"""A5: emit a single parquet of per-triplet scores for every baseline.

Rebuilds the seed=42 drug-level + hard-negative test split and produces
one parquet where each row is a test triplet (positive or hard-neg)
with scores from all baselines aligned side-by-side. Downstream use:
case-study selection (Phase B).

Baselines included:
  - A1 Tanimoto (mean / max / min)
  - A2 Morgan + RandomForest (RF retrained at seed=42)
  - A3-main pairwise-avg (M2 SAGE, mean / max / min)
  - A3-supp pairwise-avg (v2-enc SAGE, mean / max / min)
  - A3-supp2 pairwise MLP (v2-enc, MLP retrained at seed=42)
  - PolyDDI v2 finetuned_symmetric_hard (triplet head inference)

Output columns:
  triplet_a, triplet_b, triplet_c         canonical sorted drug indices
  label                                    1 positive, 0 hard-negative
  row_kind                                 "positive" or "negative"
  drug_a_id, drug_b_id, drug_c_id          DrugBank IDs (if resolvable)
  drug_a_name, drug_b_name, drug_c_name    Display names (if resolvable)
  score_tanimoto_{mean,max,min}
  score_morgan_rf
  score_pairavg_m2_{mean,max,min}
  score_pairavg_v2enc_{mean,max,min}
  score_pairmlp_v2enc
  score_polyddi_v2

Usage (VM):
    python scripts/aggregate_predictions.py \\
        --pairwise-config configs/models/sage_pairwise.yaml \\
        --m2-pairwise-run artifacts/runs/pairwise/sage/seed-42 \\
        --v2enc-pairwise-run artifacts/runs/pairwise/sage_v2enc/seed-42 \\
        --v2-triplet-config configs/models/finetuned_symmetric_triplet_hard.yaml \\
        --v2-triplet-run artifacts/runs/triplet/finetuned_symmetric_hard/seed-42 \\
        --triplet-dir artifacts/faers/triplet_dataset/seed-42 \\
        --drugbank-dir artifacts/data/drugbank/seed-42 \\
        --output results/predictions_all_baselines.parquet \\
        --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Make the sibling scripts importable when this module is run directly
# (e.g. `python scripts/aggregate_predictions.py` from the repo root).
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from polyddi.models import build_pairwise_model, build_triplet_model
from polyddi.training.negative_sampling import augment_triplet_splits_with_negatives
from polyddi.utils.config import load_config
from polyddi.utils.io import (
    load_json,
    load_prepared_pairwise_data,
    load_prepared_triplet_data,
)
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed

# Reuse already-validated scoring utilities from the baseline scripts
from scripts.b1_baseline_tanimoto import (
    build_fingerprint_cache,
    score_triplets as score_triplets_tanimoto,
)
from scripts.b2_baseline_rf import build_feature_matrix as build_rf_features
from scripts.b3_baseline_pairwise_avg import score_triplets as score_triplets_pairavg
from scripts.b3m_baseline_pairwise_mlp import (
    PairLogitMLP,
    compute_pair_logit_features,
)


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Emit per-triplet baseline predictions parquet.")
    parser.add_argument("--pairwise-config", required=True)
    parser.add_argument("--m2-pairwise-run", required=True)
    parser.add_argument("--v2enc-pairwise-run", required=True)
    parser.add_argument("--v2-triplet-config", required=True)
    parser.add_argument("--v2-triplet-run", required=True)
    parser.add_argument("--triplet-dir", required=True)
    parser.add_argument("--drugbank-dir", required=True)
    parser.add_argument("--output", default="results/predictions_all_baselines.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negative-strategy", default="hard", choices=["hard", "random"])
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    # Re-training hyperparams for RF (must match b2_baseline_rf defaults)
    parser.add_argument("--rf-n-estimators", type=int, default=500)
    parser.add_argument("--rf-nbits", type=int, default=1024)
    parser.add_argument("--rf-radius", type=int, default=2)
    # MLP hyperparams (must match b3m defaults used at evaluation time)
    parser.add_argument("--mlp-hidden", type=int, default=16)
    parser.add_argument("--mlp-epochs", type=int, default=50)
    parser.add_argument("--mlp-lr", type=float, default=1e-3)
    parser.add_argument("--mlp-weight-decay", type=float, default=1e-4)
    parser.add_argument("--mlp-batch-size", type=int, default=256)
    parser.add_argument("--mlp-patience", type=int, default=10)
    return parser.parse_args(argv)


def load_pairwise(config_path: str, run_dir: Path, input_dim: int) -> Any:
    config = load_config(config_path)
    model = build_pairwise_model(config["model"], in_channels=int(input_dim))
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model


def load_v2_triplet(config_path: str, run_dir: Path, input_dim: int) -> Any:
    config = load_config(config_path)
    model = build_triplet_model(config, in_channels=int(input_dim))
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def score_v2_triplet(model: Any, graph: Any, triplets: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        node_emb = model.encode(graph.x, graph.edge_index)
        logits = model.score_triplets(node_emb, triplets).reshape(-1)
    return logits.detach().cpu().numpy().astype(np.float64)


def score_morgan_rf(
    *,
    fp_cache: dict[int, np.ndarray],
    nbits: int,
    n_estimators: int,
    train_triplets: torch.Tensor,
    train_labels: np.ndarray,
    test_triplets: torch.Tensor,
    seed: int,
) -> np.ndarray:
    x_train = build_rf_features(train_triplets, fp_cache, nbits)
    x_test = build_rf_features(test_triplets, fp_cache, nbits)
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    clf.fit(x_train, train_labels)
    return clf.predict_proba(x_test)[:, 1].astype(np.float64)


def train_and_score_pair_mlp(
    *,
    features: dict[str, torch.Tensor],
    labels: dict[str, np.ndarray],
    hidden: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    patience: int,
    seed: int,
) -> np.ndarray:
    """Retrain the A3-supp2 MLP at the canonical seed and emit test scores."""
    torch.manual_seed(seed)
    mlp = PairLogitMLP(hidden=hidden)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    x_train = features["train"]
    y_train = torch.as_tensor(labels["train"], dtype=torch.float32)
    x_val = features["val"]
    y_val = labels["val"]

    best_val_auroc = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_since_best = 0

    from sklearn.metrics import roc_auc_score

    n = x_train.size(0)
    for epoch in range(1, epochs + 1):
        mlp.train()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(mlp(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
        mlp.eval()
        with torch.no_grad():
            val_scores = mlp(x_val).detach().cpu().numpy()
        if len(np.unique(y_val)) < 2:
            val_auroc = float("nan")
        else:
            val_auroc = float(roc_auc_score(y_val, val_scores))
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                break

    if best_state is not None:
        mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        test_scores = mlp(features["test"]).detach().cpu().numpy().astype(np.float64)
    LOGGER.info("A3-supp2 MLP: best_val_auroc=%.4f", best_val_auroc)
    return test_scores


def resolve_drug_name_map(pairwise_data: Any, drugbank_dir: Path) -> tuple[dict[int, str], dict[int, str]]:
    """Return (idx_to_drugbank_id, idx_to_name) dicts."""
    idx_to_id: dict[int, str] = {}
    for drug_id, idx in pairwise_data.drug_id_map.items():
        idx_to_id[int(idx)] = str(drug_id)

    vocab_path = Path(drugbank_dir) / "drugbank_vocabulary.json"
    idx_to_name: dict[int, str] = {}
    if vocab_path.exists():
        vocab = load_json(vocab_path)
        id_to_name: dict[str, str] = {}
        for entry in vocab.get("entries", []) if isinstance(vocab, dict) else []:
            drug_id = entry.get("drugbank_id") or entry.get("id")
            name = entry.get("name") or entry.get("canonical_name")
            if drug_id and name:
                id_to_name[str(drug_id)] = str(name)
        for idx, drug_id in idx_to_id.items():
            if drug_id in id_to_name:
                idx_to_name[idx] = id_to_name[drug_id]
    return idx_to_id, idx_to_name


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    set_global_seed(args.seed)

    triplet_data = load_prepared_triplet_data(args.triplet_dir)
    pairwise_data = load_prepared_pairwise_data(args.drugbank_dir)
    input_dim = int(pairwise_data.graph.x.size(1))

    # 1. Canonical seed-42 hard-neg augmentation (applies to ALL baselines)
    augmented = augment_triplet_splits_with_negatives(
        triplet_indices=triplet_data.triplet_indices,
        labels=triplet_data.labels,
        split_indices=triplet_data.split_indices,
        strategy=args.negative_strategy,
        ratio=args.negative_ratio,
        seed=args.seed,
    )
    train_triplets = augmented.split_triplets["train"]
    train_labels_np = augmented.split_labels["train"].detach().cpu().numpy().astype(np.int64)
    val_triplets = augmented.split_triplets["val"]
    val_labels_np = augmented.split_labels["val"].detach().cpu().numpy().astype(np.int64)
    test_triplets = augmented.split_triplets["test"]
    test_labels_np = augmented.split_labels["test"].detach().cpu().numpy().astype(np.int64)
    LOGGER.info(
        "Splits (seed=%d, %s, ratio=%.2f): train=%d val=%d test=%d (test_pos=%d)",
        args.seed, args.negative_strategy, args.negative_ratio,
        train_triplets.size(0), val_triplets.size(0), test_triplets.size(0),
        int((test_labels_np > 0).sum()),
    )

    # 2. Drug lookups
    idx_to_id, idx_to_name = resolve_drug_name_map(pairwise_data, Path(args.drugbank_dir))

    # 3. Tanimoto baseline
    LOGGER.info("Scoring: A1 Tanimoto")
    fp_cache = build_fingerprint_cache(
        drug_smiles=pairwise_data.drug_smiles,
        drug_id_map=pairwise_data.drug_id_map,
        nbits=args.rf_nbits,
        radius=args.rf_radius,
    )
    tanimoto_scores = score_triplets_tanimoto(test_triplets, fp_cache)

    # 4. Morgan + RF (retrain at seed=42)
    LOGGER.info("Scoring: A2 Morgan+RF (retraining at seed=%d)", args.seed)
    morgan_rf_scores = score_morgan_rf(
        fp_cache=fp_cache,
        nbits=args.rf_nbits,
        n_estimators=args.rf_n_estimators,
        train_triplets=train_triplets,
        train_labels=train_labels_np,
        test_triplets=test_triplets,
        seed=args.seed,
    )

    # 5. A3-main pairwise-avg (M2 SAGE)
    LOGGER.info("Scoring: A3-main pairwise-avg (M2)")
    model_m2 = load_pairwise(args.pairwise_config, Path(args.m2_pairwise_run), input_dim)
    with torch.no_grad():
        node_emb_m2 = model_m2.encode(pairwise_data.graph.x, pairwise_data.graph.edge_index)
    pairavg_m2_scores = score_triplets_pairavg(test_triplets, node_emb_m2, model_m2)

    # 6. A3-supp pairwise-avg (v2-enc)
    LOGGER.info("Scoring: A3-supp pairwise-avg (v2-enc)")
    model_v2enc = load_pairwise(args.pairwise_config, Path(args.v2enc_pairwise_run), input_dim)
    with torch.no_grad():
        node_emb_v2enc = model_v2enc.encode(pairwise_data.graph.x, pairwise_data.graph.edge_index)
    pairavg_v2enc_scores = score_triplets_pairavg(test_triplets, node_emb_v2enc, model_v2enc)

    # 7. A3-supp2 pairwise MLP (retrain at seed=42, using v2-enc pair logits)
    LOGGER.info("Scoring: A3-supp2 pairwise MLP (retraining at seed=%d)", args.seed)
    mlp_features = {
        "train": compute_pair_logit_features(train_triplets, node_emb_v2enc, model_v2enc),
        "val": compute_pair_logit_features(val_triplets, node_emb_v2enc, model_v2enc),
        "test": compute_pair_logit_features(test_triplets, node_emb_v2enc, model_v2enc),
    }
    mlp_labels = {
        "train": train_labels_np,
        "val": val_labels_np,
        "test": test_labels_np,
    }
    pairmlp_scores = train_and_score_pair_mlp(
        features=mlp_features,
        labels=mlp_labels,
        hidden=args.mlp_hidden,
        epochs=args.mlp_epochs,
        lr=args.mlp_lr,
        weight_decay=args.mlp_weight_decay,
        batch_size=args.mlp_batch_size,
        patience=args.mlp_patience,
        seed=args.seed,
    )

    # 8. PolyDDI v2 triplet head
    LOGGER.info("Scoring: PolyDDI v2 (finetuned_symmetric_hard)")
    v2_model = load_v2_triplet(
        args.v2_triplet_config, Path(args.v2_triplet_run), input_dim,
    )
    v2_scores = score_v2_triplet(v2_model, pairwise_data.graph, test_triplets)

    # 9. Assemble dataframe
    LOGGER.info("Assembling parquet")
    test_rows = test_triplets.tolist()
    n = len(test_rows)
    df = pd.DataFrame({
        "triplet_a": [r[0] for r in test_rows],
        "triplet_b": [r[1] for r in test_rows],
        "triplet_c": [r[2] for r in test_rows],
        "label": test_labels_np.astype(np.int64),
        "row_kind": np.where(test_labels_np > 0, "positive", "negative"),
        "drug_a_id": [idx_to_id.get(r[0], "") for r in test_rows],
        "drug_b_id": [idx_to_id.get(r[1], "") for r in test_rows],
        "drug_c_id": [idx_to_id.get(r[2], "") for r in test_rows],
        "drug_a_name": [idx_to_name.get(r[0], "") for r in test_rows],
        "drug_b_name": [idx_to_name.get(r[1], "") for r in test_rows],
        "drug_c_name": [idx_to_name.get(r[2], "") for r in test_rows],
        "score_tanimoto_mean": tanimoto_scores["mean"],
        "score_tanimoto_max": tanimoto_scores["max"],
        "score_tanimoto_min": tanimoto_scores["min"],
        "score_morgan_rf": morgan_rf_scores,
        "score_pairavg_m2_mean": pairavg_m2_scores["mean"],
        "score_pairavg_m2_max": pairavg_m2_scores["max"],
        "score_pairavg_m2_min": pairavg_m2_scores["min"],
        "score_pairavg_v2enc_mean": pairavg_v2enc_scores["mean"],
        "score_pairavg_v2enc_max": pairavg_v2enc_scores["max"],
        "score_pairavg_v2enc_min": pairavg_v2enc_scores["min"],
        "score_pairmlp_v2enc": pairmlp_scores,
        "score_polyddi_v2": v2_scores,
    })
    assert len(df) == n

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    LOGGER.info("Wrote %d rows x %d cols to %s", len(df), len(df.columns), output_path)
    LOGGER.info("Positives: %d  Negatives: %d", int((df.label > 0).sum()), int((df.label == 0).sum()))
    return output_path


if __name__ == "__main__":
    main()
