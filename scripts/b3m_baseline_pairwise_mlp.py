"""A3-supp2: learnable MLP aggregation over pair logits.

Extends A3-main/supp by replacing the fixed aggregation (mean/max/min)
with a small learned MLP. Each triplet is scored as follows:

  1. Use a FROZEN pairwise link predictor to compute the 3 pair logits
     l(A,B), l(A,C), l(B,C) for the canonical triplet (A, B, C).
  2. Sort the 3 logits ascending → features [min, median, max].
     Sorting makes the feature permutation-invariant to which pair is
     assigned to which slot, which is necessary because under
     canonicalized triplets the pair indexing (A,B)/(A,C)/(B,C) has no
     intrinsic meaning beyond drug-index order.
  3. MLP head: Linear(3, 16) → ReLU → Linear(16, 1) → sigmoid.
  4. Train head only (pairwise model stays frozen) on triplet train
     split (positives + hard negatives), BCE loss.
  5. Early-stop on triplet val split AUROC. Report triplet test AUROC/
     AUPRC.

Purpose: decide whether the triplet-head gain (+17.7pt over A3-supp) is
recoverable by ANY aggregation of the same pair logits, not just fixed
mean/max/min. If the MLP stays near A3-supp numbers, the paper's claim
"irreducible to pair aggregation" is supported. If the MLP closes most
of the gap, the claim has to weaken to "fixed aggregations fail; the
triplet head is a convenient learned aggregation, not a fundamentally
different operation".

Recommended input checkpoint: the A3-supp pairwise model (v2 encoder +
fresh scorer), which represents the strongest pairwise embedding
available. Using the M2 checkpoint instead biases the experiment toward
the weaker pair logits.

Usage:
    python scripts/b3m_baseline_pairwise_mlp.py \\
        --pairwise-config configs/models/sage_pairwise.yaml \\
        --pairwise-run artifacts/runs/pairwise/sage_v2enc/seed-42 \\
        --triplet-dir artifacts/faers/triplet_dataset/seed-42 \\
        --drugbank-dir artifacts/data/drugbank/seed-42 \\
        --output-dir artifacts/analysis/baseline_pairwise_mlp \\
        --seeds 42 43 44
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from polyddi.models import build_pairwise_model
from polyddi.training.negative_sampling import augment_triplet_splits_with_negatives
from polyddi.utils.config import load_config
from polyddi.utils.io import (
    ensure_dir,
    load_prepared_pairwise_data,
    load_prepared_triplet_data,
    save_json,
)
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Learnable MLP aggregation baseline over pair logits."
    )
    parser.add_argument("--pairwise-config", required=True)
    parser.add_argument("--pairwise-run", required=True, help="Frozen pairwise model run dir.")
    parser.add_argument("--triplet-dir", required=True)
    parser.add_argument("--drugbank-dir", required=True)
    parser.add_argument(
        "--output-dir",
        default="artifacts/analysis/baseline_pairwise_mlp",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--hidden", type=int, default=16, help="MLP hidden dim.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=10, help="Early-stop patience on val AUROC.")
    parser.add_argument(
        "--negative-strategy", default="hard", choices=["hard", "random"],
    )
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    return parser.parse_args(argv)


class PairLogitMLP(nn.Module):
    """Tiny MLP over sorted pair logits."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_frozen_pairwise_model(config_path: str, run_dir: Path, input_dim: int) -> Any:
    config = load_config(config_path)
    model = build_pairwise_model(config["model"], in_channels=int(input_dim))
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    LOGGER.info("Loaded frozen pairwise model from %s", run_dir / "best_model.pt")
    return model


def compute_pair_logit_features(
    triplets: torch.Tensor,
    node_embeddings: torch.Tensor,
    model: Any,
) -> torch.Tensor:
    """Return sorted pair logits per triplet, shape [N, 3] with [min, median, max]."""
    if triplets.size(0) == 0:
        return torch.empty((0, 3), dtype=torch.float32)
    a, b, c = triplets[:, 0], triplets[:, 1], triplets[:, 2]
    pair_indices = [
        torch.stack([a, b], dim=0),
        torch.stack([a, c], dim=0),
        torch.stack([b, c], dim=0),
    ]
    scorer = model.scorer
    with torch.no_grad():
        pair_logits = torch.stack(
            [scorer(node_embeddings, idx) for idx in pair_indices],
            dim=1,
        )  # shape [N, 3]
    sorted_logits, _ = torch.sort(pair_logits, dim=1)  # ascending
    return sorted_logits.detach().cpu().float()


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


def train_and_evaluate_mlp(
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
) -> dict[str, Any]:
    torch.manual_seed(seed)
    mlp = PairLogitMLP(hidden=hidden)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    x_train = features["train"]
    y_train = torch.as_tensor(labels["train"], dtype=torch.float32)
    x_val = features["val"]
    y_val = labels["val"]
    x_test = features["test"]
    y_test = labels["test"]

    best_val_auroc = float("-inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_since_best = 0

    n = x_train.size(0)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        mlp.train()
        permutation = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = permutation[start : start + batch_size]
            optimizer.zero_grad()
            logits = mlp(x_train[idx])
            loss = loss_fn(logits, y_train[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * idx.numel()
        epoch_loss /= max(n, 1)

        mlp.eval()
        with torch.no_grad():
            val_scores = mlp(x_val).detach().cpu().numpy()
        val_metrics = compute_metrics(y_val, val_scores)
        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "val_auroc": val_metrics["auroc"],
            "val_auprc": val_metrics["auprc"],
        })

        if val_metrics["auroc"] > best_val_auroc:
            best_val_auroc = val_metrics["auroc"]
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
        test_scores = mlp(x_test).detach().cpu().numpy()
    test_metrics = compute_metrics(y_test, test_scores)

    return {
        "seed": int(seed),
        "best_val_auroc": float(best_val_auroc),
        "epochs_run": history[-1]["epoch"] if history else 0,
        "test_metrics": test_metrics,
        "n_train": int(x_train.size(0)),
        "n_val": int(x_val.size(0)),
        "n_test": int(x_test.size(0)),
        "n_test_positive": int((y_test > 0).sum()),
        "param_count": mlp.param_count,
    }


def run_single_seed(
    *,
    triplet_data: Any,
    node_embeddings: torch.Tensor,
    model: Any,
    seed: int,
    strategy: str,
    ratio: float,
    hidden: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    patience: int,
) -> dict[str, Any]:
    set_global_seed(seed)
    result = augment_triplet_splits_with_negatives(
        triplet_indices=triplet_data.triplet_indices,
        labels=triplet_data.labels,
        split_indices=triplet_data.split_indices,
        strategy=strategy,
        ratio=ratio,
        seed=seed,
    )

    features: dict[str, torch.Tensor] = {}
    labels: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        split_triplets = result.split_triplets[split_name]
        split_labels = result.split_labels[split_name].detach().cpu().numpy().astype(np.int64)
        features[split_name] = compute_pair_logit_features(split_triplets, node_embeddings, model)
        labels[split_name] = split_labels

    LOGGER.info(
        "seed=%d: feature shapes train=%s val=%s test=%s",
        seed,
        tuple(features["train"].shape),
        tuple(features["val"].shape),
        tuple(features["test"].shape),
    )
    return train_and_evaluate_mlp(
        features=features,
        labels=labels,
        hidden=hidden,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        patience=patience,
        seed=seed,
    )


def aggregate_across_seeds(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    aurocs = np.array([r["test_metrics"]["auroc"] for r in seed_results], dtype=np.float64)
    auprcs = np.array([r["test_metrics"]["auprc"] for r in seed_results], dtype=np.float64)
    return {
        "auroc_mean": float(np.nanmean(aurocs)),
        "auroc_std": float(np.nanstd(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
        "auprc_mean": float(np.nanmean(auprcs)),
        "auprc_std": float(np.nanstd(auprcs, ddof=1)) if len(auprcs) > 1 else 0.0,
        "seeds": [int(r["seed"]) for r in seed_results],
    }


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)

    triplet_data = load_prepared_triplet_data(args.triplet_dir)
    pairwise_data = load_prepared_pairwise_data(args.drugbank_dir)

    model = load_frozen_pairwise_model(
        config_path=args.pairwise_config,
        run_dir=Path(args.pairwise_run),
        input_dim=int(pairwise_data.graph.x.size(1)),
    )
    with torch.no_grad():
        node_embeddings = model.encode(pairwise_data.graph.x, pairwise_data.graph.edge_index)
    LOGGER.info("Node embeddings: shape=%s", tuple(node_embeddings.shape))

    seed_results: list[dict[str, Any]] = []
    for seed in args.seeds:
        LOGGER.info("Running MLP baseline with seed=%d", seed)
        result = run_single_seed(
            triplet_data=triplet_data,
            node_embeddings=node_embeddings,
            model=model,
            seed=seed,
            strategy=args.negative_strategy,
            ratio=args.negative_ratio,
            hidden=args.hidden,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            patience=args.patience,
        )
        seed_results.append(result)
        LOGGER.info(
            "  seed=%d best_val_auroc=%.4f test_auroc=%.4f test_auprc=%.4f (ran %d epochs, %d params)",
            seed,
            result["best_val_auroc"],
            result["test_metrics"]["auroc"],
            result["test_metrics"]["auprc"],
            result["epochs_run"],
            result["param_count"],
        )

    summary = aggregate_across_seeds(seed_results)
    payload = {
        "baseline": "pairwise_mlp_sorted_logits",
        "config": {
            "pairwise_run": str(args.pairwise_run),
            "feature": "sorted_pair_logits_min_median_max",
            "feature_dim": 3,
            "mlp_hidden": int(args.hidden),
            "epochs_max": int(args.epochs),
            "early_stop_patience": int(args.patience),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "batch_size": int(args.batch_size),
            "negative_strategy": str(args.negative_strategy),
            "negative_ratio": float(args.negative_ratio),
            "split": "drug_level",
        },
        "seeds": [int(s) for s in args.seeds],
        "per_seed": seed_results,
        "summary": summary,
    }

    output_path = ensure_dir(args.output_dir) / "metrics.json"
    save_json(payload, output_path)
    LOGGER.info(
        "Summary across %d seed(s): AUROC %.4f ± %.4f | AUPRC %.4f ± %.4f",
        len(args.seeds),
        summary["auroc_mean"], summary["auroc_std"],
        summary["auprc_mean"], summary["auprc_std"],
    )
    return output_path


if __name__ == "__main__":
    main()
