"""A2 Baseline: Morgan fingerprint + RandomForest for triplet DDI.

Builds a triplet feature vector by concatenating the three drugs' Morgan
fingerprints (radius=2, 1024 bits) in canonical order, producing a 3072-dim
vector. Trains sklearn RandomForestClassifier on the train split (positives
+ hard negatives) and evaluates on the test split.

Purpose: measure how much a simple learned non-GNN model can extract from
pairwise chemical features alone. Expected to improve over Tanimoto A1 but
fall below the trained GNN (paper_plan §1-A).

Usage:
    python scripts/b2_baseline_rf.py \
        --triplet-dir artifacts/faers/triplet_dataset/seed-42 \
        --drugbank-dir artifacts/data/drugbank/seed-42 \
        --output-dir artifacts/analysis/baseline_rf \
        --seeds 42 43 44

Output: {output_dir}/metrics.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from polyddi.data.features import smiles_to_morgan
from polyddi.training.negative_sampling import augment_triplet_splits_with_negatives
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
        description="Morgan FP + RandomForest baseline for triplet DDI prediction."
    )
    parser.add_argument("--triplet-dir", required=True, help="Prepared triplet artifact directory.")
    parser.add_argument("--drugbank-dir", required=True, help="Prepared DrugBank artifact directory.")
    parser.add_argument(
        "--output-dir",
        default="artifacts/analysis/baseline_rf",
        help="Output directory for metrics.json.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds (drive negative sampling + RF random_state).",
    )
    parser.add_argument("--nbits", type=int, default=1024, help="Morgan FP bit size.")
    parser.add_argument("--radius", type=int, default=2, help="Morgan FP radius.")
    parser.add_argument(
        "--n-estimators", type=int, default=500, help="Number of trees in the RF."
    )
    parser.add_argument(
        "--n-jobs", type=int, default=-1, help="Parallelism for RF training."
    )
    parser.add_argument(
        "--negative-strategy",
        default="hard",
        choices=["hard", "random"],
        help="Negative sampling strategy (paper default: hard).",
    )
    parser.add_argument("--negative-ratio", type=float, default=1.0, help="Negatives per positive.")
    return parser.parse_args(argv)


def build_fingerprint_cache(
    drug_smiles: dict[str, str],
    drug_id_map: dict[str, int],
    nbits: int,
    radius: int,
) -> dict[int, np.ndarray]:
    """Precompute one Morgan FP per drug index. Missing SMILES → zero vector."""
    cache: dict[int, np.ndarray] = {}
    missing = 0
    for drug_id, idx in drug_id_map.items():
        smiles = drug_smiles.get(drug_id)
        fp: np.ndarray | None = None
        if smiles:
            fp = smiles_to_morgan(smiles, nbits=nbits, radius=radius)
        if fp is None:
            missing += 1
            fp = np.zeros(nbits, dtype=np.float32)
        cache[int(idx)] = fp
    LOGGER.info(
        "Morgan FP cache: %d drugs mapped, %d missing/invalid SMILES.",
        len(cache),
        missing,
    )
    return cache


def build_feature_matrix(
    triplets: torch.Tensor,
    fp_cache: dict[int, np.ndarray],
    nbits: int,
) -> np.ndarray:
    """Concat 3 drugs' Morgan FPs (canonical triplet order) → (N, 3*nbits).

    Triplets are already canonicalized (sorted by drug index) upstream in
    augment_triplet_splits_with_negatives, so the concatenation is
    deterministic and order-invariant.
    """
    rows = triplets.tolist()
    feat = np.zeros((len(rows), 3 * nbits), dtype=np.float32)
    for i, (a, b, c) in enumerate(rows):
        feat[i, 0:nbits] = fp_cache[a]
        feat[i, nbits : 2 * nbits] = fp_cache[b]
        feat[i, 2 * nbits : 3 * nbits] = fp_cache[c]
    return feat


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


def run_single_seed(
    triplet_data: Any,
    fp_cache: dict[int, np.ndarray],
    nbits: int,
    n_estimators: int,
    n_jobs: int,
    seed: int,
    strategy: str,
    ratio: float,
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

    train_triplets = result.split_triplets["train"]
    train_labels = result.split_labels["train"].detach().cpu().numpy().astype(np.int64)
    test_triplets = result.split_triplets["test"]
    test_labels = result.split_labels["test"].detach().cpu().numpy().astype(np.int64)

    x_train = build_feature_matrix(train_triplets, fp_cache, nbits)
    x_test = build_feature_matrix(test_triplets, fp_cache, nbits)

    LOGGER.info(
        "Fitting RF: train=(%d, %d) test=(%d, %d) n_estimators=%d",
        x_train.shape[0], x_train.shape[1],
        x_test.shape[0], x_test.shape[1],
        n_estimators,
    )
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=n_jobs,
    )
    clf.fit(x_train, train_labels)
    test_scores = clf.predict_proba(x_test)[:, 1]

    metrics = compute_metrics(test_labels, test_scores)
    return {
        "seed": int(seed),
        "n_train_total": int(train_triplets.size(0)),
        "n_train_positive": int((train_labels > 0).sum()),
        "n_test_total": int(test_triplets.size(0)),
        "n_test_positive": int((test_labels > 0).sum()),
        "metrics": metrics,
    }


def aggregate_across_seeds(seed_results: list[dict[str, Any]]) -> dict[str, float]:
    aurocs = np.array([r["metrics"]["auroc"] for r in seed_results], dtype=np.float64)
    auprcs = np.array([r["metrics"]["auprc"] for r in seed_results], dtype=np.float64)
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

    fp_cache = build_fingerprint_cache(
        drug_smiles=pairwise_data.drug_smiles,
        drug_id_map=pairwise_data.drug_id_map,
        nbits=args.nbits,
        radius=args.radius,
    )

    seed_results: list[dict[str, Any]] = []
    for seed in args.seeds:
        LOGGER.info("Running baseline with seed=%d", seed)
        result = run_single_seed(
            triplet_data=triplet_data,
            fp_cache=fp_cache,
            nbits=args.nbits,
            n_estimators=args.n_estimators,
            n_jobs=args.n_jobs,
            seed=seed,
            strategy=args.negative_strategy,
            ratio=args.negative_ratio,
        )
        seed_results.append(result)
        m = result["metrics"]
        LOGGER.info(
            "  seed=%d AUROC=%.4f AUPRC=%.4f (train=%d, test=%d)",
            seed, m["auroc"], m["auprc"],
            result["n_train_total"], result["n_test_total"],
        )

    summary = aggregate_across_seeds(seed_results)
    payload = {
        "baseline": "morgan_rf_concat",
        "config": {
            "nbits": int(args.nbits),
            "radius": int(args.radius),
            "feature": "canonical_concat_3x_morgan_fp",
            "feature_dim": 3 * int(args.nbits),
            "model": "sklearn.RandomForestClassifier",
            "n_estimators": int(args.n_estimators),
            "negative_strategy": str(args.negative_strategy),
            "negative_ratio": float(args.negative_ratio),
            "split": "drug_level",
        },
        "seeds": [int(s) for s in args.seeds],
        "per_seed": seed_results,
        "summary": summary,
    }

    output_dir = ensure_dir(args.output_dir)
    output_path = output_dir / "metrics.json"
    save_json(payload, output_path)
    LOGGER.info("Wrote metrics to %s", output_path)

    LOGGER.info("=== Summary across %d seed(s) ===", len(args.seeds))
    LOGGER.info(
        "  AUROC %.4f ± %.4f | AUPRC %.4f ± %.4f",
        summary["auroc_mean"], summary["auroc_std"],
        summary["auprc_mean"], summary["auprc_std"],
    )
    return output_path


if __name__ == "__main__":
    main()
