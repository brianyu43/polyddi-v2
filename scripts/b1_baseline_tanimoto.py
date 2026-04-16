"""A1 Baseline: Tanimoto similarity on Morgan fingerprints for triplet DDI.

Scores each triplet (A, B, C) by aggregating pairwise Tanimoto similarities
on Morgan fingerprints (default radius=2, 1024 bits). Three aggregations are
reported: mean, max, min.

This is a pre-learning sanity baseline: if structural similarity alone
matches the trained GNN, the trained model has no added value. Expected
AUROC is near 0.5-0.6 under the hard-negative + drug-level-split regime.

Usage:
    python scripts/b1_baseline_tanimoto.py \
        --triplet-dir artifacts/faers/triplet_dataset/seed-42 \
        --drugbank-dir artifacts/data/drugbank/seed-42 \
        --output-dir artifacts/analysis/baseline_tanimoto \
        --seeds 42 43 44

Output: {output_dir}/metrics.json
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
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

AGGREGATIONS = ("mean", "max", "min")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tanimoto similarity baseline for triplet DDI prediction."
    )
    parser.add_argument("--triplet-dir", required=True, help="Prepared triplet artifact directory.")
    parser.add_argument("--drugbank-dir", required=True, help="Prepared DrugBank artifact directory.")
    parser.add_argument(
        "--output-dir",
        default="artifacts/analysis/baseline_tanimoto",
        help="Output directory for metrics.json.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds for negative resampling (Tanimoto itself is deterministic).",
    )
    parser.add_argument("--nbits", type=int, default=1024, help="Morgan FP bit size.")
    parser.add_argument("--radius", type=int, default=2, help="Morgan FP radius.")
    parser.add_argument(
        "--negative-strategy",
        default="hard",
        choices=["hard", "random"],
        help="Negative sampling strategy (paper default: hard).",
    )
    parser.add_argument("--negative-ratio", type=float, default=1.0, help="Negatives per positive.")
    return parser.parse_args(argv)


def tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """Tanimoto on binary/bit-valued vectors expressed as {0,1} floats."""
    intersection = float(np.sum(np.minimum(fp_a, fp_b)))
    union = float(np.sum(np.maximum(fp_a, fp_b)))
    if union <= 0.0:
        return 0.0
    return intersection / union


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


def score_triplets(
    triplets: torch.Tensor,
    fp_cache: dict[int, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return {aggregation: scores[N]} for mean/max/min of 3 pairwise Tanimoto."""
    rows = triplets.tolist()
    n = len(rows)
    out = {agg: np.zeros(n, dtype=np.float64) for agg in AGGREGATIONS}
    for i, (a, b, c) in enumerate(rows):
        t_ab = tanimoto_similarity(fp_cache[a], fp_cache[b])
        t_ac = tanimoto_similarity(fp_cache[a], fp_cache[c])
        t_bc = tanimoto_similarity(fp_cache[b], fp_cache[c])
        trio = (t_ab, t_ac, t_bc)
        out["mean"][i] = sum(trio) / 3.0
        out["max"][i] = max(trio)
        out["min"][i] = min(trio)
    return out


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
    test_triplets = result.split_triplets["test"]
    test_labels = result.split_labels["test"].detach().cpu().numpy().astype(np.int64)
    agg_scores = score_triplets(test_triplets, fp_cache)

    metrics_per_agg = {
        agg: compute_metrics(test_labels, agg_scores[agg]) for agg in AGGREGATIONS
    }
    return {
        "seed": int(seed),
        "n_test_total": int(test_triplets.size(0)),
        "n_test_positive": int((test_labels > 0).sum()),
        "metrics": metrics_per_agg,
    }


def aggregate_across_seeds(seed_results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for agg in AGGREGATIONS:
        aurocs = np.array([r["metrics"][agg]["auroc"] for r in seed_results], dtype=np.float64)
        auprcs = np.array([r["metrics"][agg]["auprc"] for r in seed_results], dtype=np.float64)
        summary[agg] = {
            "auroc_mean": float(np.nanmean(aurocs)),
            "auroc_std": float(np.nanstd(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
            "auprc_mean": float(np.nanmean(auprcs)),
            "auprc_std": float(np.nanstd(auprcs, ddof=1)) if len(auprcs) > 1 else 0.0,
            "seeds": [int(r["seed"]) for r in seed_results],
        }
    return summary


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
            seed=seed,
            strategy=args.negative_strategy,
            ratio=args.negative_ratio,
        )
        seed_results.append(result)
        for agg in AGGREGATIONS:
            m = result["metrics"][agg]
            LOGGER.info(
                "  seed=%d agg=%s AUROC=%.4f AUPRC=%.4f",
                seed, agg, m["auroc"], m["auprc"],
            )

    summary = aggregate_across_seeds(seed_results)
    payload = {
        "baseline": "tanimoto_morgan",
        "config": {
            "nbits": int(args.nbits),
            "radius": int(args.radius),
            "negative_strategy": str(args.negative_strategy),
            "negative_ratio": float(args.negative_ratio),
            "split": "drug_level",
            "aggregations": list(AGGREGATIONS),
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
    for agg in AGGREGATIONS:
        s = summary[agg]
        LOGGER.info(
            "  %-4s AUROC %.4f ± %.4f | AUPRC %.4f ± %.4f",
            agg, s["auroc_mean"], s["auroc_std"], s["auprc_mean"], s["auprc_std"],
        )
    return output_path


if __name__ == "__main__":
    main()
