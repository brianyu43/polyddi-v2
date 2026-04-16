from __future__ import annotations

import numpy as np
import torch

from scripts.b1_baseline_tanimoto import (
    AGGREGATIONS,
    aggregate_across_seeds,
    compute_metrics,
    score_triplets,
    tanimoto_similarity,
)


def test_tanimoto_similarity_identical_is_one() -> None:
    fp = np.array([1, 1, 0, 0, 1], dtype=np.float32)
    assert tanimoto_similarity(fp, fp) == 1.0


def test_tanimoto_similarity_disjoint_is_zero() -> None:
    a = np.array([1, 1, 0, 0, 0], dtype=np.float32)
    b = np.array([0, 0, 1, 1, 1], dtype=np.float32)
    assert tanimoto_similarity(a, b) == 0.0


def test_tanimoto_similarity_all_zero_is_zero() -> None:
    z = np.zeros(5, dtype=np.float32)
    assert tanimoto_similarity(z, z) == 0.0


def test_tanimoto_similarity_partial_overlap() -> None:
    a = np.array([1, 1, 1, 0, 0], dtype=np.float32)
    b = np.array([1, 1, 0, 0, 0], dtype=np.float32)
    # intersection=2, union=3
    assert abs(tanimoto_similarity(a, b) - 2.0 / 3.0) < 1e-9


def test_score_triplets_returns_three_aggregations_per_triplet() -> None:
    fp_cache = {
        0: np.array([1, 1, 0, 0], dtype=np.float32),
        1: np.array([1, 0, 0, 0], dtype=np.float32),
        2: np.array([0, 0, 1, 1], dtype=np.float32),
    }
    triplets = torch.tensor([[0, 1, 2]], dtype=torch.long)
    scores = score_triplets(triplets, fp_cache)

    # t(0,1)=1/2, t(0,2)=0, t(1,2)=0
    assert set(scores.keys()) == set(AGGREGATIONS)
    assert abs(scores["mean"][0] - (0.5 + 0.0 + 0.0) / 3.0) < 1e-9
    assert scores["max"][0] == 0.5
    assert scores["min"][0] == 0.0


def test_compute_metrics_returns_nan_for_single_class() -> None:
    labels = np.ones(5, dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    metrics = compute_metrics(labels, scores)
    assert np.isnan(metrics["auroc"])
    assert np.isnan(metrics["auprc"])


def test_compute_metrics_perfect_separator() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.9, 1.0])
    metrics = compute_metrics(labels, scores)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0


def test_aggregate_across_seeds_computes_mean_and_std() -> None:
    seed_results = [
        {
            "seed": 42,
            "metrics": {
                "mean": {"auroc": 0.60, "auprc": 0.55},
                "max": {"auroc": 0.70, "auprc": 0.65},
                "min": {"auroc": 0.50, "auprc": 0.45},
            },
        },
        {
            "seed": 43,
            "metrics": {
                "mean": {"auroc": 0.62, "auprc": 0.57},
                "max": {"auroc": 0.72, "auprc": 0.67},
                "min": {"auroc": 0.52, "auprc": 0.47},
            },
        },
    ]
    summary = aggregate_across_seeds(seed_results)
    assert set(summary.keys()) == set(AGGREGATIONS)
    assert abs(summary["mean"]["auroc_mean"] - 0.61) < 1e-9
    assert summary["mean"]["auroc_std"] > 0
    assert summary["mean"]["seeds"] == [42, 43]
