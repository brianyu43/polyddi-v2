from __future__ import annotations

import numpy as np
import torch

from scripts.b2_baseline_rf import (
    aggregate_across_seeds,
    build_feature_matrix,
    compute_metrics,
)


def test_build_feature_matrix_concatenates_three_fps_in_order() -> None:
    nbits = 4
    fp_cache = {
        0: np.array([1, 1, 0, 0], dtype=np.float32),
        1: np.array([0, 1, 1, 0], dtype=np.float32),
        2: np.array([0, 0, 1, 1], dtype=np.float32),
    }
    triplets = torch.tensor([[0, 1, 2]], dtype=torch.long)
    feat = build_feature_matrix(triplets, fp_cache, nbits)

    assert feat.shape == (1, 3 * nbits)
    assert np.array_equal(feat[0, 0:nbits], fp_cache[0])
    assert np.array_equal(feat[0, nbits : 2 * nbits], fp_cache[1])
    assert np.array_equal(feat[0, 2 * nbits : 3 * nbits], fp_cache[2])


def test_build_feature_matrix_multiple_triplets() -> None:
    nbits = 3
    fp_cache = {
        0: np.array([1, 0, 0], dtype=np.float32),
        1: np.array([0, 1, 0], dtype=np.float32),
        2: np.array([0, 0, 1], dtype=np.float32),
        3: np.array([1, 1, 1], dtype=np.float32),
    }
    triplets = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    feat = build_feature_matrix(triplets, fp_cache, nbits)

    assert feat.shape == (2, 9)
    # Row 0: [0|1|2]
    assert feat[0].tolist() == [1, 0, 0, 0, 1, 0, 0, 0, 1]
    # Row 1: [1|2|3]
    assert feat[1].tolist() == [0, 1, 0, 0, 0, 1, 1, 1, 1]


def test_compute_metrics_single_class_returns_nan() -> None:
    labels = np.ones(4, dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    m = compute_metrics(labels, scores)
    assert np.isnan(m["auroc"])
    assert np.isnan(m["auprc"])


def test_compute_metrics_perfect_classifier() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.9, 1.0])
    m = compute_metrics(labels, scores)
    assert m["auroc"] == 1.0
    assert m["auprc"] == 1.0


def test_aggregate_across_seeds_computes_mean_and_std() -> None:
    seed_results = [
        {"seed": 42, "metrics": {"auroc": 0.70, "auprc": 0.65}},
        {"seed": 43, "metrics": {"auroc": 0.72, "auprc": 0.67}},
        {"seed": 44, "metrics": {"auroc": 0.68, "auprc": 0.63}},
    ]
    summary = aggregate_across_seeds(seed_results)
    assert abs(summary["auroc_mean"] - 0.70) < 1e-9
    assert summary["auroc_std"] > 0
    assert summary["seeds"] == [42, 43, 44]
