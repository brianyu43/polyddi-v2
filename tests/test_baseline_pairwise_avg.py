from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts.b3_baseline_pairwise_avg import (
    AGGREGATIONS,
    aggregate_across_seeds,
    compute_metrics,
    score_triplets,
)


class _StubScorer(nn.Module):
    """Matches BinaryPairwiseScorer API: logits = <x, y> + bias."""

    def __init__(self, bias: float = 0.0) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(bias))

    def forward(self, node_embeddings: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        left = node_embeddings[edge_label_index[0]]
        right = node_embeddings[edge_label_index[1]]
        return (left * right).sum(dim=-1) + self.bias


class _StubModel(nn.Module):
    def __init__(self, scorer: _StubScorer) -> None:
        super().__init__()
        self.scorer = scorer


def test_score_triplets_returns_three_aggregations() -> None:
    # Embeddings chosen so pair logits are distinct and known:
    # emb[0] = (1,0), emb[1] = (0,1), emb[2] = (1,1)
    # <0,1>=0, <0,2>=1, <1,2>=1
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    model = _StubModel(_StubScorer(bias=0.0))
    triplets = torch.tensor([[0, 1, 2]], dtype=torch.long)

    scores = score_triplets(triplets, emb, model)

    assert set(scores.keys()) == set(AGGREGATIONS)
    assert abs(scores["mean"][0] - (0.0 + 1.0 + 1.0) / 3.0) < 1e-6
    assert scores["max"][0] == 1.0
    assert scores["min"][0] == 0.0


def test_score_triplets_applies_bias() -> None:
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    model = _StubModel(_StubScorer(bias=0.5))
    triplets = torch.tensor([[0, 1, 2]], dtype=torch.long)

    scores = score_triplets(triplets, emb, model)
    # logits with bias: 0.5, 1.5, 1.5
    assert abs(scores["mean"][0] - (0.5 + 1.5 + 1.5) / 3.0) < 1e-6
    assert abs(scores["max"][0] - 1.5) < 1e-6
    assert abs(scores["min"][0] - 0.5) < 1e-6


def test_score_triplets_handles_empty() -> None:
    emb = torch.zeros(3, 2)
    model = _StubModel(_StubScorer())
    triplets = torch.empty((0, 3), dtype=torch.long)
    scores = score_triplets(triplets, emb, model)
    for agg in AGGREGATIONS:
        assert scores[agg].shape == (0,)


def test_score_triplets_multiple_rows() -> None:
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    model = _StubModel(_StubScorer(bias=0.0))
    triplets = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.long)

    scores = score_triplets(triplets, emb, model)
    assert scores["mean"].shape == (2,)
    # Row 0: <0,1>=0, <0,2>=1, <1,2>=1  => mean=2/3
    # Row 1: <0,2>=1, <0,3>=2, <2,3>=2  => mean=5/3, max=2, min=1
    assert abs(scores["mean"][1] - 5.0 / 3.0) < 1e-6
    assert abs(scores["max"][1] - 2.0) < 1e-6
    assert abs(scores["min"][1] - 1.0) < 1e-6


def test_compute_metrics_perfect_and_degenerate() -> None:
    assert np.isnan(compute_metrics(np.ones(3, dtype=np.int64), np.array([0.1, 0.2, 0.3]))["auroc"])
    perfect = compute_metrics(np.array([0, 0, 1, 1], dtype=np.int64), np.array([0.1, 0.2, 0.9, 1.0]))
    assert perfect["auroc"] == 1.0
    assert perfect["auprc"] == 1.0


def test_aggregate_across_seeds_computes_summary() -> None:
    seed_results = [
        {
            "seed": 42,
            "metrics": {
                "mean": {"auroc": 0.70, "auprc": 0.65},
                "max": {"auroc": 0.72, "auprc": 0.67},
                "min": {"auroc": 0.68, "auprc": 0.63},
            },
        },
        {
            "seed": 43,
            "metrics": {
                "mean": {"auroc": 0.72, "auprc": 0.67},
                "max": {"auroc": 0.74, "auprc": 0.69},
                "min": {"auroc": 0.70, "auprc": 0.65},
            },
        },
    ]
    summary = aggregate_across_seeds(seed_results)
    assert set(summary.keys()) == set(AGGREGATIONS)
    assert abs(summary["mean"]["auroc_mean"] - 0.71) < 1e-9
    assert summary["mean"]["seeds"] == [42, 43]
