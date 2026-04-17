from __future__ import annotations

import numpy as np
import torch
from torch import nn

from scripts.b3m_baseline_pairwise_mlp import (
    PairLogitMLP,
    aggregate_across_seeds,
    compute_metrics,
    compute_pair_logit_features,
)


class _StubScorer(nn.Module):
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


def test_compute_pair_logit_features_returns_sorted_ascending() -> None:
    # Embeddings yielding pair logits: (0,1)=0, (0,2)=1, (1,2)=1
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    model = _StubModel(_StubScorer(bias=0.0))
    triplets = torch.tensor([[0, 1, 2]], dtype=torch.long)

    features = compute_pair_logit_features(triplets, emb, model)
    assert features.shape == (1, 3)
    # Sorted ascending: min=0, median=1, max=1
    assert features[0].tolist() == [0.0, 1.0, 1.0]


def test_compute_pair_logit_features_handles_empty() -> None:
    emb = torch.zeros(3, 2)
    model = _StubModel(_StubScorer())
    empty = torch.empty((0, 3), dtype=torch.long)
    features = compute_pair_logit_features(empty, emb, model)
    assert features.shape == (0, 3)


def test_compute_pair_logit_features_permutation_invariant() -> None:
    emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    model = _StubModel(_StubScorer(bias=0.0))
    t1 = torch.tensor([[0, 1, 2]], dtype=torch.long)
    # Under canonicalization these would be identical, but the function
    # itself should give the same sorted result regardless of input order.
    t2 = torch.tensor([[2, 1, 0]], dtype=torch.long)
    f1 = compute_pair_logit_features(t1, emb, model)
    f2 = compute_pair_logit_features(t2, emb, model)
    assert torch.allclose(f1, f2)


def test_pair_logit_mlp_shapes_and_param_count() -> None:
    mlp = PairLogitMLP(hidden=16)
    x = torch.randn(5, 3)
    out = mlp(x)
    assert out.shape == (5,)
    # Linear(3,16) + Linear(16,1) = 3*16+16 + 16*1+1 = 81
    assert mlp.param_count == 81


def test_pair_logit_mlp_can_learn_identity_of_a_single_input() -> None:
    # Sanity: if the label equals sign(max_logit), the MLP should fit in a few steps.
    torch.manual_seed(0)
    mlp = PairLogitMLP(hidden=8)
    opt = torch.optim.Adam(mlp.parameters(), lr=0.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    # max > 0 ⇒ label 1; else 0
    x = torch.randn(128, 3)
    x_sorted, _ = torch.sort(x, dim=1)
    y = (x_sorted[:, 2] > 0).float()

    for _ in range(200):
        opt.zero_grad()
        loss = loss_fn(mlp(x_sorted), y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = (torch.sigmoid(mlp(x_sorted)) > 0.5).float()
    accuracy = (preds == y).float().mean().item()
    assert accuracy > 0.9


def test_compute_metrics_degenerate_and_perfect() -> None:
    assert np.isnan(compute_metrics(np.ones(3, dtype=np.int64), np.array([0.1, 0.2, 0.3]))["auroc"])
    perfect = compute_metrics(np.array([0, 0, 1, 1], dtype=np.int64), np.array([0.1, 0.2, 0.9, 1.0]))
    assert perfect["auroc"] == 1.0


def test_aggregate_across_seeds() -> None:
    seed_results = [
        {"seed": 42, "test_metrics": {"auroc": 0.60, "auprc": 0.55}},
        {"seed": 43, "test_metrics": {"auroc": 0.62, "auprc": 0.57}},
    ]
    summary = aggregate_across_seeds(seed_results)
    assert abs(summary["auroc_mean"] - 0.61) < 1e-9
    assert summary["seeds"] == [42, 43]
