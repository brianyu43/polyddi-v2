from __future__ import annotations

import json
from pathlib import Path

import torch

from polyddi.models import (
    AttentionPoolHead,
    PairwiseEncoderTripletModel,
    SymmetricPolynomialHead,
    build_pairwise_model,
    load_pairwise_encoder_from_checkpoint,
)
from polyddi.utils.io import save_json


def test_symmetric_polynomial_head_is_permutation_invariant() -> None:
    head = SymmetricPolynomialHead(input_dim=6, hidden_dim=8)
    embeddings = torch.randn(4, 3, 6)
    permuted = embeddings[:, [2, 0, 1], :]

    output = head(embeddings)
    permuted_output = head(permuted)

    assert output.shape == (4,)
    assert torch.all((output >= 0.0) & (output <= 1.0))
    assert torch.allclose(output, permuted_output, atol=1e-6)


def test_attention_pool_head_forward_and_permutation_invariance() -> None:
    head = AttentionPoolHead(input_dim=5, hidden_dim=7)
    embeddings = torch.randn(3, 3, 5)
    permuted = embeddings[:, [1, 2, 0], :]

    output = head(embeddings)
    permuted_output = head(permuted)

    assert output.shape == (3,)
    assert torch.all((output >= 0.0) & (output <= 1.0))
    assert torch.allclose(output, permuted_output, atol=1e-6)


def test_pairwise_encoder_triplet_model_loads_checkpoint_and_scores_triplets(tmp_path: Path) -> None:
    config = {
        "encoder": {
            "type": "sage",
            "hidden_channels": 8,
            "out_channels": 4,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "scorer": {"type": "dot_product"},
    }
    pairwise_model = build_pairwise_model(config, in_channels=4)
    checkpoint_path = tmp_path / "run" / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": pairwise_model.state_dict()}, checkpoint_path)
    save_json({"model": config}, checkpoint_path.parent / "resolved_config.json")

    encoder = load_pairwise_encoder_from_checkpoint(checkpoint_path, in_channels=4)
    head = SymmetricPolynomialHead(input_dim=encoder.output_dim, hidden_dim=6)
    model = PairwiseEncoderTripletModel(encoder=encoder, head=head, freeze_encoder=True)

    x = torch.randn(6, 4)
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]],
        dtype=torch.long,
    )
    triplet_indices = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)

    output = model(x, edge_index, triplet_indices)

    assert output.shape == (2,)
    assert torch.all((output >= 0.0) & (output <= 1.0))
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
