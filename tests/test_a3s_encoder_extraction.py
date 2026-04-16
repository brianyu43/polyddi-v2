from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.b3s_train_pairwise_scorer_v2enc import (
    ENCODER_PREFIX,
    extract_encoder_state_dict,
    freeze_encoder,
)


class _StubEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)


class _StubModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _StubEncoder()
        self.head = nn.Linear(4, 1)


def _write_fake_triplet_checkpoint(tmp_path: Path) -> Path:
    # Mimics the real triplet checkpoint structure: nested encoder.* + head.* keys.
    state = {
        f"{ENCODER_PREFIX}convs.0.lin_l.weight": torch.randn(2, 3),
        f"{ENCODER_PREFIX}convs.0.lin_l.bias": torch.randn(2),
        "head.mlp.0.weight": torch.randn(1, 2),
        "head.mlp.0.bias": torch.randn(1),
    }
    checkpoint = {"model_state_dict": state}
    path = tmp_path / "best_model.pt"
    torch.save(checkpoint, path)
    return path


def test_extract_encoder_state_dict_strips_prefix_and_drops_head(tmp_path: Path) -> None:
    ckpt_path = _write_fake_triplet_checkpoint(tmp_path)
    encoder_state = extract_encoder_state_dict(ckpt_path)

    assert set(encoder_state.keys()) == {
        "convs.0.lin_l.weight",
        "convs.0.lin_l.bias",
    }
    for key in encoder_state.keys():
        assert not key.startswith(ENCODER_PREFIX)


def test_extract_encoder_state_dict_raises_on_missing_encoder(tmp_path: Path) -> None:
    state = {"head.mlp.weight": torch.randn(1, 2)}
    checkpoint = {"model_state_dict": state}
    path = tmp_path / "best_model.pt"
    torch.save(checkpoint, path)

    with pytest.raises(ValueError, match="No keys starting with"):
        extract_encoder_state_dict(path)


def test_freeze_encoder_sets_requires_grad_false_on_all_encoder_params() -> None:
    model = _StubModel()
    for parameter in model.encoder.parameters():
        assert parameter.requires_grad is True
    for parameter in model.head.parameters():
        assert parameter.requires_grad is True

    frozen_count = freeze_encoder(model)
    assert frozen_count > 0

    for parameter in model.encoder.parameters():
        assert parameter.requires_grad is False
    # Head must remain trainable
    for parameter in model.head.parameters():
        assert parameter.requires_grad is True
