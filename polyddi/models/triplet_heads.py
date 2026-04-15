from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from polyddi.models.encoders import DrugEncoder


class SymmetricPolynomialHead(nn.Module):
    """Permutation-invariant triplet head based on sum and triple product features."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward_logits(self, triplet_embeddings: torch.Tensor) -> torch.Tensor:
        embeddings = _validate_triplet_embeddings(triplet_embeddings)
        summed = embeddings.sum(dim=1)
        product = embeddings.prod(dim=1)
        return self.mlp(torch.cat([summed, product], dim=-1)).squeeze(-1)

    def forward(self, triplet_embeddings: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(triplet_embeddings))


class AttentionPoolHead(nn.Module):
    """Permutation-invariant attention pooling over 3-drug embeddings."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.attention_mlp = nn.Sequential(
            nn.Linear(self.input_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.output_mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward_logits(self, triplet_embeddings: torch.Tensor) -> torch.Tensor:
        embeddings = _validate_triplet_embeddings(triplet_embeddings)
        context = (embeddings.sum(dim=1, keepdim=True) - embeddings) / 2.0
        attention_inputs = torch.cat([embeddings, context], dim=-1)
        attention_scores = self.attention_mlp(attention_inputs).squeeze(-1)
        attention_weights = torch.softmax(attention_scores, dim=1).unsqueeze(-1)
        pooled = (attention_weights * embeddings).sum(dim=1)
        return self.output_mlp(pooled).squeeze(-1)

    def forward(self, triplet_embeddings: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(triplet_embeddings))


class PairwiseEncoderTripletModel(nn.Module):
    """Wrap an M2 graph encoder with a triplet head for frozen or fine-tuned runs."""

    def __init__(
        self,
        encoder: DrugEncoder,
        head: nn.Module,
        *,
        freeze_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)

    @property
    def encoder_output_dim(self) -> int:
        return int(getattr(self.encoder, "output_dim"))

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            encoder_training = self.encoder.training
            self.encoder.eval()
            with torch.no_grad():
                embeddings = self.encoder(x, edge_index)
            if encoder_training:
                self.encoder.train()
            return embeddings
        return self.encoder(x, edge_index)

    def encode_nodes(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encode(x, edge_index)

    def score_triplets(
        self,
        node_embeddings: torch.Tensor,
        triplet_indices: torch.Tensor,
    ) -> torch.Tensor:
        triplet_embeddings = gather_triplet_embeddings(node_embeddings, triplet_indices)
        forward_logits = getattr(self.head, "forward_logits", None)
        if not callable(forward_logits):
            raise TypeError("Triplet head must implement forward_logits().")
        return forward_logits(triplet_embeddings)

    def forward_logits(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        triplet_indices: torch.Tensor,
    ) -> torch.Tensor:
        node_embeddings = self.encode_nodes(x, edge_index)
        return self.score_triplets(node_embeddings, triplet_indices)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        triplet_indices: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x, edge_index, triplet_indices))


def build_triplet_head(head_type: str, input_dim: int, *, hidden_dim: int = 64) -> nn.Module:
    normalized = str(head_type).strip().lower()
    if normalized in {"symmetric_polynomial", "symmetric-polynomial"}:
        return SymmetricPolynomialHead(input_dim=input_dim, hidden_dim=hidden_dim)
    if normalized in {"attention_pool", "attention-pool"}:
        return AttentionPoolHead(input_dim=input_dim, hidden_dim=hidden_dim)
    raise ValueError(f"Unsupported triplet head: {head_type}")


def gather_triplet_embeddings(
    node_embeddings: torch.Tensor,
    triplet_indices: torch.Tensor,
) -> torch.Tensor:
    if node_embeddings.ndim != 2:
        raise ValueError("node_embeddings must have shape [num_nodes, embedding_dim].")
    if triplet_indices.ndim != 2 or triplet_indices.size(1) != 3:
        raise ValueError("triplet_indices must have shape [batch_size, 3].")
    return node_embeddings[triplet_indices]


def load_pairwise_encoder_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    in_channels: int,
    pairwise_model_config: dict[str, Any] | None = None,
    map_location: str = "cpu",
) -> DrugEncoder:
    from polyddi.models.factory import build_pairwise_model

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    resolved_config = pairwise_model_config or _load_pairwise_model_config(checkpoint_path)
    pairwise_model = build_pairwise_model(resolved_config, in_channels=in_channels)
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    pairwise_model.load_state_dict(checkpoint["model_state_dict"])
    return pairwise_model.encoder


def _load_pairwise_model_config(checkpoint_path: Path) -> dict[str, Any]:
    resolved_config_path = checkpoint_path.parent / "resolved_config.json"
    if not resolved_config_path.exists():
        raise FileNotFoundError(
            f"Could not infer pairwise model config. Missing: {resolved_config_path}"
        )
    resolved = json.loads(resolved_config_path.read_text(encoding="utf-8"))
    model_config = resolved.get("model")
    if not isinstance(model_config, dict):
        raise ValueError(f"resolved_config.json must contain a 'model' mapping: {resolved_config_path}")
    return model_config


def _validate_triplet_embeddings(triplet_embeddings: torch.Tensor) -> torch.Tensor:
    if triplet_embeddings.ndim != 3 or triplet_embeddings.size(1) != 3:
        raise ValueError("triplet_embeddings must have shape [batch_size, 3, embedding_dim].")
    return triplet_embeddings
