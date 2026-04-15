from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv, SAGEConv
except ModuleNotFoundError:  # pragma: no cover - import guard for optional runtime
    GCNConv = None
    SAGEConv = None


@dataclass(frozen=True, slots=True)
class ModelSummary:
    """Compact, read-friendly model metadata for experiment logging."""

    encoder_name: str
    scorer_name: str
    input_dim: int
    hidden_dim: int
    output_dim: int
    num_layers: int
    dropout: float
    encoder_param_count: int
    scorer_param_count: int
    num_parameters: int


class DrugEncoder(nn.Module, ABC):
    """Common interface for message-passing drug encoders."""

    def __init__(self, input_dim: int, output_dim: int, name: str):
        super().__init__()
        self._input_dim = int(input_dim)
        self._output_dim = int(output_dim)
        self._name = str(name)

    @property
    def name(self) -> str:
        return self._name

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def param_count(self) -> int:
        return _count_parameters(self)

    @property
    def num_parameters(self) -> int:
        return self.param_count

    @abstractmethod
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "param_count": self.param_count,
        }


class _StackedGraphEncoder(DrugEncoder):
    """Small helper that stacks message-passing layers with shared activation."""

    conv_cls: type[nn.Module] | None = None

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int | None = None,
        num_layers: int = 2,
        dropout: float = 0.0,
        activation: str = "relu",
        name: str = "encoder",
        **conv_kwargs: Any,
    ) -> None:
        if self.conv_cls is None:
            raise ModuleNotFoundError(
                "torch_geometric is required to construct PolyDDI encoders."
            )
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        resolved_output_dim = int(hidden_dim if output_dim is None else output_dim)
        super().__init__(input_dim=input_dim, output_dim=resolved_output_dim, name=name)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.activation_name = _normalize_activation_name(activation)
        self.activation = _make_activation(self.activation_name)

        layer_dims = [self.input_dim]
        if self.num_layers == 1:
            layer_dims.append(self.output_dim)
        else:
            layer_dims.extend([self.hidden_dim] * (self.num_layers - 1))
            layer_dims.append(self.output_dim)

        self.convs = nn.ModuleList(
            self.conv_cls(layer_dims[index], layer_dims[index + 1], **conv_kwargs)
            for index in range(len(layer_dims) - 1)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        _validate_graph_inputs(x, edge_index)
        h = x
        last_index = len(self.convs) - 1
        for layer_index, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if layer_index != last_index:
                h = self.activation(h)
                if self.dropout > 0:
                    h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update(
            {
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "activation": self.activation_name,
            }
        )
        return base


class GCNDrugEncoder(_StackedGraphEncoder):
    """Minimal GCN encoder for pairwise baselines."""

    conv_cls = GCNConv

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int | None = None,
        num_layers: int = 2,
        dropout: float = 0.0,
        activation: str = "relu",
        **conv_kwargs: Any,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            name="gcn",
            **conv_kwargs,
        )


class SAGEDrugEncoder(_StackedGraphEncoder):
    """Minimal GraphSAGE encoder for pairwise baselines."""

    conv_cls = SAGEConv

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int | None = None,
        num_layers: int = 2,
        dropout: float = 0.0,
        activation: str = "relu",
        **conv_kwargs: Any,
    ) -> None:
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            name="sage",
            **conv_kwargs,
        )


class BinaryPairwiseScorer(nn.Module):
    """Symmetric dot-product scorer for binary link prediction."""

    def __init__(self, bias: bool = True):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(())) if bias else None

    @property
    def param_count(self) -> int:
        return _count_parameters(self)

    @property
    def num_parameters(self) -> int:
        return self.param_count

    def forward(
        self,
        node_embeddings: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        _validate_edge_label_index(edge_label_index)
        left = node_embeddings[edge_label_index[0]]
        right = node_embeddings[edge_label_index[1]]
        logits = (left * right).sum(dim=-1)
        if self.bias is not None:
            logits = logits + self.bias
        return logits

    def describe(self) -> dict[str, Any]:
        return {
            "name": "dot",
            "param_count": self.param_count,
            "bias": self.bias is not None,
        }


class PairwiseLinkPredictor(nn.Module):
    """Encoder plus binary scorer for pairwise DDI baselines."""

    def __init__(self, encoder: DrugEncoder, scorer: BinaryPairwiseScorer):
        super().__init__()
        self.encoder = encoder
        self.scorer = scorer

    @property
    def encoder_name(self) -> str:
        return self.encoder.name

    @property
    def encoder_output_dim(self) -> int:
        return self.encoder.output_dim

    @property
    def encoder_param_count(self) -> int:
        return self.encoder.param_count

    @property
    def scorer_param_count(self) -> int:
        return self.scorer.param_count

    @property
    def param_count(self) -> int:
        return _count_parameters(self)

    @property
    def num_parameters(self) -> int:
        return self.param_count

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def score_edges(
        self,
        node_embeddings: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        return self.scorer(node_embeddings, edge_label_index)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        node_embeddings = self.encode(x, edge_index)
        return self.score_edges(node_embeddings, edge_label_index)

    def describe(self) -> ModelSummary:
        encoder_summary = self.encoder.describe()
        scorer_summary = self.scorer.describe()
        return ModelSummary(
            encoder_name=str(encoder_summary["name"]),
            scorer_name=str(scorer_summary["name"]),
            input_dim=int(encoder_summary["input_dim"]),
            hidden_dim=int(encoder_summary.get("hidden_dim", encoder_summary["output_dim"])),
            output_dim=int(encoder_summary["output_dim"]),
            num_layers=int(encoder_summary.get("num_layers", 1)),
            dropout=float(encoder_summary.get("dropout", 0.0)),
            encoder_param_count=self.encoder_param_count,
            scorer_param_count=self.scorer_param_count,
            num_parameters=self.num_parameters,
        )

def _count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def _validate_graph_inputs(x: torch.Tensor, edge_index: torch.Tensor) -> None:
    if x.ndim != 2:
        raise ValueError("Node feature tensor must have shape [num_nodes, feature_dim].")
    _validate_edge_index(edge_index)


def _validate_edge_index(edge_index: torch.Tensor) -> None:
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges].")


def _validate_edge_label_index(edge_label_index: torch.Tensor) -> None:
    if edge_label_index.ndim != 2 or edge_label_index.size(0) != 2:
        raise ValueError("edge_label_index must have shape [2, num_pairs].")


def _normalize_activation_name(name: str) -> str:
    normalized = str(name).strip().lower()
    if normalized not in {"relu", "gelu", "elu", "leaky_relu"}:
        raise ValueError(
            f"Unsupported activation: {name}. Supported: relu, gelu, elu, leaky_relu."
        )
    return normalized


def _make_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    if name == "leaky_relu":
        return nn.LeakyReLU()
    raise ValueError(f"Unsupported activation: {name}")
