from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from polyddi.models.encoders import (
    BinaryPairwiseScorer,
    DrugEncoder,
    GCNDrugEncoder,
    PairwiseLinkPredictor,
    SAGEDrugEncoder,
)
from polyddi.models.triplet_heads import (
    PairwiseEncoderTripletModel,
    build_triplet_head,
    load_pairwise_encoder_from_checkpoint,
)


def build_drug_encoder(
    encoder_name: str,
    input_dim: int,
    *,
    hidden_dim: int = 128,
    output_dim: int | None = None,
    num_layers: int = 2,
    dropout: float = 0.0,
    activation: str = "relu",
    **conv_kwargs: Any,
) -> DrugEncoder:
    """Build the minimal M2 encoder set: GCN or SAGE."""
    normalized_name = str(encoder_name).strip().lower()
    if normalized_name == "gcn":
        return GCNDrugEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            **conv_kwargs,
        )
    if normalized_name == "sage":
        return SAGEDrugEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            **conv_kwargs,
        )
    raise ValueError("Unsupported encoder. Expected 'gcn' or 'sage'.")


def build_pairwise_scorer(
    scorer_name: str = "dot",
    *,
    bias: bool = True,
) -> BinaryPairwiseScorer:
    """Build the minimal binary pairwise scorer."""
    normalized_name = str(scorer_name).strip().lower()
    if normalized_name not in {"dot", "dot_product"}:
        raise ValueError("Unsupported scorer. Expected 'dot' or 'dot_product'.")
    return BinaryPairwiseScorer(bias=bias)


def build_pairwise_model(
    config: dict[str, Any],
    in_channels: int,
) -> PairwiseLinkPredictor:
    """Assemble the encoder + head used by M2 pairwise baselines."""
    encoder_config = _mapping_value(config.get("encoder"))
    model_config = _mapping_value(config.get("model"))
    scorer_config = _mapping_value(config.get("scorer"))

    encoder_name = _first_string(
        encoder_config.get("type"),
        encoder_config.get("name"),
        config.get("encoder_name"),
        model_config.get("encoder"),
        "sage",
    )
    hidden_dim = _first_int(
        encoder_config.get("hidden_channels"),
        encoder_config.get("hidden_dim"),
        config.get("hidden_dim"),
        config.get("embedding_dim"),
        128,
    )
    output_dim = _first_optional_int(
        encoder_config.get("out_channels"),
        encoder_config.get("output_dim"),
        config.get("output_dim"),
    )
    num_layers = _first_int(
        encoder_config.get("num_layers"),
        config.get("num_layers"),
        2,
    )
    dropout = _first_float(
        encoder_config.get("dropout"),
        config.get("dropout"),
        0.0,
    )
    activation = _first_string(
        encoder_config.get("activation"),
        config.get("activation"),
        "relu",
    )
    scorer_name = _first_string(
        scorer_config.get("type"),
        config.get("scorer_name"),
        "dot",
    )
    scorer_bias = _first_bool(
        scorer_config.get("bias"),
        config.get("scorer_bias"),
        True,
    )

    encoder = build_drug_encoder(
        encoder_name=encoder_name,
        input_dim=in_channels,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        dropout=dropout,
        activation=activation,
    )
    scorer = build_pairwise_scorer(scorer_name=scorer_name, bias=scorer_bias)
    return PairwiseLinkPredictor(encoder=encoder, scorer=scorer)


def build_pairwise_model_from_config(
    config: Mapping[str, Any],
    input_dim: int,
) -> PairwiseLinkPredictor:
    """Backward-compatible wrapper for config-driven experiments."""
    return build_pairwise_model(dict(config), in_channels=input_dim)


def build_triplet_model(
    config: dict[str, Any],
    *,
    in_channels: int,
) -> PairwiseEncoderTripletModel:
    encoder_config = _mapping_value(config.get("encoder"))
    head_config = _mapping_value(config.get("head"))
    checkpoint = encoder_config.get("checkpoint")
    if checkpoint is None:
        raise ValueError("Triplet config requires encoder.checkpoint.")

    encoder = load_pairwise_encoder_from_checkpoint(
        checkpoint_path=str(checkpoint),
        in_channels=int(in_channels),
    )
    requested_encoder_type = encoder_config.get("type")
    if requested_encoder_type is not None and str(requested_encoder_type).lower() != str(encoder.name).lower():
        raise ValueError(
            "encoder.type does not match checkpoint encoder. "
            f"Requested={requested_encoder_type}, checkpoint={encoder.name}."
        )

    head_type = _first_string(head_config.get("type"), "symmetric_polynomial")
    hidden_dim = _first_int(head_config.get("hidden_dim"), 64)
    freeze_encoder = _first_bool(encoder_config.get("freeze"), True)
    head = build_triplet_head(head_type, input_dim=int(encoder.output_dim), hidden_dim=hidden_dim)
    return PairwiseEncoderTripletModel(
        encoder=encoder,
        head=head,
        freeze_encoder=freeze_encoder,
    )


def build_triplet_model_from_config(
    config: Mapping[str, Any],
    *,
    input_dim: int,
) -> PairwiseEncoderTripletModel:
    return build_triplet_model(dict(config), in_channels=input_dim)


def _mapping_value(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _first_string(*values: Any) -> str:
    for value in values:
        if value is not None:
            return str(value)
    return "sage"


def _first_int(*values: Any) -> int:
    for value in values:
        if value is not None:
            return int(value)
    return 0


def _first_optional_int(*values: Any) -> int | None:
    for value in values:
        if value is not None:
            return int(value)
    return None


def _first_float(*values: Any) -> float:
    for value in values:
        if value is not None:
            return float(value)
    return 0.0


def _first_bool(*values: Any) -> bool:
    for value in values:
        if value is not None:
            return bool(value)
    return True
