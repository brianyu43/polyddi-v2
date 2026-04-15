"""Minimal model layer for PolyDDI M2 pairwise baselines."""

from polyddi.models.encoders import (
    BinaryPairwiseScorer,
    DrugEncoder,
    GCNDrugEncoder,
    ModelSummary,
    PairwiseLinkPredictor,
    SAGEDrugEncoder,
)
from polyddi.models.factory import (
    build_drug_encoder,
    build_pairwise_model,
    build_pairwise_model_from_config,
    build_pairwise_scorer,
    build_triplet_model,
    build_triplet_model_from_config,
)
from polyddi.models.triplet_heads import (
    AttentionPoolHead,
    PairwiseEncoderTripletModel,
    SymmetricPolynomialHead,
    build_triplet_head,
    gather_triplet_embeddings,
    load_pairwise_encoder_from_checkpoint,
)

__all__ = [
    "BinaryPairwiseScorer",
    "DrugEncoder",
    "GCNDrugEncoder",
    "ModelSummary",
    "PairwiseLinkPredictor",
    "SAGEDrugEncoder",
    "AttentionPoolHead",
    "PairwiseEncoderTripletModel",
    "SymmetricPolynomialHead",
    "build_drug_encoder",
    "build_pairwise_model",
    "build_pairwise_model_from_config",
    "build_pairwise_scorer",
    "build_triplet_model",
    "build_triplet_model_from_config",
    "build_triplet_head",
    "gather_triplet_embeddings",
    "load_pairwise_encoder_from_checkpoint",
]
