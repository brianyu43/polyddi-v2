from __future__ import annotations

import torch

from polyddi.data.features import build_feature_matrix_with_mask, smiles_to_morgan


def test_smiles_to_morgan_returns_none_for_invalid_smiles() -> None:
    assert smiles_to_morgan("not-a-smiles") is None


def test_build_feature_matrix_tracks_dimension_and_invalid_rows() -> None:
    drug_smiles = {
        "drug_a": "CCO",
        "drug_b": "not-a-smiles",
        "drug_c": "CCN",
    }
    drug_id_map = {
        "drug_a": 0,
        "drug_b": 1,
        "drug_c": 2,
    }

    matrix, invalid_drug_ids = build_feature_matrix_with_mask(
        drug_smiles=drug_smiles,
        drug_id_map=drug_id_map,
        method="morgan",
        nbits=32,
        radius=2,
    )

    assert matrix.shape == (3, 32)
    assert invalid_drug_ids == ["drug_b"]
    assert torch.count_nonzero(matrix[0]).item() > 0
    assert torch.count_nonzero(matrix[1]).item() == 0
    assert torch.count_nonzero(matrix[2]).item() > 0

