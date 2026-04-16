from __future__ import annotations

from typing import Mapping

import numpy as np


def smiles_to_morgan(
    smiles: str,
    nbits: int = 1024,
    radius: int = 2,
) -> np.ndarray | None:
    """Convert SMILES into a Morgan fingerprint, or None if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "rdkit is required to compute Morgan fingerprints."
        ) from exc

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None

    bit_vector = AllChem.GetMorganFingerprintAsBitVect(
        molecule,
        radius,
        nBits=nbits,
    )
    array = np.zeros((nbits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bit_vector, array)
    return array


def smiles_to_descriptors(smiles: str) -> np.ndarray | None:
    """Forward-compatible stub for later ablations."""
    raise NotImplementedError("Descriptor features are outside M1 scope.")


def build_feature_matrix(
    drug_smiles: Mapping[str, str],
    drug_id_map: Mapping[str, int],
    method: str = "morgan",
    **kwargs: int,
):
    """Build a feature matrix aligned to drug_id_map ordering."""
    matrix, _ = build_feature_matrix_with_mask(
        drug_smiles=drug_smiles,
        drug_id_map=drug_id_map,
        method=method,
        **kwargs,
    )
    return matrix


def build_feature_matrix_with_mask(
    drug_smiles: Mapping[str, str],
    drug_id_map: Mapping[str, int],
    method: str = "morgan",
    **kwargs: int,
):
    """Build features and return the invalid drug IDs handled as zero rows."""
    method = method.lower()
    if method == "descriptors":
        raise NotImplementedError("Descriptor features are outside M1 scope.")
    if method == "combined":
        raise NotImplementedError("Combined features are outside M1 scope.")
    if method != "morgan":
        raise ValueError(f"Unsupported feature method: {method}")

    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("torch is required to build feature tensors.") from exc

    nbits = int(kwargs.get("nbits", 1024))
    radius = int(kwargs.get("radius", 2))
    matrix = np.zeros((len(drug_id_map), nbits), dtype=np.float32)
    invalid_drug_ids: list[str] = []

    ordered_items = sorted(drug_id_map.items(), key=lambda item: item[1])
    for drug_id, row_index in ordered_items:
        fingerprint = smiles_to_morgan(
            drug_smiles.get(drug_id, ""),
            nbits=nbits,
            radius=radius,
        )
        if fingerprint is None:
            invalid_drug_ids.append(drug_id)
            continue
        matrix[row_index] = fingerprint

    return torch.from_numpy(matrix), invalid_drug_ids

