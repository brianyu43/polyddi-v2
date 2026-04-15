from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    file_path = Path(path)
    file_path.write_text(
        json.dumps(_jsonify(data), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return file_path


def load_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8"))


def save_prepared_pairwise_data(prepared_data: Any, output_dir: str | Path) -> Path:
    """Persist the M1 artifact bundle under the fixed directory contract."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torch is required to serialize PolyDDI artifacts."
        ) from exc

    destination = ensure_dir(output_dir)
    features = getattr(prepared_data.graph, "x", None)
    if features is None:
        raise ValueError("Prepared graph must expose node features via graph.x.")

    torch.save(prepared_data.graph, destination / "graph.pt")
    torch.save(features, destination / "features.pt")
    torch.save(prepared_data.split_edges, destination / "splits.pt")

    metadata = dict(prepared_data.stats)
    metadata["drug_id_map"] = prepared_data.drug_id_map
    metadata["drug_smiles"] = prepared_data.drug_smiles
    save_json(metadata, destination / "metadata.json")
    return destination


def load_prepared_pairwise_data(output_dir: str | Path) -> Any:
    """Load the artifact bundle back into a PreparedPairwiseData instance."""
    from polyddi.data.tdc_loader import PreparedPairwiseData

    destination = Path(output_dir)
    graph = _torch_load(destination / "graph.pt")
    features = _torch_load(destination / "features.pt")
    splits = _torch_load(destination / "splits.pt")
    metadata = load_json(destination / "metadata.json")

    setattr(graph, "x", features)

    drug_id_map = metadata.pop("drug_id_map")
    drug_smiles = metadata.pop("drug_smiles")
    edge_types = getattr(graph, "edge_type", None)

    return PreparedPairwiseData(
        graph=graph,
        drug_id_map=drug_id_map,
        drug_smiles=drug_smiles,
        edge_types=edge_types,
        split_edges=splits,
        stats=metadata,
    )


def save_prepared_triplet_data(prepared_data: Any, output_dir: str | Path) -> Path:
    """Persist the M4-A triplet dataset bundle."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torch is required to serialize PolyDDI triplet artifacts."
        ) from exc

    destination = ensure_dir(output_dir)
    payload = {
        "triplet_indices": prepared_data.triplet_indices,
        "labels": prepared_data.labels,
        "reaction_meta": prepared_data.reaction_meta,
        "split_indices": prepared_data.split_indices,
        "stats": prepared_data.stats,
    }
    torch.save(payload, destination / "triplet_data.pt")
    save_json(dict(prepared_data.stats), destination / "triplet_metadata.json")
    return destination


def load_prepared_triplet_data(output_dir: str | Path) -> Any:
    """Load the M4-A triplet dataset bundle back into a PreparedTripletData instance."""
    from polyddi.data.triplet_dataset import PreparedTripletData

    destination = Path(output_dir)
    payload = _torch_load(destination / "triplet_data.pt")
    metadata = load_json(destination / "triplet_metadata.json")

    return PreparedTripletData(
        triplet_indices=payload["triplet_indices"],
        labels=payload["labels"],
        reaction_meta=payload["reaction_meta"],
        split_indices=payload["split_indices"],
        stats=metadata,
    )


def _torch_load(path: Path) -> Any:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _jsonify(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
