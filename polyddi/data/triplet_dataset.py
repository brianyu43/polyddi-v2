from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from polyddi.data.splits import triplet_drug_split, triplet_random_split
from polyddi.utils.io import load_json
from polyddi.utils.logging import get_logger


LOGGER = get_logger(__name__)


@dataclass(slots=True)
class PreparedTripletData:
    triplet_indices: Any
    labels: Any
    reaction_meta: list[dict[str, Any]]
    split_indices: dict[str, Any]
    stats: dict[str, Any]


def prepare_triplet_dataset(
    merged_dir: str | Path,
    drugbank_dir: str | Path,
    *,
    split: str = "drug_level",
    seed: int = 42,
) -> PreparedTripletData:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("torch is required to prepare triplet datasets.") from exc

    merged_dir = Path(merged_dir)
    drugbank_dir = Path(drugbank_dir)
    merged_path = merged_dir / "merged_triplets.parquet"
    metadata_path = drugbank_dir / "metadata.json"
    if not merged_path.exists():
        raise FileNotFoundError(f"Missing merged triplet artifact: {merged_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing DrugBank metadata artifact: {metadata_path}")
    merged_frame = pd.read_parquet(merged_path)
    _validate_merged_triplets(merged_frame)

    pairwise_metadata = load_json(metadata_path)
    drug_id_map = pairwise_metadata.get("drug_id_map")
    if not isinstance(drug_id_map, dict) or not drug_id_map:
        raise ValueError("DrugBank metadata.json must contain a non-empty drug_id_map.")

    num_pairwise_drugs = _resolve_pairwise_num_drugs(drugbank_dir, pairwise_metadata)

    triplet_rows: list[list[int]] = []
    reaction_meta: list[dict[str, Any]] = []
    dropped_triplets = 0

    for row in merged_frame.to_dict(orient="records"):
        drug_ids = [
            str(row["mapped_drug_1_id"]),
            str(row["mapped_drug_2_id"]),
            str(row["mapped_drug_3_id"]),
        ]
        missing = [drug_id for drug_id in drug_ids if drug_id not in drug_id_map]
        if missing:
            dropped_triplets += 1
            continue

        triplet_rows.append([int(drug_id_map[drug_id]) for drug_id in drug_ids])
        reaction_meta.append(
            {
                "drugbank_ids": drug_ids,
                "reactions": _coerce_str_list(row.get("reactions")),
                "quarters": _coerce_str_list(row.get("quarters")),
                "combo_total": int(row.get("combo_total", 0)),
                "reaction_case_count_total": int(row.get("reaction_case_count_total", 0)),
                "n_reactions": int(row.get("n_reactions", 0)),
                "n_quarters": int(row.get("n_quarters", 0)),
                "source_signal_rows": int(row.get("source_signal_rows", 0)),
            }
        )

    if not triplet_rows:
        raise ValueError("No valid triplets remained after DrugBank node-index mapping.")

    triplet_tensor = torch.tensor(triplet_rows, dtype=torch.long)
    labels = torch.ones(len(triplet_rows), dtype=torch.long)
    split_payload = _split_triplets(
        triplet_tensor.cpu().numpy(),
        labels.cpu().numpy(),
        split=split,
        seed=seed,
    )
    split_indices = {
        split_name: torch.as_tensor(payload["indices"], dtype=torch.long)
        for split_name, payload in split_payload.items()
        if split_name in {"train", "val", "test"}
    }
    scenario_tags = _build_scenario_tags(triplet_tensor, split_indices)
    for index, scenario in enumerate(scenario_tags):
        reaction_meta[index]["scenario"] = scenario

    split_sizes = {split_name: int(indices.numel()) for split_name, indices in split_indices.items()}
    scenario_counts = _count_scenarios(scenario_tags, split_indices)
    covered_drugs = sorted({int(node) for triplet in triplet_rows for node in triplet})
    stats = {
        "split": str(split).lower(),
        "seed": int(seed),
        "n_triplets": int(triplet_tensor.size(0)),
        "n_dropped_unmapped_triplets": int(dropped_triplets),
        "n_drugs_covered": int(len(covered_drugs)),
        "pairwise_num_drugs": int(num_pairwise_drugs),
        "split_sizes": split_sizes,
        "scenario_counts": scenario_counts,
        "s1_count": int(sum(1 for tag in scenario_tags if tag == "S1")),
        "s2_count": int(sum(1 for tag in scenario_tags if tag == "S2")),
    }

    LOGGER.info(
        "Prepared triplet dataset | kept_triplets=%s dropped_unmapped=%s split=%s",
        stats["n_triplets"],
        stats["n_dropped_unmapped_triplets"],
        stats["split"],
    )

    return PreparedTripletData(
        triplet_indices=triplet_tensor,
        labels=labels,
        reaction_meta=reaction_meta,
        split_indices=split_indices,
        stats=stats,
    )


def _split_triplets(
    triplets,
    labels,
    *,
    split: str,
    seed: int,
) -> dict[str, Any]:
    split_name = str(split).lower()
    if split_name == "random":
        return triplet_random_split(triplets, labels, seed=seed)
    if split_name in {"drug", "drug_level", "drug-level"}:
        return triplet_drug_split(triplets, labels, seed=seed)
    raise ValueError(f"Unsupported triplet split: {split}")


def _build_scenario_tags(triplet_indices, split_indices: dict[str, Any]) -> list[str]:
    train_indices = split_indices["train"]
    train_triplets = triplet_indices[train_indices]
    train_drugs = set(train_triplets.reshape(-1).tolist())
    train_index_set = {int(index) for index in train_indices.tolist()}
    tags: list[str] = []

    for index, triplet in enumerate(triplet_indices.tolist()):
        if int(index) in train_index_set:
            tags.append("train")
            continue
        triplet_drugs = set(int(node) for node in triplet)
        tags.append("S2" if not triplet_drugs.issubset(train_drugs) else "S1")
    return tags


def _count_scenarios(scenario_tags: list[str], split_indices: dict[str, Any]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for split_name, indices in split_indices.items():
        split_counts = {"train": 0, "S1": 0, "S2": 0}
        for index in indices.tolist():
            split_counts[scenario_tags[int(index)]] += 1
        counts[split_name] = split_counts
    return counts


def _resolve_pairwise_num_drugs(drugbank_dir: Path, metadata: dict[str, Any]) -> int:
    num_drugs = int(metadata.get("num_drugs", 0))
    features_path = drugbank_dir / "features.pt"
    graph_path = drugbank_dir / "graph.pt"

    if features_path.exists():
        features = _torch_load(features_path)
        return int(features.size(0))
    if graph_path.exists():
        graph = _torch_load(graph_path)
        graph_num_nodes = getattr(graph, "num_nodes", None)
        if graph_num_nodes is not None:
            return int(graph_num_nodes)
        if getattr(graph, "x", None) is not None:
            return int(graph.x.size(0))
    if num_drugs > 0:
        return num_drugs
    raise ValueError("Unable to infer pairwise graph size from DrugBank artifacts.")


def _torch_load(path: Path) -> Any:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _validate_merged_triplets(frame: pd.DataFrame) -> None:
    required_columns = {
        "mapped_drug_1_id",
        "mapped_drug_2_id",
        "mapped_drug_3_id",
        "combo_total",
        "reaction_case_count_total",
    }
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(
            f"merged_triplets.parquet is missing required columns: {sorted(missing)}"
        )


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]
