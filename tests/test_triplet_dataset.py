from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

from polyddi.data.triplet_dataset import prepare_triplet_dataset
from polyddi.utils.io import load_prepared_triplet_data, save_json


def _load_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "06_prepare_triplets.py"
    spec = importlib.util.spec_from_file_location("prepare_triplets_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_prepare_triplet_dataset_maps_ids_and_tags_drug_level_scenarios(tmp_path: Path) -> None:
    merged_dir, drugbank_dir = _write_synthetic_triplet_inputs(tmp_path)

    prepared = prepare_triplet_dataset(
        merged_dir=merged_dir,
        drugbank_dir=drugbank_dir,
        split="drug_level",
        seed=7,
    )

    assert prepared.triplet_indices.shape[1] == 3
    assert torch.all(prepared.labels == 1)
    assert prepared.stats["n_triplets"] == 8
    assert prepared.stats["n_dropped_unmapped_triplets"] == 1
    assert prepared.stats["split_sizes"]["test"] > 0

    train_indices = prepared.split_indices["train"]
    test_indices = prepared.split_indices["test"]
    train_drugs = set(prepared.triplet_indices[train_indices].reshape(-1).tolist())
    test_drugs = set(prepared.triplet_indices[test_indices].reshape(-1).tolist())
    assert len(test_drugs - train_drugs) >= 1

    test_scenarios = {prepared.reaction_meta[int(index)]["scenario"] for index in test_indices.tolist()}
    assert test_scenarios == {"S2"}
    assert prepared.stats["scenario_counts"]["test"]["S2"] == int(test_indices.numel())


def test_prepare_triplet_cli_writes_expected_artifacts_and_round_trips(tmp_path: Path) -> None:
    merged_dir, drugbank_dir = _write_synthetic_triplet_inputs(tmp_path)
    script = _load_script()
    output_dir = tmp_path / "triplet_dataset" / "seed-42"

    result = script.main(
        [
            "--merged-dir",
            str(merged_dir),
            "--drugbank-dir",
            str(drugbank_dir),
            "--output-dir",
            str(output_dir),
            "--split",
            "random",
            "--seed",
            "42",
        ]
    )

    assert result == output_dir
    assert (output_dir / "triplet_data.pt").exists()
    assert (output_dir / "triplet_metadata.json").exists()

    metadata = json.loads((output_dir / "triplet_metadata.json").read_text(encoding="utf-8"))
    loaded = load_prepared_triplet_data(output_dir)

    assert metadata["n_triplets"] == 8
    assert loaded.triplet_indices.shape == (8, 3)
    assert loaded.stats["split_sizes"]["train"] > 0
    assert len(loaded.reaction_meta) == 8


def _write_synthetic_triplet_inputs(tmp_path: Path) -> tuple[Path, Path]:
    merged_dir = tmp_path / "merged" / "seed-42"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = pd.DataFrame(
        [
            _merged_row(("DB0001", "DB0002", "DB0003"), ["rash"]),
            _merged_row(("DB0001", "DB0002", "DB0004"), ["rash"]),
            _merged_row(("DB0001", "DB0003", "DB0004"), ["nausea"]),
            _merged_row(("DB0002", "DB0003", "DB0004"), ["dizziness"]),
            _merged_row(("DB0001", "DB0002", "DB0005"), ["rash"]),
            _merged_row(("DB0001", "DB0003", "DB0005"), ["rash", "nausea"]),
            _merged_row(("DB0002", "DB0004", "DB0005"), ["rash"]),
            _merged_row(("DB0003", "DB0004", "DB0005"), ["dizziness"]),
            _merged_row(("DB0001", "DB0002", "DB9999"), ["rash"]),
        ]
    )
    merged.to_parquet(merged_dir / "merged_triplets.parquet", index=False)

    drugbank_dir = tmp_path / "drugbank" / "seed-42"
    drugbank_dir.mkdir(parents=True, exist_ok=True)
    graph = Data(
        x=torch.eye(6, dtype=torch.float32),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        num_nodes=6,
    )
    torch.save(graph, drugbank_dir / "graph.pt")
    torch.save(graph.x, drugbank_dir / "features.pt")
    save_json(
        {
            "num_drugs": 6,
            "feature_dim": 6,
            "drug_id_map": {f"DB000{i}": i - 1 for i in range(1, 7)},
        },
        drugbank_dir / "metadata.json",
    )
    return merged_dir, drugbank_dir


def _merged_row(drug_ids: tuple[str, str, str], reactions: list[str]) -> dict[str, object]:
    return {
        "mapped_drug_1_id": drug_ids[0],
        "mapped_drug_2_id": drug_ids[1],
        "mapped_drug_3_id": drug_ids[2],
        "combo_total": 10,
        "reaction_case_count_total": 4,
        "reactions": reactions,
        "n_reactions": len(reactions),
        "quarters": ["2023Q1"],
        "n_quarters": 1,
        "source_signal_rows": len(reactions),
    }
