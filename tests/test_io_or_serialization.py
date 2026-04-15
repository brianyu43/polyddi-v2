from __future__ import annotations

import torch
from torch_geometric.data import Data

from polyddi.data.tdc_loader import PreparedPairwiseData
from polyddi.data.triplet_dataset import PreparedTripletData
from polyddi.utils.io import load_prepared_pairwise_data, save_prepared_pairwise_data
from polyddi.utils.io import load_prepared_triplet_data, save_prepared_triplet_data


def test_prepared_pairwise_data_round_trip(tmp_path) -> None:
    graph = Data(
        x=torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_type=torch.tensor([0, 0], dtype=torch.long),
        num_nodes=2,
    )
    prepared = PreparedPairwiseData(
        graph=graph,
        drug_id_map={"drug_a": 0, "drug_b": 1},
        drug_smiles={"drug_a": "CCO", "drug_b": "CCN"},
        edge_types=graph.edge_type,
        split_edges={
            "train": {
                "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
                "edge_types": torch.tensor([0], dtype=torch.long),
            },
            "val": {
                "edge_index": torch.tensor([[1], [0]], dtype=torch.long),
                "edge_types": torch.tensor([0], dtype=torch.long),
            },
            "test": {
                "edge_index": torch.tensor([[0], [1]], dtype=torch.long),
                "edge_types": torch.tensor([0], dtype=torch.long),
            },
        },
        stats={
            "dataset": "drugbank",
            "num_drugs": 2,
            "num_edges": 1,
            "feature_dim": 2,
            "split_sizes": {"train": 1, "val": 1, "test": 1},
        },
    )

    output_dir = tmp_path / "artifacts"
    save_prepared_pairwise_data(prepared, output_dir)
    loaded = load_prepared_pairwise_data(output_dir)

    assert torch.equal(loaded.graph.x, prepared.graph.x)
    assert torch.equal(loaded.graph.edge_index, prepared.graph.edge_index)
    assert loaded.drug_id_map == prepared.drug_id_map
    assert loaded.drug_smiles == prepared.drug_smiles
    assert loaded.stats["num_drugs"] == 2


def test_prepared_triplet_data_round_trip(tmp_path) -> None:
    prepared = PreparedTripletData(
        triplet_indices=torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.long),
        labels=torch.ones(2, dtype=torch.long),
        reaction_meta=[
            {"reactions": ["rash"], "scenario": "train"},
            {"reactions": ["nausea"], "scenario": "S1"},
        ],
        split_indices={
            "train": torch.tensor([0], dtype=torch.long),
            "val": torch.tensor([], dtype=torch.long),
            "test": torch.tensor([1], dtype=torch.long),
        },
        stats={
            "n_triplets": 2,
            "n_dropped_unmapped_triplets": 0,
            "n_drugs_covered": 4,
            "split_sizes": {"train": 1, "val": 0, "test": 1},
            "scenario_counts": {
                "train": {"train": 1, "S1": 0, "S2": 0},
                "val": {"train": 0, "S1": 0, "S2": 0},
                "test": {"train": 0, "S1": 1, "S2": 0},
            },
            "s1_count": 1,
            "s2_count": 0,
        },
    )

    output_dir = tmp_path / "triplets"
    save_prepared_triplet_data(prepared, output_dir)
    loaded = load_prepared_triplet_data(output_dir)

    assert torch.equal(loaded.triplet_indices, prepared.triplet_indices)
    assert torch.equal(loaded.labels, prepared.labels)
    assert loaded.reaction_meta[1]["scenario"] == "S1"
    assert loaded.stats["n_triplets"] == 2
