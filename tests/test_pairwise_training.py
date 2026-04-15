from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest
import torch
import yaml
from torch_geometric.data import Data

from polyddi.data.tdc_loader import PreparedPairwiseData
from polyddi.models import build_pairwise_model
from polyddi.utils.io import save_prepared_pairwise_data


def _load_script(script_name: str):
    script_path = Path(f"/Users/xavier/dev/polyddi/scripts/{script_name}")
    spec = importlib.util.spec_from_file_location(f"{script_name}_module", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _synthetic_prepared_pairwise_data() -> PreparedPairwiseData:
    x = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.8, 0.2, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.8, 0.2, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.8, 0.2],
            [0.0, 0.0, 0.0, 1.0],
            [0.2, 0.0, 0.0, 0.8],
        ],
        dtype=torch.float32,
    )
    train_edge_index = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.long)
    undirected_edge_index = torch.cat([train_edge_index, train_edge_index[[1, 0], :]], dim=1)
    edge_type = torch.zeros(undirected_edge_index.size(1), dtype=torch.long)
    graph = Data(x=x, edge_index=undirected_edge_index, edge_type=edge_type, num_nodes=x.size(0))

    split_edges = {
        "train": {
            "edge_index": train_edge_index,
            "edge_types": torch.zeros(train_edge_index.size(1), dtype=torch.long),
        },
        "val": {
            "edge_index": torch.tensor([[0, 2], [2, 4]], dtype=torch.long),
            "edge_types": torch.zeros(2, dtype=torch.long),
        },
        "test": {
            "edge_index": torch.tensor([[1, 3], [5, 7]], dtype=torch.long),
            "edge_types": torch.zeros(2, dtype=torch.long),
        },
    }
    drug_ids = {f"DB{i:04d}": i for i in range(x.size(0))}
    drug_smiles = {drug_id: "CCO" for drug_id in drug_ids}

    return PreparedPairwiseData(
        graph=graph,
        drug_id_map=drug_ids,
        drug_smiles=drug_smiles,
        edge_types=edge_type,
        split_edges=split_edges,
        stats={
            "dataset": "drugbank",
            "pairwise_split": "tdc_standard",
            "feature_method": "morgan",
            "num_drugs": x.size(0),
            "num_edges": train_edge_index.size(1),
            "feature_dim": x.size(1),
            "split_sizes": {"train": 4, "val": 2, "test": 2},
            "invalid_smiles_count": 0,
            "invalid_smiles_ids": [],
            "edge_type_vocab": {"0": 0},
        },
    )


def test_pairwise_model_factory_supports_sage_and_gcn() -> None:
    graph = _synthetic_prepared_pairwise_data().graph
    edge_label_index = torch.tensor([[0, 2], [1, 3]], dtype=torch.long)

    for encoder_type in ("sage", "gcn"):
        model = build_pairwise_model(
            {
                "encoder": {
                    "type": encoder_type,
                    "hidden_channels": 8,
                    "out_channels": 4,
                    "num_layers": 2,
                    "dropout": 0.1,
                },
                "scorer": {"type": "dot_product"},
            },
            in_channels=graph.x.size(1),
        )
        logits = model(graph.x, graph.edge_index, edge_label_index)
        assert logits.shape == (2,)
        assert model.encoder_output_dim == 4
        assert model.num_parameters > 0


def test_pairwise_training_cli_runs_end_to_end(tmp_path) -> None:
    prepared_dir = tmp_path / "prepared" / "seed-42"
    save_prepared_pairwise_data(_synthetic_prepared_pairwise_data(), prepared_dir)

    config = {
        "model": {
            "encoder": {
                "type": "sage",
                "hidden_channels": 16,
                "out_channels": 8,
                "num_layers": 2,
                "dropout": 0.1,
            },
            "scorer": {"type": "dot_product"},
        },
        "training": {
            "lr": 0.01,
            "weight_decay": 0.0,
            "epochs": 2,
            "batch_size": 4,
            "neg_ratio": 1,
            "monitor": "val_auroc",
        },
        "data": {"prepared_dir": str(prepared_dir.parent)},
        "output": {"root_dir": str(tmp_path / "runs" / "sage")},
    }
    config_path = tmp_path / "sage_pairwise.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    script = _load_script("02_train_pairwise.py")
    run_dir = tmp_path / "runs" / "sage" / "seed-42"
    result = script.main(
        [
            "--config",
            str(config_path),
            "--seed",
            "42",
            "--data-dir",
            str(prepared_dir),
            "--output-dir",
            str(run_dir),
        ]
    )

    assert result == run_dir
    assert (run_dir / "best_model.pt").exists()
    assert (run_dir / "history.json").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "resolved_config.json").exists()

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    assert len(history["epochs"]) == 2
    assert summary["best_epoch"] >= 1
    assert summary["model_summary"]["encoder_name"] == "sage"
    assert summary["model_summary"]["num_parameters"] > 0
    assert "val" in summary["evaluation"]
    assert "test" in summary["evaluation"]


@pytest.mark.real_data
def test_pairwise_training_real_data_smoke(tmp_path) -> None:
    if os.environ.get("POLYDDI_RUN_REAL_DATA") != "1":
        pytest.skip("Set POLYDDI_RUN_REAL_DATA=1 to enable real-data smoke tests.")

    prepared_dir = os.environ.get("POLYDDI_REAL_DATA_DIR")
    if not prepared_dir:
        pytest.skip("Set POLYDDI_REAL_DATA_DIR to an existing prepared artifact directory.")

    prepared_path = Path(prepared_dir)
    if not prepared_path.exists():
        pytest.skip(f"Prepared artifact directory does not exist: {prepared_path}")

    config = {
        "model": {
            "encoder": {
                "type": "sage",
                "hidden_channels": 32,
                "out_channels": 16,
                "num_layers": 2,
                "dropout": 0.1,
            },
            "scorer": {"type": "dot_product"},
        },
        "training": {
            "lr": 0.001,
            "weight_decay": 0.0,
            "epochs": 1,
            "batch_size": 256,
            "neg_ratio": 1,
        },
        "data": {"prepared_dir": str(prepared_path.parent)},
        "output": {"root_dir": str(tmp_path / "runs" / "sage")},
    }
    config_path = tmp_path / "real_sage_pairwise.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    script = _load_script("02_train_pairwise.py")
    run_dir = tmp_path / "runs" / "sage" / "seed-42"
    script.main(
        [
            "--config",
            str(config_path),
            "--seed",
            "42",
            "--data-dir",
            str(prepared_path),
            "--output-dir",
            str(run_dir),
        ]
    )

    assert (run_dir / "summary.json").exists()
