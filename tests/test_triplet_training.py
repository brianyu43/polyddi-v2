from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
import yaml
from torch_geometric.data import Data

from polyddi.data.tdc_loader import PreparedPairwiseData
from polyddi.data.triplet_dataset import PreparedTripletData
from polyddi.models import build_pairwise_model, build_triplet_model
from polyddi.training import NegativeSamplingConfig, TripletTrainer, TripletTrainerConfig
from polyddi.utils.io import save_prepared_pairwise_data, save_prepared_triplet_data


def _load_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "07_train_triplet.py"
    spec = importlib.util.spec_from_file_location("train_triplet_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_triplet_trainer_uses_discriminative_lr_for_finetuning(tmp_path: Path) -> None:
    _, _, checkpoint_path = _write_synthetic_training_inputs(tmp_path)
    model = build_triplet_model(
        {
            "encoder": {"type": "sage", "checkpoint": str(checkpoint_path), "freeze": False},
            "head": {"type": "symmetric_polynomial", "hidden_dim": 8},
        },
        in_channels=4,
    )
    trainer = TripletTrainer(
        model=model,
        config=TripletTrainerConfig(lr=1e-3, encoder_lr_scale=0.1),
        negative_sampling=NegativeSamplingConfig(strategy="random", ratio=1.0),
    )

    optimizer = trainer._build_optimizer(model, trainer.config)
    learning_rates = sorted(group["lr"] for group in optimizer.param_groups)

    assert learning_rates == [0.0001, 0.001]


def test_triplet_training_cli_runs_end_to_end(tmp_path: Path) -> None:
    triplet_dir, drugbank_dir, checkpoint_path = _write_synthetic_training_inputs(tmp_path)
    config_path = tmp_path / "frozen_symmetric_triplet.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "encoder": {
                    "type": "sage",
                    "checkpoint": str(checkpoint_path),
                    "freeze": True,
                },
                "head": {
                    "type": "symmetric_polynomial",
                    "hidden_dim": 8,
                },
                "negative_sampling": {
                    "strategy": "random",
                    "ratio": 1.0,
                },
                "training": {
                    "lr": 0.001,
                    "encoder_lr_scale": 0.1,
                    "weight_decay": 0.0,
                    "epochs": 3,
                    "patience": 2,
                    "batch_size": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    script = _load_script()
    run_dir = tmp_path / "runs" / "triplet" / "seed-42"
    result = script.main(
        [
            "--config",
            str(config_path),
            "--triplet-dir",
            str(triplet_dir),
            "--drugbank-dir",
            str(drugbank_dir),
            "--output-dir",
            str(tmp_path / "runs" / "triplet"),
            "--seed",
            "42",
        ]
    )

    assert result == run_dir
    assert (run_dir / "best_model.pt").exists()
    assert (run_dir / "history.json").exists()
    assert (run_dir / "run_summary.json").exists()
    assert (run_dir / "resolved_config.json").exists()

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))

    assert len(history["epochs"]) >= 1
    assert summary["config"]["encoder"]["freeze"] is True
    assert summary["config"]["head"]["type"] == "symmetric_polynomial"
    assert summary["split_sizes"]["train"]["positive"] > 0
    assert summary["split_sizes"]["train"]["negative"] > 0
    assert summary["best_val_auroc"] >= 0.0
    assert summary["best_test_auprc"] >= 0.0
    assert "S1" in summary["test_by_scenario"]
    assert "S2" in summary["test_by_scenario"]


def _write_synthetic_training_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    drugbank_dir = tmp_path / "drugbank" / "seed-42"
    graph = Data(
        x=torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.9, 0.1, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.8, 0.2],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(
            [[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]],
            dtype=torch.long,
        ),
        edge_type=torch.zeros(6, dtype=torch.long),
        num_nodes=6,
    )
    prepared_pairwise = PreparedPairwiseData(
        graph=graph,
        drug_id_map={f"DB000{i}": i - 1 for i in range(1, 7)},
        drug_smiles={f"DB000{i}": "CCO" for i in range(1, 7)},
        edge_types=graph.edge_type,
        split_edges={
            "train": {"edge_index": torch.tensor([[0, 2], [1, 3]], dtype=torch.long), "edge_types": torch.zeros(2, dtype=torch.long)},
            "val": {"edge_index": torch.tensor([[1], [2]], dtype=torch.long), "edge_types": torch.zeros(1, dtype=torch.long)},
            "test": {"edge_index": torch.tensor([[3], [4]], dtype=torch.long), "edge_types": torch.zeros(1, dtype=torch.long)},
        },
        stats={
            "dataset": "drugbank",
            "num_drugs": 6,
            "feature_dim": 4,
            "num_edges": 2,
            "split_sizes": {"train": 2, "val": 1, "test": 1},
        },
    )
    save_prepared_pairwise_data(prepared_pairwise, drugbank_dir)

    pairwise_model_config = {
        "encoder": {
            "type": "sage",
            "hidden_channels": 8,
            "out_channels": 4,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "scorer": {"type": "dot_product"},
    }
    pairwise_model = build_pairwise_model(pairwise_model_config, in_channels=4)
    checkpoint_path = tmp_path / "pairwise_run" / "seed-42" / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": pairwise_model.state_dict()}, checkpoint_path)
    (checkpoint_path.parent / "resolved_config.json").write_text(
        json.dumps({"model": pairwise_model_config}),
        encoding="utf-8",
    )

    triplet_dir = tmp_path / "triplets" / "seed-42"
    prepared_triplets = PreparedTripletData(
        triplet_indices=torch.tensor(
            [
                [0, 1, 2],
                [0, 1, 3],
                [0, 2, 3],
                [1, 2, 4],
                [0, 3, 4],
                [1, 3, 5],
            ],
            dtype=torch.long,
        ),
        labels=torch.ones(6, dtype=torch.long),
        reaction_meta=[
            {"scenario": "train", "reactions": ["rash"]},
            {"scenario": "train", "reactions": ["rash"]},
            {"scenario": "train", "reactions": ["nausea"]},
            {"scenario": "S1", "reactions": ["dizziness"]},
            {"scenario": "S1", "reactions": ["rash"]},
            {"scenario": "S2", "reactions": ["rash"]},
        ],
        split_indices={
            "train": torch.tensor([0, 1, 2], dtype=torch.long),
            "val": torch.tensor([3], dtype=torch.long),
            "test": torch.tensor([4, 5], dtype=torch.long),
        },
        stats={
            "n_triplets": 6,
            "n_dropped_unmapped_triplets": 0,
            "n_drugs_covered": 6,
            "split_sizes": {"train": 3, "val": 1, "test": 2},
            "scenario_counts": {
                "train": {"train": 3, "S1": 0, "S2": 0},
                "val": {"train": 0, "S1": 1, "S2": 0},
                "test": {"train": 0, "S1": 1, "S2": 1},
            },
            "s1_count": 2,
            "s2_count": 1,
        },
    )
    save_prepared_triplet_data(prepared_triplets, triplet_dir)
    return triplet_dir, drugbank_dir, checkpoint_path
