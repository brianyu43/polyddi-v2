from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pandas as pd
import pytest
import torch

from polyddi.data.tdc_loader import TDCLoader


class FakeDDIBenchmark:
    def __init__(self) -> None:
        self._frame = pd.DataFrame(
            {
                "Drug1_ID": ["DB0001", "DB0001", "DB0002", "DB0003", "DB0002", "DB0004"],
                "Drug1": ["CCO", "CCO", "CCN", "CCC", "CCN", "CCCl"],
                "Drug2_ID": ["DB0002", "DB0003", "DB0003", "DB0004", "DB0004", "DB0001"],
                "Drug2": ["CCN", "CCC", "CCC", "CCCl", "CCCl", "CCO"],
                "Y": [0, 1, 1, 0, 1, 0],
            }
        )

    def get_data(self, format: str = "df") -> pd.DataFrame:
        return self._frame.copy()

    def get_split(self):
        return {
            "train": self._frame.iloc[:3].copy(),
            "valid": self._frame.iloc[3:4].copy(),
            "test": self._frame.iloc[4:].copy(),
        }


def _load_prepare_script():
    script_path = Path("/Users/xavier/dev/polyddi/scripts/01_prepare_data.py")
    spec = importlib.util.spec_from_file_location("prepare_data_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_prepare_data_cli_writes_expected_artifacts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(TDCLoader, "_create_benchmark", lambda self: FakeDDIBenchmark())

    script = _load_prepare_script()
    config_path = Path("/Users/xavier/dev/polyddi/configs/data/drugbank.yaml")
    output_dir = tmp_path / "prepared"

    result_path = script.main(
        [
            "--config",
            str(config_path),
            "--seed",
            "11",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert result_path == output_dir
    assert (output_dir / "graph.pt").exists()
    assert (output_dir / "features.pt").exists()
    assert (output_dir / "splits.pt").exists()
    assert (output_dir / "metadata.json").exists()

    graph = torch.load(output_dir / "graph.pt", map_location="cpu", weights_only=False)
    features = torch.load(output_dir / "features.pt", map_location="cpu", weights_only=False)
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))

    assert graph.num_nodes > 0
    assert features.shape[0] == graph.num_nodes
    assert metadata["num_drugs"] == graph.num_nodes
    assert metadata["num_edges"] > 0
    assert metadata["feature_dim"] == features.shape[1]
    assert metadata["split_sizes"]["train"] > 0


@pytest.mark.real_data
def test_real_tdc_loader_smoke():
    if os.environ.get("POLYDDI_RUN_REAL_DATA") != "1":
        pytest.skip("Set POLYDDI_RUN_REAL_DATA=1 to enable real TDC smoke tests.")
    pytest.importorskip("tdc")
    pytest.importorskip("torch_geometric")

    loader = TDCLoader(
        {
            "dataset": "drugbank",
            "fp": {"method": "morgan", "nbits": 32, "radius": 2},
            "pairwise_split": "tdc_standard",
            "output_dir": "artifacts/data/drugbank",
        }
    )
    prepared = loader.load()

    assert prepared.graph.num_nodes > 0
    assert prepared.stats["num_drugs"] > 0
