from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from polyddi.analysis.signal_detection import SignalConfig


def _load_mine_faers_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "03_mine_faers.py"
    spec = importlib.util.spec_from_file_location("mine_faers_script", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load script module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mine_faers = _load_mine_faers_module()


def test_cap_eligible_cases_keeps_head_order_and_resets_index() -> None:
    frame = pd.DataFrame(
        {
            "case_id": ["c3", "c1", "c2"],
            "drugs": [["A", "B", "C"], ["D", "E", "F"], ["G", "H", "I"]],
            "reactions": [["R"], ["S"], ["T"]],
        }
    )

    capped = mine_faers.cap_eligible_cases(frame, max_cases=2)

    assert capped["case_id"].tolist() == ["c3", "c1"]
    assert capped.index.tolist() == [0, 1]


def test_cap_eligible_cases_rejects_non_positive_limit() -> None:
    frame = pd.DataFrame({"case_id": ["c1"], "drugs": [["A", "B", "C"]], "reactions": [["R"]]})

    with pytest.raises(ValueError, match="max_cases must be at least 1"):
        mine_faers.cap_eligible_cases(frame, max_cases=0)


def test_build_signal_summary_tracks_case_cap_counts() -> None:
    parsed_artifact = SimpleNamespace(stats={"n_cases": 10, "source": "data/faers/raw", "quarter_stats": {}})
    eligible_frame = pd.DataFrame(
        {
            "case_id": [f"c{idx}" for idx in range(5)],
            "drugs": [["A", "B", "C"]] * 5,
            "reactions": [["R"]] * 5,
        }
    )
    signals_df = pd.DataFrame({"is_emergent": [True, False, True]})

    summary = mine_faers.build_signal_summary(
        parsed_artifact=parsed_artifact,
        eligible_frame=eligible_frame,
        signals_df=signals_df,
        quarters=["2023Q1"],
        roles=["PS", "C"],
        cases_after_drug_filter=7,
        max_drugs_per_case=4,
        max_cases=5,
        signal_config=SignalConfig(),
    )

    assert summary["n_raw_cases"] == 10
    assert summary["n_cases_after_max_drugs_filter"] == 7
    assert summary["n_cases_after_case_cap"] == 5
    assert summary["n_cases_dropped_by_max_drugs"] == 3
    assert summary["n_cases_dropped_by_case_cap"] == 2
    assert summary["n_candidate_triplets"] == 3
    assert summary["n_emergent_signals"] == 2
    assert summary["max_cases"] == 5
