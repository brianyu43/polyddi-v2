from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from polyddi.data.faers_aggregate import (
    build_merge_summary,
    discover_mapped_triplet_artifacts,
    load_mapped_triplets,
    merge_triplet_reaction_rows,
    merge_triplet_rows,
)


def _load_merge_script():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "05_merge_mapped_triplets.py"
    spec = importlib.util.spec_from_file_location("merge_mapped_triplets_script", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load merge_mapped_triplets script module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


merge_script = _load_merge_script()


def test_merge_mapped_triplets_aggregates_quarter_support_without_reaction_double_count(
    tmp_path: Path,
) -> None:
    root = tmp_path / "mapped"
    _write_quarter(
        root,
        "2023Q1",
        pd.DataFrame(
            [
                _row(("DB00003", "DB00001", "DB00002"), "rash", n_cases=3, combo_total=10),
                _row(("DB00003", "DB00001", "DB00002"), "nausea", n_cases=2, combo_total=10),
                _row(("DB00004", "DB00005", "DB00006"), "rash", n_cases=1, combo_total=5),
            ]
        ),
    )
    _write_quarter(
        root,
        "2023Q2",
        pd.DataFrame(
            [
                _row(("DB00002", "DB00003", "DB00001"), "rash", n_cases=4, combo_total=7),
            ]
        ),
    )

    artifacts = discover_mapped_triplet_artifacts(root, seed=42)
    all_rows = load_mapped_triplets(artifacts)
    merged_signal_rows = merge_triplet_reaction_rows(all_rows)
    merged_triplets = merge_triplet_rows(all_rows)
    summary = build_merge_summary(
        artifacts=artifacts,
        all_rows=all_rows,
        merged_signal_rows=merged_signal_rows,
        merged_triplets=merged_triplets,
        seed=42,
    )

    assert [artifact.quarter for artifact in artifacts] == ["2023Q1", "2023Q2"]
    assert len(merged_signal_rows) == 3

    rash_row = merged_signal_rows.loc[
        (merged_signal_rows["mapped_drug_1_id"] == "DB00001")
        & (merged_signal_rows["mapped_drug_2_id"] == "DB00002")
        & (merged_signal_rows["mapped_drug_3_id"] == "DB00003")
        & (merged_signal_rows["reaction"] == "rash")
    ].iloc[0]
    assert int(rash_row["n_cases"]) == 7
    assert int(rash_row["combo_total"]) == 17
    assert rash_row["quarters"] == ["2023Q1", "2023Q2"]

    triplet_row = merged_triplets.loc[
        (merged_triplets["mapped_drug_1_id"] == "DB00001")
        & (merged_triplets["mapped_drug_2_id"] == "DB00002")
        & (merged_triplets["mapped_drug_3_id"] == "DB00003")
    ].iloc[0]
    assert int(triplet_row["combo_total"]) == 17
    assert int(triplet_row["reaction_case_count_total"]) == 9
    assert int(triplet_row["n_reactions"]) == 2
    assert triplet_row["reactions"] == ["nausea", "rash"]
    assert triplet_row["quarters"] == ["2023Q1", "2023Q2"]

    assert summary["n_input_mapped_rows"] == 4
    assert summary["n_unique_mapped_triplet_reactions"] == 3
    assert summary["n_unique_mapped_triplets"] == 2
    assert summary["n_fully_mapped_triplets"] == 2


def test_merge_script_writes_expected_artifacts(tmp_path: Path) -> None:
    root = tmp_path / "mapped"
    _write_quarter(
        root,
        "2023Q1",
        pd.DataFrame([_row(("DB00003", "DB00001", "DB00002"), "rash", n_cases=3, combo_total=10)]),
    )

    output_dir = merge_script.main(
        [
            "--input-root",
            str(root),
            "--output-dir",
            str(tmp_path / "merged"),
            "--seed",
            "42",
        ]
    )

    assert (output_dir / "merged_triplet_signals.parquet").exists()
    assert (output_dir / "merged_triplets.parquet").exists()
    assert (output_dir / "merge_summary.json").exists()


def _write_quarter(root: Path, quarter: str, frame: pd.DataFrame) -> None:
    destination = root / quarter / "seed-42"
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination / "mapped_triplets.parquet", index=False)


def _row(
    mapped_ids: tuple[str, str, str],
    reaction: str,
    *,
    n_cases: int,
    combo_total: int,
) -> dict[str, object]:
    return {
        "drug_a": "drug-a",
        "drug_b": "drug-b",
        "drug_c": "drug-c",
        "reaction": reaction,
        "n_cases": n_cases,
        "combo_total": combo_total,
        "reaction_total": 100,
        "prr": 2.5,
        "chi2": 4.2,
        "pairwise_max_prr": 1.0,
        "pairwise_max_chi2": 1.5,
        "pairwise_any_significant": False,
        "is_emergent": True,
        "mapped_drug_a_id": mapped_ids[0],
        "mapped_drug_b_id": mapped_ids[1],
        "mapped_drug_c_id": mapped_ids[2],
    }
