from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


TRIPLET_KEY_COLUMNS = ["mapped_drug_1_id", "mapped_drug_2_id", "mapped_drug_3_id"]
REQUIRED_MAPPED_COLUMNS = {
    "reaction",
    "n_cases",
    "combo_total",
    "reaction_total",
    "mapped_drug_a_id",
    "mapped_drug_b_id",
    "mapped_drug_c_id",
}


@dataclass(slots=True)
class QuarterMappedArtifact:
    quarter: str
    path: Path


def discover_mapped_triplet_artifacts(
    input_root: str | Path,
    *,
    seed: int,
) -> list[QuarterMappedArtifact]:
    root = Path(input_root)
    seed_dir_name = f"seed-{seed}"
    artifacts: list[QuarterMappedArtifact] = []

    if not root.exists():
        raise FileNotFoundError(f"Mapped artifact root does not exist: {root}")

    for quarter_dir in sorted(child for child in root.iterdir() if child.is_dir()):
        candidate = quarter_dir / seed_dir_name / "mapped_triplets.parquet"
        if candidate.exists():
            artifacts.append(QuarterMappedArtifact(quarter=quarter_dir.name, path=candidate))

    if not artifacts:
        raise FileNotFoundError(
            f"No quarter-level mapped_triplets.parquet files found under {root} for {seed_dir_name}."
        )
    return artifacts


def load_mapped_triplets(artifacts: list[QuarterMappedArtifact]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for artifact in artifacts:
        frame = pd.read_parquet(artifact.path)
        _validate_mapped_triplets(frame)
        annotated = frame.copy()
        annotated["source_quarter"] = artifact.quarter
        frames.append(annotated)

    if not frames:
        return pd.DataFrame(columns=[*sorted(REQUIRED_MAPPED_COLUMNS), "source_quarter"])
    return pd.concat(frames, ignore_index=True)


def canonicalize_triplet_ids(frame: pd.DataFrame) -> pd.DataFrame:
    _validate_mapped_triplets(frame)
    canonical = frame.copy()

    sorted_ids = canonical.apply(
        lambda row: sorted(
            [
                str(row["mapped_drug_a_id"]),
                str(row["mapped_drug_b_id"]),
                str(row["mapped_drug_c_id"]),
            ]
        ),
        axis=1,
        result_type="expand",
    )
    sorted_ids.columns = TRIPLET_KEY_COLUMNS
    return pd.concat([canonical.reset_index(drop=True), sorted_ids], axis=1)


def merge_triplet_reaction_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                *TRIPLET_KEY_COLUMNS,
                "reaction",
                "n_cases",
                "combo_total",
                "reaction_total",
                "quarters",
                "n_quarters",
                "source_row_count",
            ]
        )

    canonical = canonicalize_triplet_ids(frame)
    grouped = (
        canonical.groupby([*TRIPLET_KEY_COLUMNS, "reaction"], as_index=False)
        .agg(
            n_cases=("n_cases", "sum"),
            combo_total=("combo_total", "sum"),
            reaction_total=("reaction_total", "sum"),
            quarters=("source_quarter", _sorted_unique),
            n_quarters=("source_quarter", _n_unique),
            source_row_count=("source_quarter", "size"),
        )
        .sort_values([*TRIPLET_KEY_COLUMNS, "reaction"], kind="stable")
        .reset_index(drop=True)
    )
    return grouped


def merge_triplet_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                *TRIPLET_KEY_COLUMNS,
                "combo_total",
                "reaction_case_count_total",
                "reactions",
                "n_reactions",
                "quarters",
                "n_quarters",
                "source_signal_rows",
            ]
        )

    canonical = canonicalize_triplet_ids(frame)

    # combo_total is a triplet-level count, so within the same quarter we keep a
    # single support value even if the triplet is linked to multiple reactions.
    triplet_quarter_support = (
        canonical.groupby([*TRIPLET_KEY_COLUMNS, "source_quarter"], as_index=False)
        .agg(combo_total=("combo_total", "max"))
    )
    support = (
        triplet_quarter_support.groupby(TRIPLET_KEY_COLUMNS, as_index=False)
        .agg(
            combo_total=("combo_total", "sum"),
            quarters=("source_quarter", _sorted_unique),
            n_quarters=("source_quarter", _n_unique),
        )
    )

    signal_rows = (
        canonical.groupby(TRIPLET_KEY_COLUMNS, as_index=False)
        .agg(
            reaction_case_count_total=("n_cases", "sum"),
            reactions=("reaction", _sorted_unique),
            n_reactions=("reaction", _n_unique),
            source_signal_rows=("reaction", "size"),
        )
    )

    merged = (
        support.merge(signal_rows, on=TRIPLET_KEY_COLUMNS, how="inner")
        .sort_values(TRIPLET_KEY_COLUMNS, kind="stable")
        .reset_index(drop=True)
    )
    return merged


def build_merge_summary(
    *,
    artifacts: list[QuarterMappedArtifact],
    all_rows: pd.DataFrame,
    merged_signal_rows: pd.DataFrame,
    merged_triplets: pd.DataFrame,
    seed: int,
) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "quarters": [artifact.quarter for artifact in artifacts],
        "n_quarters": int(len(artifacts)),
        "n_input_mapped_rows": int(len(all_rows)),
        "n_unique_mapped_triplet_reactions": int(len(merged_signal_rows)),
        "n_unique_mapped_triplets": int(len(merged_triplets)),
        "n_fully_mapped_triplets": int(len(merged_triplets)),
        "total_triplet_occurrence_support": int(merged_triplets["combo_total"].sum())
        if not merged_triplets.empty
        else 0,
        "total_reaction_case_support": int(merged_triplets["reaction_case_count_total"].sum())
        if not merged_triplets.empty
        else 0,
    }


def _validate_mapped_triplets(frame: pd.DataFrame) -> None:
    missing = REQUIRED_MAPPED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"mapped_triplets frame is missing required columns: {sorted(missing)}")


def _sorted_unique(values: pd.Series) -> list[str]:
    return sorted({str(value) for value in values if str(value).strip()})


def _n_unique(values: pd.Series) -> int:
    return len({str(value) for value in values if str(value).strip()})
