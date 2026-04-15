from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pandas as pd

from polyddi.analysis import SignalConfig, mine_triplet_signals
from polyddi.data.faers_parser import FAERSParser
from polyddi.utils.config import load_faers_config
from polyddi.utils.io import ensure_dir, save_json
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)
_SEED_DIR_RE = re.compile(r"^seed-(?P<seed>\d+)$")
_QUARTER_RE = re.compile(r"^(?P<year>\d{4})Q(?P<quarter>[1-4])$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine emergent 3-drug FAERS signals.")
    parser.add_argument("--config", required=True, help="Path to the FAERS YAML config.")
    parser.add_argument(
        "--quarters",
        default=None,
        help="Optional quarter override, e.g. '2023Q1,2023Q2' or '2023Q1-2024Q4'.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/faers/signals",
        help="Signal artifact root or explicit seed directory.",
    )
    parser.add_argument(
        "--max-drugs-per-case",
        default=None,
        type=int,
        help="Optional override for the per-case unique drug cap.",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Seed used for artifact naming and reproducibility metadata.",
    )
    parser.add_argument(
        "--max-cases",
        default=None,
        type=int,
        help="Optional deterministic cap on eligible cases for smoke runs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    config = load_faers_config(args.config)
    set_global_seed(args.seed)

    quarters = parse_quarter_spec(args.quarters) or list(config["faers"]["quarters"])
    max_drugs_per_case = int(args.max_drugs_per_case or config["faers"]["max_drugs_per_case"])
    roles = list(config["faers"]["roles"])
    raw_dir = Path(config["faers"]["raw_dir"])
    if not raw_dir.exists():
        raise FileNotFoundError(f"Configured FAERS raw_dir does not exist: {raw_dir}")

    parser = FAERSParser(quarters=quarters, roles=roles)
    parsed_artifact = parser.parse(raw_dir)
    if parsed_artifact.stats["n_cases"] == 0:
        raise ValueError(
            "FAERS parser produced zero cases. Check raw_dir, quarter filters, and role filters."
        )
    parsed_frame = parsed_artifact.to_frame()
    drug_filtered_frame = filter_cases_by_max_drugs(parsed_frame, max_drugs_per_case=max_drugs_per_case)
    eligible_frame = cap_eligible_cases(drug_filtered_frame, max_cases=args.max_cases)

    signal_config = SignalConfig(**config["signal"])
    signals_df = mine_triplet_signals(eligible_frame, signal_config)

    signal_dir = resolve_seeded_output_dir(args.output_dir, seed=args.seed)
    parsed_dir = resolve_parsed_output_dir(signal_dir, seed=args.seed)
    write_parsed_artifacts(parsed_artifact, eligible_frame=eligible_frame, output_dir=parsed_dir)
    write_signal_artifacts(
        signals_df,
        output_dir=signal_dir,
        summary=build_signal_summary(
            parsed_artifact=parsed_artifact,
            eligible_frame=eligible_frame,
            signals_df=signals_df,
            quarters=quarters,
            roles=roles,
            cases_after_drug_filter=len(drug_filtered_frame),
            max_drugs_per_case=max_drugs_per_case,
            max_cases=args.max_cases,
            signal_config=signal_config,
        ),
    )

    LOGGER.info("Parsed FAERS cases written to %s", parsed_dir)
    LOGGER.info("Triplet FAERS signals written to %s", signal_dir)
    return signal_dir


def parse_quarter_spec(raw: str | None) -> list[str] | None:
    if raw is None or not str(raw).strip():
        return None

    expanded: list[str] = []
    for chunk in [part.strip() for part in str(raw).split(",") if part.strip()]:
        if "-" not in chunk:
            expanded.append(normalize_quarter(chunk))
            continue

        start_raw, end_raw = [part.strip() for part in chunk.split("-", maxsplit=1)]
        start = quarter_to_index(normalize_quarter(start_raw))
        end = quarter_to_index(normalize_quarter(end_raw))
        if start > end:
            raise ValueError(f"Quarter range must be ascending: {chunk}")
        for index in range(start, end + 1):
            expanded.append(index_to_quarter(index))
    return dedupe_preserve_order(expanded)


def normalize_quarter(value: str) -> str:
    normalized = str(value).strip().upper().replace(" ", "")
    if _QUARTER_RE.match(normalized) is None:
        raise ValueError(f"Invalid quarter label: {value}")
    return normalized


def quarter_to_index(quarter: str) -> int:
    match = _QUARTER_RE.match(quarter)
    if match is None:
        raise ValueError(f"Invalid quarter label: {quarter}")
    return int(match.group("year")) * 4 + (int(match.group("quarter")) - 1)


def index_to_quarter(index: int) -> str:
    year, quarter_offset = divmod(index, 4)
    return f"{year:04d}Q{quarter_offset + 1}"


def dedupe_preserve_order(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def filter_cases_by_max_drugs(frame: pd.DataFrame, *, max_drugs_per_case: int) -> pd.DataFrame:
    if max_drugs_per_case < 3:
        raise ValueError("max_drugs_per_case must be at least 3.")

    if frame.empty:
        return frame.copy()

    mask = frame["drugs"].map(
        lambda items: len(extract_drug_names(items)) <= max_drugs_per_case
    )
    return frame.loc[mask].reset_index(drop=True)


def cap_eligible_cases(frame: pd.DataFrame, *, max_cases: int | None) -> pd.DataFrame:
    if max_cases is None:
        return frame.copy()
    if max_cases < 1:
        raise ValueError("max_cases must be at least 1.")
    if frame.empty:
        return frame.copy()
    return frame.head(max_cases).reset_index(drop=True)


def extract_drug_names(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    names: list[str] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            candidate = item.get("name") or item.get("drug_name")
        else:
            candidate = item
        text = str(candidate).strip() if candidate is not None else ""
        if not text or text in seen:
            continue
        seen.add(text)
        names.append(text)
    return names


def resolve_seeded_output_dir(output_dir: str | Path, *, seed: int) -> Path:
    base_dir = Path(output_dir)
    if _SEED_DIR_RE.match(base_dir.name):
        return ensure_dir(base_dir)
    return ensure_dir(base_dir / f"seed-{seed}")


def resolve_parsed_output_dir(signal_dir: Path, *, seed: int) -> Path:
    if signal_dir.parent.name == "signals" and _SEED_DIR_RE.match(signal_dir.name):
        faers_root = signal_dir.parent.parent
    elif _SEED_DIR_RE.match(signal_dir.name):
        faers_root = signal_dir.parent
    else:
        faers_root = signal_dir
    return ensure_dir(faers_root / "parsed" / f"seed-{seed}")


def write_parsed_artifacts(
    parsed_artifact,
    *,
    eligible_frame: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    destination = ensure_dir(output_dir)
    parsed_artifact.to_frame().to_json(
        destination / "cases.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )
    eligible_frame.to_json(
        destination / "eligible_cases.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )
    save_json(parsed_artifact.stats, destination / "parsed_summary.json")


def build_signal_summary(
    *,
    parsed_artifact,
    eligible_frame: pd.DataFrame,
    signals_df: pd.DataFrame,
    quarters: list[str],
    roles: list[str],
    cases_after_drug_filter: int,
    max_drugs_per_case: int,
    max_cases: int | None,
    signal_config: SignalConfig,
) -> dict[str, Any]:
    n_raw_cases = int(parsed_artifact.stats["n_cases"])
    n_cases_after_drug_filter = int(cases_after_drug_filter)
    n_cases_after_case_cap = int(len(eligible_frame))
    return {
        "n_raw_cases": n_raw_cases,
        "n_cases_after_max_drugs_filter": n_cases_after_drug_filter,
        "n_cases_after_case_cap": n_cases_after_case_cap,
        "n_cases_dropped_by_max_drugs": int(n_raw_cases - n_cases_after_drug_filter),
        "n_cases_dropped_by_case_cap": int(n_cases_after_drug_filter - n_cases_after_case_cap),
        "n_candidate_triplets": int(len(signals_df)),
        "n_emergent_signals": int(signals_df["is_emergent"].sum()) if not signals_df.empty else 0,
        "quarters": quarters,
        "roles": roles,
        "max_drugs_per_case": max_drugs_per_case,
        "max_cases": max_cases,
        "thresholds_used": {
            "min_case_count": signal_config.min_case_count,
            "prr_threshold": signal_config.prr_threshold,
            "chi2_threshold": signal_config.chi2_threshold,
            "require_emergent": signal_config.require_emergent,
        },
        "source": parsed_artifact.stats["source"],
        "quarter_stats": parsed_artifact.stats.get("quarter_stats", {}),
    }


def write_signal_artifacts(
    signals_df: pd.DataFrame,
    *,
    output_dir: str | Path,
    summary: dict[str, Any],
) -> None:
    destination = ensure_dir(output_dir)
    signals_df.to_parquet(destination / "candidate_triplets.parquet", index=False)
    save_json(summary, destination / "signal_summary.json")


if __name__ == "__main__":
    main()
