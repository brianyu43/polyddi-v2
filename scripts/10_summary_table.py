"""M5-E: Aggregate all run_summary.json into a comparison table.

Reads all triplet run summaries and produces CSV + markdown table.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from polyddi.utils.io import ensure_dir, load_json, save_json
from polyddi.utils.logging import configure_logging, get_logger


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate summary comparison table.")
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Root artifacts directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/analysis",
        help="Output directory for summary table.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    artifacts_dir = Path(args.artifacts_dir)
    output_dir = ensure_dir(Path(args.output_dir))

    # --- Discover all run_summary.json files ---
    runs_dir = artifacts_dir / "runs" / "triplet"
    summaries = sorted(runs_dir.glob("*/seed-*/run_summary.json"))
    LOGGER.info("Found %d run summaries", len(summaries))

    rows: list[dict[str, Any]] = []
    for summary_path in summaries:
        summary = load_json(summary_path)
        config_name = summary_path.parent.parent.name  # e.g., finetuned_symmetric
        row = _extract_row(config_name, summary)
        rows.append(row)

    # --- Also check permutation results ---
    perm_path = artifacts_dir / "analysis" / "permutation" / "permutation_results.json"
    perm_p_value = None
    if perm_path.exists():
        perm_data = load_json(perm_path)
        perm_p_value = perm_data.get("p_value")

    # Attach p-value to finetuned_symmetric row if available
    for row in rows:
        if row["config"] == "finetuned_symmetric" and row["negative"] == "random" and row["split"] == "drug_level":
            row["perm_p"] = perm_p_value

    # --- Write CSV ---
    csv_path = output_dir / "summary_table.csv"
    _write_csv(rows, csv_path)
    LOGGER.info("CSV written to %s", csv_path)

    # --- Write markdown ---
    md_path = output_dir / "summary_table.md"
    _write_markdown(rows, md_path)
    LOGGER.info("Markdown written to %s", md_path)

    # --- Write JSON ---
    json_path = output_dir / "summary_table.json"
    save_json(rows, json_path)

    return output_dir


def _extract_row(config_name: str, summary: dict[str, Any]) -> dict[str, Any]:
    config = summary.get("config", {})
    neg_strategy = config.get("negative_sampling", {}).get("strategy", "random")
    triplet_stats = summary.get("triplet_stats", {})
    split_type = triplet_stats.get("split", "drug_level")

    test_by_scenario = summary.get("test_by_scenario", {})
    s1_metrics = test_by_scenario.get("S1", {}).get("metrics")
    s2_metrics = test_by_scenario.get("S2", {}).get("metrics")

    return {
        "config": config_name,
        "split": split_type,
        "negative": neg_strategy,
        "test_auroc": summary.get("best_test_auroc"),
        "test_auprc": summary.get("best_test_auprc"),
        "val_auroc": summary.get("best_val_auroc"),
        "s1_auroc": s1_metrics.get("auroc") if s1_metrics else None,
        "s2_auroc": s2_metrics.get("auroc") if s2_metrics else None,
        "best_epoch": summary.get("best_epoch"),
        "perm_p": None,
    }


COLUMNS = ["config", "split", "negative", "test_auroc", "test_auprc", "val_auroc", "s1_auroc", "s2_auroc", "best_epoch", "perm_p"]
HEADERS = ["Config", "Split", "Neg", "Test AUROC", "Test AUPRC", "Val AUROC", "S1", "S2", "Epoch", "Perm p"]


def _write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(rows: list[dict], path: Path) -> None:
    def _fmt(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    col_widths = [max(len(h), max((len(_fmt(r[c])) for r in rows), default=0)) for h, c in zip(HEADERS, COLUMNS)]
    header_line = "| " + " | ".join(h.ljust(w) for h, w in zip(HEADERS, col_widths)) + " |"
    sep_line = "|" + "|".join("-" * (w + 2) for w in col_widths) + "|"
    data_lines = []
    for row in rows:
        data_lines.append("| " + " | ".join(_fmt(row[c]).ljust(w) for c, w in zip(COLUMNS, col_widths)) + " |")

    with open(path, "w") as f:
        f.write(header_line + "\n")
        f.write(sep_line + "\n")
        for line in data_lines:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
