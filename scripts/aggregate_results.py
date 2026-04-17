"""A5: consolidate per-baseline metrics.json into a single summary CSV.

Walks results/*/metrics.json plus results/polyddi_v2/summary.json and
emits results/summary_table.csv. The CSV schema is paper-table-ready:
one row per (baseline_id, aggregation) combination, with enough
metadata to reconstruct any configuration.

Tracks (per paper_plan discussion):

- pairwise: similarity or pairwise-logit-aggregation baselines
  (A1 Tanimoto, A3-main, A3-supp, A3-supp2)
- non_pairwise: learned non-GNN baselines that do not consume pair
  structure (A2 Morgan+RF)
- triplet: triplet-head models (PolyDDI v2 training runs)

Usage:
    python scripts/aggregate_results.py \\
        --results-dir results \\
        --output results/summary_table.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


COLUMNS = [
    "baseline_id",
    "family",
    "track",
    "variant",
    "encoder",
    "aggregation",
    "split",
    "negative_strategy",
    "n_seeds",
    "test_auroc_mean",
    "test_auroc_std",
    "test_auprc_mean",
    "test_auprc_std",
    "seeds",
    "source_file",
    "notes",
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_seeds(seeds: list[int]) -> str:
    return "|".join(str(int(s)) for s in seeds)


def _row(**fields: Any) -> dict[str, Any]:
    row = {key: "" for key in COLUMNS}
    row.update(fields)
    return row


def collect_tanimoto(results_dir: Path) -> list[dict[str, Any]]:
    path = results_dir / "baseline_tanimoto" / "metrics.json"
    if not path.exists():
        return []
    data = _load(path)
    config = data["config"]
    summary = data["summary"]
    seeds = data["seeds"]
    rows: list[dict[str, Any]] = []
    for agg in config["aggregations"]:
        stats = summary[agg]
        rows.append(_row(
            baseline_id=f"A1_tanimoto_{agg}",
            family="Tanimoto",
            track="pairwise",
            variant="structural_similarity",
            encoder="none",
            aggregation=f"fixed_{agg}",
            split=config["split"],
            negative_strategy=config["negative_strategy"],
            n_seeds=len(seeds),
            test_auroc_mean=stats["auroc_mean"],
            test_auroc_std=stats["auroc_std"],
            test_auprc_mean=stats["auprc_mean"],
            test_auprc_std=stats["auprc_std"],
            seeds=_fmt_seeds(seeds),
            source_file=str(path.relative_to(results_dir.parent)),
            notes=f"Morgan FP r={config['radius']} nbits={config['nbits']}",
        ))
    return rows


def collect_morgan_rf(results_dir: Path) -> list[dict[str, Any]]:
    path = results_dir / "baseline_rf" / "metrics.json"
    if not path.exists():
        return []
    data = _load(path)
    config = data["config"]
    summary = data["summary"]
    seeds = data["seeds"]
    return [_row(
        baseline_id="A2_morgan_rf",
        family="MorganRF",
        track="non_pairwise",
        variant="concat_3x_fp",
        encoder="none",
        aggregation="rf_500_trees",
        split=config["split"],
        negative_strategy=config["negative_strategy"],
        n_seeds=len(seeds),
        test_auroc_mean=summary["auroc_mean"],
        test_auroc_std=summary["auroc_std"],
        test_auprc_mean=summary["auprc_mean"],
        test_auprc_std=summary["auprc_std"],
        seeds=_fmt_seeds(seeds),
        source_file=str(path.relative_to(results_dir.parent)),
        notes=f"feature_dim={config['feature_dim']} sklearn defaults",
    )]


def _collect_pairwise_avg(
    path: Path,
    *,
    baseline_prefix: str,
    family: str,
    encoder_name: str,
    results_dir: Path,
    note: str,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = _load(path)
    config = data["config"]
    summary = data["summary"]
    seeds = data["seeds"]
    rows: list[dict[str, Any]] = []
    for agg in config["aggregations"]:
        stats = summary[agg]
        rows.append(_row(
            baseline_id=f"{baseline_prefix}_{agg}",
            family=family,
            track="pairwise",
            variant="pair_logit_aggregation",
            encoder=encoder_name,
            aggregation=f"fixed_{agg}",
            split=config["split"],
            negative_strategy=config["negative_strategy"],
            n_seeds=len(seeds),
            test_auroc_mean=stats["auroc_mean"],
            test_auroc_std=stats["auroc_std"],
            test_auprc_mean=stats["auprc_mean"],
            test_auprc_std=stats["auprc_std"],
            seeds=_fmt_seeds(seeds),
            source_file=str(path.relative_to(results_dir.parent)),
            notes=note,
        ))
    return rows


def collect_pairwise_avg_main(results_dir: Path) -> list[dict[str, Any]]:
    return _collect_pairwise_avg(
        results_dir / "baseline_pairwise_avg" / "metrics.json",
        baseline_prefix="A3main_pairavg_m2",
        family="PairwiseAvg",
        encoder_name="M2_SAGE",
        results_dir=results_dir,
        note="M2 pretrained SAGE; raw dot-product logits",
    )


def collect_pairwise_avg_v2enc(results_dir: Path) -> list[dict[str, Any]]:
    return _collect_pairwise_avg(
        results_dir / "baseline_pairwise_avg_v2enc" / "metrics.json",
        baseline_prefix="A3supp_pairavg_v2enc",
        family="PairwiseAvg",
        encoder_name="v2_SAGE",
        results_dir=results_dir,
        note="v2 fine-tuned encoder (frozen) + fresh pairwise scorer",
    )


def collect_pairwise_mlp(results_dir: Path) -> list[dict[str, Any]]:
    path = results_dir / "baseline_pairwise_mlp" / "metrics.json"
    if not path.exists():
        return []
    data = _load(path)
    config = data["config"]
    summary = data["summary"]
    seeds = data["seeds"]
    return [_row(
        baseline_id="A3supp2_pairmlp_v2enc",
        family="PairwiseMLP",
        track="pairwise",
        variant="sorted_pair_logits",
        encoder="v2_SAGE",
        aggregation="learned_mlp_3_16_1",
        split=config["split"],
        negative_strategy=config["negative_strategy"],
        n_seeds=len(seeds),
        test_auroc_mean=summary["auroc_mean"],
        test_auroc_std=summary["auroc_std"],
        test_auprc_mean=summary["auprc_mean"],
        test_auprc_std=summary["auprc_std"],
        seeds=_fmt_seeds(seeds),
        source_file=str(path.relative_to(results_dir.parent)),
        notes=(
            f"hidden={config['mlp_hidden']} lr={config['lr']} "
            f"patience={config['early_stop_patience']}"
        ),
    )]


def collect_polyddi_v2(results_dir: Path) -> list[dict[str, Any]]:
    """Read v2 numbers from the honest re-evaluation (triplet-only pool, 3 seeds).

    Prefers results/v2_triplet_only_reeval/per_config_metrics.json. Falls back
    to legacy training-time summary if honest reeval is missing; fallback rows
    are flagged in the notes field.
    """
    honest_path = results_dir / "v2_triplet_only_reeval" / "per_config_metrics.json"
    if honest_path.exists():
        data = _load(honest_path)
        rows: list[dict[str, Any]] = []
        for e in data.get("entries", []):
            summary = e["reeval_summary"]
            seeds = e["seeds"]
            neg_strategy = e.get("train_neg_strategy", "unknown")
            split_type = e.get("train_split", "unknown")
            run_name = e["run"]
            original_auroc = e.get("original", {}).get("auroc")
            note = "honest_protocol=triplet_only_pool"
            if isinstance(original_auroc, (int, float)):
                note += f"; orig_allgraph_seed42={original_auroc:.4f}"
            rows.append(_row(
                baseline_id=f"v2_{run_name}",
                family="PolyDDI_v2",
                track="triplet",
                variant=run_name,
                encoder="v2_SAGE",
                aggregation=_v2_aggregation(run_name),
                split=split_type,
                negative_strategy=neg_strategy,
                n_seeds=int(summary.get("n_seeds", len(seeds))),
                test_auroc_mean=float(summary["auroc_mean"]),
                test_auroc_std=float(summary["auroc_std"]),
                test_auprc_mean=float(summary["auprc_mean"]),
                test_auprc_std=float(summary["auprc_std"]),
                seeds=_fmt_seeds(seeds),
                source_file=str(honest_path.relative_to(results_dir.parent)),
                notes=note,
            ))
        return rows

    # Fallback path (should not be used in normal workflow).
    path = results_dir / "polyddi_v2" / "summary.json"
    if not path.exists():
        return []
    data = _load(path)
    runs = data["polyddi_v2_runs"]
    rows: list[dict[str, Any]] = []
    for run in runs:
        seed = int(run["seed"]) if run.get("seed") is not None else None
        neg_strategy = run["negative_sampling"].get("strategy", "unknown")
        split_type = run.get("split_type", "unknown")
        auroc = run.get("best_test_auroc")
        auprc = run.get("best_test_auprc")
        rows.append(_row(
            baseline_id=f"v2_{run['run']}",
            family="PolyDDI_v2",
            track="triplet",
            variant=run["run"],
            encoder="v2_SAGE",
            aggregation=_v2_aggregation(run["run"]),
            split=split_type,
            negative_strategy=neg_strategy,
            n_seeds=1,
            test_auroc_mean=(float(auroc) if auroc is not None else math.nan),
            test_auroc_std=math.nan,
            test_auprc_mean=(float(auprc) if auprc is not None else math.nan),
            test_auprc_std=math.nan,
            seeds=(str(seed) if seed is not None else ""),
            source_file=str(path.relative_to(results_dir.parent)),
            notes=(
                f"best_epoch={run.get('best_epoch')} "
                f"n_test_pos={run.get('n_test_positive')}"
            ),
        ))
    return rows


def _v2_aggregation(run_name: str) -> str:
    if "attention" in run_name:
        return "triplet_head_attention"
    if "symmetric" in run_name:
        return "triplet_head_symmetric"
    return "triplet_head"


def _format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def write_csv(rows: list[dict[str, Any]], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format_cell(row.get(key, "")) for key in COLUMNS})
    return output


def collect_all(results_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(collect_tanimoto(results_dir))
    rows.extend(collect_pairwise_avg_main(results_dir))
    rows.extend(collect_pairwise_avg_v2enc(results_dir))
    rows.extend(collect_pairwise_mlp(results_dir))
    rows.extend(collect_morgan_rf(results_dir))
    rows.extend(collect_polyddi_v2(results_dir))
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate baseline + v2 metrics into a single summary CSV."
    )
    parser.add_argument("--results-dir", default="results", help="Directory containing per-baseline metrics.")
    parser.add_argument("--output", default="results/summary_table.csv", help="Output CSV path.")
    parser.add_argument("--print-summary", action="store_true", help="Also print a tall summary to stdout.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    rows = collect_all(results_dir)
    output = write_csv(rows, Path(args.output))
    if args.print_summary or True:
        print(f"Wrote {len(rows)} rows to {output}")
        print()
        header = f"{'baseline_id':35s} {'track':12s} {'split':11s} {'neg':6s} {'AUROC':>9s} {'±std':>8s} {'AUPRC':>9s}"
        print(header)
        print("-" * len(header))
        for row in rows:
            auroc_mean = row["test_auroc_mean"]
            auroc_std = row["test_auroc_std"]
            auprc_mean = row["test_auprc_mean"]
            fmt_mean = f"{auroc_mean:.4f}" if isinstance(auroc_mean, float) and not math.isnan(auroc_mean) else "-"
            fmt_std = f"±{auroc_std:.4f}" if isinstance(auroc_std, float) and not math.isnan(auroc_std) else "-"
            fmt_auprc = f"{auprc_mean:.4f}" if isinstance(auprc_mean, float) and not math.isnan(auprc_mean) else "-"
            print(
                f"{row['baseline_id']:35s} {row['track']:12s} {row['split']:11s} "
                f"{row['negative_strategy']:6s} {fmt_mean:>9s} {fmt_std:>8s} {fmt_auprc:>9s}"
            )
    return output


if __name__ == "__main__":
    main()
