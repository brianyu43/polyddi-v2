"""Re-evaluate every v2 triplet checkpoint under the triplet-only pool.

Rationale: the original v2 training-time evaluation used an all-graph
negative pool (torch.arange(num_nodes) over all 1706 DrugBank drugs),
while the baseline evaluation scripts (A1/A2/A3) use the
triplet-only default pool (unique drugs that appear in any FAERS
triplet, 260 drugs in the seed-42 dataset). The
diagnose_eval_mismatch.py script confirms the 0.11pt gap between
run_summary.json and aggregate_predictions.py is driven almost
entirely by this pool choice (seed effect is +0.009pt, within noise).

For the paper all numbers must sit on the same evaluation protocol.
Because A1/A2/A3 already use triplet-only, we re-evaluate the v2
checkpoints under triplet-only as well. No retraining — only inference
on the fresh hard-negative augmented test split.

Outputs:
  - results/v2_triplet_only_reeval/per_config_metrics.json   full dump
  - results/v2_triplet_only_reeval/comparison.csv            side-by-side

The comparison CSV is the primary artifact. Each row is a v2
configuration, with the original training-time AUROC (all-graph,
single seed=42) next to the re-evaluated AUROC (triplet-only, 3
seeds, mean ± std). Δ quantifies the per-config pool-induced
inflation; consistency across configs is informative on its own.

Usage:
    python scripts/eval_v2_triplet_only.py \\
        --runs-root artifacts/runs/triplet \\
        --configs-root configs/models \\
        --triplet-dir artifacts/faers/triplet_dataset/seed-42 \\
        --drugbank-dir artifacts/data/drugbank/seed-42 \\
        --output-dir results/v2_triplet_only_reeval \\
        --seeds 42 43 44
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from polyddi.models import build_triplet_model
from polyddi.training.negative_sampling import augment_triplet_splits_with_negatives
from polyddi.utils.config import load_config
from polyddi.utils.io import (
    ensure_dir,
    load_prepared_pairwise_data,
    load_prepared_triplet_data,
    save_json,
)
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)


# Map each run-directory name to its training YAML under configs/models.
# Order here is also the preferred display order in the comparison CSV.
RUN_TO_CONFIG: list[tuple[str, str]] = [
    ("finetuned_symmetric_hard", "finetuned_symmetric_triplet_hard.yaml"),
    ("finetuned_attention_hard", "finetuned_attention_triplet_hard.yaml"),
    ("frozen_symmetric_hard", "frozen_symmetric_triplet_hard.yaml"),
    ("finetuned_symmetric", "finetuned_symmetric_triplet.yaml"),
    ("frozen_symmetric", "frozen_symmetric_triplet.yaml"),
    ("finetuned_attention", "finetuned_attention_triplet.yaml"),
    ("frozen_attention", "frozen_attention_triplet.yaml"),
    ("finetuned_symmetric_random_split", "finetuned_symmetric_triplet.yaml"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate v2 triplet runs under triplet-only pool.")
    parser.add_argument("--runs-root", required=True, help="Directory containing per-config run folders.")
    parser.add_argument("--configs-root", required=True, help="configs/models directory.")
    parser.add_argument("--triplet-dir", required=True)
    parser.add_argument("--drugbank-dir", required=True)
    parser.add_argument("--output-dir", default="results/v2_triplet_only_reeval")
    parser.add_argument("--seed-tag", default="seed-42", help="Run directory seed tag (e.g. seed-42).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--negative-strategy", default="hard", choices=["hard", "random"])
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    return parser.parse_args(argv)


def load_triplet_model(config_path: Path, run_dir: Path, input_dim: int) -> Any:
    config = load_config(str(config_path))
    model = build_triplet_model(config, in_channels=int(input_dim))
    checkpoint_path = run_dir / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def evaluate_once(
    model: Any,
    graph: Any,
    triplet_data: Any,
    seed: int,
    strategy: str,
    ratio: float,
) -> dict[str, float]:
    set_global_seed(seed)
    result = augment_triplet_splits_with_negatives(
        triplet_indices=triplet_data.triplet_indices,
        labels=triplet_data.labels,
        split_indices=triplet_data.split_indices,
        strategy=strategy,
        ratio=ratio,
        seed=seed,
        # drug_pool intentionally omitted → default triplet-only pool.
    )
    test_triplets = result.split_triplets["test"]
    test_labels = result.split_labels["test"].detach().cpu().numpy().astype(np.int64)
    with torch.no_grad():
        node_emb = model.encode(graph.x, graph.edge_index)
        logits = model.score_triplets(node_emb, test_triplets).reshape(-1)
    scores = logits.detach().cpu().numpy().astype(np.float64)
    if len(np.unique(test_labels)) < 2:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "n_test": int(test_triplets.size(0)),
            "n_positive": int((test_labels > 0).sum()),
        }
    return {
        "auroc": float(roc_auc_score(test_labels, scores)),
        "auprc": float(average_precision_score(test_labels, scores)),
        "n_test": int(test_triplets.size(0)),
        "n_positive": int((test_labels > 0).sum()),
    }


def load_original_metric(run_dir: Path) -> dict[str, Any]:
    """Extract the training-time (all-graph pool, single seed) metrics."""
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        return {"auroc": None, "auprc": None, "note": "run_summary.json missing"}
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "auroc": data.get("best_test_auroc"),
        "auprc": data.get("best_test_auprc"),
        "best_epoch": data.get("best_epoch"),
        "negative_sampling": data.get("negative_sampling", {}),
        "split_sizes": data.get("split_sizes", {}),
    }


def summarize(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    aurocs = np.array([r["auroc"] for r in per_seed], dtype=np.float64)
    auprcs = np.array([r["auprc"] for r in per_seed], dtype=np.float64)
    return {
        "auroc_mean": float(np.nanmean(aurocs)),
        "auroc_std": float(np.nanstd(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
        "auprc_mean": float(np.nanmean(auprcs)),
        "auprc_std": float(np.nanstd(auprcs, ddof=1)) if len(auprcs) > 1 else 0.0,
        "n_seeds": int(len(aurocs)),
    }


def write_comparison_csv(
    output_path: Path,
    entries: list[dict[str, Any]],
) -> None:
    columns = [
        "run",
        "head_variant",
        "encoder_mode",
        "train_neg_strategy",
        "train_split",
        "original_auroc_allgraph_seed42",
        "original_auprc_allgraph_seed42",
        "reeval_auroc_tripletonly_3seed_mean",
        "reeval_auroc_tripletonly_3seed_std",
        "reeval_auprc_tripletonly_3seed_mean",
        "reeval_auprc_tripletonly_3seed_std",
        "delta_auroc",
        "seeds",
        "original_source",
        "reeval_source",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for e in entries:
            reeval_mean = e["reeval_summary"]["auroc_mean"]
            original = e["original"]["auroc"]
            delta = (
                (reeval_mean - original)
                if (reeval_mean is not None and original is not None)
                else None
            )
            writer.writerow({
                "run": e["run"],
                "head_variant": e["head_variant"],
                "encoder_mode": e["encoder_mode"],
                "train_neg_strategy": e["train_neg_strategy"],
                "train_split": e["train_split"],
                "original_auroc_allgraph_seed42": _fmt(original),
                "original_auprc_allgraph_seed42": _fmt(e["original"].get("auprc")),
                "reeval_auroc_tripletonly_3seed_mean": _fmt(reeval_mean),
                "reeval_auroc_tripletonly_3seed_std": _fmt(e["reeval_summary"]["auroc_std"]),
                "reeval_auprc_tripletonly_3seed_mean": _fmt(e["reeval_summary"]["auprc_mean"]),
                "reeval_auprc_tripletonly_3seed_std": _fmt(e["reeval_summary"]["auprc_std"]),
                "delta_auroc": _fmt(delta),
                "seeds": "|".join(str(s) for s in e["seeds"]),
                "original_source": e["original_source"],
                "reeval_source": e["reeval_source"],
            })


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)

    triplet_data = load_prepared_triplet_data(args.triplet_dir)
    pairwise_data = load_prepared_pairwise_data(args.drugbank_dir)
    input_dim = int(pairwise_data.graph.x.size(1))

    runs_root = Path(args.runs_root)
    configs_root = Path(args.configs_root)
    output_dir = ensure_dir(args.output_dir)

    entries: list[dict[str, Any]] = []
    for run_name, config_yaml in RUN_TO_CONFIG:
        run_dir = runs_root / run_name / args.seed_tag
        config_path = configs_root / config_yaml
        if not run_dir.exists():
            LOGGER.warning("Skipping %s: run dir missing (%s)", run_name, run_dir)
            continue
        if not config_path.exists():
            LOGGER.warning("Skipping %s: config missing (%s)", run_name, config_path)
            continue

        LOGGER.info("=== %s ===", run_name)
        config = load_config(str(config_path))
        head_variant = config.get("model", {}).get("head", {}).get("type", "unknown")
        encoder_mode = config.get("training", {}).get("encoder_mode", config.get("model", {}).get("encoder_mode", "unknown"))
        if encoder_mode == "unknown":
            encoder_mode = "finetuned" if run_name.startswith("finetuned") else ("frozen" if run_name.startswith("frozen") else "unknown")
        neg_strategy = config.get("negative_sampling", {}).get("strategy", "unknown")
        split_type = "random" if "random_split" in run_name else "drug_level"

        model = load_triplet_model(config_path, run_dir, input_dim)

        per_seed: list[dict[str, Any]] = []
        for seed in args.seeds:
            metrics = evaluate_once(
                model=model,
                graph=pairwise_data.graph,
                triplet_data=triplet_data,
                seed=int(seed),
                strategy=args.negative_strategy,
                ratio=args.negative_ratio,
            )
            LOGGER.info(
                "  %s seed=%d AUROC=%.4f AUPRC=%.4f",
                run_name, seed, metrics["auroc"], metrics["auprc"],
            )
            per_seed.append({"seed": int(seed), **metrics})

        reeval_summary = summarize(per_seed)
        original = load_original_metric(run_dir)
        entry = {
            "run": run_name,
            "config_yaml": str(config_path),
            "run_dir": str(run_dir),
            "head_variant": head_variant,
            "encoder_mode": encoder_mode,
            "train_neg_strategy": neg_strategy,
            "train_split": split_type,
            "seeds": list(args.seeds),
            "reeval_per_seed": per_seed,
            "reeval_summary": reeval_summary,
            "original": original,
            "original_source": str(run_dir / "run_summary.json"),
            "reeval_source": "triplet_only_pool_3seed",
        }
        entries.append(entry)

    # Save per-config JSON
    json_path = output_dir / "per_config_metrics.json"
    save_json({
        "eval_protocol": {
            "pool": "triplet_only (default)",
            "strategy": args.negative_strategy,
            "ratio": args.negative_ratio,
            "seeds": list(args.seeds),
        },
        "entries": entries,
    }, json_path)
    LOGGER.info("Wrote %s (%d entries)", json_path, len(entries))

    # Save comparison CSV
    csv_path = output_dir / "comparison.csv"
    write_comparison_csv(csv_path, entries)
    LOGGER.info("Wrote %s", csv_path)

    # Pretty print
    LOGGER.info("=== Comparison ===")
    header = f"{'run':40s} {'orig(all-graph s42)':>22s} {'reeval(triplet-only 3s)':>28s} {'Δ':>9s}"
    print(header)
    print("-" * len(header))
    for e in entries:
        orig = e["original"]["auroc"]
        mean = e["reeval_summary"]["auroc_mean"]
        std = e["reeval_summary"]["auroc_std"]
        delta = (mean - orig) if (mean is not None and orig is not None) else float("nan")
        orig_s = f"{orig:.4f}" if isinstance(orig, (int, float)) else "-"
        reeval_s = f"{mean:.4f} ± {std:.4f}" if mean is not None else "-"
        delta_s = f"{delta:+.4f}" if not math.isnan(delta) else "-"
        print(f"{e['run']:40s} {orig_s:>22s} {reeval_s:>28s} {delta_s:>9s}")

    return csv_path


if __name__ == "__main__":
    main()
