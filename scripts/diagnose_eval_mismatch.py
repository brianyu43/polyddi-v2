"""Diagnose the v2-triplet vs baseline evaluation mismatch.

The v2 training-time evaluation reports test AUROC 0.7626 for
finetuned_symmetric_hard at seed=42, but re-evaluating the same
checkpoint via aggregate_predictions.py (seed=42, triplet-only pool)
gives 0.6530. This script decomposes the 0.11pt gap along two axes:

  Pool        : all-graph (1706 drugs) vs triplet-only (unique drugs
                that appear in any FAERS-derived triplet)
  Seeds       : single seed=42 vs 3-seed mean (42, 43, 44)

For each (pool, seed-set) combination we load the FROZEN v2 triplet
checkpoint, rebuild the hard-negative augmented test split under that
configuration, score every test triplet, and compute AUROC/AUPRC.

Why this matters (paper §Methodology):
  - Triplet-only pool produces harder negatives because drugs that
    appear in FAERS triplets already carry a polypharmacy signal;
    replacing one of them with another such drug yields a more
    chemically-plausible negative.
  - All-graph pool pulls replacements from all 1706 DrugBank drugs,
    many of which have no FAERS co-prescription record and are
    therefore trivially distinguishable negatives.
  - The 0.7626 reported in v2 run_summary.json uses the all-graph pool.
  - A1/A2/A3 baselines all use the triplet-only default.
  - Any claim that compares v2 to these baselines must use the same
    pool on both sides. The diagnostic below quantifies how large the
    pool effect actually is.

Usage:
    python scripts/diagnose_eval_mismatch.py \\
        --v2-triplet-config configs/models/finetuned_symmetric_triplet_hard.yaml \\
        --v2-triplet-run artifacts/runs/triplet/finetuned_symmetric_hard/seed-42 \\
        --triplet-dir artifacts/faers/triplet_dataset/seed-42 \\
        --drugbank-dir artifacts/data/drugbank/seed-42 \\
        --output results/diagnostics/eval_pool_mismatch.json

Output: a JSON with one entry per (pool, seed-set) combination.
"""
from __future__ import annotations

import argparse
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose v2 eval-pool mismatch.")
    parser.add_argument("--v2-triplet-config", required=True)
    parser.add_argument("--v2-triplet-run", required=True)
    parser.add_argument("--triplet-dir", required=True)
    parser.add_argument("--drugbank-dir", required=True)
    parser.add_argument(
        "--output",
        default="results/diagnostics/eval_pool_mismatch.json",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--negative-strategy", default="hard", choices=["hard", "random"])
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    return parser.parse_args(argv)


def load_v2_triplet(config_path: str, run_dir: Path, input_dim: int) -> Any:
    config = load_config(config_path)
    model = build_triplet_model(config, in_channels=int(input_dim))
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def evaluate_one(
    *,
    model: Any,
    graph: Any,
    triplet_data: Any,
    seed: int,
    strategy: str,
    ratio: float,
    drug_pool: torch.Tensor | None,
) -> dict[str, float]:
    set_global_seed(seed)
    result = augment_triplet_splits_with_negatives(
        triplet_indices=triplet_data.triplet_indices,
        labels=triplet_data.labels,
        split_indices=triplet_data.split_indices,
        strategy=strategy,
        ratio=ratio,
        seed=seed,
        drug_pool=drug_pool,
    )
    test_triplets = result.split_triplets["test"]
    test_labels = result.split_labels["test"].detach().cpu().numpy().astype(np.int64)

    with torch.no_grad():
        node_emb = model.encode(graph.x, graph.edge_index)
        logits = model.score_triplets(node_emb, test_triplets).reshape(-1)
    scores = logits.detach().cpu().numpy().astype(np.float64)

    if len(np.unique(test_labels)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {
        "auroc": float(roc_auc_score(test_labels, scores)),
        "auprc": float(average_precision_score(test_labels, scores)),
    }


def summarize(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    aurocs = np.array([r["auroc"] for r in per_seed], dtype=np.float64)
    auprcs = np.array([r["auprc"] for r in per_seed], dtype=np.float64)
    return {
        "auroc_mean": float(np.nanmean(aurocs)),
        "auroc_std": float(np.nanstd(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
        "auprc_mean": float(np.nanmean(auprcs)),
        "auprc_std": float(np.nanstd(auprcs, ddof=1)) if len(auprcs) > 1 else 0.0,
        "n_seeds": len(aurocs),
    }


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)

    triplet_data = load_prepared_triplet_data(args.triplet_dir)
    pairwise_data = load_prepared_pairwise_data(args.drugbank_dir)
    graph = pairwise_data.graph
    num_nodes = int(graph.x.size(0))
    input_dim = int(graph.x.size(1))

    all_graph_pool = torch.arange(num_nodes, dtype=torch.long)
    # Match training-time unique-drugs behavior: compute once here for the log.
    triplet_only_pool_size = int(torch.unique(
        torch.as_tensor(triplet_data.triplet_indices).reshape(-1)
    ).numel())
    LOGGER.info(
        "Pool sizes — all-graph: %d drugs | triplet-only: %d drugs",
        num_nodes, triplet_only_pool_size,
    )

    model = load_v2_triplet(args.v2_triplet_config, Path(args.v2_triplet_run), input_dim)

    configurations = [
        ("all_graph_pool", all_graph_pool),
        ("triplet_only_pool", None),  # default pool behavior inside augment_...
    ]

    output: dict[str, Any] = {
        "checkpoint": str(args.v2_triplet_run),
        "strategy": args.negative_strategy,
        "ratio": args.negative_ratio,
        "seeds": args.seeds,
        "pool_sizes": {
            "all_graph": num_nodes,
            "triplet_only": triplet_only_pool_size,
        },
        "results": {},
    }

    for pool_name, pool_tensor in configurations:
        LOGGER.info("Evaluating with pool=%s", pool_name)
        per_seed: list[dict[str, Any]] = []
        for seed in args.seeds:
            metrics = evaluate_one(
                model=model,
                graph=graph,
                triplet_data=triplet_data,
                seed=int(seed),
                strategy=args.negative_strategy,
                ratio=args.negative_ratio,
                drug_pool=pool_tensor,
            )
            LOGGER.info(
                "  pool=%s seed=%d AUROC=%.4f AUPRC=%.4f",
                pool_name, seed, metrics["auroc"], metrics["auprc"],
            )
            per_seed.append({"seed": int(seed), **metrics})
        output["results"][pool_name] = {
            "per_seed": per_seed,
            "summary": summarize(per_seed),
            "single_seed_42": next((r for r in per_seed if r["seed"] == 42), None),
        }

    # Pretty summary to stdout
    LOGGER.info("=== Summary ===")
    LOGGER.info("Original v2 run_summary.json best_test_auroc = 0.7626 (all-graph pool, single seed=42)")
    for pool_name in ("all_graph_pool", "triplet_only_pool"):
        block = output["results"][pool_name]
        single = block["single_seed_42"]
        summary = block["summary"]
        LOGGER.info(
            "pool=%s: seed=42 AUROC=%.4f | 3-seed mean %.4f ± %.4f",
            pool_name,
            single["auroc"] if single else float("nan"),
            summary["auroc_mean"], summary["auroc_std"],
        )

    output_path = ensure_dir(Path(args.output).parent) / Path(args.output).name
    save_json(output, output_path)
    LOGGER.info("Saved: %s", output_path)
    return output_path


if __name__ == "__main__":
    main()
