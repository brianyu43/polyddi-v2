"""A3 Baseline: naive triplet extension of the M2 pairwise SAGE model.

Loads the trained pairwise link predictor (SAGE encoder + dot-product
BinaryPairwiseScorer), computes node embeddings via full-graph forward on
the pairwise DDI graph, and scores each triplet (A, B, C) by aggregating
the three pairwise logits:

    score_mean(A,B,C) = (l(A,B) + l(A,C) + l(B,C)) / 3
    score_max (A,B,C) = max(l(A,B), l(A,C), l(B,C))
    score_min (A,B,C) = min(l(A,B), l(A,C), l(B,C))

where l(x, y) = <emb_x, emb_y> + bias are the raw logits produced by the
M2 pretrained BinaryPairwiseScorer. Sigmoid is not applied (monotone
transform does not change AUROC/AUPRC for max/min, and we want a single
consistent choice for mean as well).

Purpose: answer the paper_plan §1-B question "how well does a naive
extension of an existing pairwise DDI model do on triplets?" Any gap
between this baseline and the v2 triplet model measures the combined
contribution of encoder fine-tuning and triplet-specific head. The
complementary A3-supp baseline isolates the head-only contribution.

Usage:
    python scripts/b3_baseline_pairwise_avg.py \\
        --pairwise-config configs/models/sage_pairwise.yaml \\
        --pairwise-run artifacts/runs/pairwise/sage/seed-42 \\
        --triplet-dir artifacts/faers/triplet_dataset/seed-42 \\
        --drugbank-dir artifacts/data/drugbank/seed-42 \\
        --output-dir artifacts/analysis/baseline_pairwise_avg \\
        --seeds 42 43 44
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from polyddi.models import build_pairwise_model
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

AGGREGATIONS = ("mean", "max", "min")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pairwise-avg naive triplet baseline using M2 pretrained SAGE."
    )
    parser.add_argument(
        "--pairwise-config",
        required=True,
        help="YAML config used for pairwise training (e.g. configs/models/sage_pairwise.yaml).",
    )
    parser.add_argument(
        "--pairwise-run",
        required=True,
        help="Pairwise run directory containing best_model.pt.",
    )
    parser.add_argument("--triplet-dir", required=True, help="Prepared triplet artifact directory.")
    parser.add_argument("--drugbank-dir", required=True, help="Prepared DrugBank artifact directory.")
    parser.add_argument(
        "--output-dir",
        default="artifacts/analysis/baseline_pairwise_avg",
        help="Output directory for metrics.json.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds for negative resampling.",
    )
    parser.add_argument(
        "--negative-strategy",
        default="hard",
        choices=["hard", "random"],
        help="Negative sampling strategy (paper default: hard).",
    )
    parser.add_argument("--negative-ratio", type=float, default=1.0, help="Negatives per positive.")
    return parser.parse_args(argv)


def load_pairwise_model(
    *, config_path: str, run_dir: Path, input_dim: int
) -> Any:
    config = load_config(config_path)
    model = build_pairwise_model(config["model"], in_channels=int(input_dim))
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    LOGGER.info(
        "Loaded pairwise checkpoint: %s (encoder=%s, input_dim=%d)",
        run_dir / "best_model.pt",
        model.encoder_name,
        input_dim,
    )
    return model


def compute_node_embeddings(model: Any, graph: Any) -> torch.Tensor:
    with torch.no_grad():
        emb = model.encode(graph.x, graph.edge_index)
    LOGGER.info("Node embeddings: shape=%s dtype=%s", tuple(emb.shape), emb.dtype)
    return emb


def score_triplets(
    triplets: torch.Tensor,
    node_embeddings: torch.Tensor,
    model: Any,
) -> dict[str, np.ndarray]:
    """Return {aggregation: scores[N]} for mean/max/min of 3 pair logits.

    Uses the same BinaryPairwiseScorer carried by the model so the bias
    term in logit computation matches training exactly.
    """
    n = triplets.size(0)
    if n == 0:
        return {agg: np.zeros(0, dtype=np.float64) for agg in AGGREGATIONS}

    # Build pair index tensors for all 3 pairs in a batched way.
    a = triplets[:, 0]
    b = triplets[:, 1]
    c = triplets[:, 2]
    pair_pairs = [
        torch.stack([a, b], dim=0),  # edge_label_index shape [2, N]
        torch.stack([a, c], dim=0),
        torch.stack([b, c], dim=0),
    ]

    scorer = model.scorer
    with torch.no_grad():
        pair_logits = torch.stack(
            [scorer(node_embeddings, idx) for idx in pair_pairs],
            dim=0,
        )  # shape [3, N]

    logits_np = pair_logits.detach().cpu().numpy().astype(np.float64)
    return {
        "mean": logits_np.mean(axis=0),
        "max": logits_np.max(axis=0),
        "min": logits_np.min(axis=0),
    }


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if len(np.unique(labels)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


def run_single_seed(
    triplet_data: Any,
    node_embeddings: torch.Tensor,
    model: Any,
    seed: int,
    strategy: str,
    ratio: float,
) -> dict[str, Any]:
    set_global_seed(seed)
    result = augment_triplet_splits_with_negatives(
        triplet_indices=triplet_data.triplet_indices,
        labels=triplet_data.labels,
        split_indices=triplet_data.split_indices,
        strategy=strategy,
        ratio=ratio,
        seed=seed,
    )
    test_triplets = result.split_triplets["test"]
    test_labels = result.split_labels["test"].detach().cpu().numpy().astype(np.int64)

    agg_scores = score_triplets(test_triplets, node_embeddings, model)
    metrics_per_agg = {
        agg: compute_metrics(test_labels, agg_scores[agg]) for agg in AGGREGATIONS
    }
    return {
        "seed": int(seed),
        "n_test_total": int(test_triplets.size(0)),
        "n_test_positive": int((test_labels > 0).sum()),
        "metrics": metrics_per_agg,
    }


def aggregate_across_seeds(seed_results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for agg in AGGREGATIONS:
        aurocs = np.array([r["metrics"][agg]["auroc"] for r in seed_results], dtype=np.float64)
        auprcs = np.array([r["metrics"][agg]["auprc"] for r in seed_results], dtype=np.float64)
        summary[agg] = {
            "auroc_mean": float(np.nanmean(aurocs)),
            "auroc_std": float(np.nanstd(aurocs, ddof=1)) if len(aurocs) > 1 else 0.0,
            "auprc_mean": float(np.nanmean(auprcs)),
            "auprc_std": float(np.nanstd(auprcs, ddof=1)) if len(auprcs) > 1 else 0.0,
            "seeds": [int(r["seed"]) for r in seed_results],
        }
    return summary


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)

    triplet_data = load_prepared_triplet_data(args.triplet_dir)
    pairwise_data = load_prepared_pairwise_data(args.drugbank_dir)

    model = load_pairwise_model(
        config_path=args.pairwise_config,
        run_dir=Path(args.pairwise_run),
        input_dim=int(pairwise_data.graph.x.size(1)),
    )
    node_embeddings = compute_node_embeddings(model=model, graph=pairwise_data.graph)

    seed_results: list[dict[str, Any]] = []
    for seed in args.seeds:
        LOGGER.info("Running baseline with seed=%d", seed)
        result = run_single_seed(
            triplet_data=triplet_data,
            node_embeddings=node_embeddings,
            model=model,
            seed=seed,
            strategy=args.negative_strategy,
            ratio=args.negative_ratio,
        )
        seed_results.append(result)
        for agg in AGGREGATIONS:
            m = result["metrics"][agg]
            LOGGER.info(
                "  seed=%d agg=%s AUROC=%.4f AUPRC=%.4f",
                seed, agg, m["auroc"], m["auprc"],
            )

    summary = aggregate_across_seeds(seed_results)
    payload = {
        "baseline": "pairwise_avg_m2_sage",
        "config": {
            "pairwise_config": str(args.pairwise_config),
            "pairwise_run": str(args.pairwise_run),
            "scoring": "raw_logit_dot_plus_bias",
            "aggregations": list(AGGREGATIONS),
            "negative_strategy": str(args.negative_strategy),
            "negative_ratio": float(args.negative_ratio),
            "split": "drug_level",
        },
        "seeds": [int(s) for s in args.seeds],
        "per_seed": seed_results,
        "summary": summary,
    }

    output_dir = ensure_dir(args.output_dir)
    output_path = output_dir / "metrics.json"
    save_json(payload, output_path)
    LOGGER.info("Wrote metrics to %s", output_path)

    LOGGER.info("=== Summary across %d seed(s) ===", len(args.seeds))
    for agg in AGGREGATIONS:
        s = summary[agg]
        LOGGER.info(
            "  %-4s AUROC %.4f ± %.4f | AUPRC %.4f ± %.4f",
            agg, s["auroc_mean"], s["auroc_std"], s["auprc_mean"], s["auprc_std"],
        )
    return output_path


if __name__ == "__main__":
    main()
