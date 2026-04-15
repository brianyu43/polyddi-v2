"""M5-A: Permutation test for triplet model significance.

Shuffles triplet labels N times, retrains from scratch each time,
and compares shuffled test AUROCs against the real AUROC.
p-value = (# shuffled >= real) / N.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from polyddi.models import build_triplet_model
from polyddi.training import (
    NegativeSamplingConfig,
    TripletTrainer,
    TripletTrainerConfig,
)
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
    parser = argparse.ArgumentParser(description="Permutation test for triplet model.")
    parser.add_argument("--config", required=True, help="Path to triplet model YAML config.")
    parser.add_argument("--triplet-dir", required=True, help="Prepared triplet artifact directory.")
    parser.add_argument("--drugbank-dir", required=True, help="Prepared DrugBank artifact directory.")
    parser.add_argument("--output-dir", default="artifacts/analysis/permutation", help="Output directory.")
    parser.add_argument("--n-permutations", type=int, default=10, help="Number of permutations.")
    parser.add_argument("--seed", required=True, type=int, help="Base random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    config = load_config(args.config)
    set_global_seed(args.seed)

    triplet_dir = Path(args.triplet_dir)
    drugbank_dir = Path(args.drugbank_dir)
    output_dir = ensure_dir(Path(args.output_dir))

    triplet_data = load_prepared_triplet_data(triplet_dir)
    pairwise_data = load_prepared_pairwise_data(drugbank_dir)
    in_channels = int(pairwise_data.graph.x.size(1))

    # --- Real model AUROC (from existing run_summary) ---
    real_auroc = _get_real_auroc(config, args.seed)
    LOGGER.info("Real test AUROC: %.4f", real_auroc)

    # --- Permutation runs ---
    shuffled_aurocs: list[float] = []
    for i in range(args.n_permutations):
        perm_seed = args.seed + 1000 + i
        set_global_seed(perm_seed)
        LOGGER.info("Permutation %d/%d (seed=%d)", i + 1, args.n_permutations, perm_seed)

        # Shuffle labels: randomly reassign split indices
        shuffled_data = _shuffle_triplet_labels(triplet_data, perm_seed)

        # Fresh model from checkpoint
        model = build_triplet_model(config, in_channels=in_channels)
        trainer_config = _build_trainer_config(config, seed=perm_seed)
        negative_config = _build_negative_config(config)
        trainer = TripletTrainer(model=model, config=trainer_config, negative_sampling=negative_config)

        run_dir = ensure_dir(output_dir / f"perm_{i:02d}")
        fit_result = trainer.fit(
            graph=pairwise_data.graph,
            triplet_data=shuffled_data,
            run_dir=run_dir,
        )
        evaluation = trainer.evaluate_best_checkpoint(
            run_dir=run_dir,
            model=model,
            graph=pairwise_data.graph,
            triplet_data=shuffled_data,
        )
        test_auroc = float(evaluation["test"]["auroc"])
        shuffled_aurocs.append(test_auroc)
        LOGGER.info("Permutation %d test AUROC: %.4f", i + 1, test_auroc)

    # --- p-value ---
    n_ge = sum(1 for a in shuffled_aurocs if a >= real_auroc)
    p_value = n_ge / len(shuffled_aurocs)

    results = {
        "real_auroc": real_auroc,
        "shuffled_aurocs": shuffled_aurocs,
        "shuffled_mean": sum(shuffled_aurocs) / len(shuffled_aurocs),
        "shuffled_std": _std(shuffled_aurocs),
        "n_permutations": args.n_permutations,
        "n_ge_real": n_ge,
        "p_value": p_value,
        "seed": args.seed,
    }
    out_path = output_dir / "permutation_results.json"
    save_json(results, out_path)
    LOGGER.info("Permutation results written to %s", out_path)
    LOGGER.info("p-value = %.4f (shuffled mean=%.4f, real=%.4f)", p_value, results["shuffled_mean"], real_auroc)
    return output_dir


def _get_real_auroc(config: dict, seed: int) -> float:
    """Read the real AUROC from the existing finetuned_symmetric run."""
    from polyddi.utils.io import load_json

    # Infer run dir from config name pattern
    encoder_type = config["encoder"]["type"]
    head_type = config["head"]["type"]
    freeze = config["encoder"]["freeze"]
    prefix = "frozen" if freeze else "finetuned"
    head_short = "symmetric" if "symmetric" in head_type else "attention"
    run_dir = Path(f"artifacts/runs/triplet/{prefix}_{head_short}/seed-{seed}")
    summary = load_json(run_dir / "run_summary.json")
    return float(summary["best_test_auroc"])


def _shuffle_triplet_labels(triplet_data, seed: int):
    """Replace real positive triplets with random drug combos.

    The real triplet_indices encode FAERS-derived DDI signals.
    Replacing them with random 3-drug combos destroys this signal
    while keeping everything else (split sizes, negative sampling) intact.
    If the model still achieves high AUROC on random positives,
    it means the evaluation is trivial (data leakage / trivial negatives).
    """
    rng = torch.Generator().manual_seed(seed)
    n = triplet_data.triplet_indices.size(0)

    # Drug pool: all unique drug indices from the original triplets
    all_drugs = torch.unique(triplet_data.triplet_indices.reshape(-1))
    num_drugs = all_drugs.numel()

    # Generate random 3-drug combos as fake "positives"
    random_triplets = []
    seen = set()
    attempts = 0
    max_attempts = n * 100
    while len(random_triplets) < n and attempts < max_attempts:
        attempts += 1
        perm = torch.randperm(num_drugs, generator=rng)[:3]
        drugs = torch.sort(all_drugs[perm]).values
        key = tuple(drugs.tolist())
        if key not in seen:
            seen.add(key)
            random_triplets.append(drugs)

    shuffled_indices = torch.stack(random_triplets)

    from dataclasses import replace
    return replace(
        triplet_data,
        triplet_indices=shuffled_indices,
        labels=torch.ones(n, dtype=triplet_data.labels.dtype),
        reaction_meta=[{"scenario": "S2"} for _ in range(n)],
    )


def _build_trainer_config(config: dict, *, seed: int) -> TripletTrainerConfig:
    training = config["training"]
    return TripletTrainerConfig(
        epochs=int(training.get("epochs", 100)),
        lr=float(training.get("lr", 1e-3)),
        encoder_lr_scale=float(training.get("encoder_lr_scale", 0.1)),
        weight_decay=float(training.get("weight_decay", 0.0)),
        batch_size=int(training.get("batch_size", 256)),
        patience=int(training.get("patience", 10)),
        threshold=float(training.get("threshold", 0.5)),
        seed=seed,
    )


def _build_negative_config(config: dict) -> NegativeSamplingConfig:
    neg = config["negative_sampling"]
    return NegativeSamplingConfig(
        strategy=str(neg.get("strategy", "random")).lower(),
        ratio=float(neg.get("ratio", 1.0)),
    )


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5


if __name__ == "__main__":
    main()
