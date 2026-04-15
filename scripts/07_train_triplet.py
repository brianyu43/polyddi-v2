from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from polyddi.models import build_triplet_model
from polyddi.training import (
    NegativeSamplingConfig,
    TripletTrainer,
    TripletTrainerConfig,
)
from polyddi.utils.config import load_config
from polyddi.utils.io import (
    ensure_dir,
    load_json,
    load_prepared_pairwise_data,
    load_prepared_triplet_data,
    save_json,
)
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PolyDDI triplet baselines.")
    parser.add_argument("--config", required=True, help="Path to the triplet model YAML config.")
    parser.add_argument("--triplet-dir", required=True, help="Prepared triplet artifact directory.")
    parser.add_argument("--drugbank-dir", required=True, help="Prepared DrugBank artifact directory.")
    parser.add_argument(
        "--output-dir",
        default="artifacts/runs/triplet",
        help="Run output root or explicit seed directory.",
    )
    parser.add_argument("--seed", required=True, type=int, help="Global random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    config = load_config(args.config)
    validate_triplet_training_config(config)
    set_global_seed(args.seed)

    checkpoint_path = resolve_checkpoint_path(config)
    validate_pairwise_checkpoint_dependency(checkpoint_path)

    triplet_dir = Path(args.triplet_dir)
    drugbank_dir = Path(args.drugbank_dir)
    run_dir = resolve_run_dir(args.output_dir, seed=args.seed)
    ensure_dir(run_dir)

    triplet_data = load_prepared_triplet_data(triplet_dir)
    pairwise_data = load_prepared_pairwise_data(drugbank_dir)
    validate_triplet_artifacts(triplet_data, pairwise_data)

    model = build_triplet_model(
        config,
        in_channels=int(pairwise_data.graph.x.size(1)),
    )
    trainer_config = build_trainer_config(config, seed=args.seed)
    negative_config = build_negative_sampling_config(config)
    trainer = TripletTrainer(model=model, config=trainer_config, negative_sampling=negative_config)

    config_summary = {
        "encoder": {
            "type": str(config["encoder"]["type"]).lower(),
            "freeze": bool(config["encoder"]["freeze"]),
            "checkpoint": str(checkpoint_path),
        },
        "head": {
            "type": str(config["head"]["type"]).lower(),
            "hidden_dim": int(config["head"].get("hidden_dim", 64)),
        },
        "negative_sampling": {
            "strategy": negative_config.strategy,
            "ratio": negative_config.ratio,
        },
    }
    run_metadata = {
        "seed": args.seed,
        "triplet_dir": str(triplet_dir),
        "drugbank_dir": str(drugbank_dir),
        "triplet_stats": triplet_data.stats,
        "pairwise_stats": pairwise_data.stats,
        "config": config_summary,
    }

    save_json(config, run_dir / "resolved_config.json")
    fit_result = trainer.fit(
        graph=pairwise_data.graph,
        triplet_data=triplet_data,
        run_dir=run_dir,
        run_metadata=run_metadata,
    )
    evaluation = trainer.evaluate_best_checkpoint(
        run_dir=run_dir,
        model=model,
        graph=pairwise_data.graph,
        triplet_data=triplet_data,
    )
    update_run_summary(
        run_dir=run_dir,
        fit_result=fit_result,
        evaluation=evaluation,
        config_summary=config_summary,
        triplet_stats=triplet_data.stats,
        training_config=trainer_config,
        negative_config=negative_config,
        seed=args.seed,
    )

    LOGGER.info("Triplet training run written to %s", run_dir)
    return run_dir


def validate_triplet_training_config(config: dict[str, Any]) -> None:
    required_top_level = {"encoder", "head", "negative_sampling", "training"}
    missing = required_top_level - set(config)
    if missing:
        raise ValueError(f"Missing triplet config sections: {sorted(missing)}")

    encoder = config["encoder"]
    head = config["head"]
    negative_sampling = config["negative_sampling"]
    training = config["training"]
    if not isinstance(encoder, dict):
        raise ValueError("config.encoder must be a mapping.")
    if not isinstance(head, dict):
        raise ValueError("config.head must be a mapping.")
    if not isinstance(negative_sampling, dict):
        raise ValueError("config.negative_sampling must be a mapping.")
    if not isinstance(training, dict):
        raise ValueError("config.training must be a mapping.")

    if not encoder.get("type"):
        raise ValueError("config.encoder.type is required.")
    if not encoder.get("checkpoint"):
        raise ValueError("config.encoder.checkpoint is required.")
    if "freeze" not in encoder:
        raise ValueError("config.encoder.freeze is required.")
    if not head.get("type"):
        raise ValueError("config.head.type is required.")
    if not negative_sampling.get("strategy"):
        raise ValueError("config.negative_sampling.strategy is required.")
    if float(negative_sampling.get("ratio", 0.0)) < 0:
        raise ValueError("config.negative_sampling.ratio must be non-negative.")
    if int(training.get("epochs", 0)) <= 0:
        raise ValueError("config.training.epochs must be positive.")
    if int(training.get("patience", -1)) < 0:
        raise ValueError("config.training.patience must be >= 0.")
    if int(training.get("batch_size", 0)) <= 0:
        raise ValueError("config.training.batch_size must be positive.")


def resolve_checkpoint_path(config: dict[str, Any]) -> Path:
    return Path(str(config["encoder"]["checkpoint"]))


def validate_pairwise_checkpoint_dependency(checkpoint_path: Path) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Triplet training requires a completed M2 pairwise checkpoint. "
            f"Missing checkpoint: {checkpoint_path}"
        )
    resolved_config_path = checkpoint_path.parent / "resolved_config.json"
    if not resolved_config_path.exists():
        raise FileNotFoundError(
            "Triplet training requires the M2 resolved config next to the checkpoint. "
            f"Missing file: {resolved_config_path}"
        )


def validate_triplet_artifacts(triplet_data: Any, pairwise_data: Any) -> None:
    if triplet_data.triplet_indices.ndim != 2 or triplet_data.triplet_indices.size(1) != 3:
        raise ValueError("triplet_data.triplet_indices must have shape [N, 3].")
    if triplet_data.labels.ndim != 1 or triplet_data.labels.size(0) != triplet_data.triplet_indices.size(0):
        raise ValueError("triplet_data.labels must align with triplet_indices.")
    if len(triplet_data.reaction_meta) != int(triplet_data.triplet_indices.size(0)):
        raise ValueError("triplet_data.reaction_meta must align with triplet_indices.")
    if getattr(pairwise_data.graph, "x", None) is None:
        raise ValueError("pairwise graph must contain graph.x.")


def build_trainer_config(config: dict[str, Any], *, seed: int) -> TripletTrainerConfig:
    training = config["training"]
    return TripletTrainerConfig(
        epochs=int(training.get("epochs", 100)),
        lr=float(training.get("lr", 1e-3)),
        encoder_lr_scale=float(training.get("encoder_lr_scale", 0.1)),
        weight_decay=float(training.get("weight_decay", 0.0)),
        batch_size=int(training.get("batch_size", 256)),
        patience=int(training.get("patience", 10)),
        threshold=float(training.get("threshold", 0.5)),
        device=training.get("device"),
        seed=int(seed),
    )


def build_negative_sampling_config(config: dict[str, Any]) -> NegativeSamplingConfig:
    negative = config["negative_sampling"]
    return NegativeSamplingConfig(
        strategy=str(negative.get("strategy", "random")).lower(),
        ratio=float(negative.get("ratio", 1.0)),
    )


def resolve_run_dir(output_dir: str | Path, *, seed: int) -> Path:
    base_dir = Path(output_dir)
    if base_dir.name == f"seed-{seed}":
        return ensure_dir(base_dir)
    return ensure_dir(base_dir / f"seed-{seed}")


def update_run_summary(
    *,
    run_dir: Path,
    fit_result: Any,
    evaluation: dict[str, Any],
    config_summary: dict[str, Any],
    triplet_stats: dict[str, Any],
    training_config: TripletTrainerConfig,
    negative_config: NegativeSamplingConfig,
    seed: int,
) -> None:
    summary_path = run_dir / "run_summary.json"
    summary = load_json(summary_path)
    summary.update(
        {
            "seed": int(seed),
            "config": config_summary,
            "training": {
                **asdict_triplet_training(training_config),
                "negative_sampling": {
                    "strategy": negative_config.strategy,
                    "ratio": negative_config.ratio,
                },
            },
            "triplet_stats": triplet_stats,
            "split_sizes": evaluation["split_sizes"],
            "best_epoch": fit_result.best_epoch,
            "best_val_auroc": evaluation["val"]["auroc"],
            "best_val_auprc": evaluation["val"]["auprc"],
            "best_test_auroc": evaluation["test"]["auroc"],
            "best_test_auprc": evaluation["test"]["auprc"],
            "best_val_metrics": evaluation["val"],
            "best_test_metrics": evaluation["test"],
            "test_by_scenario": evaluation["test_by_scenario"],
        }
    )
    save_json(summary, summary_path)


def asdict_triplet_training(config: TripletTrainerConfig) -> dict[str, Any]:
    return {
        "epochs": config.epochs,
        "lr": config.lr,
        "encoder_lr_scale": config.encoder_lr_scale,
        "weight_decay": config.weight_decay,
        "batch_size": config.batch_size,
        "patience": config.patience,
        "threshold": config.threshold,
        "device": config.device,
        "seed": config.seed,
    }


if __name__ == "__main__":
    main()
