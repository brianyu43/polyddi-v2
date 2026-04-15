from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch

from polyddi.models import build_pairwise_model
from polyddi.training import PairwiseTrainer, PairwiseTrainerConfig
from polyddi.utils.config import load_config
from polyddi.utils.io import ensure_dir, load_json, load_prepared_pairwise_data, save_json
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PolyDDI pairwise baselines.")
    parser.add_argument("--config", required=True, help="Path to the model YAML config.")
    parser.add_argument("--seed", required=True, type=int, help="Global random seed.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional explicit prepared artifact directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional explicit run output directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    config = load_config(args.config)
    validate_pairwise_training_config(config)
    set_global_seed(args.seed)

    prepared_dir = resolve_prepared_dir(config, seed=args.seed, data_dir=args.data_dir)
    run_dir = resolve_run_dir(config, seed=args.seed, output_dir=args.output_dir)
    ensure_dir(run_dir)

    prepared_data = load_prepared_pairwise_data(prepared_dir)
    validate_prepared_pairwise_data(prepared_data)

    model = build_pairwise_model(config["model"], in_channels=int(prepared_data.graph.x.size(1)))
    model_summary = _serialize_model_summary(model.describe() if hasattr(model, "describe") else {})
    trainer_config = build_trainer_config(config, seed=args.seed)
    trainer = PairwiseTrainer(model=model, config=trainer_config)

    run_metadata = {
        "seed": args.seed,
        "prepared_dir": str(prepared_dir),
        "prepared_stats": prepared_data.stats,
        "supervision_split_sizes": {
            split_name: int(split_payload["edge_index"].size(1))
            for split_name, split_payload in prepared_data.split_edges.items()
        },
        "edge_type_cardinality": len(prepared_data.stats.get("edge_type_vocab", {})),
        "model": model_summary,
    }

    save_json(config, run_dir / "resolved_config.json")
    fit_result = trainer.fit(
        graph=prepared_data.graph,
        split_edges=prepared_data.split_edges,
        run_dir=run_dir,
        run_metadata=run_metadata,
    )
    final_metrics = evaluate_best_checkpoint(
        run_dir=run_dir,
        model=model,
        graph=prepared_data.graph,
        split_edges=prepared_data.split_edges,
        trainer_config=trainer_config,
        best_epoch=fit_result.best_epoch,
    )
    update_run_summary(
        run_dir=run_dir,
        fit_result=fit_result,
        final_metrics=final_metrics,
        model_summary=model_summary,
        prepared_stats=prepared_data.stats,
    )

    LOGGER.info("Pairwise training run written to %s", run_dir)
    return run_dir


def validate_pairwise_training_config(config: dict[str, Any]) -> None:
    required_top_level = {"model", "training", "data", "output"}
    missing_top_level = required_top_level - set(config)
    if missing_top_level:
        raise ValueError(f"Missing config sections: {sorted(missing_top_level)}")

    encoder_config = config["model"].get("encoder")
    if not isinstance(encoder_config, dict):
        raise ValueError("Config section model.encoder must be a mapping.")
    if "type" not in encoder_config:
        raise ValueError("Config section model.encoder.type is required.")

    if "prepared_dir" not in config["data"]:
        raise ValueError("Config section data.prepared_dir is required.")
    if "root_dir" not in config["output"]:
        raise ValueError("Config section output.root_dir is required.")


def resolve_prepared_dir(
    config: dict[str, Any],
    seed: int,
    data_dir: str | Path | None = None,
) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    prepared_root = Path(config["data"]["prepared_dir"])
    return prepared_root / f"seed-{seed}"


def resolve_run_dir(
    config: dict[str, Any],
    seed: int,
    output_dir: str | Path | None = None,
) -> Path:
    if output_dir is not None:
        return Path(output_dir)
    output_root = Path(config["output"]["root_dir"])
    return output_root / f"seed-{seed}"


def build_trainer_config(config: dict[str, Any], seed: int) -> PairwiseTrainerConfig:
    training_config = dict(config.get("training", {}))
    negative_ratio = int(training_config.get("negative_ratio", training_config.get("neg_ratio", 1)))
    return PairwiseTrainerConfig(
        epochs=int(training_config.get("epochs", 1)),
        lr=float(training_config.get("lr", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 0.0)),
        negative_ratio=negative_ratio,
        batch_size=int(training_config.get("batch_size", 512)),
        monitor=str(training_config.get("monitor", "val_auroc")),
        threshold=float(training_config.get("threshold", 0.5)),
        device=training_config.get("device"),
        seed=seed,
    )


def validate_prepared_pairwise_data(prepared_data: Any) -> None:
    graph = prepared_data.graph
    if getattr(graph, "x", None) is None:
        raise ValueError("Prepared graph must contain node features in graph.x.")
    if getattr(graph, "edge_index", None) is None:
        raise ValueError("Prepared graph must contain edge_index.")
    if graph.x.ndim != 2:
        raise ValueError("graph.x must have shape [num_nodes, feature_dim].")
    if graph.edge_index.ndim != 2 or graph.edge_index.size(0) != 2:
        raise ValueError("graph.edge_index must have shape [2, num_edges].")

    stats = prepared_data.stats
    if int(stats["num_drugs"]) != int(graph.x.size(0)):
        raise ValueError("Prepared metadata num_drugs does not match graph.x.")
    if int(stats["feature_dim"]) != int(graph.x.size(1)):
        raise ValueError("Prepared metadata feature_dim does not match graph.x.")

    for split_name in ("train", "val", "test"):
        if split_name not in prepared_data.split_edges:
            raise ValueError(f"Missing split '{split_name}' in prepared artifacts.")
        split_edge_index = prepared_data.split_edges[split_name]["edge_index"]
        if split_edge_index.ndim != 2 or split_edge_index.size(0) != 2:
            raise ValueError(f"{split_name} edge_index must have shape [2, num_edges].")


def evaluate_best_checkpoint(
    *,
    run_dir: Path,
    model: Any,
    graph: Any,
    split_edges: dict[str, dict[str, Any]],
    trainer_config: PairwiseTrainerConfig,
    best_epoch: int,
) -> dict[str, Any]:
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    evaluation_trainer = PairwiseTrainer(model=model, config=trainer_config)
    device = evaluation_trainer._resolve_device(trainer_config.device)
    graph_on_device = evaluation_trainer._move_to_device(graph, device)
    model_on_device = evaluation_trainer._move_to_device(model, device)
    positive_pairs = evaluation_trainer._collect_positive_pairs(split_edges)

    metrics_by_split: dict[str, Any] = {}
    for split_name in ("val", "test"):
        result = evaluation_trainer.evaluate_split(
            model=model_on_device,
            graph=graph_on_device,
            positive_edge_index=split_edges[split_name]["edge_index"],
            positive_pairs=positive_pairs,
            device=device,
            run_config=trainer_config,
            split_name=split_name,
            epoch=max(best_epoch, 0),
        )
        metrics_by_split[split_name] = {
            "loss": result.loss,
            **result.metrics.to_dict(),
        }
    return metrics_by_split


def update_run_summary(
    *,
    run_dir: Path,
    fit_result: Any,
    final_metrics: dict[str, Any],
    model_summary: dict[str, Any],
    prepared_stats: dict[str, Any],
) -> None:
    summary_path = run_dir / "summary.json"
    summary = load_json(summary_path)
    summary["best_epoch"] = fit_result.best_epoch
    summary["best_score"] = fit_result.best_score
    summary["model_summary"] = model_summary
    summary["prepared_stats"] = prepared_stats
    summary["evaluation"] = final_metrics
    save_json(summary, summary_path)


def _serialize_model_summary(summary: Any) -> dict[str, Any]:
    if is_dataclass(summary):
        return asdict(summary)
    if isinstance(summary, dict):
        return summary
    return {"value": summary}


if __name__ == "__main__":
    main()
