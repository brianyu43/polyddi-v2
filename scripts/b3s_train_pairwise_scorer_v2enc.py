"""A3-supplementary: train a fresh pairwise scorer on a FROZEN v2 encoder.

Loads the SAGE encoder that was fine-tuned during the v2 triplet
training run, freezes it, attaches a fresh BinaryPairwiseScorer, and
trains only the scorer on the DrugBank pairwise edge split. The output
is a pairwise link predictor whose encoder has seen 3-way FAERS signal
(because it was fine-tuned jointly with the triplet head) but whose
scorer has never been explicitly optimized for pairwise DDI.

Purpose: compared to A3-main (M2 pretrained encoder + M2 scorer), this
isolates the encoder-finetune contribution. Compared to the v2 triplet
model, it isolates the triplet-head contribution. See
docs/KNOWN_LIMITATIONS.md §"Pairwise baseline split asymmetry" for
what this does and does not disentangle.

Downstream: the produced checkpoint is consumed by
scripts/b3_baseline_pairwise_avg.py via --pairwise-run pointing at
the output run directory.

Usage:
    python scripts/b3s_train_pairwise_scorer_v2enc.py \\
        --pairwise-config configs/models/sage_pairwise.yaml \\
        --triplet-run artifacts/runs/triplet/finetuned_symmetric_hard/seed-42 \\
        --drugbank-dir artifacts/data/drugbank/seed-42 \\
        --output-dir artifacts/runs/pairwise/sage_v2enc/seed-42 \\
        --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from polyddi.models import build_pairwise_model
from polyddi.training import PairwiseTrainer, PairwiseTrainerConfig
from polyddi.utils.config import load_config
from polyddi.utils.io import ensure_dir, load_prepared_pairwise_data, save_json
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)

ENCODER_PREFIX = "encoder."


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a fresh pairwise scorer on a frozen v2 encoder."
    )
    parser.add_argument(
        "--pairwise-config",
        required=True,
        help="YAML config defining the pairwise model architecture (same shape as M2).",
    )
    parser.add_argument(
        "--triplet-run",
        required=True,
        help="Directory of a v2 triplet run whose best_model.pt contains the fine-tuned encoder.",
    )
    parser.add_argument(
        "--drugbank-dir",
        required=True,
        help="Prepared DrugBank pairwise artifact directory.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output run directory (will receive best_model.pt, history.json, summary.json).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override training.epochs from the pairwise config (default: use config value).",
    )
    return parser.parse_args(argv)


def extract_encoder_state_dict(triplet_checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Strip 'encoder.' prefix from a triplet checkpoint to get just the encoder weights."""
    checkpoint = torch.load(triplet_checkpoint_path, map_location="cpu", weights_only=False)
    full_state = checkpoint["model_state_dict"]
    encoder_state = {
        key[len(ENCODER_PREFIX):]: tensor
        for key, tensor in full_state.items()
        if key.startswith(ENCODER_PREFIX)
    }
    if not encoder_state:
        raise ValueError(
            f"No keys starting with '{ENCODER_PREFIX}' found in {triplet_checkpoint_path}."
        )
    LOGGER.info(
        "Extracted %d encoder tensors from %s.",
        len(encoder_state), triplet_checkpoint_path,
    )
    return encoder_state


def freeze_encoder(model: Any) -> int:
    """Set requires_grad=False on all encoder parameters. Returns count frozen."""
    count = 0
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
        count += 1
    model.encoder.eval()
    LOGGER.info("Froze %d encoder parameter tensors.", count)
    return count


def build_trainer_config(config: dict[str, Any], seed: int, epoch_override: int | None) -> PairwiseTrainerConfig:
    training_cfg = config.get("training", {})
    epochs = int(epoch_override if epoch_override is not None else training_cfg.get("epochs", 20))
    return PairwiseTrainerConfig(
        epochs=epochs,
        lr=float(training_cfg.get("lr", 1e-3)),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
        negative_ratio=int(training_cfg.get("neg_ratio", 1)),
        batch_size=int(training_cfg.get("batch_size", 512)),
        seed=int(seed),
    )


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    set_global_seed(args.seed)

    config = load_config(args.pairwise_config)
    run_dir = ensure_dir(args.output_dir)

    prepared_data = load_prepared_pairwise_data(args.drugbank_dir)
    input_dim = int(prepared_data.graph.x.size(1))

    model = build_pairwise_model(config["model"], in_channels=input_dim)

    encoder_state = extract_encoder_state_dict(Path(args.triplet_run) / "best_model.pt")
    missing, unexpected = model.encoder.load_state_dict(encoder_state, strict=True)
    if missing or unexpected:
        raise ValueError(
            f"Encoder state_dict mismatch. missing={missing} unexpected={unexpected}"
        )
    freeze_encoder(model)

    trainer_config = build_trainer_config(config, seed=args.seed, epoch_override=args.epochs)
    trainer = PairwiseTrainer(model=model, config=trainer_config)

    save_json(
        {
            "pairwise_config": config,
            "trainer_config": {
                "epochs": trainer_config.epochs,
                "lr": trainer_config.lr,
                "weight_decay": trainer_config.weight_decay,
                "negative_ratio": trainer_config.negative_ratio,
                "batch_size": trainer_config.batch_size,
                "seed": trainer_config.seed,
            },
            "triplet_run": str(args.triplet_run),
            "drugbank_dir": str(args.drugbank_dir),
            "encoder_frozen": True,
        },
        run_dir / "resolved_config.json",
    )

    fit_result = trainer.fit(
        graph=prepared_data.graph,
        split_edges=prepared_data.split_edges,
        run_dir=run_dir,
    )
    LOGGER.info(
        "A3-supp pairwise training complete: best_epoch=%d best_score=%.4f run_dir=%s",
        fit_result.best_epoch, fit_result.best_score, run_dir,
    )
    return run_dir


if __name__ == "__main__":
    main()
