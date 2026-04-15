"""M5-C: Val-Test gap analysis and learning curve extraction.

Reads history.json from triplet runs and produces:
- gap_analysis.json: epoch-level metrics, divergence point
- learning_curves.png: train/val/test loss + AUROC curves
"""
from __future__ import annotations

import argparse
from pathlib import Path

from polyddi.utils.io import ensure_dir, load_json, save_json
from polyddi.utils.logging import configure_logging, get_logger


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze val-test gap and learning curves.")
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Triplet run directory containing history.json and run_summary.json.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/analysis",
        help="Output directory for analysis results.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    run_dir = Path(args.run_dir)
    output_dir = ensure_dir(Path(args.output_dir))

    history_data = load_json(run_dir / "history.json")
    run_summary = load_json(run_dir / "run_summary.json")
    epochs = history_data["epochs"]

    # --- Extract curves ---
    train_losses = [e["train"]["loss"] for e in epochs]
    val_losses = [e["val"]["loss"] for e in epochs]
    train_aurocs = [e["train"]["auroc"] for e in epochs]
    val_aurocs = [e["val"]["auroc"] for e in epochs]
    epoch_nums = [e["epoch"] for e in epochs]

    # --- Find divergence point ---
    best_epoch = history_data["best_epoch"]
    best_val_auroc = run_summary.get("best_val_auroc", 0.0)
    best_test_auroc = run_summary.get("best_test_auroc", 0.0)
    val_test_gap = best_val_auroc - best_test_auroc

    # Find epoch where val-train gap first exceeds 0.05
    overfit_epoch = None
    for ep in epochs:
        gap = ep["val"]["loss"] - ep["train"]["loss"]
        if gap > 0.05 and overfit_epoch is None:
            overfit_epoch = ep["epoch"]

    # --- Split sizes from run summary ---
    split_sizes = run_summary.get("split_sizes", {})
    test_by_scenario = run_summary.get("test_by_scenario", {})

    gap_analysis = {
        "run_dir": str(run_dir),
        "total_epochs": len(epochs),
        "best_epoch": best_epoch,
        "best_val_auroc": best_val_auroc,
        "best_test_auroc": best_test_auroc,
        "val_test_gap": val_test_gap,
        "overfit_start_epoch": overfit_epoch,
        "split_sizes": split_sizes,
        "test_by_scenario": test_by_scenario,
        "curves": {
            "epochs": epoch_nums,
            "train_loss": train_losses,
            "val_loss": val_losses,
            "train_auroc": train_aurocs,
            "val_auroc": val_aurocs,
        },
    }

    gap_path = output_dir / "gap_analysis.json"
    save_json(gap_analysis, gap_path)
    LOGGER.info("Gap analysis written to %s", gap_path)

    # --- Generate plot ---
    _plot_learning_curves(
        epoch_nums=epoch_nums,
        train_losses=train_losses,
        val_losses=val_losses,
        train_aurocs=train_aurocs,
        val_aurocs=val_aurocs,
        best_epoch=best_epoch,
        output_path=output_dir / "learning_curves.png",
    )

    return output_dir


def _plot_learning_curves(
    *,
    epoch_nums: list[int],
    train_losses: list[float],
    val_losses: list[float],
    train_aurocs: list[float],
    val_aurocs: list[float],
    best_epoch: int,
    output_path: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Loss
        ax1.plot(epoch_nums, train_losses, label="Train Loss", linewidth=1.5)
        ax1.plot(epoch_nums, val_losses, label="Val Loss", linewidth=1.5)
        ax1.axvline(x=best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best epoch ({best_epoch})")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training & Validation Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # AUROC
        ax2.plot(epoch_nums, train_aurocs, label="Train AUROC", linewidth=1.5)
        ax2.plot(epoch_nums, val_aurocs, label="Val AUROC", linewidth=1.5)
        ax2.axvline(x=best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best epoch ({best_epoch})")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("AUROC")
        ax2.set_title("Training & Validation AUROC")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        LOGGER.info("Learning curves plot saved to %s", output_path)
    except ImportError:
        LOGGER.warning("matplotlib not available, skipping plot generation.")


if __name__ == "__main__":
    main()
