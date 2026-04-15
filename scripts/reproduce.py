"""End-to-end reproduction script for PolyDDI v2.

Runs the full pipeline from raw FAERS data to final results with a single seed.
Each step checks for existing artifacts and skips if --skip-existing is set.

Usage:
    python scripts/reproduce.py --seed 42 --faers-raw-dir data/faers/raw
    python scripts/reproduce.py --seed 42 --faers-raw-dir data/faers/raw --skip-existing
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

QUARTERS = ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4"]

TRIPLET_CONFIGS = [
    ("finetuned_symmetric", "configs/models/finetuned_symmetric_triplet.yaml", "artifacts/runs/triplet/finetuned_symmetric"),
    ("finetuned_attention", "configs/models/finetuned_attention_triplet.yaml", "artifacts/runs/triplet/finetuned_attention"),
    ("frozen_symmetric", "configs/models/frozen_symmetric_triplet.yaml", "artifacts/runs/triplet/frozen_symmetric"),
    ("frozen_attention", "configs/models/frozen_attention_triplet.yaml", "artifacts/runs/triplet/frozen_attention"),
]

HARD_NEG_CONFIGS = [
    ("finetuned_symmetric_hard", "configs/models/finetuned_symmetric_triplet_hard.yaml", "artifacts/runs/triplet/finetuned_symmetric_hard"),
    ("frozen_symmetric_hard", "configs/models/frozen_symmetric_triplet_hard.yaml", "artifacts/runs/triplet/frozen_symmetric_hard"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce PolyDDI v2 end-to-end.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--faers-raw-dir", default="data/faers/raw", help="Directory containing raw FAERS ZIP files.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip steps whose output artifacts already exist.")
    return parser.parse_args()


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run(cmd: list[str], label: str) -> None:
    log(f"START {label}")
    t0 = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        log(f"FAIL  {label} (exit={result.returncode}, {elapsed:.1f}s)")
        sys.exit(result.returncode)
    log(f"DONE  {label} ({elapsed:.1f}s)")


def artifact_exists(path: str | Path) -> bool:
    return Path(path).exists()


def main() -> None:
    args = parse_args()
    seed = args.seed
    skip = args.skip_existing

    log(f"PolyDDI v2 reproduction — seed={seed}, skip_existing={skip}")

    # --- Step 01: Prepare DrugBank pairwise data ---
    step_out = f"artifacts/data/drugbank/seed-{seed}/graph.pt"
    if skip and artifact_exists(step_out):
        log(f"SKIP  01_prepare_data (found {step_out})")
    else:
        run([sys.executable, "scripts/01_prepare_data.py", "--seed", str(seed)], "01_prepare_data")

    # --- Step 00: Build DrugBank vocabulary ---
    step_out = f"artifacts/data/drugbank/seed-{seed}/drugbank_vocabulary.json"
    if skip and artifact_exists(step_out):
        log(f"SKIP  00_build_drugbank_vocabulary (found {step_out})")
    else:
        run([
            sys.executable, "scripts/00_build_drugbank_vocabulary.py",
            "--drugbank-dir", f"artifacts/data/drugbank/seed-{seed}",
        ], "00_build_drugbank_vocabulary")

    # --- Step 03+04: Mine FAERS signals + Map drugs per quarter ---
    for q in QUARTERS:
        signal_out = f"artifacts/faers/signals/{q}/seed-{seed}"
        mapped_out = f"artifacts/faers/mapped/{q}/seed-{seed}"

        if skip and artifact_exists(f"{signal_out}/candidate_triplets.parquet"):
            log(f"SKIP  03_mine_faers {q}")
        else:
            run([
                sys.executable, "scripts/03_mine_faers.py",
                "--config", "configs/data/faers.yaml",
                "--quarters", q,
                "--output-dir", f"artifacts/faers/signals/{q}",
                "--seed", str(seed),
            ], f"03_mine_faers {q}")

        if skip and artifact_exists(f"{mapped_out}/mapped_triplets.parquet"):
            log(f"SKIP  04_map_drugs {q}")
        else:
            run([
                sys.executable, "scripts/04_map_drugs.py",
                "--config", "configs/data/faers.yaml",
                "--signal-dir", signal_out,
                "--drugbank-dir", f"artifacts/data/drugbank/seed-{seed}",
                "--output-dir", f"artifacts/faers/mapped/{q}",
                "--seed", str(seed),
            ], f"04_map_drugs {q}")

    # --- Step 05: Merge mapped triplets ---
    merge_out = f"artifacts/faers/merged/seed-{seed}/merged_triplets.parquet"
    if skip and artifact_exists(merge_out):
        log(f"SKIP  05_merge_mapped_triplets")
    else:
        run([
            sys.executable, "scripts/05_merge_mapped_triplets.py",
            "--seed", str(seed),
        ], "05_merge_mapped_triplets")

    # --- Step 06: Prepare triplet dataset (drug_level split) ---
    triplet_out = f"artifacts/faers/triplet_dataset/seed-{seed}/triplet_data.pt"
    if skip and artifact_exists(triplet_out):
        log(f"SKIP  06_prepare_triplets (drug_level)")
    else:
        run([
            sys.executable, "scripts/06_prepare_triplets.py",
            "--merged-dir", f"artifacts/faers/merged/seed-{seed}",
            "--drugbank-dir", f"artifacts/data/drugbank/seed-{seed}",
            "--output-dir", f"artifacts/faers/triplet_dataset/seed-{seed}",
            "--split", "drug_level",
            "--seed", str(seed),
        ], "06_prepare_triplets (drug_level)")

    # --- Step 02: Train pairwise SAGE ---
    pairwise_out = f"artifacts/runs/pairwise/sage/seed-{seed}/best_model.pt"
    if skip and artifact_exists(pairwise_out):
        log(f"SKIP  02_train_pairwise")
    else:
        run([
            sys.executable, "scripts/02_train_pairwise.py",
            "--config", "configs/models/sage_pairwise.yaml",
            "--seed", str(seed),
        ], "02_train_pairwise")

    # --- Step 07: Train triplet models (random neg) ---
    for name, config_path, output_dir in TRIPLET_CONFIGS:
        model_out = f"{output_dir}/seed-{seed}/best_model.pt"
        if skip and artifact_exists(model_out):
            log(f"SKIP  07_train_triplet {name}")
        else:
            run([
                sys.executable, "scripts/07_train_triplet.py",
                "--config", config_path,
                "--triplet-dir", f"artifacts/faers/triplet_dataset/seed-{seed}",
                "--drugbank-dir", f"artifacts/data/drugbank/seed-{seed}",
                "--output-dir", output_dir,
                "--seed", str(seed),
            ], f"07_train_triplet {name}")

    # --- Step 07: Train triplet models (hard neg) ---
    for name, config_path, output_dir in HARD_NEG_CONFIGS:
        model_out = f"{output_dir}/seed-{seed}/best_model.pt"
        if skip and artifact_exists(model_out):
            log(f"SKIP  07_train_triplet {name}")
        else:
            run([
                sys.executable, "scripts/07_train_triplet.py",
                "--config", config_path,
                "--triplet-dir", f"artifacts/faers/triplet_dataset/seed-{seed}",
                "--drugbank-dir", f"artifacts/data/drugbank/seed-{seed}",
                "--output-dir", output_dir,
                "--seed", str(seed),
            ], f"07_train_triplet {name}")

    log("Pipeline complete")


if __name__ == "__main__":
    main()
