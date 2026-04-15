from __future__ import annotations

import argparse
import re
from pathlib import Path

from polyddi.data.faers_aggregate import (
    build_merge_summary,
    discover_mapped_triplet_artifacts,
    load_mapped_triplets,
    merge_triplet_reaction_rows,
    merge_triplet_rows,
)
from polyddi.utils.io import ensure_dir, save_json
from polyddi.utils.logging import configure_logging, get_logger


LOGGER = get_logger(__name__)
_SEED_DIR_RE = re.compile(r"^seed-(?P<seed>\d+)$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge quarter-level FAERS mapped triplets.")
    parser.add_argument(
        "--input-root",
        default="artifacts/faers/mapped",
        help="Root directory containing quarter-level mapped artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/faers/merged",
        help="Merged artifact root or explicit seed directory.",
    )
    parser.add_argument(
        "--seed",
        default=42,
        type=int,
        help="Seed used for artifact discovery and output naming.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)

    artifacts = discover_mapped_triplet_artifacts(args.input_root, seed=args.seed)
    all_rows = load_mapped_triplets(artifacts)
    merged_signal_rows = merge_triplet_reaction_rows(all_rows)
    merged_triplets = merge_triplet_rows(all_rows)
    summary = build_merge_summary(
        artifacts=artifacts,
        all_rows=all_rows,
        merged_signal_rows=merged_signal_rows,
        merged_triplets=merged_triplets,
        seed=args.seed,
    )

    output_dir = resolve_seeded_output_dir(args.output_dir, seed=args.seed)
    merged_signal_rows.to_parquet(output_dir / "merged_triplet_signals.parquet", index=False)
    merged_triplets.to_parquet(output_dir / "merged_triplets.parquet", index=False)
    save_json(summary, output_dir / "merge_summary.json")

    LOGGER.info("Merged %s quarter artifacts into %s", len(artifacts), output_dir)
    return output_dir


def resolve_seeded_output_dir(output_dir: str | Path, *, seed: int) -> Path:
    base_dir = Path(output_dir)
    if _SEED_DIR_RE.match(base_dir.name):
        return ensure_dir(base_dir)
    return ensure_dir(base_dir / f"seed-{seed}")


if __name__ == "__main__":
    main()
