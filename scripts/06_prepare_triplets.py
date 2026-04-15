from __future__ import annotations

import argparse
from pathlib import Path

from polyddi.data.triplet_dataset import prepare_triplet_dataset
from polyddi.utils.io import save_prepared_triplet_data
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare PolyDDI triplet dataset artifacts.")
    parser.add_argument(
        "--merged-dir",
        required=True,
        help="Directory containing merged_triplets.parquet.",
    )
    parser.add_argument(
        "--drugbank-dir",
        required=True,
        help="Prepared DrugBank artifact directory containing metadata.json and graph/features.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Explicit triplet artifact output directory.",
    )
    parser.add_argument(
        "--split",
        default="drug_level",
        choices=("random", "drug_level"),
        help="Triplet split strategy.",
    )
    parser.add_argument("--seed", required=True, type=int, help="Global random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    set_global_seed(args.seed)

    prepared_data = prepare_triplet_dataset(
        merged_dir=args.merged_dir,
        drugbank_dir=args.drugbank_dir,
        split=args.split,
        seed=args.seed,
    )
    output_dir = Path(args.output_dir)
    save_prepared_triplet_data(prepared_data, output_dir)

    LOGGER.info("Prepared triplet dataset written to %s", output_dir)
    return output_dir


if __name__ == "__main__":
    main()
