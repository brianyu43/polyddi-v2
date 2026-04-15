from __future__ import annotations

import argparse
from pathlib import Path

from polyddi.data.tdc_loader import TDCLoader
from polyddi.utils.config import load_prepare_data_config, resolve_output_dir
from polyddi.utils.io import save_prepared_pairwise_data
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare PolyDDI pairwise artifacts.")
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument("--seed", required=True, type=int, help="Global random seed.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional explicit artifact output directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    config = load_prepare_data_config(args.config)
    set_global_seed(args.seed)

    loader = TDCLoader(config)
    prepared_data = loader.load()
    output_dir = resolve_output_dir(config, seed=args.seed, output_dir=args.output_dir)
    save_prepared_pairwise_data(prepared_data, output_dir)

    LOGGER.info("Prepared dataset written to %s", output_dir)
    return output_dir


if __name__ == "__main__":
    main()
