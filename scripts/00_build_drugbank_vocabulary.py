from __future__ import annotations

import argparse
from pathlib import Path

from polyddi.data.drugbank_vocabulary import (
    parse_drugbank_vocabulary_source,
    save_drugbank_vocabulary_json,
)
from polyddi.utils.logging import configure_logging, get_logger


LOGGER = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a DrugBank vocabulary artifact from DrugBank XML.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--xml-path",
        help="Path to DrugBank XML or a zip containing the XML.",
    )
    source_group.add_argument(
        "--csv-path",
        help="Path to DrugBank vocabulary CSV or a zip containing the CSV.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where drugbank_vocabulary.json will be written.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)

    reference_table = parse_drugbank_vocabulary_source(
        xml_source=args.xml_path,
        csv_source=args.csv_path,
    )
    if reference_table.empty:
        source = args.xml_path or args.csv_path
        raise ValueError(f"No DrugBank vocabulary rows were parsed from {source}")

    output_path = save_drugbank_vocabulary_json(reference_table, args.output_dir)
    LOGGER.info("DrugBank vocabulary written to %s", output_path)
    return output_path


if __name__ == "__main__":
    main()
