from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from polyddi.data.faers_mapper import FAERSDrugMapper
from polyddi.utils.config import load_faers_config
from polyddi.utils.io import ensure_dir, save_json
from polyddi.utils.logging import configure_logging, get_logger
from polyddi.utils.reproducibility import set_global_seed


LOGGER = get_logger(__name__)
_SEED_DIR_RE = re.compile(r"^seed-(?P<seed>\d+)$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Map FAERS signal drugs into DrugBank space.")
    parser.add_argument("--config", required=True, help="Path to the FAERS YAML config.")
    parser.add_argument(
        "--signal-dir",
        required=True,
        help="Signal artifact directory containing candidate_triplets.parquet.",
    )
    parser.add_argument(
        "--drugbank-dir",
        required=True,
        help="Prepared DrugBank artifact directory or vocabulary directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/faers/mapped",
        help="Mapped artifact root or explicit seed directory.",
    )
    parser.add_argument(
        "--enable-rxnorm",
        action="store_true",
        help="Enable opt-in RxNorm lookup for manual-review notes.",
    )
    parser.add_argument(
        "--seed",
        default=None,
        type=int,
        help="Optional seed override. If omitted, inferred from signal-dir when possible.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    configure_logging()
    args = parse_args(argv)
    config = load_faers_config(args.config)
    seed = resolve_seed(args.seed, args.signal_dir)
    set_global_seed(seed)

    signal_dir = Path(args.signal_dir)
    signals_path = signal_dir / "candidate_triplets.parquet"
    if not signals_path.exists():
        raise FileNotFoundError(f"Could not find signal artifact: {signals_path}")

    signals_df = pd.read_parquet(signals_path)
    mapper = FAERSDrugMapper.from_drugbank_dir(
        args.drugbank_dir,
        fuzzy_threshold=float(config["mapping"]["fuzzy_threshold"]),
        manual_review_fuzzy_min=float(config["mapping"]["manual_review_fuzzy_min"]),
        salt_strip=bool(config["mapping"]["salt_strip"]),
        enable_rxnorm=bool(args.enable_rxnorm or config["mapping"]["enable_rxnorm"]),
    )
    mapping_df, manual_review_df, mapped_triplets_df, summary = mapper.map_candidate_triplets(signals_df)

    output_dir = resolve_seeded_output_dir(args.output_dir, seed=seed)
    mapping_df.to_parquet(output_dir / "drug_mapping.parquet", index=False)
    manual_review_df.to_csv(output_dir / "manual_review.csv", index=False)
    mapped_triplets_df.to_parquet(output_dir / "mapped_triplets.parquet", index=False)
    summary.update(
        {
            "seed": seed,
            "signal_dir": str(signal_dir),
            "drugbank_dir": str(Path(args.drugbank_dir)),
            "enable_rxnorm": bool(args.enable_rxnorm or config["mapping"]["enable_rxnorm"]),
        }
    )
    save_json(summary, output_dir / "mapping_summary.json")

    LOGGER.info("Mapped FAERS triplets written to %s", output_dir)
    return output_dir


def resolve_seed(seed: int | None, signal_dir: str | Path) -> int:
    if seed is not None:
        return int(seed)

    match = _SEED_DIR_RE.match(Path(signal_dir).name)
    if match is not None:
        return int(match.group("seed"))
    return 42


def resolve_seeded_output_dir(output_dir: str | Path, *, seed: int) -> Path:
    base_dir = Path(output_dir)
    if _SEED_DIR_RE.match(base_dir.name):
        return ensure_dir(base_dir)
    return ensure_dir(base_dir / f"seed-{seed}")


if __name__ == "__main__":
    main()
