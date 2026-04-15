from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import yaml


DEFAULT_PREPARE_DATA_CONFIG: dict[str, Any] = {
    "dataset": "drugbank",
    "fp": {
        "method": "morgan",
        "nbits": 1024,
        "radius": 2,
    },
    "pairwise_split": "tdc_standard",
    "output_dir": "artifacts/data/drugbank",
}

DEFAULT_FAERS_CONFIG: dict[str, Any] = {
    "faers": {
        "raw_dir": "data/faers/raw",
        "quarters": ["2023Q1", "2023Q2", "2023Q3", "2023Q4"],
        "max_drugs_per_case": 10,
        "roles": ["PS", "SS", "C", "I"],
    },
    "signal": {
        "min_case_count": 3,
        "prr_threshold": 2.0,
        "chi2_threshold": 3.84,
        "require_emergent": True,
    },
    "mapping": {
        "enable_rxnorm": False,
        "fuzzy_threshold": 0.85,
        "salt_strip": True,
        "manual_review_fuzzy_min": 0.7,
    },
}


def load_config(
    path: str | Path,
    *,
    defaults: dict[str, Any] | None = None,
    validate_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Load a YAML config file and optionally merge defaults and validate."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    merged = _deep_merge(deepcopy(defaults or {}), loaded)
    if validate_fn is not None:
        validate_fn(merged)
    return merged


def load_prepare_data_config(path: str | Path) -> dict[str, Any]:
    """Load the prepare-data config with M1 defaults and validation."""
    return load_config(
        path,
        defaults=DEFAULT_PREPARE_DATA_CONFIG,
        validate_fn=validate_prepare_data_config,
    )


def load_faers_config(path: str | Path) -> dict[str, Any]:
    """Load FAERS mining/mapping config with M3 defaults and validation."""
    return load_config(
        path,
        defaults=DEFAULT_FAERS_CONFIG,
        validate_fn=validate_faers_config,
    )


def validate_prepare_data_config(config: dict[str, Any]) -> None:
    """Validate the small config surface used in M1."""
    required_top_level = {"dataset", "fp", "pairwise_split", "output_dir"}
    missing_top_level = required_top_level - set(config)
    if missing_top_level:
        raise ValueError(f"Missing config keys: {sorted(missing_top_level)}")

    fp_config = config.get("fp")
    if not isinstance(fp_config, dict):
        raise ValueError("Config key 'fp' must be a mapping.")

    required_fp = {"method", "nbits", "radius"}
    missing_fp = required_fp - set(fp_config)
    if missing_fp:
        raise ValueError(f"Missing fingerprint config keys: {sorted(missing_fp)}")

    method = str(fp_config["method"]).lower()
    if method not in {"morgan", "descriptors", "combined"}:
        raise ValueError(f"Unsupported fingerprint method: {fp_config['method']}")

    if int(fp_config["nbits"]) <= 0:
        raise ValueError("Fingerprint bit dimension must be positive.")
    if int(fp_config["radius"]) < 0:
        raise ValueError("Fingerprint radius must be non-negative.")


def validate_faers_config(config: dict[str, Any]) -> None:
    required_top_level = {"faers", "signal", "mapping"}
    missing_top_level = required_top_level - set(config)
    if missing_top_level:
        raise ValueError(f"Missing FAERS config keys: {sorted(missing_top_level)}")

    faers_config = config.get("faers")
    signal_config = config.get("signal")
    mapping_config = config.get("mapping")
    if not isinstance(faers_config, dict):
        raise ValueError("Config key 'faers' must be a mapping.")
    if not isinstance(signal_config, dict):
        raise ValueError("Config key 'signal' must be a mapping.")
    if not isinstance(mapping_config, dict):
        raise ValueError("Config key 'mapping' must be a mapping.")

    raw_dir = faers_config.get("raw_dir")
    if raw_dir is None or not str(raw_dir).strip():
        raise ValueError("faers.raw_dir is required.")
    quarters = faers_config.get("quarters")
    if not isinstance(quarters, list) or not quarters:
        raise ValueError("faers.quarters must be a non-empty list.")
    roles = faers_config.get("roles")
    if not isinstance(roles, list) or not roles:
        raise ValueError("faers.roles must be a non-empty list.")
    if int(faers_config.get("max_drugs_per_case", 0)) < 3:
        raise ValueError("faers.max_drugs_per_case must be at least 3.")

    if int(signal_config.get("min_case_count", 0)) <= 0:
        raise ValueError("signal.min_case_count must be positive.")
    if float(signal_config.get("prr_threshold", 0.0)) <= 0:
        raise ValueError("signal.prr_threshold must be positive.")
    if float(signal_config.get("chi2_threshold", 0.0)) < 0:
        raise ValueError("signal.chi2_threshold must be non-negative.")

    fuzzy_threshold = float(mapping_config.get("fuzzy_threshold", 0.0))
    manual_review_threshold = float(mapping_config.get("manual_review_fuzzy_min", 0.0))
    if not 0.0 <= manual_review_threshold <= 1.0:
        raise ValueError("mapping.manual_review_fuzzy_min must be between 0 and 1.")
    if not 0.0 <= fuzzy_threshold <= 1.0:
        raise ValueError("mapping.fuzzy_threshold must be between 0 and 1.")
    if manual_review_threshold > fuzzy_threshold:
        raise ValueError(
            "mapping.manual_review_fuzzy_min must be <= mapping.fuzzy_threshold."
        )


def resolve_output_dir(
    config: dict[str, Any],
    seed: int,
    output_dir: str | Path | None = None,
) -> Path:
    """Resolve the output directory for artifact writing."""
    if output_dir is not None:
        return Path(output_dir)
    base_dir = Path(config["output_dir"])
    return base_dir / f"seed-{seed}"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_merge(base[key], value)
        else:
            base[key] = value
    return base
