from __future__ import annotations

import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import inf
from multiprocessing import Pool
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
_PASS1_PROGRESS_EVERY = 100_000
_MIN_PARALLEL_TASKS = 8
_WORKER_CONTEXT: dict[str, Any] = {}

_OUTPUT_COLUMNS = [
    "drug_a",
    "drug_b",
    "drug_c",
    "reaction",
    "n_cases",
    "combo_total",
    "reaction_total",
    "prr",
    "chi2",
    "pairwise_max_prr",
    "pairwise_max_chi2",
    "pairwise_any_significant",
    "is_emergent",
]


@dataclass(frozen=True, slots=True)
class _PreparedCase:
    drugs: tuple[str, ...]
    reactions: tuple[str, ...]


@dataclass(frozen=True)
class SignalConfig:
    """Thresholds controlling triplet signal selection."""

    min_case_count: int = 3
    prr_threshold: float = 2.0
    chi2_threshold: float = 3.84
    require_emergent: bool = True

    def __post_init__(self) -> None:
        if self.min_case_count < 1:
            raise ValueError("min_case_count must be at least 1.")
        if self.prr_threshold <= 0:
            raise ValueError("prr_threshold must be positive.")
        if self.chi2_threshold < 0:
            raise ValueError("chi2_threshold must be non-negative.")


def mine_triplet_signals(cases: pd.DataFrame, config: SignalConfig | None = None) -> pd.DataFrame:
    """Mine 3-drug × reaction signals from case-level records.

    Expected input columns:
    - ``drugs``: list-like or scalar drug names per case
    - ``reactions``: list-like or scalar reaction terms per case

    The output is a DataFrame with one row per triplet/reaction pair that
    passes the configured thresholds. When ``require_emergent`` is enabled,
    only triplets whose three pairwise combinations are all non-significant
    are retained.
    """

    config = config or SignalConfig()
    _validate_cases_frame(cases)

    total_cases = int(len(cases))
    if total_cases == 0:
        return _empty_signal_frame()

    prepared_cases = _prepare_cases(cases)

    pass1_start = perf_counter()
    _log_pass_start("Pass 1", total_cases=total_cases)
    triplet_counts = _count_triplet_frequencies(prepared_cases)
    _log_pass_end(
        "Pass 1",
        started_at=pass1_start,
        processed_cases=total_cases,
        unique_triplets=len(triplet_counts),
    )

    pass2_start = perf_counter()
    _log_pass_start("Pass 2", unique_triplets=len(triplet_counts), min_case_count=config.min_case_count)
    frequent_triplet_counts = Counter(
        {
            triplet: count
            for triplet, count in triplet_counts.items()
            if count >= config.min_case_count
        }
    )
    _log_pass_end(
        "Pass 2",
        started_at=pass2_start,
        unique_triplets_before=len(triplet_counts),
        unique_triplets_after=len(frequent_triplet_counts),
    )

    if not frequent_triplet_counts:
        return _empty_signal_frame()

    pass3_start = perf_counter()
    _log_pass_start("Pass 3", frequent_triplets=len(frequent_triplet_counts), total_cases=total_cases)
    relevant_pairs = {
        pair
        for triplet in frequent_triplet_counts
        for pair in combinations(triplet, 2)
    }
    (
        reaction_counts,
        pair_counts,
        pair_reaction_counts,
        triplet_reaction_counts,
    ) = _collect_frequent_triplet_statistics(
        prepared_cases,
        frequent_triplets=set(frequent_triplet_counts),
        relevant_pairs=relevant_pairs,
    )
    rows = _evaluate_triplet_rows(
        total_cases=total_cases,
        config=config,
        frequent_triplet_counts=frequent_triplet_counts,
        reaction_counts=reaction_counts,
        pair_counts=pair_counts,
        pair_reaction_counts=pair_reaction_counts,
        triplet_reaction_counts=triplet_reaction_counts,
    )
    _log_pass_end(
        "Pass 3",
        started_at=pass3_start,
        frequent_triplets=len(frequent_triplet_counts),
        triplet_reaction_pairs=sum(len(counter) for counter in triplet_reaction_counts.values()),
        candidate_rows=len(rows),
    )

    pass4_start = perf_counter()
    _log_pass_start("Pass 4", candidate_rows=len(rows), require_emergent=config.require_emergent)
    if config.require_emergent:
        rows = [row for row in rows if bool(row["is_emergent"])]
    _log_pass_end(
        "Pass 4",
        started_at=pass4_start,
        candidate_rows_after_filter=len(rows),
    )

    if not rows:
        return _empty_signal_frame()

    result = pd.DataFrame.from_records(rows, columns=_OUTPUT_COLUMNS)
    result = result.sort_values(
        by=["prr", "chi2", "n_cases", "drug_a", "drug_b", "drug_c", "reaction"],
        ascending=[False, False, False, True, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return result


def _prepare_cases(cases: pd.DataFrame) -> list[_PreparedCase]:
    prepared: list[_PreparedCase] = []
    for row in cases.itertuples(index=False):
        prepared.append(
            _PreparedCase(
                drugs=_normalize_terms(getattr(row, "drugs")),
                reactions=_normalize_terms(getattr(row, "reactions")),
            )
        )
    return prepared


def _count_triplet_frequencies(prepared_cases: list[_PreparedCase]) -> Counter[tuple[str, str, str]]:
    triplet_counts: Counter[tuple[str, str, str]] = Counter()
    for index, prepared_case in enumerate(prepared_cases, start=1):
        if len(prepared_case.drugs) >= 3:
            triplet_counts.update(combinations(prepared_case.drugs, 3))
        if index % _PASS1_PROGRESS_EVERY == 0:
            LOGGER.info(
                "Pass 1 progress | processed_cases=%s unique_triplets=%s",
                index,
                len(triplet_counts),
            )
    return triplet_counts


def _collect_frequent_triplet_statistics(
    prepared_cases: list[_PreparedCase],
    *,
    frequent_triplets: set[tuple[str, str, str]],
    relevant_pairs: set[tuple[str, str]],
) -> tuple[
    Counter[str],
    Counter[tuple[str, str]],
    Counter[tuple[tuple[str, str], str]],
    dict[tuple[str, str, str], Counter[str]],
]:
    reaction_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_reaction_counts: Counter[tuple[tuple[str, str], str]] = Counter()
    triplet_reaction_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)

    for prepared_case in prepared_cases:
        reactions = prepared_case.reactions
        for reaction in reactions:
            reaction_counts[reaction] += 1

        drugs = prepared_case.drugs
        if len(drugs) < 3:
            continue

        case_pairs = [pair for pair in combinations(drugs, 2) if pair in relevant_pairs]
        pair_counts.update(case_pairs)
        if reactions:
            for pair in case_pairs:
                for reaction in reactions:
                    pair_reaction_counts[(pair, reaction)] += 1

        if not reactions:
            continue

        for triplet in combinations(drugs, 3):
            if triplet not in frequent_triplets:
                continue
            triplet_reaction_counts[triplet].update(reactions)

    return reaction_counts, pair_counts, pair_reaction_counts, triplet_reaction_counts


def _evaluate_triplet_rows(
    *,
    total_cases: int,
    config: SignalConfig,
    frequent_triplet_counts: Counter[tuple[str, str, str]],
    reaction_counts: Counter[str],
    pair_counts: Counter[tuple[str, str]],
    pair_reaction_counts: Counter[tuple[tuple[str, str], str]],
    triplet_reaction_counts: dict[tuple[str, str, str], Counter[str]],
) -> list[dict[str, Any]]:
    tasks = [
        (
            triplet,
            frequent_triplet_counts[triplet],
            tuple(reaction_supports.items()),
        )
        for triplet, reaction_supports in triplet_reaction_counts.items()
        if reaction_supports
    ]
    if not tasks:
        return []

    worker_count = min(len(tasks), os.cpu_count() or 1)
    if worker_count <= 1 or len(tasks) < _MIN_PARALLEL_TASKS:
        return _evaluate_triplet_rows_serial(
            tasks=tasks,
            total_cases=total_cases,
            config=config,
            reaction_counts=reaction_counts,
            pair_counts=pair_counts,
            pair_reaction_counts=pair_reaction_counts,
        )

    chunksize = max(1, len(tasks) // (worker_count * 4))
    with Pool(
        processes=worker_count,
        initializer=_init_triplet_worker,
        initargs=(total_cases, config, reaction_counts, pair_counts, pair_reaction_counts),
    ) as pool:
        row_chunks = pool.imap_unordered(_evaluate_triplet_task, tasks, chunksize=chunksize)
        return [row for chunk in row_chunks for row in chunk]


def _evaluate_triplet_rows_serial(
    *,
    tasks: list[tuple[tuple[str, str, str], int, tuple[tuple[str, int], ...]]],
    total_cases: int,
    config: SignalConfig,
    reaction_counts: Counter[str],
    pair_counts: Counter[tuple[str, str]],
    pair_reaction_counts: Counter[tuple[tuple[str, str], str]],
) -> list[dict[str, Any]]:
    _init_triplet_worker(total_cases, config, reaction_counts, pair_counts, pair_reaction_counts)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        rows.extend(_evaluate_triplet_task(task))
    return rows


def _init_triplet_worker(
    total_cases: int,
    config: SignalConfig,
    reaction_counts: Counter[str],
    pair_counts: Counter[tuple[str, str]],
    pair_reaction_counts: Counter[tuple[tuple[str, str], str]],
) -> None:
    _WORKER_CONTEXT["total_cases"] = total_cases
    _WORKER_CONTEXT["config"] = config
    _WORKER_CONTEXT["reaction_counts"] = reaction_counts
    _WORKER_CONTEXT["pair_counts"] = pair_counts
    _WORKER_CONTEXT["pair_reaction_counts"] = pair_reaction_counts


def _evaluate_triplet_task(
    task: tuple[tuple[str, str, str], int, tuple[tuple[str, int], ...]]
) -> list[dict[str, Any]]:
    triplet, combo_total, reaction_supports = task
    total_cases = _WORKER_CONTEXT["total_cases"]
    config = _WORKER_CONTEXT["config"]
    reaction_counts = _WORKER_CONTEXT["reaction_counts"]
    pair_counts = _WORKER_CONTEXT["pair_counts"]
    pair_reaction_counts = _WORKER_CONTEXT["pair_reaction_counts"]

    rows: list[dict[str, Any]] = []
    triplet_pairs = tuple(combinations(triplet, 2))
    for reaction, support in reaction_supports:
        reaction_total = reaction_counts[reaction]
        triplet_stats = _association_stats(
            total_cases=total_cases,
            combo_total=combo_total,
            reaction_total=reaction_total,
            support=support,
            config=config,
        )
        if triplet_stats is None or not triplet_stats["is_significant"]:
            continue

        pair_stats: list[dict[str, Any]] = []
        invalid_pairwise_stats = False
        for pair in triplet_pairs:
            pair_stat = _association_stats(
                total_cases=total_cases,
                combo_total=pair_counts[pair],
                reaction_total=reaction_total,
                support=pair_reaction_counts[(pair, reaction)],
                config=config,
            )
            if pair_stat is None:
                invalid_pairwise_stats = True
                break
            pair_stats.append(pair_stat)
        if invalid_pairwise_stats:
            continue

        pairwise_any_significant = any(stat["is_significant"] for stat in pair_stats)
        is_emergent = not pairwise_any_significant
        rows.append(
            {
                "drug_a": triplet[0],
                "drug_b": triplet[1],
                "drug_c": triplet[2],
                "reaction": reaction,
                "n_cases": support,
                "combo_total": combo_total,
                "reaction_total": reaction_total,
                "prr": triplet_stats["prr"],
                "chi2": triplet_stats["chi2"],
                "pairwise_max_prr": max(stat["prr"] for stat in pair_stats),
                "pairwise_max_chi2": max(stat["chi2"] for stat in pair_stats),
                "pairwise_any_significant": pairwise_any_significant,
                "is_emergent": is_emergent,
            }
        )
    return rows


def _log_pass_start(pass_name: str, **counts: Any) -> None:
    details = " ".join(f"{key}={value}" for key, value in counts.items())
    LOGGER.info("%s start | %s", pass_name, details)


def _log_pass_end(pass_name: str, *, started_at: float, **counts: Any) -> None:
    details = " ".join(f"{key}={value}" for key, value in counts.items())
    LOGGER.info("%s end | duration_s=%.2f %s", pass_name, perf_counter() - started_at, details)


def compute_prr_chi2(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Compute PRR and Pearson chi-square from a 2x2 contingency table."""

    if min(a, b, c, d) < 0:
        raise ValueError("Contingency counts must be non-negative.")

    total = a + b + c + d
    if total == 0:
        return 0.0, 0.0

    exposed_total = a + b
    unexposed_total = c + d
    reaction_total = a + c
    no_reaction_total = b + d
    if exposed_total == 0 or unexposed_total == 0:
        return 0.0, 0.0

    if c == 0:
        prr = inf if a > 0 else 0.0
    else:
        prr = (a / exposed_total) / (c / unexposed_total)

    denominator = exposed_total * unexposed_total * reaction_total * no_reaction_total
    if denominator == 0:
        chi2 = 0.0
    else:
        chi2 = total * (a * d - b * c) ** 2 / denominator
    return float(prr), float(chi2)


def _association_stats(
    *,
    total_cases: int,
    combo_total: int,
    reaction_total: int,
    support: int,
    config: SignalConfig,
) -> dict[str, Any] | None:
    if support < 0 or combo_total < 0 or reaction_total < 0:
        raise ValueError("Counts must be non-negative.")
    if support > combo_total or support > reaction_total:
        return None

    b = combo_total - support
    c = reaction_total - support
    d = total_cases - support - b - c
    if d < 0:
        return None

    prr, chi2 = compute_prr_chi2(support, b, c, d)
    is_significant = (
        support >= config.min_case_count
        and prr >= config.prr_threshold
        and chi2 >= config.chi2_threshold
    )
    return {
        "prr": prr,
        "chi2": chi2,
        "is_significant": is_significant,
    }


def _validate_cases_frame(cases: pd.DataFrame) -> None:
    if not isinstance(cases, pd.DataFrame):
        raise TypeError("cases must be a pandas DataFrame.")
    required_columns = {"drugs", "reactions"}
    missing = required_columns.difference(cases.columns)
    if missing:
        raise ValueError(f"cases is missing required columns: {sorted(missing)}")


def _normalize_terms(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()

    if isinstance(value, str):
        raw_terms = [value]
    elif isinstance(value, (list, tuple, set, frozenset, np.ndarray, pd.Series)):
        raw_terms = list(value)
    else:
        raw_terms = [value]

    cleaned: list[str] = []
    seen: set[str] = set()
    for term in raw_terms:
        extracted = _extract_term(term)
        if _is_missing(extracted):
            continue
        text = str(extracted).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    return tuple(sorted(cleaned))


def _extract_term(value: Any) -> Any:
    if isinstance(value, dict):
        for key in ("name", "term", "drug_name", "reaction", "value"):
            candidate = value.get(key)
            if not _is_missing(candidate):
                return candidate
        return None
    return value


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if value is pd.NA:
        return True
    if isinstance(value, str):
        return False
    if np.isscalar(value):
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False
    return False


def _empty_signal_frame() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype="object") for column in _OUTPUT_COLUMNS})
