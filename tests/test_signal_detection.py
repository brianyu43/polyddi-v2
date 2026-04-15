from __future__ import annotations

import pandas as pd
import pytest

from polyddi.analysis.signal_detection import SignalConfig, compute_prr_chi2, mine_triplet_signals


def _make_case(case_id: str, drugs: list[str], reactions: list[str]) -> dict[str, object]:
    return {"case_id": case_id, "drugs": drugs, "reactions": reactions}


def _emergent_positive_cases() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    records.extend(
        [
            _make_case("c1", ["A", "B", "C"], ["R"]),
            _make_case("c2", ["A", "B", "C"], ["R"]),
            _make_case("c3", ["A", "B", "C"], ["R"]),
            _make_case("c4", ["A", "B", "C"], ["S"]),
            _make_case("c5", ["A", "B", "C"], ["S"]),
            _make_case("c6", ["A", "B", "C"], ["S"]),
        ]
    )

    for idx in range(17):
        records.append(_make_case(f"ab{idx}", ["A", "B", f"X{idx}"], ["S"]))
        records.append(_make_case(f"ac{idx}", ["A", "C", f"Y{idx}"], ["S"]))
        records.append(_make_case(f"bc{idx}", ["B", "C", f"Z{idx}"], ["S"]))

    for idx in range(7):
        records.append(_make_case(f"r{idx}", [f"D{idx}", f"E{idx}", f"F{idx}"], ["R"]))

    for idx in range(36):
        records.append(_make_case(f"f{idx}", [f"G{idx}", f"H{idx}", f"I{idx}"], ["S"]))

    return pd.DataFrame.from_records(records)


def _pairwise_significant_cases() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    records.extend(
        [
            _make_case("c1", ["A", "B", "C"], ["R"]),
            _make_case("c2", ["A", "B", "C"], ["R"]),
            _make_case("c3", ["A", "B", "C"], ["R"]),
            _make_case("c4", ["A", "B", "C"], ["S"]),
            _make_case("c5", ["A", "B", "C"], ["S"]),
            _make_case("c6", ["A", "B", "C"], ["S"]),
        ]
    )

    for idx in range(7):
        records.append(_make_case(f"ab{idx}", ["A", "B", f"X{idx}"], ["R"]))

    for idx in range(87):
        records.append(_make_case(f"f{idx}", [f"G{idx}", f"H{idx}", f"I{idx}"], ["S"]))

    return pd.DataFrame.from_records(records)


def test_compute_prr_chi2_matches_hand_calculated_values() -> None:
    prr, chi2 = compute_prr_chi2(3, 3, 7, 87)
    expected_prr = (3 / 6) / (7 / 94)
    expected_chi2 = 100 * (3 * 87 - 3 * 7) ** 2 / ((3 + 3) * (7 + 87) * (3 + 7) * (3 + 87))

    assert prr == pytest.approx(expected_prr, rel=1e-9)
    assert chi2 == pytest.approx(expected_chi2, rel=1e-9)


def test_mine_triplet_signals_keeps_emergent_triplet_and_computes_pairwise_stats() -> None:
    cases = _emergent_positive_cases()
    result = mine_triplet_signals(cases, SignalConfig(require_emergent=False))

    assert list(result.columns) == [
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

    target = result.loc[
        (result["drug_a"] == "A")
        & (result["drug_b"] == "B")
        & (result["drug_c"] == "C")
        & (result["reaction"] == "R")
    ]

    assert len(target) == 1
    row = target.iloc[0]
    assert row["n_cases"] == 3
    assert row["combo_total"] == 6
    assert row["reaction_total"] == 10
    expected_prr = (3 / 6) / (7 / 94)
    expected_chi2 = 100 * (3 * 87 - 3 * 7) ** 2 / ((3 + 3) * (7 + 87) * (3 + 7) * (3 + 87))
    assert row["prr"] == pytest.approx(expected_prr, rel=1e-9)
    assert row["chi2"] == pytest.approx(expected_chi2, rel=1e-9)
    assert bool(row["pairwise_any_significant"]) is False
    assert bool(row["is_emergent"]) is True


def test_require_emergent_removes_triplet_when_any_pairwise_signal_is_significant() -> None:
    cases = _pairwise_significant_cases()

    relaxed = mine_triplet_signals(cases, SignalConfig(require_emergent=False))
    target = relaxed.loc[
        (relaxed["drug_a"] == "A")
        & (relaxed["drug_b"] == "B")
        & (relaxed["drug_c"] == "C")
        & (relaxed["reaction"] == "R")
    ]
    assert len(target) == 1
    assert bool(target.iloc[0]["pairwise_any_significant"]) is True
    assert bool(target.iloc[0]["is_emergent"]) is False

    emergent_only = mine_triplet_signals(cases, SignalConfig(require_emergent=True))
    assert emergent_only.empty


def test_mine_triplet_signals_accepts_nested_drug_records() -> None:
    cases = _emergent_positive_cases().copy()
    cases["drugs"] = cases["drugs"].map(
        lambda names: [{"name": name, "role": "primarysuspect"} for name in names]
    )

    result = mine_triplet_signals(cases, SignalConfig(require_emergent=False))

    assert not result.empty
    target = result.loc[
        (result["drug_a"] == "A")
        & (result["drug_b"] == "B")
        & (result["drug_c"] == "C")
        & (result["reaction"] == "R")
    ]
    assert len(target) == 1
