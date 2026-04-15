from __future__ import annotations

from pathlib import Path

import pandas as pd

from polyddi.data import faers_mapper as mapper_module
from polyddi.data.faers_mapper import FAERSDrugMapper, load_drugbank_reference


def _reference_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "drugbank_id": ["DB0001", "DB0002", "DB0003"],
            "name": ["Aspirin", "Metformin", "Warfarin"],
            "synonyms": [["ASA"], ["Glucophage"], ["Coumadin"]],
            "rxnorm": ["1191", "860975", "11289"],
        }
    )


def test_exact_and_normalized_matches_are_automatic() -> None:
    mapper = FAERSDrugMapper(_reference_table(), enable_rxnorm=False)

    exact = mapper.map_name("aspirin")
    normalized = mapper.map_name("Metformin HCL")

    assert exact.match_type == "automatic"
    assert exact.match_method == "exact"
    assert exact.drugbank_id == "DB0001"

    assert normalized.match_type == "automatic"
    assert normalized.match_method == "normalized"
    assert normalized.drugbank_id == "DB0002"


def test_fuzzy_match_stays_manual_review_and_can_record_rxnorm_note(monkeypatch) -> None:
    monkeypatch.setattr(mapper_module, "lookup_rxnorm_rxcui", lambda name: "11289")
    mapper = FAERSDrugMapper(_reference_table(), enable_rxnorm=True)

    result = mapper.map_name("warfarn")

    assert result.match_type == "manual_review"
    assert result.match_method == "fuzzy"
    assert result.drugbank_id == "DB0003"
    assert "rxnorm_lookup=11289" in result.notes


def test_map_candidate_triplets_keeps_only_fully_automatic_rows_and_writes_review_table(tmp_path: Path) -> None:
    reference_dir = tmp_path / "drugbank"
    reference_dir.mkdir(parents=True, exist_ok=True)
    _reference_table().to_csv(reference_dir / "drugbank_vocabulary.csv", index=False)

    loaded_reference = load_drugbank_reference(reference_dir)
    mapper = FAERSDrugMapper(loaded_reference, enable_rxnorm=False)

    signals_df = pd.DataFrame(
        [
            {
                "drug_a": "Aspirin",
                "drug_b": "Metformin HCL",
                "drug_c": "Coumadin",
                "reaction": "Bleeding",
                "n_cases": 4,
                "combo_total": 8,
                "reaction_total": 12,
                "prr": 3.2,
                "chi2": 5.1,
                "pairwise_max_prr": 1.4,
                "pairwise_max_chi2": 2.0,
                "pairwise_any_significant": False,
                "is_emergent": True,
            },
            {
                "drug_a": "warfarn",
                "drug_b": "Metformin HCL",
                "drug_c": "Unknown Drug",
                "reaction": "Nausea",
                "n_cases": 3,
                "combo_total": 6,
                "reaction_total": 10,
                "prr": 2.4,
                "chi2": 4.2,
                "pairwise_max_prr": 1.1,
                "pairwise_max_chi2": 1.9,
                "pairwise_any_significant": False,
                "is_emergent": True,
            },
        ]
    )

    mapping_df, manual_review_df, mapped_triplets_df, summary = mapper.map_candidate_triplets(signals_df)

    assert len(mapping_df) == 5
    assert len(manual_review_df) == 1
    assert manual_review_df.iloc[0]["faers_name"] == "warfarn"

    assert len(mapped_triplets_df) == 1
    row = mapped_triplets_df.iloc[0]
    assert row["mapped_drug_a_id"] == "DB0001"
    assert row["mapped_drug_b_id"] == "DB0002"
    assert row["mapped_drug_c_id"] == "DB0003"

    assert summary["n_auto_matched"] == 3
    assert summary["n_manual_review"] == 1
    assert summary["n_unmatched"] == 1
    assert summary["n_fully_mapped_triplets"] == 1
