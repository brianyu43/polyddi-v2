from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote
from urllib.request import urlopen
import json
import math
import re

import pandas as pd

from polyddi.utils.io import load_json


MatchType = Literal["automatic", "manual_review", "unmatched"]
_MAPPING_COLUMNS = [
    "faers_name",
    "drugbank_id",
    "match_type",
    "match_method",
    "confidence",
    "notes",
]
_MANUAL_REVIEW_COLUMNS = [
    *_MAPPING_COLUMNS,
    "candidate_name",
    "candidate_score",
    "candidate_alias",
]
_MAPPED_TRIPLET_COLUMNS = [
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
    "mapped_drug_a_id",
    "mapped_drug_b_id",
    "mapped_drug_c_id",
]

_SALT_TOKENS = {
    "acetate",
    "besylate",
    "calcium",
    "citrate",
    "fumarate",
    "hbr",
    "hcl",
    "hydrobromide",
    "hydrochloride",
    "maleate",
    "mesylate",
    "nitrate",
    "phosphate",
    "potassium",
    "sodium",
    "succinate",
    "sulfate",
    "sulphate",
    "tartrate",
}


@dataclass(slots=True)
class MappingResult:
    faers_name: str
    drugbank_id: str | None
    match_type: MatchType
    match_method: str
    confidence: float
    notes: str


class FAERSDrugMapper:
    """Map FAERS free-text names into a DrugBank-aligned vocabulary."""

    def __init__(
        self,
        reference_table: pd.DataFrame,
        *,
        fuzzy_threshold: float = 0.85,
        manual_review_fuzzy_min: float = 0.7,
        salt_strip: bool = True,
        enable_rxnorm: bool = False,
    ) -> None:
        self.reference_table = _normalize_reference_table(reference_table)
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.manual_review_fuzzy_min = float(manual_review_fuzzy_min)
        self.salt_strip = bool(salt_strip)
        self.enable_rxnorm = bool(enable_rxnorm)
        self._manual_review_records: dict[str, dict[str, Any]] = {}
        self._exact_index, self._normalized_index, self._alias_records = self._build_indices()

    @classmethod
    def from_drugbank_dir(
        cls,
        drugbank_dir: str | Path,
        *,
        fuzzy_threshold: float = 0.85,
        manual_review_fuzzy_min: float = 0.7,
        salt_strip: bool = True,
        enable_rxnorm: bool = False,
    ) -> "FAERSDrugMapper":
        reference_table = load_drugbank_reference(drugbank_dir)
        return cls(
            reference_table=reference_table,
            fuzzy_threshold=fuzzy_threshold,
            manual_review_fuzzy_min=manual_review_fuzzy_min,
            salt_strip=salt_strip,
            enable_rxnorm=enable_rxnorm,
        )

    def map_name(self, faers_name: str) -> MappingResult:
        query = str(faers_name).strip()
        if not query:
            return MappingResult(
                faers_name=query,
                drugbank_id=None,
                match_type="unmatched",
                match_method="empty",
                confidence=0.0,
                notes="Empty FAERS name.",
            )

        exact_matches = self._lookup_index(self._exact_index, query.casefold())
        if exact_matches:
            return self._resolve_lookup(
                faers_name=query,
                matches=exact_matches,
                match_method="exact",
                confidence=1.0,
            )

        normalized = normalize_drug_name(query, salt_strip=self.salt_strip)
        normalized_matches = self._lookup_index(self._normalized_index, normalized)
        if normalized_matches:
            return self._resolve_lookup(
                faers_name=query,
                matches=normalized_matches,
                match_method="normalized",
                confidence=0.95,
            )

        fuzzy_candidates = self._fuzzy_candidates(normalized)
        rxnorm_note = self._rxnorm_note(query) if self.enable_rxnorm else ""
        if fuzzy_candidates:
            best = fuzzy_candidates[0]
            if best["score"] >= self.manual_review_fuzzy_min:
                candidate_summary = "; ".join(
                    f"{candidate['drugbank_id']}:{candidate['name']}:{candidate['score']:.3f}"
                    for candidate in fuzzy_candidates[:5]
                )
                notes = f"Manual review candidates={candidate_summary}"
                if rxnorm_note:
                    notes = f"{notes}; {rxnorm_note}"
                result = MappingResult(
                    faers_name=query,
                    drugbank_id=best["drugbank_id"] if best["score"] >= self.fuzzy_threshold else None,
                    match_type="manual_review",
                    match_method="fuzzy",
                    confidence=float(best["score"]),
                    notes=notes,
                )
                self._manual_review_records[query] = {
                    **asdict(result),
                    "candidate_name": best["name"],
                    "candidate_score": float(best["score"]),
                    "candidate_alias": best["alias"],
                }
                return result

        notes = rxnorm_note if rxnorm_note else "No exact, normalized, or fuzzy match."
        return MappingResult(
            faers_name=query,
            drugbank_id=None,
            match_type="unmatched",
            match_method="none",
            confidence=0.0,
            notes=notes,
        )

    def map_names(self, faers_names: list[str] | pd.Series) -> pd.DataFrame:
        self._manual_review_records = {}
        unique_names = sorted({str(name).strip() for name in list(faers_names) if str(name).strip()})
        rows = [asdict(self.map_name(name)) for name in unique_names]
        return pd.DataFrame(rows, columns=_MAPPING_COLUMNS)

    def map_candidate_triplets(
        self,
        signals_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        required_columns = {"drug_a", "drug_b", "drug_c", "reaction"}
        missing = required_columns - set(signals_df.columns)
        if missing:
            raise ValueError(f"signals_df is missing required columns: {sorted(missing)}")

        unique_names = pd.unique(
            pd.concat(
                [
                    signals_df["drug_a"].astype(str),
                    signals_df["drug_b"].astype(str),
                    signals_df["drug_c"].astype(str),
                ],
                ignore_index=True,
            )
        )
        mapping_df = self.map_names(list(unique_names))
        mapping_lookup = mapping_df.set_index("faers_name").to_dict(orient="index")

        mapped_rows = []
        for row in signals_df.to_dict(orient="records"):
            mapped = []
            statuses = []
            for field in ("drug_a", "drug_b", "drug_c"):
                info = mapping_lookup[str(row[field])]
                mapped.append(info["drugbank_id"])
                statuses.append(info["match_type"])
            if all(status == "automatic" for status in statuses) and all(mapped):
                mapped_rows.append(
                    {
                        **row,
                        "mapped_drug_a_id": mapped[0],
                        "mapped_drug_b_id": mapped[1],
                        "mapped_drug_c_id": mapped[2],
                    }
                )

        manual_review_df = pd.DataFrame(
            sorted(self._manual_review_records.values(), key=lambda record: record["faers_name"]),
            columns=_MANUAL_REVIEW_COLUMNS,
        )
        mapped_triplets_df = pd.DataFrame(mapped_rows, columns=_MAPPED_TRIPLET_COLUMNS)

        summary = {
            "n_unique_faers_names": int(len(mapping_df)),
            "n_auto_matched": int((mapping_df["match_type"] == "automatic").sum()) if not mapping_df.empty else 0,
            "n_manual_review": int((mapping_df["match_type"] == "manual_review").sum()) if not mapping_df.empty else 0,
            "n_unmatched": int((mapping_df["match_type"] == "unmatched").sum()) if not mapping_df.empty else 0,
            "mapping_rate": float(
                (mapping_df["match_type"] == "automatic").mean()
            ) if not mapping_df.empty else 0.0,
            "n_input_triplets": int(len(signals_df)),
            "n_fully_mapped_triplets": int(len(mapped_triplets_df)),
            "triplet_mapping_rate": float(
                len(mapped_triplets_df) / len(signals_df)
            ) if len(signals_df) else 0.0,
        }
        return mapping_df, manual_review_df, mapped_triplets_df, summary

    def _build_indices(self):
        exact_index: dict[str, list[dict[str, Any]]] = {}
        normalized_index: dict[str, list[dict[str, Any]]] = {}
        alias_records: list[dict[str, Any]] = []

        for row in self.reference_table.to_dict(orient="records"):
            for alias in row["aliases"]:
                alias_record = {
                    "drugbank_id": row["drugbank_id"],
                    "name": row["name"],
                    "alias": alias,
                    "normalized_alias": normalize_drug_name(alias, salt_strip=self.salt_strip),
                    "rxnorm": row.get("rxnorm"),
                }
                alias_records.append(alias_record)
                exact_index.setdefault(alias.casefold(), []).append(alias_record)
                normalized_index.setdefault(alias_record["normalized_alias"], []).append(alias_record)
        return exact_index, normalized_index, alias_records

    def _lookup_index(
        self,
        index: dict[str, list[dict[str, Any]]],
        key: str,
    ) -> list[dict[str, Any]]:
        return index.get(key, [])

    def _resolve_lookup(
        self,
        *,
        faers_name: str,
        matches: list[dict[str, Any]],
        match_method: str,
        confidence: float,
    ) -> MappingResult:
        unique_ids = {match["drugbank_id"] for match in matches}
        if len(unique_ids) == 1:
            match = matches[0]
            return MappingResult(
                faers_name=faers_name,
                drugbank_id=str(match["drugbank_id"]),
                match_type="automatic",
                match_method=match_method,
                confidence=float(confidence),
                notes=f"{match_method} match via alias '{match['alias']}'.",
            )

        candidate_summary = "; ".join(
            f"{match['drugbank_id']}:{match['name']}" for match in matches[:5]
        )
        result = MappingResult(
            faers_name=faers_name,
            drugbank_id=None,
            match_type="manual_review",
            match_method=match_method,
            confidence=float(confidence),
            notes=f"Ambiguous {match_method} match: {candidate_summary}",
        )
        self._manual_review_records[faers_name] = {
            **asdict(result),
            "candidate_name": matches[0]["name"],
            "candidate_score": float(confidence),
            "candidate_alias": matches[0]["alias"],
        }
        return result

    def _fuzzy_candidates(self, normalized_query: str) -> list[dict[str, Any]]:
        if not normalized_query:
            return []

        prefix = normalized_query[:2]
        candidates = [
            record
            for record in self._alias_records
            if record["normalized_alias"][:2] == prefix
            or record["normalized_alias"][:1] == normalized_query[:1]
        ]
        if not candidates:
            candidates = self._alias_records

        scored = []
        max_length = max(1, len(normalized_query))
        for candidate in candidates:
            alias = candidate["normalized_alias"]
            if not alias:
                continue
            if abs(len(alias) - len(normalized_query)) > max(3, math.ceil(max_length * 0.4)):
                continue
            score = normalized_levenshtein_ratio(normalized_query, alias)
            if score < self.manual_review_fuzzy_min:
                continue
            scored.append({**candidate, "score": score})

        scored.sort(key=lambda item: (-item["score"], item["drugbank_id"], item["alias"]))
        deduplicated: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for candidate in scored:
            if candidate["drugbank_id"] in seen_ids:
                continue
            seen_ids.add(candidate["drugbank_id"])
            deduplicated.append(candidate)
            if len(deduplicated) >= 5:
                break
        return deduplicated

    def _rxnorm_note(self, faers_name: str) -> str:
        try:
            rxcui = lookup_rxnorm_rxcui(faers_name)
        except Exception as exc:  # pragma: no cover - network path
            return f"rxnorm_lookup=error:{exc.__class__.__name__}"
        if rxcui is None:
            return "rxnorm_lookup=none"
        matching_ids = {
            record["drugbank_id"]
            for record in self._alias_records
            if record.get("rxnorm") == rxcui
        }
        if matching_ids:
            return f"rxnorm_lookup={rxcui}; reference_matches={','.join(sorted(matching_ids))}"
        return f"rxnorm_lookup={rxcui}"


def load_drugbank_reference(drugbank_dir: str | Path) -> pd.DataFrame:
    directory = Path(drugbank_dir)
    for candidate in (
        directory / "drugbank_vocabulary.parquet",
        directory / "drugbank_vocabulary.csv",
        directory / "drugbank_vocabulary.json",
    ):
        if not candidate.exists():
            continue
        if candidate.suffix == ".parquet":
            return _normalize_reference_table(pd.read_parquet(candidate))
        if candidate.suffix == ".csv":
            return _normalize_reference_table(pd.read_csv(candidate))
        if candidate.suffix == ".json":
            payload = load_json(candidate)
            return _normalize_reference_table(_reference_table_from_json_payload(payload))

    metadata_path = directory / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Could not find drugbank_vocabulary.(parquet|csv|json) or metadata.json "
            f"under {directory}"
        )

    metadata = load_json(metadata_path)
    drug_ids = sorted((metadata.get("drug_id_map") or {}).keys())
    drug_name_map = metadata.get("drug_name_map") or {}
    drug_synonyms = metadata.get("drug_synonyms") or {}
    return _normalize_reference_table(
        pd.DataFrame(
            {
                "drugbank_id": drug_ids,
                "name": [str(drug_name_map.get(drug_id, drug_id)) for drug_id in drug_ids],
                "synonyms": [drug_synonyms.get(drug_id, []) for drug_id in drug_ids],
            }
        )
    )


def _reference_table_from_json_payload(payload: Any) -> pd.DataFrame:
    if isinstance(payload, list):
        return pd.DataFrame(payload)

    if isinstance(payload, dict):
        if "drugbank_id" in payload and "name" in payload:
            return pd.DataFrame(payload)
        rows = []
        for drugbank_id, attributes in payload.items():
            if isinstance(attributes, dict):
                rows.append({"drugbank_id": str(drugbank_id), **attributes})
            else:
                rows.append({"drugbank_id": str(drugbank_id), "name": str(attributes)})
        return pd.DataFrame(rows)

    raise TypeError("Unsupported JSON payload for DrugBank vocabulary.")


def normalize_drug_name(name: str, *, salt_strip: bool = True) -> str:
    text = str(name).strip().casefold()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = text.replace("-", " ")
    tokens = [token for token in text.split() if token]
    if salt_strip:
        while tokens and tokens[-1] in _SALT_TOKENS:
            tokens.pop()
    return "".join(tokens)


def normalized_levenshtein_ratio(left: str, right: str) -> float:
    if left == right:
        return 1.0
    if not left or not right:
        return 0.0
    distance = levenshtein_distance(left, right)
    return 1.0 - (distance / max(len(left), len(right)))


def levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            replace_cost = previous[j - 1] + (char_left != char_right)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def lookup_rxnorm_rxcui(name: str) -> str | None:
    url = f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={quote(str(name))}"
    with urlopen(url, timeout=10) as response:
        payload = json.loads(response.read().decode("utf-8"))
    ids = payload.get("idGroup", {}).get("rxnormId") or []
    return str(ids[0]) if ids else None


def _normalize_reference_table(reference_table: pd.DataFrame) -> pd.DataFrame:
    if "drugbank_id" not in reference_table.columns:
        raise ValueError("Reference vocabulary must include a 'drugbank_id' column.")
    if "name" not in reference_table.columns:
        raise ValueError("Reference vocabulary must include a 'name' column.")

    normalized = reference_table.copy()
    if "synonyms" not in normalized.columns:
        normalized["synonyms"] = [[] for _ in range(len(normalized))]
    if "rxnorm" not in normalized.columns:
        normalized["rxnorm"] = None

    normalized["drugbank_id"] = normalized["drugbank_id"].astype(str)
    normalized["name"] = normalized["name"].astype(str)
    normalized["synonyms"] = normalized["synonyms"].apply(_coerce_synonyms)
    normalized["aliases"] = normalized.apply(
        lambda row: _dedupe_aliases([row["name"], *row["synonyms"]]),
        axis=1,
    )
    return normalized[["drugbank_id", "name", "synonyms", "aliases", "rxnorm"]]


def _coerce_synonyms(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                try:
                    parsed = ast.literal_eval(stripped)
                except (ValueError, SyntaxError):
                    parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed if str(item).strip()]
        return [part.strip() for part in stripped.split("|") if part.strip()]
    return [str(value)]


def _dedupe_aliases(values: list[str]) -> list[str]:
    aliases: list[str] = []
    seen: set[str] = set()
    for value in values:
        candidate = str(value).strip()
        if not candidate:
            continue
        lowered = candidate.casefold()
        if lowered in seen:
            continue
        seen.add(lowered)
        aliases.append(candidate)
    return aliases
