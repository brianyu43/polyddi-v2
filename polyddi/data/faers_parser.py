from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
import io
import re
import zipfile

import pandas as pd

from polyddi.utils.logging import get_logger

__all__ = [
    "FAERSParser",
    "FaersParser",
    "FaersCaseRecord",
    "FaersParsedArtifact",
    "load_faers_frame",
    "load_faers_records",
    "parse_faers_frame",
    "parse_faers_records",
    "parse_faers",
]


_QUARTER_RE = re.compile(r"^(?P<year>\d{4})\s*Q(?P<quarter>[1-4])$", re.IGNORECASE)
_TABLE_KEYS = ("DRUG", "REAC", "DEMO", "INDI")
_CASE_GROUP_COLUMN = "__faers_case_id__"
_CASE_PROGRESS_EVERY = 100_000
_ROLE_ALIASES = {
    "PS": "primarysuspect",
    "PRIMARYSUSPECT": "primarysuspect",
    "PRIMARY_SUSPECT": "primarysuspect",
    "SS": "secondarysuspect",
    "SECONDARYSUSPECT": "secondarysuspect",
    "SECONDARY_SUSPECT": "secondarysuspect",
    "C": "concomitant",
    "CONCOMITANT": "concomitant",
    "I": "interacting",
    "INTERACTING": "interacting",
}
_SEX_ALIASES = {
    "M": "M",
    "MALE": "M",
    "F": "F",
    "FEMALE": "F",
    "U": "UNK",
    "UNK": "UNK",
    "UNKNOWN": "UNK",
    "": None,
}
LOGGER = get_logger(__name__)


@dataclass(slots=True)
class FaersCaseRecord:
    case_id: str
    drugs: list[dict[str, Any]] = field(default_factory=list)
    reactions: list[str] = field(default_factory=list)
    age: float | int | None = None
    sex: str | None = None
    date: str | None = None
    indications: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "drugs": [dict(item) for item in self.drugs],
            "reactions": list(self.reactions),
            "age": self.age,
            "sex": self.sex,
            "date": self.date,
            "indications": list(self.indications),
        }

    def merge_from(self, other: "FaersCaseRecord") -> None:
        self.drugs = _merge_dict_lists(self.drugs, other.drugs)
        self.reactions = _merge_value_lists(self.reactions, other.reactions)
        self.indications = _merge_value_lists(self.indications, other.indications)
        if self.age is None and other.age is not None:
            self.age = other.age
        if self.sex is None and other.sex is not None:
            self.sex = other.sex
        self.date = _choose_latest_date(self.date, other.date)


@dataclass(slots=True)
class FaersParsedArtifact:
    records: list[FaersCaseRecord]
    frame: pd.DataFrame
    stats: dict[str, Any]

    def to_frame(self) -> pd.DataFrame:
        return self.frame.copy()

    def to_records(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self.records]


@dataclass(frozen=True, slots=True)
class _QuarterSource:
    label: str | None
    path: Path
    kind: str


class FAERSParser:
    """Parse FAERS quarterly exports into merged case-level records."""

    def __init__(
        self,
        quarters: Iterable[str] | str | None = None,
        roles: Iterable[str] | str | None = None,
    ) -> None:
        self.quarters = _normalize_quarter_filter(quarters)
        self.roles = _normalize_role_filter(roles)

    def parse(self, source: str | Path) -> FaersParsedArtifact:
        source_path = Path(source)
        quarter_sources = list(_discover_quarter_sources(source_path))
        if not quarter_sources and source_path.exists():
            quarter_sources = [_build_single_source(source_path)]

        records_by_case: dict[str, FaersCaseRecord] = {}
        quarter_stats: dict[str, Any] = {}
        loaded_quarters: list[str | None] = []

        for quarter_source in quarter_sources:
            quarter_label = quarter_source.label
            if self.quarters is not None and quarter_label not in self.quarters:
                continue

            loaded_quarters.append(quarter_label)
            quarter_artifact = self._parse_single_source(quarter_source)
            quarter_stats[quarter_label or quarter_source.path.name] = quarter_artifact["stats"]

            for record in quarter_artifact["records"]:
                existing = records_by_case.get(record.case_id)
                if existing is None:
                    records_by_case[record.case_id] = record
                else:
                    existing.merge_from(record)

        records = sorted(records_by_case.values(), key=lambda item: item.case_id)
        frame = _records_to_frame(records)
        stats = {
            "n_cases": len(records),
            "n_quarters": len([quarter for quarter in loaded_quarters if quarter is not None]) or len(loaded_quarters),
            "quarters": [quarter for quarter in loaded_quarters],
            "quarter_stats": quarter_stats,
            "source": str(source_path),
        }
        return FaersParsedArtifact(records=records, frame=frame, stats=stats)

    def parse_records(self, source: str | Path) -> list[FaersCaseRecord]:
        return self.parse(source).records

    def parse_frame(self, source: str | Path) -> pd.DataFrame:
        return self.parse(source).frame

    def _parse_single_source(self, quarter_source: _QuarterSource) -> dict[str, Any]:
        tables = _load_quarter_tables(quarter_source.path)
        stats = {
            "tables_present": sorted(tables.keys()),
            "table_rows": {name: int(len(frame)) for name, frame in tables.items()},
        }
        LOGGER.info(
            "FAERS table load complete | source=%s tables=%s rows=%s",
            quarter_source.label or quarter_source.path.name,
            stats["tables_present"],
            stats["table_rows"],
        )
        records = _build_case_records(tables, roles=self.roles)
        stats["cases"] = len(records)
        return {"records": records, "stats": stats}


def parse_faers(
    source: str | Path,
    *,
    quarters: Iterable[str] | str | None = None,
    roles: Iterable[str] | str | None = None,
) -> FaersParsedArtifact:
    return FAERSParser(quarters=quarters, roles=roles).parse(source)


def load_faers_records(
    source: str | Path,
    *,
    quarters: Iterable[str] | str | None = None,
    roles: Iterable[str] | str | None = None,
) -> list[FaersCaseRecord]:
    return parse_faers(source, quarters=quarters, roles=roles).records


def load_faers_frame(
    source: str | Path,
    *,
    quarters: Iterable[str] | str | None = None,
    roles: Iterable[str] | str | None = None,
) -> pd.DataFrame:
    return parse_faers(source, quarters=quarters, roles=roles).frame


def parse_faers_records(
    source: str | Path,
    *,
    quarters: Iterable[str] | str | None = None,
    roles: Iterable[str] | str | None = None,
) -> list[dict[str, Any]]:
    return [record.to_dict() for record in load_faers_records(source, quarters=quarters, roles=roles)]


def parse_faers_frame(
    source: str | Path,
    *,
    quarters: Iterable[str] | str | None = None,
    roles: Iterable[str] | str | None = None,
) -> pd.DataFrame:
    return load_faers_frame(source, quarters=quarters, roles=roles)


FaersParser = FAERSParser


def _discover_quarter_sources(source: Path) -> list[_QuarterSource]:
    if source.is_file():
        label = _normalize_quarter_label(source.stem)
        return [_QuarterSource(label=label, path=source, kind="zip" if source.suffix.lower() == ".zip" else "file")]

    if not source.is_dir():
        return []

    direct_children = sorted(source.iterdir())
    quarter_like_children = [
        child
        for child in direct_children
        if child.is_dir() or child.suffix.lower() == ".zip"
    ]
    labeled_children = [
        child
        for child in quarter_like_children
        if _normalize_quarter_label(child.stem if child.is_file() else child.name) is not None
    ]
    if labeled_children:
        return [
            _QuarterSource(
                label=_normalize_quarter_label(child.stem if child.is_file() else child.name),
                path=child,
                kind="zip" if child.suffix.lower() == ".zip" else "directory",
            )
            for child in labeled_children
        ]

    if _contains_faers_tables(source):
        return [_build_single_source(source)]

    return []


def _build_single_source(path: Path) -> _QuarterSource:
    label = _normalize_quarter_label(path.stem if path.is_file() else path.name)
    kind = "zip" if path.is_file() and path.suffix.lower() == ".zip" else "directory"
    return _QuarterSource(label=label, path=path, kind=kind)


def _contains_faers_tables(path: Path) -> bool:
    if path.is_file():
        return _has_table_name(path.name)
    for child in path.rglob("*"):
        if child.is_file() and _has_table_name(child.name):
            return True
    return False


def _load_quarter_tables(path: Path) -> dict[str, pd.DataFrame]:
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            return {
                table_name: _read_table_from_zip(archive, _select_table_member(names, table_name))
                for table_name in _TABLE_KEYS
                if _select_table_member(names, table_name) is not None
            }

    if path.is_dir():
        files = [child for child in path.rglob("*") if child.is_file()]
        return {
            table_name: _read_table_from_path(_select_table_member(files, table_name))
            for table_name in _TABLE_KEYS
            if _select_table_member(files, table_name) is not None
        }

    raise FileNotFoundError(f"Unsupported FAERS source: {path}")


def _select_table_member(candidates: Iterable[Any], table_name: str) -> Path | str | None:
    table_token = table_name.upper()
    best_candidate: Path | str | None = None
    best_score: tuple[int, int, int] | None = None
    for candidate in candidates:
        candidate_path = Path(candidate)
        candidate_name = candidate_path.name.upper()
        if not _has_table_name(candidate_name, table_token):
            continue
        suffix = candidate_path.suffix.lower()
        score = (
            0 if suffix in {".txt", ".csv", ".tsv"} else 1,
            0 if candidate_name.startswith(table_token) else 1,
            len(candidate_name),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_candidate = candidate
    return best_candidate


def _has_table_name(name: str, table_token: str | None = None) -> bool:
    token = (table_token or "").upper()
    upper_name = name.upper()
    if token:
        if upper_name == token:
            return True
        if upper_name.startswith(token):
            return True
        if f"_{token}" in upper_name or f"-{token}" in upper_name:
            return True
        if token in upper_name and any(separator in upper_name for separator in ("_", "-", ".")):
            return True
        return False
    return any(_has_table_name(name, table) for table in _TABLE_KEYS)


def _read_table_from_path(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        return _read_delimited_frame(handle)


def _read_table_from_zip(archive: zipfile.ZipFile, member_name: str | None) -> pd.DataFrame:
    if member_name is None:
        raise FileNotFoundError("Table member not found in zip archive.")
    with archive.open(member_name) as raw_handle:
        text_handle = io.TextIOWrapper(raw_handle, encoding="utf-8-sig", errors="replace")
        return _read_delimited_frame(text_handle)


def _read_delimited_frame(handle: io.TextIOBase) -> pd.DataFrame:
    content = handle.read()
    first_line = content.splitlines()[0] if content else ""
    last_error: Exception | None = None
    for kwargs in (
        {"sep": "$"},
        {"sep": "\t"},
        {"sep": ","},
    ):
        separator = kwargs["sep"]
        if separator not in first_line:
            continue
        try:
            frame = pd.read_csv(io.StringIO(content), dtype=str, keep_default_na=False, **kwargs)
            return frame
        except Exception as exc:  # pragma: no cover - fallback path
            last_error = exc
    try:
        return pd.read_csv(
            io.StringIO(content),
            dtype=str,
            keep_default_na=False,
            sep=None,
            engine="python",
        )
    except Exception as exc:  # pragma: no cover - fallback path
        last_error = exc
    raise ValueError("Unable to parse FAERS table with known delimiters.") from last_error


def _build_case_records(
    tables: dict[str, pd.DataFrame],
    *,
    roles: set[str] | None,
) -> list[FaersCaseRecord]:
    drug_frame, drug_lookup = _build_case_row_lookup(_prepare_frame(tables.get("DRUG")), table_name="DRUG")
    reac_frame, reac_lookup = _build_case_row_lookup(_prepare_frame(tables.get("REAC")), table_name="REAC")
    demo_frame, demo_lookup = _build_case_row_lookup(_prepare_frame(tables.get("DEMO")), table_name="DEMO")
    indi_frame, indi_lookup = _build_case_row_lookup(_prepare_frame(tables.get("INDI")), table_name="INDI")

    case_ids = set()
    for lookup in (drug_lookup, reac_lookup, demo_lookup, indi_lookup):
        case_ids.update(lookup.keys())

    empty_drug_rows = drug_frame.iloc[0:0]
    empty_reac_rows = reac_frame.iloc[0:0]
    empty_demo_rows = demo_frame.iloc[0:0]
    empty_indi_rows = indi_frame.iloc[0:0]

    total_cases = len(case_ids)
    LOGGER.info("FAERS groupby complete | total_cases=%s", total_cases)

    records: list[FaersCaseRecord] = []
    for index, case_id in enumerate(sorted(case_ids), start=1):
        demo_rows = _lookup_case_rows(demo_frame, demo_lookup, case_id, empty_demo_rows)
        drug_rows = _lookup_case_rows(drug_frame, drug_lookup, case_id, empty_drug_rows)
        reac_rows = _lookup_case_rows(reac_frame, reac_lookup, case_id, empty_reac_rows)
        indi_rows = _lookup_case_rows(indi_frame, indi_lookup, case_id, empty_indi_rows)

        record = FaersCaseRecord(
            case_id=case_id,
            drugs=_build_drug_entries(drug_rows, roles=roles),
            reactions=_build_reaction_entries(reac_rows),
            age=_extract_age(demo_rows),
            sex=_extract_sex(demo_rows),
            date=_extract_date(demo_rows),
            indications=_build_indication_entries(indi_rows),
        )
        records.append(record)
        if index % _CASE_PROGRESS_EVERY == 0:
            LOGGER.info(
                "FAERS case assembly progress | processed_cases=%s total_cases=%s",
                index,
                total_cases,
            )
    return records


def _prepare_frame(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    cleaned = frame.copy()
    cleaned.columns = [str(column).strip() for column in cleaned.columns]
    return cleaned


def _extract_case_ids(frame: pd.DataFrame) -> set[str]:
    column = _find_column(frame, ["CASEID", "CASE_ID", "CASE ID", "ISR"], required=False)
    if column is None:
        return set()
    return {
        case_id
        for case_id in (
            _normalize_text(value)
            for value in frame[column].tolist()
        )
        if case_id is not None
    }


def _build_case_row_lookup(
    frame: pd.DataFrame,
    *,
    table_name: str,
) -> tuple[pd.DataFrame, dict[str, list[int]]]:
    if frame.empty:
        LOGGER.info("FAERS groupby complete | table=%s rows=0 groups=0", table_name)
        return frame, {}

    case_column = _find_column(frame, ["CASEID", "CASE_ID", "CASE ID", "ISR"], required=False)
    if case_column is None:
        LOGGER.info("FAERS groupby complete | table=%s rows=%s groups=0", table_name, len(frame))
        return frame, {}

    indexed_frame = frame.copy()
    indexed_frame[_CASE_GROUP_COLUMN] = indexed_frame[case_column].map(_normalize_text)
    indexed_frame = indexed_frame.loc[indexed_frame[_CASE_GROUP_COLUMN].notna()].reset_index(drop=True)
    if indexed_frame.empty:
        LOGGER.info("FAERS groupby complete | table=%s rows=0 groups=0", table_name)
        return indexed_frame, {}

    grouped = indexed_frame.groupby(_CASE_GROUP_COLUMN, sort=False).indices
    lookup = {str(case_id): list(indices) for case_id, indices in grouped.items()}
    LOGGER.info(
        "FAERS groupby complete | table=%s rows=%s groups=%s",
        table_name,
        len(indexed_frame),
        len(lookup),
    )
    return indexed_frame, lookup


def _lookup_case_rows(
    frame: pd.DataFrame,
    lookup: dict[str, list[int]],
    case_id: str,
    empty_frame: pd.DataFrame,
) -> pd.DataFrame:
    indices = lookup.get(case_id)
    if indices is None:
        return empty_frame
    return frame.iloc[indices]


def _case_rows(frame: pd.DataFrame, case_id: str) -> pd.DataFrame:
    if frame.empty:
        return frame.iloc[0:0]
    column = _find_column(frame, ["CASEID", "CASE_ID", "CASE ID", "ISR"], required=False)
    if column is None:
        return frame.iloc[0:0]
    mask = frame[column].map(lambda value: _normalize_text(value) == case_id)
    return frame.loc[mask].copy()


def _build_drug_entries(rows: pd.DataFrame, *, roles: set[str] | None) -> list[dict[str, Any]]:
    if rows.empty:
        return []
    name_col = _find_column(rows, ["DRUGNAME", "DRUG_NAME", "DRUG", "PRODUCT", "NAME"], required=False)
    role_col = _find_column(rows, ["ROLE_COD", "ROLE", "ROLECODE", "ROLE COD"], required=False)
    route_col = _find_column(rows, ["ROUTE", "ROUTE_ADMIN", "ADMIN_ROUTE"], required=False)
    id_col = _find_column(rows, ["DRUGID", "DRUG_ID", "PRODUCT_ID", "DRUG_SEQ"], required=False)

    entries: list[dict[str, Any]] = []
    for _, row in rows.iterrows():
        role_code = _normalize_role_code(row.get(role_col)) if role_col is not None else None
        role_name = _ROLE_ALIASES.get(role_code or "", role_code.lower() if role_code else None)
        if roles is not None and role_name not in roles:
            continue

        name = _normalize_text(row.get(name_col)) if name_col is not None else None
        if name is None:
            name = _normalize_text(row.get(id_col)) if id_col is not None else None
        if name is None:
            continue

        entry: dict[str, Any] = {"name": name}
        if id_col is not None:
            drug_id = _normalize_text(row.get(id_col))
            if drug_id is not None:
                entry["drug_id"] = drug_id
        if role_code is not None:
            entry["role_code"] = role_code
        if role_name is not None:
            entry["role"] = role_name
        route = _normalize_text(row.get(route_col)) if route_col is not None else None
        if route is not None:
            entry["route"] = route
        entries.append(entry)
    return _merge_dict_lists([], entries)


def _build_reaction_entries(rows: pd.DataFrame) -> list[str]:
    if rows.empty:
        return []
    term_col = _find_column(
        rows,
        ["PT", "REACTION", "REACTION_TERM", "EVENT_PT", "MEDDRA_PT", "TERM"],
        required=False,
    )
    entries: list[str] = []
    for _, row in rows.iterrows():
        term = _normalize_text(row.get(term_col)) if term_col is not None else None
        if term is None:
            continue
        entries.append(term)
    return _merge_value_lists([], entries)


def _build_indication_entries(rows: pd.DataFrame) -> list[str]:
    if rows.empty:
        return []
    term_col = _find_column(
        rows,
        ["INDI_PT", "INDICATION", "INDI", "TERM", "DISEASE"],
        required=False,
    )
    entries: list[str] = []
    for _, row in rows.iterrows():
        term = _normalize_text(row.get(term_col)) if term_col is not None else None
        if term is None:
            continue
        entries.append(term)
    return _merge_value_lists([], entries)


def _extract_age(rows: pd.DataFrame) -> float | int | None:
    if rows.empty:
        return None
    age_col = _find_column(rows, ["AGE", "AGE_COD", "AGE_YRS"], required=False)
    if age_col is None:
        return None
    for value in rows[age_col].tolist():
        age = _coerce_number(value)
        if age is not None:
            return age
    return None


def _extract_sex(rows: pd.DataFrame) -> str | None:
    if rows.empty:
        return None
    sex_col = _find_column(rows, ["SEX", "GENDER"], required=False)
    if sex_col is None:
        return None
    for value in rows[sex_col].tolist():
        sex = _normalize_sex(value)
        if sex is not None:
            return sex
    return None


def _extract_date(rows: pd.DataFrame) -> str | None:
    if rows.empty:
        return None
    date_col = _find_column(rows, ["EVENT_DT", "EVENT_DATE", "REPT_DT", "DATE", "PRIMARYID_DT"], required=False)
    if date_col is None:
        return None
    chosen: str | None = None
    for value in rows[date_col].tolist():
        date_value = _normalize_date(value)
        chosen = _choose_latest_date(chosen, date_value)
    return chosen


def _find_column(frame: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    if frame.empty:
        return None if not required else _missing_column(candidates)

    normalized_lookup = {str(column).strip().upper(): column for column in frame.columns}
    for candidate in candidates:
        lookup_key = candidate.strip().upper()
        if lookup_key in normalized_lookup:
            return normalized_lookup[lookup_key]
    if required:
        _missing_column(candidates)
    return None


def _missing_column(candidates: list[str]) -> None:
    raise ValueError(f"Could not infer required FAERS column from candidates: {candidates}")


def _normalize_text(value: Any) -> str | None:
    if value is None:
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.upper() in {"NA", "N/A", "NULL", "NONE", "NAN"}:
        return None
    return text


def _coerce_number(value: Any) -> float | int | None:
    text = _normalize_text(value)
    if text is None:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if number.is_integer():
        return int(number)
    return number


def _normalize_sex(value: Any) -> str | None:
    text = _normalize_text(value)
    if text is None:
        return None
    normalized = _SEX_ALIASES.get(text.upper())
    if normalized is not None:
        return normalized
    return text.upper()


def _normalize_date(value: Any) -> str | None:
    text = _normalize_text(value)
    if text is None:
        return None
    timestamp = pd.to_datetime(text, errors="coerce")
    if pd.isna(timestamp):
        return text
    return timestamp.date().isoformat()


def _choose_latest_date(current: str | None, candidate: str | None) -> str | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    try:
        current_ts = pd.to_datetime(current, errors="coerce")
        candidate_ts = pd.to_datetime(candidate, errors="coerce")
        if pd.isna(current_ts):
            return candidate
        if pd.isna(candidate_ts):
            return current
        return candidate if candidate_ts >= current_ts else current
    except Exception:  # pragma: no cover - defensive
        return candidate


def _normalize_role_code(value: Any) -> str | None:
    text = _normalize_text(value)
    if text is None:
        return None
    return text.upper().replace(" ", "")


def _normalize_role_filter(roles: Iterable[str] | str | None) -> set[str] | None:
    normalized = _normalize_multi_value(roles)
    if normalized is None:
        return None
    return {
        _ROLE_ALIASES.get(role.upper().replace(" ", "").replace("-", ""), role.lower())
        for role in normalized
    }


def _normalize_quarter_filter(quarters: Iterable[str] | str | None) -> set[str] | None:
    normalized = _normalize_multi_value(quarters)
    if normalized is None:
        return None
    return {label for item in normalized if (label := _normalize_quarter_label(item)) is not None}


def _normalize_multi_value(values: Iterable[str] | str | None) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        items = [piece.strip() for piece in values.split(",") if piece.strip()]
        return items or None
    items = []
    for value in values:
        text = _normalize_text(value)
        if text is not None:
            items.append(text)
    return items or None


def _normalize_quarter_label(value: str | Path | None) -> str | None:
    if value is None:
        return None
    text = _normalize_text(value)
    if text is None:
        return None
    candidate = text.upper().replace(" ", "")
    match = _QUARTER_RE.match(candidate)
    if match is None:
        return candidate if _QUARTER_RE.match(candidate) else None
    return f"{match.group('year')}Q{match.group('quarter')}"


def _merge_dict_lists(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, Any], ...]] = set()
    for item in existing + incoming:
        signature = tuple(sorted(item.items()))
        if signature in seen:
            continue
        seen.add(signature)
        merged.append(dict(item))
    return merged


def _merge_value_lists(existing: list[str], incoming: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in existing + incoming:
        candidate = str(item).strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        merged.append(candidate)
    return merged


def _records_to_frame(records: list[FaersCaseRecord]) -> pd.DataFrame:
    columns = ["case_id", "drugs", "reactions", "age", "sex", "date", "indications"]
    if not records:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame([record.to_dict() for record in records])
    return frame.reindex(columns=columns)
