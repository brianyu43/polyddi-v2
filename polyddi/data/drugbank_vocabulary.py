from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
import csv
import zipfile

import pandas as pd

from polyddi.utils.io import ensure_dir, save_json


def parse_drugbank_vocabulary_source(
    *,
    xml_source: str | Path | None = None,
    csv_source: str | Path | None = None,
) -> pd.DataFrame:
    if xml_source is not None and csv_source is not None:
        raise ValueError("Specify either xml_source or csv_source, not both.")
    if xml_source is None and csv_source is None:
        raise ValueError("Either xml_source or csv_source must be provided.")
    if xml_source is not None:
        return parse_drugbank_vocabulary(xml_source)
    return parse_drugbank_vocabulary_csv(csv_source)


def parse_drugbank_vocabulary(xml_source: str | Path) -> pd.DataFrame:
    source_path = Path(xml_source)
    context, archive = _open_drugbank_xml_context(source_path)
    try:
        rows: list[dict[str, Any]] = []
        root_tag: str | None = None
        namespace: str = ""

        for _, element in context:
            if root_tag is None:
                root_tag = element.tag
                namespace = _extract_namespace(root_tag)

            if element.tag != _qualify("drug", namespace):
                continue

            drugbank_id = _extract_primary_drugbank_id(element, namespace)
            name = _child_text(element, _qualify("name", namespace))
            if drugbank_id and name:
                rows.append(
                    {
                        "drugbank_id": drugbank_id,
                        "name": name,
                        "synonyms": _extract_synonyms(element, namespace),
                    }
                )

            element.clear()

        return pd.DataFrame(rows, columns=["drugbank_id", "name", "synonyms"])
    finally:
        if archive is not None:
            archive.close()


def parse_drugbank_vocabulary_csv(csv_source: str | Path) -> pd.DataFrame:
    source_path = Path(csv_source)
    handle, archive = _open_drugbank_csv_handle(source_path)
    try:
        frame = pd.read_csv(handle, dtype=str, keep_default_na=False)
    finally:
        if archive is not None:
            archive.close()

    required_columns = {"DrugBank ID", "Common name"}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(
            f"DrugBank vocabulary CSV is missing required columns: {sorted(missing)}"
        )

    rows: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        drugbank_id = str(row.get("DrugBank ID", "")).strip()
        name = str(row.get("Common name", "")).strip()
        if not drugbank_id or not name:
            continue
        rows.append(
            {
                "drugbank_id": drugbank_id,
                "name": name,
                "synonyms": _split_pipe_synonyms(row.get("Synonyms")),
            }
        )
    return pd.DataFrame(rows, columns=["drugbank_id", "name", "synonyms"])


def save_drugbank_vocabulary_json(reference_table: pd.DataFrame, output_dir: str | Path) -> Path:
    destination = ensure_dir(output_dir)
    payload = {
        str(row["drugbank_id"]): {
            "name": str(row["name"]),
            "synonyms": [str(value) for value in row["synonyms"]],
        }
        for row in reference_table.to_dict(orient="records")
    }
    return save_json(payload, destination / "drugbank_vocabulary.json")


def _open_drugbank_xml_context(
    source_path: Path,
) -> tuple[Any, zipfile.ZipFile | None]:
    if source_path.suffix.lower() == ".zip":
        archive = zipfile.ZipFile(source_path)
        xml_members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".xml")
        ]
        if not xml_members:
            archive.close()
            raise FileNotFoundError(f"No XML member found inside archive: {source_path}")
        member_name = sorted(xml_members)[0]
        handle = archive.open(member_name)
        return ET.iterparse(handle, events=("end",)), archive

    return ET.iterparse(source_path, events=("end",)), None


def _open_drugbank_csv_handle(
    source_path: Path,
) -> tuple[Any, zipfile.ZipFile | None]:
    if source_path.suffix.lower() == ".zip":
        archive = zipfile.ZipFile(source_path)
        csv_members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]
        if not csv_members:
            archive.close()
            raise FileNotFoundError(f"No CSV member found inside archive: {source_path}")
        member_name = sorted(csv_members)[0]
        return archive.open(member_name), archive

    return source_path.open("rb"), None


def _extract_namespace(tag: str) -> str:
    if tag.startswith("{") and "}" in tag:
        return tag[1 : tag.index("}")]
    return ""


def _qualify(tag: str, namespace: str) -> str:
    if not namespace:
        return tag
    return f"{{{namespace}}}{tag}"


def _child_text(element: ET.Element, qualified_tag: str) -> str | None:
    child = element.find(qualified_tag)
    if child is None or child.text is None:
        return None
    text = child.text.strip()
    return text or None


def _extract_primary_drugbank_id(element: ET.Element, namespace: str) -> str | None:
    identifiers = element.findall(_qualify("drugbank-id", namespace))
    for identifier in identifiers:
        if identifier.attrib.get("primary", "").lower() == "true" and identifier.text:
            text = identifier.text.strip()
            if text:
                return text
    for identifier in identifiers:
        if identifier.text:
            text = identifier.text.strip()
            if text:
                return text
    return None


def _extract_synonyms(element: ET.Element, namespace: str) -> list[str]:
    candidates: list[str] = []

    synonyms_parent = element.find(_qualify("synonyms", namespace))
    if synonyms_parent is not None:
        for synonym in synonyms_parent.findall(_qualify("synonym", namespace)):
            if synonym.text:
                text = synonym.text.strip()
                if text:
                    candidates.append(text)

    for container_name in ("international-brands", "products"):
        container = element.find(_qualify(container_name, namespace))
        if container is None:
            continue
        for child in list(container):
            name = _child_text(child, _qualify("name", namespace))
            if name:
                candidates.append(name)

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = candidate.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def _split_pipe_synonyms(value: Any) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in csv.reader([text], delimiter="|", skipinitialspace=True).__next__():
        normalized = str(candidate).strip().strip('"').strip()
        if not normalized:
            continue
        key = normalized.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
    return deduped
