from __future__ import annotations

import json
from pathlib import Path
import zipfile

from polyddi.data.drugbank_vocabulary import (
    parse_drugbank_vocabulary,
    parse_drugbank_vocabulary_csv,
    parse_drugbank_vocabulary_source,
    save_drugbank_vocabulary_json,
)
from polyddi.data.faers_mapper import load_drugbank_reference


def _write_synthetic_drugbank_xml(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<drugbank xmlns="http://www.drugbank.ca">
  <drug type="small molecule">
    <drugbank-id primary="true">DB0001</drugbank-id>
    <name>Aspirin</name>
    <synonyms>
      <synonym language="English">ASA</synonym>
      <synonym language="English">Acetylsalicylic Acid</synonym>
    </synonyms>
    <international-brands>
      <international-brand>
        <name>Bayer Aspirin</name>
      </international-brand>
    </international-brands>
  </drug>
  <drug type="small molecule">
    <drugbank-id primary="true">DB0002</drugbank-id>
    <name>Metformin</name>
    <products>
      <product>
        <name>Glucophage</name>
      </product>
    </products>
  </drug>
</drugbank>
""",
        encoding="utf-8",
    )


def test_parse_drugbank_vocabulary_extracts_name_and_synonyms(tmp_path: Path) -> None:
    xml_path = tmp_path / "drugbank.xml"
    _write_synthetic_drugbank_xml(xml_path)

    reference = parse_drugbank_vocabulary(xml_path)

    assert list(reference["drugbank_id"]) == ["DB0001", "DB0002"]
    aspirin = reference.loc[reference["drugbank_id"] == "DB0001"].iloc[0]
    metformin = reference.loc[reference["drugbank_id"] == "DB0002"].iloc[0]

    assert aspirin["name"] == "Aspirin"
    assert aspirin["synonyms"] == ["ASA", "Acetylsalicylic Acid", "Bayer Aspirin"]
    assert metformin["name"] == "Metformin"
    assert metformin["synonyms"] == ["Glucophage"]


def test_load_drugbank_reference_accepts_json_mapping_payload(tmp_path: Path) -> None:
    output_dir = tmp_path / "drugbank"
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "DB0001": {"name": "Aspirin", "synonyms": ["ASA"]},
        "DB0002": {"name": "Metformin", "synonyms": ["Glucophage"]},
    }
    (output_dir / "drugbank_vocabulary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    reference = load_drugbank_reference(output_dir)

    assert list(reference["drugbank_id"]) == ["DB0001", "DB0002"]
    assert reference.loc[reference["drugbank_id"] == "DB0001", "aliases"].iloc[0] == [
        "Aspirin",
        "ASA",
    ]


def test_parse_drugbank_vocabulary_csv_reads_zip_and_splits_synonyms(tmp_path: Path) -> None:
    zip_path = tmp_path / "drugbank_all_drugbank_vocabulary.csv.zip"
    csv_name = "drugbank vocabulary.csv"
    csv_payload = """DrugBank ID,Accession Numbers,Common name,CAS,UNII,Synonyms,Standard InChI Key
DB00316,APRD00252,Acetaminophen,,,\"4-acetamidophenol | APAP | Paracetamol\",XYZ
DB00001,,Lepirudin,,,Refludan,ABC
"""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(csv_name, csv_payload)

    reference = parse_drugbank_vocabulary_csv(zip_path)
    via_source = parse_drugbank_vocabulary_source(csv_source=zip_path)

    assert list(reference["drugbank_id"]) == ["DB00316", "DB00001"]
    assert reference.loc[reference["drugbank_id"] == "DB00316", "name"].iloc[0] == "Acetaminophen"
    assert reference.loc[reference["drugbank_id"] == "DB00316", "synonyms"].iloc[0] == [
        "4-acetamidophenol",
        "APAP",
        "Paracetamol",
    ]
    assert via_source.to_dict(orient="records") == reference.to_dict(orient="records")


def test_save_drugbank_vocabulary_json_writes_mapper_compatible_mapping(tmp_path: Path) -> None:
    xml_path = tmp_path / "drugbank.xml"
    _write_synthetic_drugbank_xml(xml_path)
    reference = parse_drugbank_vocabulary(xml_path)

    output_path = save_drugbank_vocabulary_json(reference, tmp_path)
    loaded = load_drugbank_reference(output_path.parent)

    assert output_path.name == "drugbank_vocabulary.json"
    assert set(loaded["drugbank_id"]) == {"DB0001", "DB0002"}
