from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from polyddi.data.faers_parser import FAERSParser, _select_table_member, parse_faers


def _write_table(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.write_text(
        "\n".join(
            ["\t".join(header)]
            + ["\t".join("" if cell is None else str(cell) for cell in row) for row in rows]
        ),
        encoding="utf-8",
    )


def _make_quarter_directory(root: Path, quarter: str, payload: dict[str, list[list[str]]]) -> Path:
    quarter_dir = root / quarter
    quarter_dir.mkdir(parents=True, exist_ok=True)
    _write_table(quarter_dir / "DRUG.txt", ["CASEID", "DRUGNAME", "ROLE_COD", "ROUTE"], payload["DRUG"])
    _write_table(quarter_dir / "REAC.txt", ["CASEID", "PT"], payload["REAC"])
    _write_table(quarter_dir / "DEMO.txt", ["CASEID", "AGE", "SEX", "EVENT_DT"], payload["DEMO"])
    _write_table(quarter_dir / "INDI.txt", ["CASEID", "INDI_PT"], payload["INDI"])
    return quarter_dir


def _make_quarter_zip(root: Path, quarter: str, payload: dict[str, list[list[str]]]) -> Path:
    archive_path = root / f"{quarter}.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for table_name, header, rows in (
            ("DRUG", ["CASEID", "DRUGNAME", "ROLE_COD", "ROUTE"], payload["DRUG"]),
            ("REAC", ["CASEID", "PT"], payload["REAC"]),
            ("DEMO", ["CASEID", "AGE", "SEX", "EVENT_DT"], payload["DEMO"]),
            ("INDI", ["CASEID", "INDI_PT"], payload["INDI"]),
        ):
            lines = ["\t".join(header)]
            lines.extend("\t".join("" if cell is None else str(cell) for cell in row) for row in rows)
            archive.writestr(f"{quarter}/{table_name}.txt", "\n".join(lines))
    return archive_path


def _build_fixture(root: Path) -> tuple[Path, Path]:
    q1_payload = {
        "DRUG": [
            ["1001", "Aspirin", "PS", "oral"],
            ["1001", "Metformin", "C", "oral"],
            ["1002", "Ibuprofen", "PS", "oral"],
        ],
        "REAC": [["1001", "Headache"], ["1002", "Nausea"]],
        "DEMO": [["1001", "45", "F", "2023-01-15"], ["1002", "60", "M", "2023-02-10"]],
        "INDI": [["1001", "Diabetes"], ["1002", "Pain"]],
    }
    q2_payload = {
        "DRUG": [
            ["1001", "Aspirin", "PS", "oral"],
            ["1001", "Lisinopril", "C", "oral"],
            ["2002", "Warfarin", "PS", "oral"],
            ["2002", "Heparin", "C", "iv"],
        ],
        "REAC": [["1001", "Rash"], ["2002", "Bleeding"]],
        "DEMO": [["1001", "46", "FEMALE", "2023-04-20"], ["2002", "70", "M", "2023-05-05"]],
        "INDI": [["1001", "Diabetes"], ["2002", "Clot"]],
    }
    q1_dir = _make_quarter_directory(root, "2023Q1", q1_payload)
    q2_zip = _make_quarter_zip(root, "2023Q2", q2_payload)
    return q1_dir, q2_zip


def test_parse_directory_and_zip_merges_case_level_records(tmp_path: Path) -> None:
    _build_fixture(tmp_path)

    artifact = parse_faers(tmp_path)

    assert artifact.stats["n_cases"] == 3
    assert set(artifact.frame.columns) == {
        "case_id",
        "drugs",
        "reactions",
        "age",
        "sex",
        "date",
        "indications",
    }

    case_ids = [record.case_id for record in artifact.records]
    assert case_ids == ["1001", "1002", "2002"]

    case_1001 = artifact.records[0]
    assert {drug["name"] for drug in case_1001.drugs} == {"Aspirin", "Metformin", "Lisinopril"}
    assert case_1001.reactions == ["Headache", "Rash"]
    assert case_1001.indications == ["Diabetes"]
    assert case_1001.age == 45
    assert case_1001.sex == "F"
    assert case_1001.date == "2023-04-20"

    row_dict = artifact.frame.iloc[0].to_dict()
    assert row_dict == case_1001.to_dict()


def test_roles_and_quarters_filters_are_applied(tmp_path: Path) -> None:
    _build_fixture(tmp_path)

    artifact = parse_faers(tmp_path, quarters=["2023Q2"], roles=["PS"])

    assert [record.case_id for record in artifact.records] == ["1001", "2002"]
    case_1001 = artifact.records[0]
    case_2002 = artifact.records[1]

    assert [drug["name"] for drug in case_1001.drugs] == ["Aspirin"]
    assert [drug["role"] for drug in case_1001.drugs] == ["primarysuspect"]
    assert [drug["name"] for drug in case_2002.drugs] == ["Warfarin"]
    assert case_1001.reactions == ["Rash"]
    assert case_2002.reactions == ["Bleeding"]


def test_direct_zip_source_is_supported(tmp_path: Path) -> None:
    _, q2_zip = _build_fixture(tmp_path)

    artifact = FAERSParser(roles="PS").parse(q2_zip)

    assert [record.case_id for record in artifact.records] == ["1001", "2002"]
    assert artifact.frame.iloc[0]["case_id"] == "1001"
    assert isinstance(artifact.frame, pd.DataFrame)


def test_select_table_member_prefers_text_over_pdf_companion() -> None:
    selected = _select_table_member(
        [
            "ASCII/DEMO23Q1.pdf",
            "ASCII/DEMO23Q1.txt",
            "ASCII/README.pdf",
        ],
        "DEMO",
    )

    assert selected == "ASCII/DEMO23Q1.txt"
