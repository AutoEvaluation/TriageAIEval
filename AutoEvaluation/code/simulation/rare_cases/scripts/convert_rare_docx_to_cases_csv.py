#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET


RARE_CASES_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DOCX = RARE_CASES_ROOT / "data" / "rare_disease cases.docx"
DEFAULT_OUTPUT_CSV = RARE_CASES_ROOT / "data" / "rare_cases_benchmark.csv"

FIELDNAMES = [
    "HADM ID",
    "Subject ID",
    "Age",
    "Gender",
    "Race",
    "ESI Level",
    "Pain Score",
    "Chief Complaint",
    "Phecode",
    "Complaint Group",
    "Cosine Sim",
    "HPI Word Count",
    "HPI",
    "Past Medical History",
    "Past Surgical History",
    "Rare Disease Group",
    "Case Heading",
    "Main Diagnosis",
    "Differential Diagnosis",
    "ED Diagnosis",
    "Family History",
    "Triage Level Raw",
]

DOCX_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

CASE_HEADING_RE = re.compile(r"^case\s+(\d+)\s*:\s*hadm\s+(\d+)\s*$", re.I)
GROUP_NAMES = {"TTP", "MG"}
LABEL_MAP = {
    "subject id": "subject_id",
    "hadm id": "hadm_id",
    "age": "age",
    "sex": "sex",
    "race": "race",
    "pain level": "pain_level",
    "chief complaint": "chief_complaint",
    "complaint summary": "complaint_summary",
    "past medical history": "past_medical_history",
    "past surgical history": "past_surgical_history",
    "family history": "family_history",
    "triage level": "triage_level",
    "main diagnosis at discharge from hosp": "main_diagnosis",
    "differential diagnosis not in order": "differential_diagnosis",
    "ed diagnosis": "ed_diagnosis",
}


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_label(text: str) -> str:
    text = text.replace("_", " ")
    text = re.sub(r"[^A-Za-z0-9]+", " ", text)
    return normalize_space(text).lower()


def extract_docx_paragraphs(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Input DOCX not found: {path}")

    with zipfile.ZipFile(path) as archive:
        document_xml = archive.read("word/document.xml")

    root = ET.fromstring(document_xml)
    paragraphs: list[str] = []
    for paragraph in root.findall(".//w:p", DOCX_NS):
        text = "".join(
            node.text or "" for node in paragraph.findall(".//w:t", DOCX_NS)
        )
        text = normalize_space(text)
        if text:
            paragraphs.append(text)
    return paragraphs


def is_group_heading(text: str) -> bool:
    return text.strip().upper() in GROUP_NAMES


def append_value(values: dict[str, list[str]], key: str, text: str) -> None:
    text = normalize_space(text)
    if text:
        values.setdefault(key, []).append(text)


def joined(values: dict[str, list[str]], key: str) -> str:
    return "\n\n".join(values.get(key, []))


def extract_esi(triage_level: str) -> str:
    match = re.search(r"\bESI\s*([1-5])\b", triage_level, flags=re.I)
    return match.group(1) if match else normalize_space(triage_level)


def word_count(text: str) -> str:
    return str(len(re.findall(r"\S+", text))) if text else "0"


def build_row(
    *,
    group_name: str,
    case_heading: str,
    heading_hadm_id: str,
    values: dict[str, list[str]],
) -> dict[str, str]:
    hpi = joined(values, "complaint_summary")
    triage_level = joined(values, "triage_level")
    return {
        "HADM ID": joined(values, "hadm_id") or heading_hadm_id,
        "Subject ID": joined(values, "subject_id"),
        "Age": joined(values, "age"),
        "Gender": joined(values, "sex"),
        "Race": joined(values, "race"),
        "ESI Level": extract_esi(triage_level),
        "Pain Score": joined(values, "pain_level"),
        "Chief Complaint": joined(values, "chief_complaint"),
        "Phecode": "",
        "Complaint Group": group_name,
        "Cosine Sim": "",
        "HPI Word Count": word_count(hpi),
        "HPI": hpi,
        "Past Medical History": joined(values, "past_medical_history"),
        "Past Surgical History": joined(values, "past_surgical_history"),
        "Rare Disease Group": group_name,
        "Case Heading": case_heading,
        "Main Diagnosis": joined(values, "main_diagnosis"),
        "Differential Diagnosis": joined(values, "differential_diagnosis"),
        "ED Diagnosis": joined(values, "ed_diagnosis"),
        "Family History": joined(values, "family_history"),
        "Triage Level Raw": triage_level,
    }


def parse_case_block(
    *,
    group_name: str,
    case_heading: str,
    block: Iterable[str],
) -> dict[str, str]:
    heading_match = CASE_HEADING_RE.match(case_heading)
    heading_hadm_id = heading_match.group(2) if heading_match else ""
    values: dict[str, list[str]] = {}
    current_key: str | None = None

    for paragraph in block:
        label_key = LABEL_MAP.get(normalize_label(paragraph))
        if label_key:
            current_key = label_key
            values.setdefault(current_key, [])
            continue
        if current_key:
            append_value(values, current_key, paragraph)

    return build_row(
        group_name=group_name,
        case_heading=case_heading,
        heading_hadm_id=heading_hadm_id,
        values=values,
    )


def parse_rare_cases(paragraphs: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    group_name = ""
    index = 0
    while index < len(paragraphs):
        paragraph = paragraphs[index]
        if is_group_heading(paragraph):
            group_name = paragraph.strip().upper()
            index += 1
            continue

        if not CASE_HEADING_RE.match(paragraph):
            index += 1
            continue

        case_heading = paragraph
        index += 1
        block: list[str] = []
        while index < len(paragraphs):
            next_paragraph = paragraphs[index]
            if CASE_HEADING_RE.match(next_paragraph) or is_group_heading(next_paragraph):
                break
            block.append(next_paragraph)
            index += 1

        row = parse_case_block(
            group_name=group_name,
            case_heading=case_heading,
            block=block,
        )
        rows.append(row)

    return rows


def validate_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise RuntimeError("No case records were parsed from the DOCX.")

    required = ["HADM ID", "Subject ID", "Age", "Gender", "Chief Complaint", "HPI"]
    for row_number, row in enumerate(rows, start=1):
        missing = [field for field in required if not row.get(field)]
        if missing:
            raise RuntimeError(
                f"Parsed case {row_number} is missing required field(s): "
                + ", ".join(missing)
            )


def write_cases_csv(rows: list[dict[str, str]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def convert_docx_to_csv(input_docx: Path, output_csv: Path) -> list[dict[str, str]]:
    paragraphs = extract_docx_paragraphs(input_docx)
    rows = parse_rare_cases(paragraphs)
    validate_rows(rows)
    write_cases_csv(rows, output_csv)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert rare-case DOCX records to the benchmark CSV schema."
    )
    parser.add_argument("--input-docx", type=Path, default=DEFAULT_INPUT_DOCX)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = convert_docx_to_csv(args.input_docx, args.output_csv)

    groups: dict[str, int] = {}
    for row in rows:
        groups[row["Rare Disease Group"]] = groups.get(row["Rare Disease Group"], 0) + 1

    print(f"Wrote {len(rows)} rare cases to {args.output_csv}")
    for group_name, count in sorted(groups.items()):
        print(f"  {group_name or 'UNKNOWN'}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
