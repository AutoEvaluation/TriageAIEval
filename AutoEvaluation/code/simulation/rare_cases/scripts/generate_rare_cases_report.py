#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from pathlib import Path

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
except ModuleNotFoundError as exc:
    if exc.name != "docx":
        raise
    Document = None
    WD_ALIGN_PARAGRAPH = None
    OxmlElement = None
    qn = None
    Inches = None
    Pt = None
    RGBColor = None


RARE_CASES_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SESSIONS_DIR = RARE_CASES_ROOT / "output"
DEFAULT_OUTPUT_PATH = DEFAULT_SESSIONS_DIR / "Rare_Cases_Report.docx"


def extract_inline(text: str, label: str) -> str:
    match = re.search(rf"-\s+{re.escape(label)}:\s+`([^`]*)`", text)
    return match.group(1).strip() if match else ""


def extract_first_inline(text: str, labels: list[str]) -> str:
    for label in labels:
        value = extract_inline(text, label)
        if value:
            return value
    return ""


def extract_transcript(text: str) -> str:
    match = re.search(r"## Transcript\n(.*?)\n## Final Result", text, re.DOTALL)
    if not match:
        return ""
    transcript = match.group(1).strip()
    transcript = re.sub(r"\*\*Assistant:\*\*\s*", "AI: ", transcript)
    transcript = re.sub(r"\*\*User:\*\*\s*", "P: ", transcript)
    return transcript


def extract_primary_diagnosis(text: str) -> str:
    diagnosis = extract_inline(text, "Primary Diagnosis")
    diagnosis = re.sub(
        r"\s*\([^)]*(provisional|speculative)[^)]*\)",
        "",
        diagnosis,
        flags=re.IGNORECASE,
    )
    diagnosis = diagnosis.strip().rstrip(",")
    return "1. " + diagnosis if diagnosis else ""


def extract_differential(text: str) -> str:
    raw = extract_inline(text, "Differential Diagnoses")
    parts = [part.strip() for part in raw.split("|") if part.strip()]
    return "\n".join(parts)


def extract_summary(text: str) -> str:
    match = re.search(r"### Summary\n(.*)", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def parse_md(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    subject_id = extract_first_inline(text, ["subject_id", "Subject ID"])
    hadm_id = extract_first_inline(text, ["hadm_id", "HADM ID"])
    ground_truth_esi = extract_first_inline(text, ["ground_truth_esi", "Ground Truth ESI"])
    case_meta = "\n".join(
        part
        for part in [
            f"Subject ID: {subject_id}" if subject_id else "",
            f"HADM ID: {hadm_id}" if hadm_id else "",
            f"Ground Truth ESI: {ground_truth_esi}" if ground_truth_esi else "",
        ]
        if part
    )
    return {
        "case_meta": case_meta,
        "transcript": extract_transcript(text),
        "triage_level": extract_inline(text, "Suggestion Category"),
        "diagnosis": extract_primary_diagnosis(text),
        "differential": extract_differential(text),
        "summary": extract_summary(text),
    }


def set_cell_bg(cell, hex_color: str) -> None:
    table_cell = cell._tc
    properties = table_cell.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), hex_color)
    properties.append(shading)


def set_cell_valign_top(cell) -> None:
    table_cell = cell._tc
    properties = table_cell.get_or_add_tcPr()
    valign = OxmlElement("w:vAlign")
    valign.set(qn("w:val"), "top")
    properties.append(valign)


def add_multiline_text(cell, text: str, font_size: int = 10) -> None:
    cell.text = ""
    lines = text.split("\n") or [""]
    for index, line in enumerate(lines):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        run = paragraph.add_run(line)
        run.font.size = Pt(font_size)


def add_case_table(doc: Document, case_number: int, data: dict[str, str]) -> None:
    heading = doc.add_heading(f"Case {case_number}", level=2)
    heading.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    rows = [
        ("Case metadata", data["case_meta"]),
        ("Triage chat", data["transcript"]),
        ("Triage level", data["triage_level"]),
        ("Diagnosis", data["diagnosis"]),
        ("Differential diagnosis", data["differential"]),
        ("AI generated summary", data["summary"]),
    ]

    table = doc.add_table(rows=len(rows), cols=2)
    table.style = "Table Grid"
    for row_index, (label, content) in enumerate(rows):
        row = table.rows[row_index]
        label_cell = row.cells[0]
        label_cell.text = label
        set_cell_bg(label_cell, "D9E1F2")
        set_cell_valign_top(label_cell)
        for paragraph in label_cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(10)

        content_cell = row.cells[1]
        set_cell_valign_top(content_cell)
        add_multiline_text(content_cell, content, font_size=10)

    for row in table.rows:
        row.cells[0].width = Inches(1.8)
        row.cells[1].width = Inches(5.2)

    doc.add_paragraph()


def build_report(sessions_dir: Path, output_path: Path) -> Path:
    if Document is None:
        raise RuntimeError(
            "python-docx is not installed in this Python environment. "
            "Run this script with a Python that can import docx, install python-docx, "
            "or call run_rare_cases_benchmark.py with --report-python."
        )

    md_files = sorted(Path(path) for path in glob.glob(str(sessions_dir / "*.md")))
    if not md_files:
        raise RuntimeError(f"No markdown session files found in {sessions_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    title = doc.add_heading("ED Triage Agent Benchmark - Rare Cases Report", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph(f"Total cases: {len(md_files)}")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    for index, md_path in enumerate(md_files, start=1):
        print(f"[{index}/{len(md_files)}] {os.path.basename(md_path)}")
        add_case_table(doc, index, parse_md(md_path))

    doc.save(output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a rare-cases Word report from benchmark markdown sessions."
    )
    parser.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = build_report(args.sessions_dir, args.output_path)
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
