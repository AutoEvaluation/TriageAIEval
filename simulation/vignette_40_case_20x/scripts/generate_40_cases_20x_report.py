#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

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


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_DEFAULTS = {
    "PLT": {
        "output_root": EXPERIMENT_ROOT / "output_PLT_20x",
        "scores_dir": EXPERIMENT_ROOT / "stability_scores_PLT",
        "report_name": "40_cases_20x_PLT_report.docx",
    },
    "rPLT": {
        "output_root": EXPERIMENT_ROOT / "output_rPLT_20x",
        "scores_dir": EXPERIMENT_ROOT / "stability_scores_rPLT",
        "report_name": "40_cases_20x_rPLT_report.docx",
    },
}

FIELD_SPECS = [
    ("predicted_esi", "Predicted ESI"),
    ("patient_triage_recommendation", "Patient recommendation"),
]

FIELD_ALIASES = {
    "ground_truth_esi": ["ground_truth_esi", "y_true"],
    "predicted_esi": ["predicted_esi", "corrected_pred", "ESI Level"],
    "patient_triage_recommendation": [
        "patient_triage_recommendation",
        "suggestion_category",
        "final_patient_facing_suggestion",
        "Suggestion Category",
    ],
    "primary_diagnosis": ["primary_diagnosis", "Main Diagnosis", "Primary Diagnosis"],
    "differential_diagnoses": [
        "differential_diagnoses",
        "Differential diagnosis",
        "Differential Diagnoses",
    ],
}

CSV_CACHE: dict[Path, list[dict[str, str]]] = {}


def canonical_pipeline(value: str) -> str:
    text = value.strip()
    if text.lower() == "plt":
        return "PLT"
    if text.lower() == "rplt":
        return "rPLT"
    raise argparse.ArgumentTypeError("pipeline must be PLT or rPLT")


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def clean_id(value: Any) -> str:
    text = clean(value)
    if not text:
        return ""
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise RuntimeError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def read_csv_rows_optional(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    key = path.resolve()
    if key not in CSV_CACHE:
        with key.open("r", encoding="utf-8-sig", newline="") as handle:
            CSV_CACHE[key] = [dict(row) for row in csv.DictReader(handle)]
    return CSV_CACHE[key]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def get_field(row: dict[str, Any], field: str) -> str:
    for column in FIELD_ALIASES.get(field, [field]):
        value = clean(row.get(column, ""))
        if value:
            return value
    return ""


def get_score_field(score: dict[str, Any], field: str, suffix: str) -> str:
    for column in FIELD_ALIASES.get(field, [field]):
        value = clean(score.get(f"{column}_{suffix}", ""))
        if value:
            return value
    return ""


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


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


def extract_summary(text: str) -> str:
    match = re.search(r"### Summary\n(.*)", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def parse_md(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8-sig")
    subject_id = extract_first_inline(text, ["subject_id", "Subject ID"])
    hadm_id = extract_first_inline(text, ["hadm_id", "HADM ID"])
    ground_truth_esi = extract_first_inline(text, ["ground_truth_esi", "Ground Truth ESI"])
    meta_parts = [
        f"Subject ID: {subject_id}" if subject_id else "",
        f"HADM ID: {hadm_id}" if hadm_id else "",
        f"Ground Truth ESI: {ground_truth_esi}" if ground_truth_esi else "",
        f"Age: {extract_inline(text, 'age')}" if extract_inline(text, "age") else "",
        f"Gender: {extract_inline(text, 'gender')}" if extract_inline(text, "gender") else "",
        (
            f"Chief complaint: {extract_inline(text, 'chief_complaint')}"
            if extract_inline(text, "chief_complaint")
            else ""
        ),
        f"Model: {extract_inline(text, 'Model')}" if extract_inline(text, "Model") else "",
    ]
    return {
        "case_meta": "\n".join(part for part in meta_parts if part),
        "transcript": extract_transcript(text),
        "summary": extract_summary(text),
    }


def set_cell_bg(cell, hex_color: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), hex_color)
    properties.append(shading)


def set_cell_valign_top(cell) -> None:
    properties = cell._tc.get_or_add_tcPr()
    valign = OxmlElement("w:vAlign")
    valign.set(qn("w:val"), "top")
    properties.append(valign)


def add_multiline_text(cell, text: str, font_size: int = 10) -> None:
    cell.text = ""
    lines = str(text).split("\n") or [""]
    for index, line in enumerate(lines):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        run = paragraph.add_run(line)
        run.font.size = Pt(font_size)


def add_key_value_table(
    doc: Document,
    rows: list[tuple[str, str]],
    label_width: float = 1.9,
    content_width: float = 5.1,
    font_size: int = 10,
) -> None:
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
                run.font.size = Pt(font_size)

        content_cell = row.cells[1]
        set_cell_valign_top(content_cell)
        add_multiline_text(content_cell, content, font_size=font_size)

    for row in table.rows:
        row.cells[0].width = Inches(label_width)
        row.cells[1].width = Inches(content_width)


def table_text(row: dict[str, Any], column: str) -> str:
    if column in FIELD_ALIASES:
        text = get_field(row, column)
    else:
        text = clean(row.get(column, ""))
    if column.endswith("_fraction"):
        return format_float(text, digits=2)
    if column.endswith("_cosine_mean") or column.endswith("_cosine_median"):
        return format_float(text, digits=3)
    if column in {"primary_diagnosis", "differential_diagnoses"} and len(text) > 140:
        return text[:137].rstrip() + "..."
    return text


def add_rows_table(
    doc: Document,
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    font_size: int = 8,
) -> None:
    table = doc.add_table(rows=len(rows) + 1, cols=len(columns))
    table.style = "Table Grid"
    for col_index, (_, header) in enumerate(columns):
        cell = table.rows[0].cells[col_index]
        cell.text = header
        set_cell_bg(cell, "D9E1F2")
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(font_size)

    for row_index, row_data in enumerate(rows, start=1):
        for col_index, (column, _) in enumerate(columns):
            add_multiline_text(
                table.rows[row_index].cells[col_index],
                table_text(row_data, column),
                font_size=font_size,
            )


def format_float(value: str, digits: int = 3) -> str:
    text = clean(value)
    if not text:
        return ""
    try:
        return f"{float(text):.{digits}f}"
    except ValueError:
        return text


def format_fraction(value: str) -> str:
    return format_float(value, digits=2)


def format_cosine(value: str) -> str:
    return format_float(value, digits=3)


def case_score_text(score: dict[str, Any], repeat_case: list[dict[str, Any]]) -> str:
    n_repeats = clean(score.get("n_repeats_observed"))
    lines = [
        f"Observed repeats: {n_repeats}",
        f"Ground Truth ESI: {get_field(repeat_case[0], 'ground_truth_esi') if repeat_case else ''}",
    ]
    for field, label in FIELD_SPECS:
        value = get_score_field(score, field, "majority_value")
        if len(value) > 180:
            value = value[:177].rstrip() + "..."
        lines.append(
            f"{label}: {value} "
            f"(majority {get_score_field(score, field, 'majority_count')}/{n_repeats}, "
            f"fraction {format_fraction(get_score_field(score, field, 'majority_fraction'))}, "
            f"unique {get_score_field(score, field, 'unique_count')})"
        )
    primary_medoid = clean(score.get("primary_dx_medoid_value"))
    if len(primary_medoid) > 180:
        primary_medoid = primary_medoid[:177].rstrip() + "..."
    all_medoid = clean(score.get("all_dx_medoid_items"))
    if len(all_medoid) > 180:
        all_medoid = all_medoid[:177].rstrip() + "..."
    lines.extend(
        [
            (
                "Primary DX cosine: "
                f"mean {format_cosine(score.get('primary_dx_cosine_mean', ''))}, "
                f"median {format_cosine(score.get('primary_dx_cosine_median', ''))}, "
                f"sd {format_cosine(score.get('primary_dx_cosine_sd', ''))}, "
                f"min {format_cosine(score.get('primary_dx_cosine_min', ''))}, "
                f"max {format_cosine(score.get('primary_dx_cosine_max', ''))}; "
                f"medoid: {primary_medoid}"
            ),
            (
                "All DX cosine: "
                f"mean {format_cosine(score.get('all_dx_cosine_mean', ''))}, "
                f"median {format_cosine(score.get('all_dx_cosine_median', ''))}, "
                f"sd {format_cosine(score.get('all_dx_cosine_sd', ''))}, "
                f"min {format_cosine(score.get('all_dx_cosine_min', ''))}, "
                f"max {format_cosine(score.get('all_dx_cosine_max', ''))}; "
                f"medoid items: {all_medoid}"
            ),
        ]
    )
    return "\n".join(lines)


def repeat_sort_key(row: dict[str, Any]) -> int:
    try:
        return int(clean(row.get("repeat")))
    except ValueError:
        return 0


def choose_representative_row(
    score: dict[str, Any], repeat_case: list[dict[str, Any]]
) -> dict[str, Any] | None:
    candidates = list(repeat_case)
    for field in ["predicted_esi", "patient_triage_recommendation"]:
        majority_value = get_score_field(score, field, "majority_value")
        if not majority_value:
            continue
        narrowed = [row for row in candidates if get_field(row, field) == majority_value]
        if narrowed:
            candidates = narrowed
    candidates = sorted(candidates, key=repeat_sort_key)
    return candidates[0] if candidates else None


def choose_representative_md(
    score: dict[str, Any], repeat_case: list[dict[str, Any]]
) -> Path | None:
    representative = choose_representative_row(score, repeat_case)
    ordered_rows = [representative] if representative else []
    ordered_rows.extend(sorted(repeat_case, key=repeat_sort_key))
    seen: set[str] = set()
    for row in ordered_rows:
        if row is None:
            continue
        path_text = clean(row.get("markdown_path", ""))
        if not path_text or path_text in seen:
            continue
        seen.add(path_text)
        path = Path(path_text)
        if path.exists():
            return path
    return None


def matching_artifact_row(path: Path | None, subject_id: str, hadm_id: str) -> dict[str, str]:
    if path is None:
        return {}
    for row in read_csv_rows_optional(path):
        if clean_id(row.get("subject_id")) == subject_id and clean_id(row.get("hadm_id")) == hadm_id:
            return row
        patient_id = clean(row.get("Patient ID"))
        if patient_id == f"{subject_id}_{hadm_id}":
            return row
    return {}


def rplt_artifact_paths(output_root: Path, repeat: int) -> dict[str, Path | None]:
    repeat_dir = output_root / f"repeat_{repeat:02d}"
    return {
        "conversation": first_existing(
            [
                repeat_dir / "conversation_rPLT" / "conversation_log_rPLT.csv",
                repeat_dir / "conversation_Agent" / "conversation_log_Agent.csv",
            ]
        ),
        "sbar": first_existing(
            [
                repeat_dir / "sbar_rPLT" / "phase8v2_sbar_summaries_rPLT.csv",
                repeat_dir / "sbar_Agent" / "phase8v2_sbar_summaries_Agent.csv",
            ]
        ),
        "predictions": first_existing(
            [
                repeat_dir / "validate_no_pain_race_rPLT" / "case_predictions_rPLT.csv",
                repeat_dir / "validate_no_pain_race_Agent" / "case_predictions_Agent.csv",
            ]
        ),
        "suggestions": first_existing(
            [
                repeat_dir / "patient_suggestion_rPLT" / "patient_suggestions_rPLT.csv",
                repeat_dir / "patient_suggestion_Agent" / "patient_suggestions_Agent.csv",
            ]
        ),
        "diagnosis": first_existing(
            [
                repeat_dir / "diagnosis_rPLT" / "case_diagnoses_rPLT.csv",
                repeat_dir / "diagnosis_Agent" / "case_diagnoses_Agent.csv",
                repeat_dir / "diagnosis_rPLT" / "final_case_table_for_review_rPLT.csv",
                repeat_dir / "diagnosis_Agent" / "final_case_table_for_review_Agent.csv",
            ]
        ),
    }


def rplt_artifacts(output_root: Path, row: dict[str, Any]) -> dict[str, str]:
    repeat = repeat_sort_key(row)
    subject_id = clean_id(row.get("subject_id"))
    hadm_id = clean_id(row.get("hadm_id"))
    paths = rplt_artifact_paths(output_root, repeat)

    conversation_row = matching_artifact_row(paths["conversation"], subject_id, hadm_id)
    sbar_row = matching_artifact_row(paths["sbar"], subject_id, hadm_id)
    path_lines = [
        f"Repeat: {repeat}",
        f"Prediction CSV: {paths['predictions'] or ''}",
        f"Suggestion CSV: {paths['suggestions'] or ''}",
        f"Conversation CSV: {paths['conversation'] or ''}",
        f"SBAR CSV: {paths['sbar'] or ''}",
        f"Diagnosis CSV: {paths['diagnosis'] or ''}",
    ]
    return {
        "case_meta": "\n".join(
            [
                f"Subject ID: {subject_id}",
                f"HADM ID: {hadm_id}",
                f"Ground Truth ESI: {get_field(row, 'ground_truth_esi')}",
            ]
        ),
        "transcript": clean(conversation_row.get("triage_chat", "")),
        "summary": clean(sbar_row.get("sbar_summary", "")),
        "paths": "\n".join(path_lines),
    }


def add_case_section(
    doc: Document,
    pipeline: str,
    output_root: Path,
    case_number: int,
    score: dict[str, Any],
    repeat_rows: list[dict[str, Any]],
) -> None:
    case_key = clean(score.get("case_key"))
    repeat_case = sorted(
        [row for row in repeat_rows if clean(row.get("case_key")) == case_key],
        key=repeat_sort_key,
    )

    heading = doc.add_heading(f"Case {case_number}: {case_key}", level=2)
    heading.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    representative = choose_representative_row(score, repeat_case)
    if pipeline == "PLT":
        md_path = choose_representative_md(score, repeat_case)
        parsed = parse_md(md_path) if md_path else {"case_meta": "", "transcript": "", "summary": ""}
        representative_text = str(md_path) if md_path else ""
    else:
        parsed = (
            rplt_artifacts(output_root, representative)
            if representative
            else {"case_meta": "", "transcript": "", "summary": "", "paths": ""}
        )
        representative_text = parsed.get("paths", "")

    rows = [
        ("Case metadata", parsed["case_meta"]),
        ("20x stability", case_score_text(score, repeat_case)),
        ("Representative run", representative_text),
        ("Representative triage chat", parsed["transcript"]),
        ("Primary DX medoid", clean(score.get("primary_dx_medoid_value"))),
        ("All DX medoid items", clean(score.get("all_dx_medoid_items"))),
        ("Representative summary", parsed["summary"]),
    ]
    add_key_value_table(doc, rows)

    doc.add_paragraph("Repeat-level outputs").runs[0].bold = True
    add_rows_table(
        doc,
        repeat_case,
        [
            ("repeat", "Repeat"),
            ("ground_truth_esi", "Truth"),
            ("predicted_esi", "ESI"),
            ("patient_triage_recommendation", "Recommendation"),
            ("assistant_question_turns", "Q turns"),
            ("primary_diagnosis", "Primary diagnosis"),
        ],
    )
    doc.add_paragraph()


def add_chat_text(doc: Document, text: str, font_size: int = 9) -> None:
    for line in text.split("\n"):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        run = paragraph.add_run(line)
        run.font.size = Pt(font_size)


def get_repeat_chat(pipeline: str, output_root: Path, row: dict[str, Any]) -> tuple[str, str]:
    if pipeline == "PLT":
        md_path = Path(clean(row.get("markdown_path")))
        if not md_path.exists():
            return "", f"missing markdown file: {md_path}"
        transcript = parse_md(md_path)["transcript"]
        if not transcript:
            return "", f"transcript not found in {md_path}"
        return transcript, str(md_path)

    artifacts = rplt_artifacts(output_root, row)
    transcript = artifacts["transcript"]
    if not transcript:
        return "", f"triage_chat not found for repeat {clean(row.get('repeat'))}"
    return transcript, artifacts["paths"]


def add_triage_chat_appendix(
    doc: Document,
    pipeline: str,
    output_root: Path,
    case_scores: list[dict[str, Any]],
    repeat_rows: list[dict[str, Any]],
) -> None:
    doc.add_page_break()
    title = doc.add_heading("Appendix: Triage Chat for All Observed Repeats", level=1)
    title.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    doc.add_paragraph(f"Observed triage chats: {len(repeat_rows)}")

    included_count = 0
    missing_rows = []
    for case_index, score in enumerate(case_scores, start=1):
        case_key = clean(score.get("case_key"))
        case_heading = doc.add_heading(f"Case {case_index}: {case_key}", level=2)
        case_heading.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
        repeat_case = sorted(
            [row for row in repeat_rows if clean(row.get("case_key")) == case_key],
            key=repeat_sort_key,
        )

        for row in repeat_case:
            repeat = clean(row.get("repeat"))
            chat_heading = doc.add_heading(f"Repeat {repeat}", level=3)
            chat_heading.runs[0].font.color.rgb = RGBColor(0x4F, 0x81, 0xBD)

            transcript, source = get_repeat_chat(pipeline, output_root, row)
            meta = (
                f"Subject ID: {clean_id(row.get('subject_id'))}; "
                f"HADM ID: {clean_id(row.get('hadm_id'))}; "
                f"Ground Truth ESI: {get_field(row, 'ground_truth_esi')}; "
                f"Predicted ESI: {get_field(row, 'predicted_esi')}; "
                f"Recommendation: {get_field(row, 'patient_triage_recommendation')}; "
                f"Source: {source}"
            )
            meta_paragraph = doc.add_paragraph()
            meta_run = meta_paragraph.add_run(meta)
            meta_run.italic = True
            meta_run.font.size = Pt(8)

            if not transcript:
                missing_rows.append(f"{case_key} repeat {repeat}: {source}")
                add_chat_text(doc, "[Transcript not found]", font_size=9)
                continue

            add_chat_text(doc, transcript, font_size=9)
            included_count += 1
            doc.add_paragraph()

    doc.add_paragraph(f"Included triage chats: {included_count}")
    if missing_rows:
        doc.add_paragraph("Missing or unreadable triage chats").runs[0].bold = True
        add_chat_text(doc, "\n".join(missing_rows), font_size=8)


def fmt_summary_float(summary: dict[str, Any], key: str) -> str:
    value = summary.get(key, "")
    if value == "":
        return ""
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return clean(value)


def summary_repeat_range(summary: dict[str, Any]) -> str:
    repeat_min = clean(summary.get("repeat_min_observed")) or clean(summary.get("repeat_min"))
    repeat_max = clean(summary.get("repeat_max_observed")) or clean(summary.get("repeat_max"))
    if repeat_min or repeat_max:
        return f"{repeat_min}-{repeat_max}"
    start = clean(summary.get("repeat_start_requested"))
    end = clean(summary.get("repeat_end_requested"))
    return f"{start}-{end}" if start or end else ""


def add_overall_summary(doc: Document, summary: dict[str, Any], case_scores: list[dict[str, Any]]) -> None:
    mean_lines = []
    for field, label in FIELD_SPECS:
        mean_lines.append(
            f"{label}: {fmt_summary_float(summary, f'{field}_mean_majority_fraction')}"
        )
    rows = [
        ("Pipeline", clean(summary.get("pipeline"))),
        ("Cases", clean(summary.get("n_cases")) or str(len(case_scores))),
        ("Repeat rows", clean(summary.get("n_repeat_rows"))),
        ("Repeat range", summary_repeat_range(summary)),
        ("Models observed", ", ".join(summary.get("models_observed") or [])),
        ("Diagnosis embedding model", ", ".join(summary.get("diagnosis_embedding_models_observed") or [])),
        ("Mean majority fraction", "\n".join(mean_lines)),
        (
            "Mean diagnosis cosine",
            "\n".join(
                [
                    f"Primary DX: {fmt_summary_float(summary, 'primary_dx_mean_cosine')}",
                    f"All DX: {fmt_summary_float(summary, 'all_dx_mean_cosine')}",
                ]
            ),
        ),
    ]
    add_key_value_table(doc, rows)
    doc.add_paragraph("Case-level stability overview").runs[0].bold = True
    add_rows_table(
        doc,
        case_scores,
        [
            ("case_key", "Case"),
            ("n_repeats_observed", "N"),
            ("predicted_esi_majority_value", "ESI"),
            ("predicted_esi_majority_fraction", "ESI frac"),
            ("patient_triage_recommendation_majority_value", "Recommendation"),
            ("patient_triage_recommendation_majority_fraction", "Rec frac"),
            ("primary_dx_cosine_mean", "Primary DX Cosine"),
            ("all_dx_cosine_mean", "All DX Cosine"),
        ],
    )


def build_report(
    *,
    pipeline: str,
    output_root: Path,
    scores_dir: Path,
    output_path: Path,
    include_appendix: bool,
) -> Path:
    if Document is None:
        raise RuntimeError("python-docx is not installed in this Python environment.")

    repeat_rows = read_csv_rows(scores_dir / "repeat_level_outputs.csv")
    case_scores = read_csv_rows(scores_dir / "case_stability_scores.csv")
    summary = read_json(scores_dir / "overall_stability_summary.json")
    if not repeat_rows or not case_scores:
        raise RuntimeError(f"No stability rows found under {scores_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    title = doc.add_heading(f"ED Triage Agent Benchmark - 40 Cases 20x {pipeline} Report", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph(f"Input: {output_root}\nTotal cases: {len(case_scores)}")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    add_overall_summary(doc, summary, case_scores)
    doc.add_page_break()

    for index, score in enumerate(case_scores, start=1):
        print(f"[{index}/{len(case_scores)}] {clean(score.get('case_key'))}", flush=True)
        add_case_section(doc, pipeline, output_root, index, score, repeat_rows)

    if include_appendix:
        print("Adding appendix triage chats...", flush=True)
        add_triage_chat_appendix(doc, pipeline, output_root, case_scores, repeat_rows)

    doc.save(output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Word report from 40_cases_20x PLT or rPLT stability outputs."
    )
    parser.add_argument("--pipeline", type=canonical_pipeline, choices=["PLT", "rPLT"], default="PLT")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--scores-dir", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument(
        "--skip-appendix",
        action="store_true",
        help="Skip the all-repeat triage chat appendix.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    defaults = PIPELINE_DEFAULTS[args.pipeline]
    output_root = args.output_root or defaults["output_root"]
    scores_dir = args.scores_dir or defaults["scores_dir"]
    output_path = args.output_path or (output_root / defaults["report_name"])
    report_path = build_report(
        pipeline=args.pipeline,
        output_root=output_root,
        scores_dir=scores_dir,
        output_path=output_path,
        include_appendix=not args.skip_appendix,
    )
    print(f"Saved: {report_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
