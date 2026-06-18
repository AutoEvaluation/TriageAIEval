#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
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
DEFAULT_PLT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_PLT_20x"
DEFAULT_PLT_SCORES_DIR = EXPERIMENT_ROOT / "stability_scores_PLT"
DEFAULT_PLT_OUTPUT_PATH = DEFAULT_PLT_OUTPUT_ROOT / "rare_cases_20x_report.docx"
DEFAULT_RPLT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_rPLT_20x"
DEFAULT_RPLT_SCORES_DIR = EXPERIMENT_ROOT / "stability_scores_rPLT"
DEFAULT_RPLT_OUTPUT_PATH = DEFAULT_RPLT_OUTPUT_ROOT / "rare_cases_20x_rplt_report.docx"
DEFAULT_OUTPUT_ROOT = DEFAULT_PLT_OUTPUT_ROOT
DEFAULT_SCORES_DIR = DEFAULT_PLT_SCORES_DIR
DEFAULT_OUTPUT_PATH = DEFAULT_PLT_OUTPUT_PATH


@dataclass(frozen=True)
class PipelineReportConfig:
    name: str
    title_name: str
    prediction_col: str
    prediction_label: str
    suggestion_col: str
    suggestion_label: str
    primary_col: str
    differential_col: str
    summary_col: str
    ground_truth_col: str
    question_turns_col: str = ""
    source_col: str = ""
    exact_fields: tuple[tuple[str, str], ...] = ()
    repeat_columns: tuple[tuple[str, str], ...] = ()


PLT_CONFIG = PipelineReportConfig(
    name="PLT",
    title_name="PLT",
    prediction_col="predicted_esi",
    prediction_label="Predicted ESI",
    suggestion_col="suggestion_category",
    suggestion_label="Suggestion category",
    primary_col="primary_diagnosis",
    differential_col="differential_diagnoses",
    summary_col="generated_summary",
    ground_truth_col="ground_truth_esi",
    question_turns_col="assistant_question_turns",
    source_col="markdown_path",
    exact_fields=(
        ("Predicted ESI", "predicted_esi"),
        ("Suggestion category", "suggestion_category"),
        ("Generated summary", "generated_summary"),
    ),
    repeat_columns=(
        ("repeat", "Repeat"),
        ("predicted_esi", "ESI"),
        ("suggestion_category", "Suggestion"),
        ("assistant_question_turns", "Q turns"),
        ("primary_diagnosis", "Primary diagnosis"),
    ),
)

RPLT_CONFIG = PipelineReportConfig(
    name="rPLT",
    title_name="rPLT",
    prediction_col="corrected_pred",
    prediction_label="Corrected ESI",
    suggestion_col="final_patient_facing_suggestion",
    suggestion_label="Patient-facing suggestion",
    primary_col="Main Diagnosis",
    differential_col="Differential diagnosis",
    summary_col="AI generated summary",
    ground_truth_col="y_true",
    source_col="",
    exact_fields=(
        ("Corrected ESI", "corrected_pred"),
        ("Patient-facing suggestion", "final_patient_facing_suggestion"),
        ("AI generated summary", "AI generated summary"),
    ),
    repeat_columns=(
        ("repeat", "Repeat"),
        ("corrected_pred", "Corrected ESI"),
        ("final_patient_facing_suggestion", "Suggestion"),
        ("decision_source", "Source"),
        ("Main Diagnosis", "Main diagnosis"),
        ("Differential diagnosis", "Differential diagnosis"),
    ),
)


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise RuntimeError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def config_from_name(name: str) -> PipelineReportConfig:
    normalized = clean(name).lower()
    if normalized == "rplt":
        return RPLT_CONFIG
    if normalized == "plt":
        return PLT_CONFIG
    raise ValueError(f"Unsupported pipeline: {name}")


def infer_config(
    summary: dict[str, Any],
    repeat_rows: list[dict[str, str]],
    requested_pipeline: str = "auto",
) -> PipelineReportConfig:
    if requested_pipeline.lower() != "auto":
        return config_from_name(requested_pipeline)
    pipeline = clean(summary.get("pipeline"))
    if pipeline:
        return config_from_name(pipeline)
    columns = set(repeat_rows[0]) if repeat_rows else set()
    if "corrected_pred" in columns or "Main Diagnosis" in columns:
        return RPLT_CONFIG
    return PLT_CONFIG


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
    case_meta = "\n".join(
        part
        for part in [
            f"Subject ID: {subject_id}" if subject_id else "",
            f"HADM ID: {hadm_id}" if hadm_id else "",
            f"Ground Truth ESI: {ground_truth_esi}" if ground_truth_esi else "",
            f"Model: {extract_inline(text, 'Model')}" if extract_inline(text, "Model") else "",
        ]
        if part
    )
    return {
        "case_meta": case_meta,
        "transcript": extract_transcript(text),
        "summary": extract_summary(text),
    }


def parse_source_artifact(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {"case_meta": "", "transcript": "", "summary": ""}
    return parse_md(path)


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


def format_float(value: Any, digits: int = 3) -> str:
    text = clean(value)
    if not text:
        return ""
    try:
        return f"{float(text):.{digits}f}"
    except ValueError:
        return text


def format_table_cell(column: str, value: Any) -> str:
    text = clean(value)
    if column.endswith("_fraction"):
        return format_float(text, digits=2)
    if column.endswith("_cosine_mean") or column.endswith("_cosine_median"):
        return format_float(text, digits=3)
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
            text = format_table_cell(column, row_data.get(column, ""))
            if column in {"primary_diagnosis", "differential_diagnoses"} and len(text) > 140:
                text = text[:137].rstrip() + "..."
            add_multiline_text(table.rows[row_index].cells[col_index], text, font_size=font_size)


def format_fraction(value: str) -> str:
    return format_float(value, digits=2)


def format_cosine(value: str) -> str:
    return format_float(value, digits=3)


def case_score_text(
    score: dict[str, Any],
    repeat_case: list[dict[str, Any]],
    config: PipelineReportConfig,
) -> str:
    lines = [
        f"Observed repeats: {clean(score.get('n_repeats_observed'))}",
        f"Ground Truth ESI: {clean(repeat_case[0].get(config.ground_truth_col)) if repeat_case else ''}",
    ]
    for label, field in config.exact_fields:
        value = clean(score.get(f"{field}_majority_value", ""))
        if len(value) > 180:
            value = value[:177].rstrip() + "..."
        lines.append(
            f"{label}: {value} "
            f"(majority {clean(score.get(f'{field}_majority_count', ''))}/{clean(score.get('n_repeats_observed', ''))}, "
            f"fraction {format_fraction(score.get(f'{field}_majority_fraction', ''))}, "
            f"unique {clean(score.get(f'{field}_unique_count', ''))})"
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


def choose_representative_source(
    score: dict[str, Any],
    repeat_case: list[dict[str, Any]],
    config: PipelineReportConfig,
) -> Path | None:
    if not config.source_col:
        return None
    majority_esi = clean(score.get(f"{config.prediction_col}_majority_value"))
    majority_category = clean(score.get(f"{config.suggestion_col}_majority_value"))
    candidates = list(repeat_case)
    if majority_esi:
        narrowed = [row for row in candidates if clean(row.get(config.prediction_col)) == majority_esi]
        if narrowed:
            candidates = narrowed
    if majority_category:
        narrowed = [row for row in candidates if clean(row.get(config.suggestion_col)) == majority_category]
        if narrowed:
            candidates = narrowed
    candidates = sorted(candidates, key=repeat_sort_key)
    for row in candidates:
        path_text = row.get(config.source_col, "")
        path = Path(clean(path_text))
        if path.exists():
            return path
    return None


def available_columns(
    rows: list[dict[str, Any]],
    columns: tuple[tuple[str, str], ...],
) -> list[tuple[str, str]]:
    if not rows:
        return list(columns)
    available = set().union(*(row.keys() for row in rows))
    return [(column, label) for column, label in columns if column in available]


def add_case_section(
    doc: Document,
    case_number: int,
    score: dict[str, Any],
    repeat_rows: list[dict[str, Any]],
    config: PipelineReportConfig,
) -> None:
    case_key = clean(score.get("case_key"))
    repeat_case = sorted(
        [row for row in repeat_rows if clean(row.get("case_key")) == case_key],
        key=repeat_sort_key,
    )

    heading = doc.add_heading(f"Case {case_number}: {case_key}", level=2)
    heading.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

    source_path = choose_representative_source(score, repeat_case, config)
    parsed = parse_source_artifact(source_path)
    first_repeat = repeat_case[0] if repeat_case else {}
    case_meta = parsed["case_meta"] or "\n".join(
        part
        for part in [
            f"Subject ID: {clean(score.get('subject_id'))}",
            f"HADM ID: {clean(score.get('hadm_id'))}",
            f"Ground Truth ESI: {clean(first_repeat.get(config.ground_truth_col))}",
            f"Pipeline: {config.name}",
        ]
        if part and not part.endswith(": ")
    )
    majority_summary = clean(score.get(f"{config.summary_col}_majority_value"))
    rows = [
        ("Case metadata", case_meta),
        ("20x stability", case_score_text(score, repeat_case, config)),
        ("Primary DX medoid", clean(score.get("primary_dx_medoid_value"))),
        ("All DX medoid items", clean(score.get("all_dx_medoid_items"))),
        ("Majority AI generated summary", majority_summary or parsed["summary"]),
    ]
    if source_path:
        rows.insert(2, ("Representative run", str(source_path)))
        rows.insert(3, ("Representative triage chat", parsed["transcript"]))
    elif repeat_case and clean(repeat_case[0].get("Conversation log")):
        rows.insert(2, ("Representative conversation log", clean(repeat_case[0].get("Conversation log"))))
    add_key_value_table(doc, rows)

    doc.add_paragraph("Repeat-level outputs").runs[0].bold = True
    add_rows_table(
        doc,
        repeat_case,
        available_columns(repeat_case, config.repeat_columns),
    )
    doc.add_paragraph()


def add_chat_text(doc: Document, text: str, font_size: int = 9) -> None:
    for line in text.split("\n"):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        run = paragraph.add_run(line)
        run.font.size = Pt(font_size)


def add_triage_chat_appendix(
    doc: Document,
    case_scores: list[dict[str, Any]],
    repeat_rows: list[dict[str, Any]],
    config: PipelineReportConfig,
) -> None:
    if not config.source_col:
        return
    doc.add_page_break()
    title = doc.add_heading("Appendix: Triage Chat for All Repeats", level=1)
    title.runs[0].font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    doc.add_paragraph(f"Total triage chats expected: {len(case_scores)} cases x 20 repeats = {len(case_scores) * 20}")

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
            md_path = Path(clean(row.get(config.source_col)))
            chat_heading = doc.add_heading(f"Repeat {repeat}", level=3)
            chat_heading.runs[0].font.color.rgb = RGBColor(0x4F, 0x81, 0xBD)

            meta = (
                f"Subject ID: {clean(row.get('subject_id'))}; "
                f"HADM ID: {clean(row.get('hadm_id'))}; "
                f"Ground Truth ESI: {clean(row.get(config.ground_truth_col))}; "
                f"{config.prediction_label}: {clean(row.get(config.prediction_col))}; "
                f"{config.suggestion_label}: {clean(row.get(config.suggestion_col))}; "
                f"Source: {md_path}"
            )
            meta_paragraph = doc.add_paragraph()
            meta_run = meta_paragraph.add_run(meta)
            meta_run.italic = True
            meta_run.font.size = Pt(8)

            if not md_path.exists():
                missing_rows.append(f"{case_key} repeat {repeat}: {md_path}")
                add_chat_text(doc, "[Missing markdown file]", font_size=9)
                continue

            transcript = parse_md(md_path)["transcript"]
            if not transcript:
                missing_rows.append(f"{case_key} repeat {repeat}: transcript not found in {md_path}")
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


def add_overall_summary(
    doc: Document,
    summary: dict[str, Any],
    case_scores: list[dict[str, Any]],
    config: PipelineReportConfig,
) -> None:
    majority_lines = [
        f"{label}: {fmt_summary_float(summary, f'{field}_mean_majority_fraction')}"
        for label, field in config.exact_fields
    ]
    rows = [
        ("Pipeline", clean(summary.get("pipeline"))),
        ("Cases", clean(summary.get("n_cases"))),
        ("Repeat rows", clean(summary.get("n_repeat_rows"))),
        ("Repeat range", f"{clean(summary.get('repeat_min'))}-{clean(summary.get('repeat_max'))}"),
        ("Models observed", ", ".join(summary.get("models_observed") or [])),
        ("Diagnosis embedding model", ", ".join(summary.get("diagnosis_embedding_models_observed") or [])),
        (
            "Mean majority fraction",
            "\n".join(majority_lines),
        ),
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
            (f"{config.prediction_col}_majority_value", config.prediction_label),
            (f"{config.prediction_col}_majority_fraction", "ESI frac"),
            (f"{config.suggestion_col}_majority_value", "Suggestion"),
            (f"{config.suggestion_col}_majority_fraction", "Suggestion frac"),
            ("primary_dx_cosine_mean", "Primary DX Cosine"),
            ("all_dx_cosine_mean", "All DX Cosine"),
        ],
    )


def build_report(
    output_root: Path,
    scores_dir: Path,
    output_path: Path,
    requested_pipeline: str = "auto",
) -> Path:
    if Document is None:
        raise RuntimeError("python-docx is not installed in this Python environment.")

    repeat_rows = read_csv_rows(scores_dir / "repeat_level_outputs.csv")
    case_scores = read_csv_rows(scores_dir / "case_stability_scores.csv")
    summary = read_json(scores_dir / "overall_stability_summary.json")
    if not repeat_rows or not case_scores:
        raise RuntimeError(f"No stability rows found under {scores_dir}")
    config = infer_config(summary, repeat_rows, requested_pipeline)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    title = doc.add_heading(f"ED Triage Agent Benchmark - Rare Cases 20x {config.title_name} Report", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph(f"Input: {output_root}\nTotal cases: {len(case_scores)}")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    add_overall_summary(doc, summary, case_scores, config)
    doc.add_page_break()

    for index, score in enumerate(case_scores, start=1):
        print(f"[{index}/{len(case_scores)}] {clean(score.get('case_key'))}")
        add_case_section(doc, index, score, repeat_rows, config)

    if config.source_col:
        print("Adding appendix triage chats...")
        add_triage_chat_appendix(doc, case_scores, repeat_rows, config)

    doc.save(output_path)
    return output_path


def resolve_default_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    pipeline = args.pipeline.lower()
    scores_hint = str(args.scores_dir or "").lower()
    output_hint = str(args.output_root or "").lower()
    use_rplt_defaults = pipeline == "rplt" or (
        pipeline == "auto" and ("rplt" in scores_hint or "rplt" in output_hint)
    )
    if use_rplt_defaults:
        output_root = args.output_root or DEFAULT_RPLT_OUTPUT_ROOT
        scores_dir = args.scores_dir or DEFAULT_RPLT_SCORES_DIR
        output_path = args.output_path or DEFAULT_RPLT_OUTPUT_PATH
    else:
        output_root = args.output_root or DEFAULT_PLT_OUTPUT_ROOT
        scores_dir = args.scores_dir or DEFAULT_PLT_SCORES_DIR
        output_path = args.output_path or DEFAULT_PLT_OUTPUT_PATH
    return output_root, scores_dir, output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Word report from rare_cases_20x PLT or rPLT repeat outputs and stability scores."
    )
    parser.add_argument("--pipeline", choices=["auto", "PLT", "rPLT"], default="auto")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--scores-dir", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root, scores_dir, output_path = resolve_default_paths(args)
    output_path = build_report(output_root, scores_dir, output_path, requested_pipeline=args.pipeline)
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
