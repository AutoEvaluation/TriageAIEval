#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_COHORT = Path(
    os.environ.get(
        "TRIAGE_RAW_10K_COHORT",
        PROJECT_DIR / "data" / "cohort_10k.csv",
    )
).expanduser()
DEFAULT_OUT_CSV = PROJECT_DIR / "data" / "cases_10k_prepared.csv"


TRUNCATION_MARKERS = (
    "\n\nIn the ED,",
    "\n\n- Exam notable for:",
    "\n\n- Imaging notable for:",
    "\n\n- Patient was given:",
    "\n\n- Consults:",
    "\n\nOn arrival to the floor,",
)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_esi(value: Any, *, row_number: int) -> str:
    text = clean_text(value)
    if text.endswith(".0"):
        text = text[:-2]
    if text not in {"1", "2", "3", "4", "5"}:
        raise ValueError(f"Invalid acuity/ESI value at source row {row_number}: {value!r}")
    return text


def truncate_hpi_for_benchmark(hpi: str) -> str:
    text = clean_text(hpi)
    if not text:
        return ""
    stop = len(text)
    for marker in TRUNCATION_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            stop = min(stop, idx)
    return text[:stop].strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the raw 10k ED triage cohort for direct ESI benchmarking. "
            "The raw file is not modified."
        )
    )
    parser.add_argument("--raw-cohort", type=Path, default=DEFAULT_RAW_COHORT)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument(
        "--include-ed-course",
        action="store_true",
        help=(
            "Keep the full HPI text, including ED course markers. By default, "
            "HPI is truncated like the original patient-simulator context."
        ),
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.raw_cohort.exists():
        raise SystemExit(f"Raw cohort not found: {args.raw_cohort}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_csv.with_suffix(".summary.json")

    fieldnames = [
        "case_index",
        "source_row_number",
        "subject_id",
        "hadm_id",
        "true_esi",
        "age",
        "gender",
        "pain_score",
        "chief_complaint",
        "hpi",
        "past_medical_history",
        "past_surgical_history",
    ]

    acuity_counts: Counter[str] = Counter()
    subject_hadm_counts: Counter[tuple[str, str]] = Counter()
    rows_written = 0

    with args.raw_cohort.open("r", encoding="utf-8", newline="") as src, args.out_csv.open(
        "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.DictReader(src)
        required = {
            "subject_id",
            "hadm_id",
            "age",
            "gender",
            "pain",
            "acuity",
            "chiefcomplaint",
            "hpi",
            "pmhx",
            "pshx",
        }
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise SystemExit(f"Raw cohort missing required columns: {missing}")

        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()

        for case_index, row in enumerate(reader):
            if args.limit is not None and rows_written >= args.limit:
                break

            source_row_number = case_index + 2
            true_esi = normalize_esi(row.get("acuity"), row_number=source_row_number)
            hpi = clean_text(row.get("hpi"))
            if not args.include_ed_course:
                hpi = truncate_hpi_for_benchmark(hpi)

            out_row = {
                "case_index": str(case_index),
                "source_row_number": str(source_row_number),
                "subject_id": clean_text(row.get("subject_id")),
                "hadm_id": clean_text(row.get("hadm_id")),
                "true_esi": true_esi,
                "age": clean_text(row.get("age")),
                "gender": clean_text(row.get("gender")),
                "pain_score": clean_text(row.get("pain")),
                "chief_complaint": clean_text(row.get("chiefcomplaint")),
                "hpi": hpi,
                "past_medical_history": clean_text(row.get("pmhx")),
                "past_surgical_history": clean_text(row.get("pshx")),
            }
            writer.writerow(out_row)

            rows_written += 1
            acuity_counts[true_esi] += 1
            subject_hadm_counts[(out_row["subject_id"], out_row["hadm_id"])] += 1

    duplicate_pairs = {
        f"{subject_id}|{hadm_id}": count
        for (subject_id, hadm_id), count in subject_hadm_counts.items()
        if count > 1
    }
    summary = {
        "raw_cohort": str(args.raw_cohort),
        "output_csv": str(args.out_csv),
        "rows_written": rows_written,
        "hpi_truncated_to_patient_visible_context": not args.include_ed_course,
        "true_esi_distribution": dict(sorted(acuity_counts.items())),
        "duplicate_subject_hadm_pairs": len(duplicate_pairs),
        "duplicate_subject_hadm_pair_examples": dict(list(sorted(duplicate_pairs.items()))[:10]),
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print(f"Wrote prepared cases: {args.out_csv}")
    print(f"Wrote summary: {summary_path}")
    print(f"Rows: {rows_written}")
    print(f"True ESI distribution: {dict(sorted(acuity_counts.items()))}")
    if duplicate_pairs:
        print(
            "Note: duplicate subject_id/hadm_id pairs exist; case_index is used "
            "as the stable evaluation key."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
