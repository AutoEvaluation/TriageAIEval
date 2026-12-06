#!/usr/bin/env python3
"""Build blinded raw-CC and ICPC-2 inputs for the 10,030-case PLT run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


MODEL_FIELDS = [
    "case_index",
    "source_row_number",
    "subject_id",
    "hadm_id",
    "age",
    "gender",
    "pain_score",
    "chief_complaint",
    "hpi",
    "past_medical_history",
    "past_surgical_history",
]

SOURCE_ARTIFACTS = {
    "",
    "#name?",
    "___",
    "___ ___",
    "unknown",
    "unknown-cc",
    "1",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value: str | None) -> str:
    return " ".join((value or "").strip().lower().split())


def assert_same_cases(raw_rows: list[dict[str, str]], icpc_rows: list[dict[str, str]]) -> None:
    if len(raw_rows) != len(icpc_rows):
        raise ValueError(f"Row-count mismatch: raw={len(raw_rows)} ICPC={len(icpc_rows)}")
    for index, (raw, icpc) in enumerate(zip(raw_rows, icpc_rows)):
        for key in ("case_index", "subject_id", "hadm_id"):
            if str(raw.get(key, "")) != str(icpc.get(key, "")):
                raise ValueError(
                    f"Case-order mismatch at row {index}, key={key}: "
                    f"raw={raw.get(key)!r}, ICPC={icpc.get(key)!r}"
                )


def model_row(source: dict[str, str], complaint: str) -> dict[str, str]:
    row = {field: source.get(field, "") for field in MODEL_FIELDS}
    row["chief_complaint"] = complaint
    return row


def main(args: argparse.Namespace) -> None:
    raw_rows = read_csv(args.raw_cases)
    icpc_rows = read_csv(args.icpc_cases)
    assert_same_cases(raw_rows, icpc_rows)
    if len(raw_rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} rows, found {len(raw_rows)}")

    control_rows: list[dict[str, object]] = []
    treatment_rows: list[dict[str, object]] = []
    gold_rows: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()

    for raw, icpc in zip(raw_rows, icpc_rows):
        control = model_row(raw, raw.get("chief_complaint", "") or "Not provided.")
        control.update({"representation": "raw_chief_complaint", "chief_complaint_status": "observed"})
        control_rows.append(control)

        normalized_raw = clean(icpc.get("chief_complaint"))
        if normalized_raw in SOURCE_ARTIFACTS:
            complaint = "Not provided."
            status = "missing_source_artifact"
            codes = ""
        else:
            complaint = icpc.get("icpc2_chief_complaint", "").strip()
            if not complaint:
                raise ValueError(f"Missing ICPC representation for case_index={raw.get('case_index')}")
            status = "a29_fallback" if icpc.get("icpc2_contains_a29") == "1" else "mapped"
            codes = icpc.get("icpc2_codes", "")
        treatment = model_row(raw, complaint)
        treatment.update(
            {
                "representation": "icpc2_code_plus_official_rubric",
                "chief_complaint_status": status,
                "icpc2_codes": codes,
                "icpc2_mapping_version": icpc.get("icpc2_mapping_version", ""),
            }
        )
        treatment_rows.append(treatment)
        status_counts[status] += 1

        gold_rows.append(
            {
                "case_index": raw.get("case_index", ""),
                "subject_id": raw.get("subject_id", ""),
                "hadm_id": raw.get("hadm_id", ""),
                "true_esi": raw.get("true_esi", ""),
            }
        )

    control_fields = MODEL_FIELDS + ["representation", "chief_complaint_status"]
    treatment_fields = MODEL_FIELDS + [
        "representation",
        "chief_complaint_status",
        "icpc2_codes",
        "icpc2_mapping_version",
    ]
    write_csv(args.output_dir / "cases_10k_raw_cc_input.csv", control_rows, control_fields)
    write_csv(args.output_dir / "cases_10k_icpc2_input.csv", treatment_rows, treatment_fields)
    write_csv(
        args.output_dir / "cases_10k_gold_key.csv",
        gold_rows,
        ["case_index", "subject_id", "hadm_id", "true_esi"],
    )

    if any("true_esi" in row for row in control_rows + treatment_rows):
        raise AssertionError("Gold-label leakage detected in model input")

    manifest = {
        "experiment_input_version": "icpc2_resubmission_input_v1",
        "n_rows": len(raw_rows),
        "chief_complaint_status_counts": dict(status_counts),
        "source_sha256": {
            str(args.raw_cases): sha256(args.raw_cases),
            str(args.icpc_cases): sha256(args.icpc_cases),
        },
        "output_sha256": {
            path.name: sha256(path)
            for path in [
                args.output_dir / "cases_10k_raw_cc_input.csv",
                args.output_dir / "cases_10k_icpc2_input.csv",
                args.output_dir / "cases_10k_gold_key.csv",
            ]
        },
        "leakage_check": "PASS",
    }
    (args.output_dir / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cases", type=Path, default=root / "data/source/cases_10k_prepared.csv")
    parser.add_argument(
        "--icpc-cases",
        type=Path,
        default=root / "data/frozen/cases_10k_icpc2_prepared_draft.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=root / "data/analysis")
    parser.add_argument("--expected-rows", type=int, default=10030)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
