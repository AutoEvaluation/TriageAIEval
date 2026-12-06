#!/usr/bin/env python3
"""Rebuild case-level ICPC-2 fields from a finalized row-level mapping."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


SOURCE_ARTIFACTS = {"", "#name?", "___", "___ ___", "unknown", "unknown-cc", "1"}


def normalize(value: str | None) -> str:
    return " ".join((value or "").strip().lower().split())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sort_key(row: dict[str, str]) -> tuple[int, int, str]:
    def integer(value: str | None) -> int:
        try:
            return int(value or "")
        except ValueError:
            return 10**9
    return integer(row.get("complaint_order")), integer(row.get("source_mapping_csv_line")), row.get("mapping_row_id", "")


def main(args: argparse.Namespace) -> None:
    cases = read_csv(args.raw_cases)
    mapping = read_csv(args.mapping)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in mapping:
        key = normalize(row.get("normalized_chief_complaint") or row.get("raw_chief_complaint"))
        if key:
            grouped[key].append(row)

    output: list[dict[str, object]] = []
    status_counts = defaultdict(int)
    for case in cases:
        key = normalize(case.get("chief_complaint"))
        codes: list[str] = []
        rubrics: list[str] = []
        row_ids: list[str] = []
        if key not in SOURCE_ARTIFACTS:
            for row in sorted(grouped.get(key, []), key=sort_key):
                row_codes = [value for value in row.get("corrected_icpc2_codes", "").split("|") if value]
                row_rubrics = [value for value in row.get("corrected_icpc2_rubrics", "").split("|") if value]
                if len(row_codes) != len(row_rubrics):
                    raise ValueError(f"Code/rubric mismatch for {row.get('mapping_row_id')}")
                for code, rubric in zip(row_codes, row_rubrics):
                    if code not in codes:
                        codes.append(code)
                        rubrics.append(rubric)
                if row_codes:
                    row_ids.append(row.get("mapping_row_id", ""))
            if not codes:
                raise ValueError(f"No finalized ICPC mapping for case_index={case.get('case_index')}, CC={key!r}")
            status = "a29_fallback" if "A29" in codes else "mapped"
        else:
            status = "missing_source_artifact"

        row: dict[str, object] = dict(case)
        row.update(
            {
                "chief_complaint_normalized": key,
                "icpc2_codes": "|".join(codes),
                "icpc2_rubrics": "|".join(rubrics),
                "icpc2_chief_complaint": "; ".join(
                    f"[{code}] {rubric}" for code, rubric in zip(codes, rubrics)
                ),
                "icpc2_code_count": len(codes),
                "icpc2_contains_a29": int("A29" in codes),
                "icpc2_mapping_status": status,
                "icpc2_mapping_row_ids": "|".join(row_ids),
                "icpc2_mapping_version": args.mapping_version,
            }
        )
        output.append(row)
        status_counts[status] += 1

    write_csv(args.output, output, list(output[0]))
    summary = {
        "mapping_version": args.mapping_version,
        "case_rows": len(output),
        "status_counts": dict(status_counts),
        "output": str(args.output),
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-cases", type=Path, default=root / "data/source/cases_10k_prepared.csv")
    parser.add_argument("--mapping", type=Path, default=root / "data/frozen/cc_icpc2_mapping_final.csv")
    parser.add_argument("--output", type=Path, default=root / "data/frozen/cases_10k_icpc2_prepared_final.csv")
    parser.add_argument("--summary", type=Path, default=root / "data/frozen/cases_10k_icpc2_prepared_final_summary.json")
    parser.add_argument("--mapping-version", default="icpc2_cleanup_llm_final_v1")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
