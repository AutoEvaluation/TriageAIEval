#!/usr/bin/env python3
"""Apply validated LLM terminology decisions to the corrected mapping draft."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_codebook(path: Path) -> dict[str, str]:
    codebook: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for line in handle:
            if not line.lstrip().startswith('"'):
                continue
            values = next(csv.reader([line], delimiter=";"))
            if len(values) >= 2:
                codebook[values[0].strip()] = values[1].strip()
    if len(codebook) != 726:
        raise ValueError(f"Expected 726 ICPC-2 codes, found {len(codebook)}")
    return codebook


def load_decisions(path: Path, codebook: dict[str, str]) -> dict[str, dict]:
    decisions: dict[str, dict] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        response = record.get("response", {})
        for decision in response.get("rows", []):
            mapping_id = str(decision.get("mapping_row_id", ""))
            selected = decision.get("selected_codes", [])
            for item in selected:
                code = str(item.get("code", ""))
                rubric = str(item.get("rubric", ""))
                if codebook.get(code) != rubric:
                    raise ValueError(
                        f"Invalid code/rubric at JSONL line {line_number}: {code}/{rubric}"
                    )
            decisions[mapping_id] = decision
    return decisions


def main(args: argparse.Namespace) -> None:
    mapping = read_csv(args.mapping)
    codebook = read_codebook(args.codebook)
    decisions = load_decisions(args.review_jsonl, codebook)
    mapping_ids = {row["mapping_row_id"] for row in mapping}
    unknown = sorted(set(decisions).difference(mapping_ids))
    if unknown:
        raise ValueError(f"LLM output contains unknown mapping IDs: {unknown[:10]}")

    output_rows: list[dict[str, object]] = []
    changed_rows: list[dict[str, object]] = []
    counts = Counter()
    for source in mapping:
        row: dict[str, object] = dict(source)
        decision = decisions.get(source["mapping_row_id"])
        if decision is None:
            counts["not_llm_reviewed"] += 1
            output_rows.append(row)
            continue

        selected = decision.get("selected_codes", [])
        codes = [item["code"] for item in selected]
        rubrics = [item["rubric"] for item in selected]
        old_codes = str(source.get("corrected_icpc2_codes", ""))
        row.update(
            {
                "corrected_icpc2_codes": "|".join(codes),
                "corrected_icpc2_rubrics": "|".join(rubrics),
                "action": decision.get("action", ""),
                "review_status": "llm_reviewed_pending_final_freeze",
                "confidence": decision.get("confidence", ""),
                "correction_method": "blinded_llm_codebook_constrained",
                "rule_id": "llm_review",
                "reason": decision.get("reason", ""),
                "prompt_version": decision.get("prompt_version", "icpc2_cleanup_prompt_v1.0"),
            }
        )
        counts["llm_reviewed"] += 1
        counts[f"action_{decision.get('action', '')}"] += 1
        counts[f"confidence_{decision.get('confidence', '')}"] += 1
        if old_codes != row["corrected_icpc2_codes"]:
            counts["code_changed_from_draft"] += 1
            changed_rows.append(row)
        output_rows.append(row)

    fields = list(mapping[0])
    write_csv(args.output, output_rows, fields)
    write_csv(args.changed_output, changed_rows, fields)
    summary = {
        "mapping_rows": len(mapping),
        "llm_decisions": len(decisions),
        "counts": dict(counts),
        "output": str(args.output),
        "changed_output": str(args.changed_output),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mapping",
        type=Path,
        default=root / "data/icpc/cc_icpc2_mapping_corrected_draft.csv",
    )
    parser.add_argument(
        "--codebook",
        type=Path,
        default=root / "data/icpc/icpc-2e-v7.0-shorttitle-csv.txt",
    )
    parser.add_argument(
        "--review-jsonl",
        type=Path,
        default=root / "outputs/mapping_review/llm_icpc2_review_raw.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "data/frozen/cc_icpc2_mapping_final.csv",
    )
    parser.add_argument(
        "--changed-output",
        type=Path,
        default=root / "outputs/mapping_review/llm_changes_from_draft.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=root / "outputs/mapping_review/apply_summary.json",
    )
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
