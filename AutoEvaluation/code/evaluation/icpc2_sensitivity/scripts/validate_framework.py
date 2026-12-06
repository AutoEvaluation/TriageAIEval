#!/usr/bin/env python3
"""Validate frozen inputs, codebook, paths, leakage controls, and secrets policy."""

from __future__ import annotations

import argparse
import os
import csv
import json
import re
from pathlib import Path


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def check(condition: bool, name: str, detail: object) -> dict[str, object]:
    return {"check": name, "status": "PASS" if condition else "FAIL", "detail": detail}


def main(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/experiment.json").read_text(encoding="utf-8"))
    results: list[dict[str, object]] = []

    raw_fields, raw = read_csv(root / "data/source/cases_10k_prepared.csv")
    icpc_fields, icpc = read_csv(root / "data/frozen/cases_10k_icpc2_prepared_draft.csv")
    gold_fields, gold = read_csv(root / "data/frozen/cases_10k_gold_key.csv")
    expected = int(config["cohort_size"])
    results.append(check(len(raw) == expected, "raw_case_rows", len(raw)))
    results.append(check(len(icpc) == expected, "icpc_case_rows", len(icpc)))
    results.append(check(len(gold) == expected, "gold_rows", len(gold)))
    results.append(check(len({row["case_index"] for row in raw}) == expected, "unique_case_index", expected))
    aligned = all(
        raw[index]["case_index"] == icpc[index]["case_index"] == gold[index]["case_index"]
        for index in range(min(len(raw), len(icpc), len(gold)))
    )
    results.append(check(aligned, "rowwise_case_alignment", aligned))

    codebook: dict[str, str] = {}
    codebook_path = root / "data/icpc/icpc-2e-v7.0-shorttitle-csv.txt"
    with codebook_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for line in handle:
            if line.lstrip().startswith('"'):
                values = next(csv.reader([line], delimiter=";"))
                if len(values) >= 2:
                    codebook[values[0].strip()] = values[1].strip()
    results.append(check(len(codebook) == 726, "official_codebook_rows", len(codebook)))
    invalid_codes = sorted(
        {
            code
            for row in icpc
            for code in row.get("icpc2_codes", "").split("|")
            if code and code not in codebook
        }
    )
    results.append(check(not invalid_codes, "case_codes_in_codebook", invalid_codes[:10]))

    analysis_dir = root / "data/analysis"
    if analysis_dir.exists():
        for filename in ("cases_10k_raw_cc_input.csv", "cases_10k_icpc2_input.csv"):
            path = analysis_dir / filename
            if path.exists():
                fields, rows = read_csv(path)
                results.append(check("true_esi" not in fields, f"no_gold_leakage_{filename}", fields))
                results.append(check(len(rows) == expected, f"row_count_{filename}", len(rows)))

    if not args.skip_external:
        for name, value in config["remote_dependencies"].items():
            path = Path(os.path.expandvars(value))
            results.append(check(path.exists(), f"external_path_{name}", str(path)))

    forbidden_patterns = [
        re.compile(r"OPENAI_API_KEY\s*=\s*[^\s\"']+"),
        re.compile(r"(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])", re.IGNORECASE),
    ]
    secret_hits: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".json", ".txt", ".csv", ""}:
            continue
        if path.stat().st_size > 2_000_000:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(pattern.search(text) for pattern in forbidden_patterns):
            secret_hits.append(str(path.relative_to(root)))
    results.append(check(not secret_hits, "no_api_keys_persisted", secret_hits))

    failures = [row for row in results if row["status"] == "FAIL"]
    report = {"framework_validation": "PASS" if not failures else "FAIL", "checks": results}
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-external", action="store_true")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
