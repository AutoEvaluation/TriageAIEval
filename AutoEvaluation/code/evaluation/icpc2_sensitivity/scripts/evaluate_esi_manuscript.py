#!/usr/bin/env python3
"""Evaluate ESI predictions using the exact manuscript outcome definitions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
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


def parse_esi(value: str | None) -> int | None:
    try:
        parsed = int(float((value or "").strip()))
    except (TypeError, ValueError):
        return None
    return parsed if 1 <= parsed <= 5 else None


def latest_predictions(
    rows: list[dict[str, str]], key: str, prediction_column: str
) -> tuple[dict[str, int], dict[str, int]]:
    indexed: dict[str, int] = {}
    stats = Counter()
    for row in rows:
        case_key = str(row.get(key, "")).strip()
        if not case_key:
            stats["rows_without_key"] += 1
            continue
        if "status" in row and str(row.get("status", "")).strip().lower() not in {"", "completed"}:
            stats["noncompleted_rows"] += 1
            continue
        predicted = parse_esi(row.get(prediction_column))
        if predicted is None:
            stats["invalid_prediction_rows"] += 1
            continue
        if case_key in indexed:
            stats["duplicate_valid_rows_overwritten"] += 1
        indexed[case_key] = predicted
        stats["valid_rows_seen"] += 1
    return indexed, dict(stats)


def rate(count: int, denominator: int) -> float | None:
    return 100.0 * count / denominator if denominator else None


def main(args: argparse.Namespace) -> None:
    gold_rows = read_csv(args.gold)
    prediction_rows = read_csv(args.predictions)
    predictions, ingest_stats = latest_predictions(prediction_rows, args.key, args.prediction_column)

    seen_gold: set[str] = set()
    totals = Counter()
    by_true: dict[int, Counter] = defaultdict(Counter)
    confusion = Counter()
    case_rows: list[dict[str, object]] = []

    for gold in gold_rows:
        case_key = str(gold.get(args.key, "")).strip()
        if not case_key or case_key in seen_gold:
            raise ValueError(f"Missing or duplicate gold key: {case_key!r}")
        seen_gold.add(case_key)
        true_esi = parse_esi(gold.get("true_esi"))
        if true_esi is None:
            raise ValueError(f"Invalid true_esi for {case_key}")
        predicted_esi = predictions.get(case_key)

        exact = acceptable = undertriage = overtriage = 0
        status = "missing_or_invalid"
        if predicted_esi is not None:
            exact = int(predicted_esi == true_esi)
            acceptable = int(predicted_esi == true_esi or predicted_esi == true_esi - 1)
            undertriage = int(predicted_esi > true_esi)
            overtriage = int(predicted_esi < true_esi)
            status = "exact" if exact else "undertriage" if undertriage else "overtriage"
            totals["valid"] += 1
            by_true[true_esi]["valid"] += 1
            confusion[(true_esi, predicted_esi)] += 1
        else:
            totals["missing_or_invalid"] += 1
            by_true[true_esi]["missing_or_invalid"] += 1

        for metric, value in {
            "exact": exact,
            "acceptable": acceptable,
            "undertriage": undertriage,
            "overtriage": overtriage,
        }.items():
            totals[metric] += value
            by_true[true_esi][metric] += value
        totals["all_gold"] += 1
        by_true[true_esi]["all_gold"] += 1

        case_rows.append(
            {
                args.key: case_key,
                "true_esi": true_esi,
                "predicted_esi": predicted_esi if predicted_esi is not None else "",
                "status": status,
                "exact": exact,
                "acceptable": acceptable,
                "undertriage": undertriage,
                "overtriage": overtriage,
            }
        )

    if totals["exact"] + totals["undertriage"] + totals["overtriage"] != totals["valid"]:
        raise AssertionError("Exact/under/over categories do not partition valid predictions")

    extra_keys = sorted(set(predictions).difference(seen_gold))
    summary: dict[str, object] = {
        "evaluation_version": "manuscript_esi_v1",
        "definitions": {
            "exact": "predicted_esi == true_esi",
            "acceptable": "predicted_esi == true_esi or predicted_esi == true_esi - 1",
            "undertriage": "predicted_esi > true_esi",
            "overtriage": "predicted_esi < true_esi",
        },
        "gold_rows": totals["all_gold"],
        "valid_predictions": totals["valid"],
        "missing_or_invalid_predictions": totals["missing_or_invalid"],
        "extra_prediction_keys": len(extra_keys),
        "extra_prediction_key_examples": extra_keys[:10],
        "prediction_ingest": ingest_stats,
    }
    for metric in ("exact", "acceptable", "undertriage", "overtriage"):
        summary[metric] = {
            "count": totals[metric],
            "percent_all_gold": rate(totals[metric], totals["all_gold"]),
            "percent_valid": rate(totals[metric], totals["valid"]),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "esi_metrics_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "esi_case_level_results.csv", case_rows, list(case_rows[0]))

    matrix_rows: list[dict[str, object]] = []
    for true_esi in range(1, 6):
        row: dict[str, object] = {"true_esi": true_esi}
        for predicted_esi in range(1, 6):
            row[f"predicted_{predicted_esi}"] = confusion[(true_esi, predicted_esi)]
        matrix_rows.append(row)
    write_csv(args.output_dir / "esi_confusion_matrix.csv", matrix_rows, list(matrix_rows[0]))

    per_true_rows: list[dict[str, object]] = []
    for true_esi in range(1, 6):
        counts = by_true[true_esi]
        row = {
            "true_esi": true_esi,
            "all_gold": counts["all_gold"],
            "valid_predictions": counts["valid"],
            "missing_or_invalid": counts["missing_or_invalid"],
        }
        for metric in ("exact", "acceptable", "undertriage", "overtriage"):
            row[f"{metric}_count"] = counts[metric]
            row[f"{metric}_percent_valid"] = rate(counts[metric], counts["valid"])
        per_true_rows.append(row)
    write_csv(args.output_dir / "esi_metrics_by_true_level.csv", per_true_rows, list(per_true_rows[0]))
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--key", default="case_index")
    parser.add_argument("--prediction-column", default="predicted_esi")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
