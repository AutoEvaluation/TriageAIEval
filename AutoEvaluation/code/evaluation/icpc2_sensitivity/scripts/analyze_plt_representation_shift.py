#!/usr/bin/env python3
"""Describe case-level ESI shifts from raw chief complaint to ICPC-2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ("exact", "acceptable", "undertriage", "overtriage")


def predictions(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"case_index": str})
    if "status" in frame.columns:
        status = frame["status"].fillna("").astype(str).str.lower()
        frame = frame[(status == "") | (status == "completed")].copy()
    frame["predicted_esi"] = pd.to_numeric(frame["predicted_esi"], errors="coerce")
    frame = frame[frame["predicted_esi"].between(1, 5)].copy()
    frame = frame.drop_duplicates("case_index", keep="last")
    return frame[["case_index", "predicted_esi"]].rename(
        columns={"predicted_esi": f"{label}_predicted_esi"}
    )


def add_metrics(frame: pd.DataFrame, prefix: str) -> None:
    true = frame["true_esi"]
    pred = frame[f"{prefix}_predicted_esi"]
    frame[f"{prefix}_exact"] = pred == true
    frame[f"{prefix}_acceptable"] = (pred == true) | (pred == true - 1)
    frame[f"{prefix}_undertriage"] = pred > true
    frame[f"{prefix}_overtriage"] = pred < true


def metric_row(group: pd.DataFrame, label: object) -> dict[str, object]:
    row: dict[str, object] = {"group": label, "n": len(group)}
    for metric in METRICS:
        baseline = 100.0 * group[f"baseline_{metric}"].mean()
        icpc = 100.0 * group[f"icpc2_{metric}"].mean()
        row[f"baseline_{metric}_percent"] = baseline
        row[f"icpc2_{metric}_percent"] = icpc
        row[f"difference_{metric}_pp"] = icpc - baseline
    return row


def main(args: argparse.Namespace) -> None:
    gold = pd.read_csv(args.gold, dtype={"case_index": str})[["case_index", "true_esi"]]
    gold["true_esi"] = pd.to_numeric(gold["true_esi"], errors="raise").astype(int)
    raw = pd.read_csv(
        args.raw_cases,
        dtype={"case_index": str},
        usecols=["case_index", "chief_complaint"],
    ).rename(columns={"chief_complaint": "raw_chief_complaint"})
    icpc_input = pd.read_csv(
        args.icpc_input,
        dtype={"case_index": str},
        usecols=[
            "case_index",
            "chief_complaint",
            "chief_complaint_status",
            "icpc2_codes",
        ],
    ).rename(columns={"chief_complaint": "icpc2_chief_complaint"})
    frame = (
        gold.merge(raw, on="case_index", validate="one_to_one")
        .merge(icpc_input, on="case_index", validate="one_to_one")
        .merge(predictions(args.baseline, "baseline"), on="case_index", validate="one_to_one")
        .merge(predictions(args.icpc2, "icpc2"), on="case_index", validate="one_to_one")
    )
    frame["baseline_predicted_esi"] = frame["baseline_predicted_esi"].astype(int)
    frame["icpc2_predicted_esi"] = frame["icpc2_predicted_esi"].astype(int)
    add_metrics(frame, "baseline")
    add_metrics(frame, "icpc2")
    frame["baseline_error"] = frame["baseline_predicted_esi"] - frame["true_esi"]
    frame["icpc2_error"] = frame["icpc2_predicted_esi"] - frame["true_esi"]
    frame["prediction_shift"] = frame["icpc2_predicted_esi"] - frame["baseline_predicted_esi"]
    frame["shift_direction"] = np.select(
        [frame["prediction_shift"] > 0, frame["prediction_shift"] < 0],
        ["less_urgent", "more_urgent"],
        default="unchanged",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "case_level_shift_analysis.csv", index=False)

    per_true = pd.DataFrame(
        [metric_row(group, true_esi) for true_esi, group in frame.groupby("true_esi")]
    ).rename(columns={"group": "true_esi"})
    per_true.to_csv(args.output_dir / "metrics_by_true_esi_comparison.csv", index=False)

    per_status = pd.DataFrame(
        [metric_row(group, status) for status, group in frame.groupby("chief_complaint_status")]
    ).rename(columns={"group": "chief_complaint_status"})
    per_status.to_csv(args.output_dir / "metrics_by_mapping_status.csv", index=False)

    transition = (
        frame.groupby(["true_esi", "baseline_predicted_esi", "icpc2_predicted_esi"])
        .size()
        .rename("n")
        .reset_index()
    )
    transition.to_csv(args.output_dir / "prediction_transition_by_true_esi.csv", index=False)

    top_raw = (
        frame[(frame["baseline_predicted_esi"] == 2) & (frame["icpc2_predicted_esi"] == 3)]
        .groupby(["raw_chief_complaint", "icpc2_chief_complaint", "true_esi"], dropna=False)
        .size()
        .rename("n")
        .reset_index()
        .sort_values("n", ascending=False)
    )
    top_raw.head(100).to_csv(args.output_dir / "top_raw_cc_for_prediction_2_to_3.csv", index=False)

    exploded = frame.assign(
        icpc2_code=frame["icpc2_codes"].fillna("").astype(str).str.split("|")
    ).explode("icpc2_code")
    exploded = exploded[exploded["icpc2_code"].astype(str).str.len() > 0].copy()
    code_rows: list[dict[str, object]] = []
    for code, group in exploded.groupby("icpc2_code"):
        if len(group) < args.minimum_code_n:
            continue
        row = metric_row(group, code)
        row["less_urgent_shift_percent"] = 100.0 * (group["prediction_shift"] > 0).mean()
        row["unchanged_prediction_percent"] = 100.0 * (group["prediction_shift"] == 0).mean()
        code_rows.append(row)
    code_table = pd.DataFrame(code_rows).rename(columns={"group": "icpc2_code"})
    code_table = code_table.sort_values(
        ["difference_undertriage_pp", "n"], ascending=[False, False]
    )
    code_table.to_csv(args.output_dir / "metrics_by_icpc2_code.csv", index=False)

    baseline_distribution = frame["baseline_predicted_esi"].value_counts().sort_index()
    icpc_distribution = frame["icpc2_predicted_esi"].value_counts().sort_index()
    shifts = frame["shift_direction"].value_counts()
    summary = {
        "n": len(frame),
        "prediction_distribution": {
            "baseline": {str(k): int(v) for k, v in baseline_distribution.items()},
            "icpc2": {str(k): int(v) for k, v in icpc_distribution.items()},
        },
        "shift_direction": {str(k): int(v) for k, v in shifts.items()},
        "shift_direction_percent": {
            str(k): 100.0 * int(v) / len(frame) for k, v in shifts.items()
        },
        "mean_absolute_error": {
            "baseline": float(frame["baseline_error"].abs().mean()),
            "icpc2": float(frame["icpc2_error"].abs().mean()),
        },
        "mean_signed_error_predicted_minus_true": {
            "baseline": float(frame["baseline_error"].mean()),
            "icpc2": float(frame["icpc2_error"].mean()),
        },
        "new_undertriage_cases": int((~frame["baseline_undertriage"] & frame["icpc2_undertriage"]).sum()),
        "resolved_undertriage_cases": int((frame["baseline_undertriage"] & ~frame["icpc2_undertriage"]).sum()),
        "new_overtriage_cases": int((~frame["baseline_overtriage"] & frame["icpc2_overtriage"]).sum()),
        "resolved_overtriage_cases": int((frame["baseline_overtriage"] & ~frame["icpc2_overtriage"]).sum()),
    }
    (args.output_dir / "shift_analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=root / "data/analysis/cases_10k_gold_key.csv")
    parser.add_argument("--raw-cases", type=Path, default=root / "data/source/cases_10k_prepared.csv")
    parser.add_argument("--icpc-input", type=Path, default=root / "data/analysis/cases_10k_icpc2_input.csv")
    parser.add_argument("--baseline", type=Path, default=root / "data/historical/plt_predictions.csv")
    parser.add_argument("--icpc2", type=Path, default=root / "outputs/plt_icpc2/primary/predictions.csv")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "outputs/plt_historical_vs_icpc2_comparison/shift_analysis",
    )
    parser.add_argument("--minimum-code-n", type=int, default=30)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
