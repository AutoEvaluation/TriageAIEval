#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_PREDICTIONS = PROJECT_DIR / "outputs" / "predictions" / "agent_no_pain_race" / "predictions.csv"
DEFAULT_OUT_ROOT = PROJECT_DIR / "outputs" / "evaluations"
DEFAULT_LABELS = [1, 2, 3, 4, 5]
DEFAULT_CUTOFFS = [1, 2, 3, 4]
DEFAULT_BINARY_OVR_CLASSES = [1, 2, 3, 4, 5]
BINARY_OVR_METRICS = ["Accuracy", "AUROC", "AUPRC", "Sensitivity", "Specificity"]


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_int(value: Any, *, label: str) -> int:
    text = clean_text(value)
    if text.endswith(".0"):
        text = text[:-2]
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {label}: {value!r}") from exc


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_float(value: Any) -> float | None:
    text = clean_text(value)
    if not text:
        return None
    try:
        out = float(text)
    except ValueError:
        return None
    if math.isnan(out):
        return None
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate no-pain-race Agent predicted ESI. Default truth is raw "
            "5-class true_esi."
        )
    )
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--truth-col", default="true_esi")
    parser.add_argument("--prediction-col", default="predicted_esi")
    parser.add_argument("--labels", default="1,2,3,4,5")
    parser.add_argument("--cutoffs", default="1,2,3,4")
    parser.add_argument(
        "--binary-classes",
        default="1,2,3,4,5",
        help="Comma-separated ESI classes for Binary OvR metrics. Default: 1,2,3,4,5",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Bootstrap replicates for Binary OvR SD. Use 0 to disable SD.",
    )
    parser.add_argument("--seed", type=int, default=20260506)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Predictions file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{key: clean_text(value) for key, value in row.items()} for row in reader]


def load_eval_rows(
    path: Path,
    *,
    truth_col: str,
    prediction_col: str,
    labels: list[int],
) -> list[dict[str, Any]]:
    raw_rows = read_rows(path)
    rows: list[dict[str, Any]] = []
    skipped = 0
    label_set = set(labels)

    for raw in raw_rows:
        try:
            true_esi = parse_int(raw.get(truth_col), label=truth_col)
            pred_esi = parse_int(raw.get(prediction_col), label=prediction_col)
        except ValueError:
            skipped += 1
            continue
        if true_esi not in label_set or pred_esi not in label_set:
            skipped += 1
            continue
        eval_row = {
            "case_index": clean_text(raw.get("case_index")),
            "subject_id": clean_text(raw.get("subject_id")),
            "hadm_id": clean_text(raw.get("hadm_id")),
            "true_esi": true_esi,
            "predicted_esi": pred_esi,
            "true_esi_raw": clean_text(raw.get("true_esi")),
            "prediction_model": clean_text(raw.get("prediction_model")),
            "baseline_pred": clean_text(raw.get("baseline_pred")),
            "corrected_expected_esi": clean_text(raw.get("corrected_expected_esi")),
            "predicted_residual": clean_text(raw.get("predicted_residual")),
        }
        for class_label in labels:
            score, source = score_for_class(raw, class_label, pred_esi)
            eval_row[f"score_esi_{class_label}"] = score
            eval_row[f"score_source_esi_{class_label}"] = source
        rows.append(eval_row)

    if not rows:
        raise SystemExit(
            f"No evaluable rows found in {path}. Skipped rows: {skipped}. "
            f"truth_col={truth_col}, prediction_col={prediction_col}, labels={labels}"
        )
    return rows


def score_for_class(raw: dict[str, str], class_label: int, predicted_esi: int) -> tuple[float, str]:
    for col in (
        f"corrA_prob_class_{class_label}",
        f"corrB_prob_class_{class_label}",
        f"baseline_prob_class_{class_label}",
    ):
        value = parse_float(raw.get(col))
        if value is not None:
            return value, col
    return (1.0 if predicted_esi == class_label else 0.0), "hard_prediction_match"


def auc_from_scores(y_true_binary: list[int], scores: list[float]) -> float:
    n = len(y_true_binary)
    n_pos = sum(y_true_binary)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan

    ranked = sorted(zip(scores, y_true_binary), key=lambda item: item[0])
    rank = 1
    idx = 0
    sum_pos_ranks = 0.0

    while idx < n:
        next_idx = idx + 1
        while next_idx < n and ranked[next_idx][0] == ranked[idx][0]:
            next_idx += 1
        group_size = next_idx - idx
        avg_rank = (rank + rank + group_size - 1) / 2.0
        pos_in_group = sum(label for _, label in ranked[idx:next_idx])
        sum_pos_ranks += avg_rank * pos_in_group
        rank += group_size
        idx = next_idx

    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auprc_from_scores(y_true_binary: list[int], scores: list[float]) -> float:
    n_pos = sum(y_true_binary)
    if n_pos == 0:
        return math.nan

    pairs = sorted(zip(scores, y_true_binary), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    idx = 0
    ap = 0.0

    while idx < len(pairs):
        next_idx = idx + 1
        while next_idx < len(pairs) and pairs[next_idx][0] == pairs[idx][0]:
            next_idx += 1

        group = pairs[idx:next_idx]
        group_pos = sum(label for _, label in group)
        group_neg = len(group) - group_pos
        tp += group_pos
        fp += group_neg

        if group_pos:
            precision = tp / (tp + fp)
            recall_increment = group_pos / n_pos
            ap += precision * recall_increment

        idx = next_idx

    return ap


def binary_ovr_metrics_for_class(rows: list[dict[str, Any]], class_label: int) -> dict[str, Any]:
    y_true = [1 if row["true_esi"] == class_label else 0 for row in rows]
    y_pred = [1 if row["predicted_esi"] == class_label else 0 for row in rows]
    scores = [float(row[f"score_esi_{class_label}"]) for row in rows]

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    n = len(rows)

    return {
        "Accuracy": (tp + tn) / n if n else math.nan,
        "AUROC": auc_from_scores(y_true, scores),
        "AUPRC": auprc_from_scores(y_true, scores),
        "Sensitivity": tp / (tp + fn) if tp + fn else math.nan,
        "Specificity": tn / (tn + fp) if tn + fp else math.nan,
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
        "N": n,
        "Positive N": sum(y_true),
        "Negative N": n - sum(y_true),
        "Score Source": score_source_summary(rows, class_label),
    }


def score_source_summary(rows: list[dict[str, Any]], class_label: int) -> str:
    sources = sorted({clean_text(row.get(f"score_source_esi_{class_label}")) for row in rows})
    return " | ".join(source for source in sources if source)


def binary_ovr_metric_rows(
    rows: list[dict[str, Any]],
    *,
    binary_classes: list[int],
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    point = {
        class_label: binary_ovr_metrics_for_class(rows, class_label)
        for class_label in binary_classes
    }
    sd_values: dict[tuple[int, str], float] = {
        (class_label, metric): math.nan
        for class_label in binary_classes
        for metric in BINARY_OVR_METRICS
    }

    if n_boot > 0:
        rng = random.Random(seed)
        n = len(rows)
        boot_values: dict[tuple[int, str], list[float]] = {
            (class_label, metric): []
            for class_label in binary_classes
            for metric in BINARY_OVR_METRICS
        }
        for _ in range(n_boot):
            sample = [rows[rng.randrange(n)] for _ in range(n)]
            for class_label in binary_classes:
                metrics = binary_ovr_metrics_for_class(sample, class_label)
                for metric in BINARY_OVR_METRICS:
                    value = metrics[metric]
                    if not math.isnan(value):
                        boot_values[(class_label, metric)].append(value)

        for key, values in boot_values.items():
            sd_values[key] = pstdev(values) if len(values) > 1 else math.nan

    out = []
    for class_label in binary_classes:
        metrics = point[class_label]
        for metric in BINARY_OVR_METRICS:
            out.append(
                {
                    "Comparison": f"ESI {class_label} vs rest",
                    "Class": class_label,
                    "Metric": metric,
                    "Estimate": metrics[metric],
                    "SD": sd_values[(class_label, metric)],
                    "N": metrics["N"],
                    "Positive N": metrics["Positive N"],
                    "Negative N": metrics["Negative N"],
                    "TP": metrics["TP"],
                    "FN": metrics["FN"],
                    "TN": metrics["TN"],
                    "FP": metrics["FP"],
                    "Score Source": metrics["Score Source"],
                    "Bootstrap Replicates": n_boot,
                }
            )
    return out


def multiclass_metric_rows(rows: list[dict[str, Any]], labels: list[int]) -> list[dict[str, Any]]:
    n = len(rows)
    accuracy = (
        sum(1 for row in rows if row["true_esi"] == row["predicted_esi"]) / n
        if n
        else math.nan
    )

    auc_rows = []
    for label in labels:
        y_true = [1 if row["true_esi"] == label else 0 for row in rows]
        scores = [float(row[f"score_esi_{label}"]) for row in rows]
        support = sum(y_true)
        auc_rows.append(
            {
                "label": label,
                "support": support,
                "auc": auc_from_scores(y_true, scores),
            }
        )

    valid_auc_rows = [row for row in auc_rows if not math.isnan(row["auc"])]
    macro_auc = mean([row["auc"] for row in valid_auc_rows]) if valid_auc_rows else math.nan
    support_sum = sum(row["support"] for row in valid_auc_rows)
    weighted_auc = (
        sum(row["auc"] * row["support"] for row in valid_auc_rows) / support_sum
        if support_sum
        else math.nan
    )
    score_sources = " ; ".join(
        f"ESI {label}: {score_source_summary(rows, label)}" for label in labels
    )

    return [
        {"Metric": "Accuracy", "Estimate": accuracy, "Score Source": "hard predicted_esi"},
        {"Metric": "Macro AUROC", "Estimate": macro_auc, "Score Source": score_sources},
        {"Metric": "Weighted AUROC", "Estimate": weighted_auc, "Score Source": score_sources},
    ]


def binary_metrics_at_cutoff(true_esi: list[int], pred_esi: list[int], cutoff: int) -> dict[str, Any]:
    y_true = [1 if value <= cutoff else 0 for value in true_esi]
    y_pred = [1 if value <= cutoff else 0 for value in pred_esi]
    scores = [-float(value) for value in pred_esi]

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)

    return {
        "AUC": auc_from_scores(y_true, scores),
        "Sensitivity": tp / (tp + fn) if tp + fn else math.nan,
        "Specificity": tn / (tn + fp) if tn + fp else math.nan,
        "PPV": tp / (tp + fp) if tp + fp else math.nan,
        "NPV": tn / (tn + fn) if tn + fn else math.nan,
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
    }


def threshold_metric_rows(rows: list[dict[str, Any]], cutoffs: list[int]) -> list[dict[str, Any]]:
    true = [row["true_esi"] for row in rows]
    pred = [row["predicted_esi"] for row in rows]
    out = []
    for cutoff in cutoffs:
        metrics = binary_metrics_at_cutoff(true, pred, cutoff)
        for metric in ["AUC", "Sensitivity", "Specificity", "PPV", "NPV"]:
            out.append(
                {
                    "Cutoff": cutoff,
                    "Cutoff Label": f"ESI <= {cutoff}",
                    "Metric": metric,
                    "Estimate": metrics[metric],
                    "TP": metrics["TP"],
                    "FN": metrics["FN"],
                    "TN": metrics["TN"],
                    "FP": metrics["FP"],
                }
            )
    return out


def confusion_matrix_rows(rows: list[dict[str, Any]], labels: list[int]) -> list[dict[str, Any]]:
    counts = Counter((row["true_esi"], row["predicted_esi"]) for row in rows)
    out = []
    for true_label in labels:
        item = {"true_esi": true_label}
        for pred_label in labels:
            item[f"predicted_esi_{pred_label}"] = counts[(true_label, pred_label)]
        out.append(item)
    return out


def under_over_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    diffs = [row["predicted_esi"] - row["true_esi"] for row in rows]
    n = len(diffs)
    definitions = [
        ("Exact match", lambda diff: diff == 0),
        ("Any mis-triage", lambda diff: diff != 0),
        ("Under-triage overall", lambda diff: diff > 0),
        ("Under-triage by 1 level", lambda diff: diff == 1),
        ("Under-triage by >=2 levels", lambda diff: diff >= 2),
        ("Over-triage overall", lambda diff: diff < 0),
        ("Over-triage by 1 level", lambda diff: diff == -1),
        ("Over-triage by >=2 levels", lambda diff: diff <= -2),
    ]
    out = []
    for outcome, predicate in definitions:
        count = sum(1 for diff in diffs if predicate(diff))
        out.append(
            {
                "Outcome": outcome,
                "n": count,
                "pct": round(100.0 * count / n, 3) if n else math.nan,
            }
        )
    return out


def ordinal_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    diffs = [row["predicted_esi"] - row["true_esi"] for row in rows]
    abs_diffs = [abs(diff) for diff in diffs]
    n = len(rows)
    exact = sum(1 for diff in diffs if diff == 0)
    within_one = sum(1 for diff in abs_diffs if diff <= 1)
    return {
        "n_evaluated": n,
        "exact_match_n": exact,
        "exact_match_rate": exact / n if n else math.nan,
        "within_1_level_n": within_one,
        "within_1_level_rate": within_one / n if n else math.nan,
        "mean_absolute_error": mean(abs_diffs) if abs_diffs else math.nan,
        "mean_signed_error_pred_minus_true": mean(diffs) if diffs else math.nan,
        "true_esi_distribution": dict(sorted(Counter(row["true_esi"] for row in rows).items())),
        "predicted_esi_distribution": dict(
            sorted(Counter(row["predicted_esi"] for row in rows).items())
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def make_out_dir(args: argparse.Namespace) -> Path:
    if args.out_dir:
        return args.out_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return args.out_root / f"agent_esi_evaluation_{timestamp}"


def main() -> int:
    args = parse_args()
    labels = parse_int_list(args.labels)
    cutoffs = parse_int_list(args.cutoffs)
    binary_classes = parse_int_list(args.binary_classes)
    rows = load_eval_rows(
        args.predictions,
        truth_col=args.truth_col,
        prediction_col=args.prediction_col,
        labels=labels,
    )

    out_dir = make_out_dir(args)
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        table_dir / "merged_evaluation_dataset.csv",
        rows,
        [
            "case_index",
            "subject_id",
            "hadm_id",
            "true_esi_raw",
            "true_esi",
            "predicted_esi",
            "prediction_model",
            "baseline_pred",
            "corrected_expected_esi",
            "predicted_residual",
        ],
    )
    write_csv(
        table_dir / "threshold_metric_point_estimates.csv",
        threshold_metric_rows(rows, cutoffs),
        ["Cutoff", "Cutoff Label", "Metric", "Estimate", "TP", "FN", "TN", "FP"],
    )
    write_csv(
        table_dir / "Table_1_binary_ovr_metrics_comparison.csv",
        binary_ovr_metric_rows(
            rows,
            binary_classes=binary_classes,
            n_boot=args.n_boot,
            seed=args.seed,
        ),
        [
            "Comparison",
            "Class",
            "Metric",
            "Estimate",
            "SD",
            "N",
            "Positive N",
            "Negative N",
            "TP",
            "FN",
            "TN",
            "FP",
            "Score Source",
            "Bootstrap Replicates",
        ],
    )
    write_csv(
        table_dir / "Table_2_multiclass_metrics_comparison.csv",
        multiclass_metric_rows(rows, labels),
        ["Metric", "Estimate", "Score Source"],
    )
    write_csv(
        table_dir / "Table_3_under_over_triage.csv",
        under_over_rows(rows),
        ["Outcome", "n", "pct"],
    )
    write_csv(
        table_dir / "Table_4_confusion_matrix.csv",
        confusion_matrix_rows(rows, labels),
        ["true_esi", *[f"predicted_esi_{label}" for label in labels]],
    )

    summary = ordinal_summary(rows)
    summary.update(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "predictions_csv": str(args.predictions),
            "output_dir": str(out_dir),
            "truth_col": args.truth_col,
            "prediction_col": args.prediction_col,
            "labels": labels,
            "cutoffs": cutoffs,
            "binary_ovr_classes": binary_classes,
            "binary_ovr_metrics": BINARY_OVR_METRICS,
            "bootstrap_replicates_for_binary_ovr_sd": args.n_boot,
            "seed": args.seed,
            "agent_variant": "no_pain_race",
            "note": (
                "Default evaluation uses raw 5-class truth: original ESI 4 and 5 "
                "are evaluated separately."
            ),
        }
    )
    with (out_dir / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print(f"Evaluated rows: {summary['n_evaluated']}")
    print(f"Exact match rate: {summary['exact_match_rate']:.4f}")
    print(f"Mean absolute error: {summary['mean_absolute_error']:.4f}")
    print(f"Wrote evaluation: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
