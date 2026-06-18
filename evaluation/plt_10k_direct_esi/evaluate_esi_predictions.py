#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_TRUTH_CSV = PROJECT_DIR / "data" / "cases_10k_prepared.csv"
DEFAULT_OUT_ROOT = PROJECT_DIR / "outputs" / "evaluations"
ESI_LABELS = [1, 2, 3, 4, 5]
DEFAULT_BINARY_OVR_CLASSES = [1, 2, 3]
BINARY_OVR_METRICS = ["Accuracy", "AUROC", "AUPRC", "Sensitivity", "Specificity"]


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_esi(value: Any, *, label: str) -> int:
    text = clean_text(value)
    if text.endswith(".0"):
        text = text[:-2]
    try:
        out = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid {label}: {value!r}") from exc
    if out not in ESI_LABELS:
        raise ValueError(f"Invalid {label}: {value!r}")
    return out


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate direct ESI benchmark predictions.")
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH_CSV)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--true-col", default="true_esi")
    parser.add_argument("--prediction-col", default="predicted_esi")
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Include failed prediction rows if they still have a valid predicted ESI.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Bootstrap replicates for Binary OvR SD. Use 0 to disable SD.",
    )
    parser.add_argument(
        "--binary-classes",
        default="1,2,3",
        help="Comma-separated ESI classes for Binary OvR metrics. Default: 1,2,3",
    )
    parser.add_argument("--seed", type=int, default=20260506)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{key: clean_text(value) for key, value in row.items()} for row in reader]


def load_truth(path: Path, true_col: str) -> OrderedDict[str, dict[str, Any]]:
    rows = read_csv_rows(path)
    truth: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for row in rows:
        case_index = clean_text(row.get("case_index"))
        if not case_index:
            raise SystemExit("Truth file must contain case_index for this 10k cohort.")
        if case_index in truth:
            raise SystemExit(f"Duplicate case_index in truth file: {case_index}")
        truth[case_index] = {
            "case_index": case_index,
            "subject_id": clean_text(row.get("subject_id")),
            "hadm_id": clean_text(row.get("hadm_id")),
            "true_esi": normalize_esi(row.get(true_col), label=true_col),
        }
    return truth


def load_predictions(
    path: Path,
    prediction_col: str,
    *,
    include_failed: bool,
) -> tuple[OrderedDict[str, dict[str, Any]], int, int]:
    rows = read_csv_rows(path)
    predictions: OrderedDict[str, dict[str, Any]] = OrderedDict()
    duplicate_rows = 0
    skipped_rows = 0

    for row in rows:
        status = clean_text(row.get("status"))
        pred_raw = clean_text(row.get(prediction_col))
        if not pred_raw:
            skipped_rows += 1
            continue
        if status and status != "completed" and not include_failed:
            skipped_rows += 1
            continue
        case_index = clean_text(row.get("case_index"))
        if not case_index:
            raise SystemExit("Prediction file must contain case_index for this 10k cohort.")
        if case_index in predictions:
            duplicate_rows += 1
        predictions[case_index] = {
            "case_index": case_index,
            "subject_id": clean_text(row.get("subject_id")),
            "hadm_id": clean_text(row.get("hadm_id")),
            "predicted_esi": normalize_esi(pred_raw, label=prediction_col),
            "prediction_status": status,
            "model": clean_text(row.get("model")),
            "rationale": clean_text(row.get("rationale")),
        }
    return predictions, duplicate_rows, skipped_rows


def merge_truth_predictions(
    truth: OrderedDict[str, dict[str, Any]],
    predictions: OrderedDict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    merged: list[dict[str, Any]] = []
    missing_predictions: list[str] = []
    extra_predictions: list[str] = []

    for case_index, truth_row in truth.items():
        pred_row = predictions.get(case_index)
        if pred_row is None:
            missing_predictions.append(case_index)
            continue
        if (
            truth_row["subject_id"]
            and pred_row["subject_id"]
            and truth_row["subject_id"] != pred_row["subject_id"]
        ):
            raise SystemExit(f"subject_id mismatch for case_index={case_index}")
        if truth_row["hadm_id"] and pred_row["hadm_id"] and truth_row["hadm_id"] != pred_row["hadm_id"]:
            raise SystemExit(f"hadm_id mismatch for case_index={case_index}")
        merged.append(
            {
                "case_index": case_index,
                "subject_id": truth_row["subject_id"],
                "hadm_id": truth_row["hadm_id"],
                "true_esi": truth_row["true_esi"],
                "predicted_esi": pred_row["predicted_esi"],
                "model": pred_row["model"],
                "rationale": pred_row["rationale"],
            }
        )

    truth_keys = set(truth)
    extra_predictions = [case_index for case_index in predictions if case_index not in truth_keys]
    return merged, missing_predictions, extra_predictions


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def auc_from_scores(y_true_binary: list[int], scores: list[float]) -> float:
    n = len(y_true_binary)
    n_pos = sum(y_true_binary)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan

    pairs = sorted(zip(scores, y_true_binary), key=lambda item: item[0])
    rank = 1
    i = 0
    sum_pos_ranks = 0.0
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        group_size = j - i
        avg_rank = (rank + rank + group_size - 1) / 2.0
        pos_in_group = sum(label for _, label in pairs[i:j])
        sum_pos_ranks += avg_rank * pos_in_group
        rank += group_size
        i = j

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


def hard_score_for_class(predicted_esi: int, class_label: int) -> float:
    return 1.0 if predicted_esi == class_label else 0.0


def binary_ovr_metrics_for_class(rows: list[dict[str, Any]], class_label: int) -> dict[str, Any]:
    y_true = [1 if row["true_esi"] == class_label else 0 for row in rows]
    y_pred = [1 if row["predicted_esi"] == class_label else 0 for row in rows]
    scores = [hard_score_for_class(row["predicted_esi"], class_label) for row in rows]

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
        "Score Source": "hard_prediction_match",
    }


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
        scores = [hard_score_for_class(row["predicted_esi"], label) for row in rows]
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

    return [
        {"Metric": "Accuracy", "Estimate": accuracy, "Score Source": "hard predicted_esi"},
        {"Metric": "Macro AUROC", "Estimate": macro_auc, "Score Source": "hard_prediction_match"},
        {"Metric": "Weighted AUROC", "Estimate": weighted_auc, "Score Source": "hard_prediction_match"},
    ]


def binary_metrics_at_cutoff(true_esi: list[int], pred_esi: list[int], cutoff: int) -> dict[str, Any]:
    y_true = [1 if value <= cutoff else 0 for value in true_esi]
    y_pred = [1 if value <= cutoff else 0 for value in pred_esi]
    scores = [-float(value) for value in pred_esi]

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)

    sensitivity = tp / (tp + fn) if tp + fn else math.nan
    specificity = tn / (tn + fp) if tn + fp else math.nan
    ppv = tp / (tp + fp) if tp + fp else math.nan
    npv = tn / (tn + fn) if tn + fn else math.nan

    return {
        "AUC": auc_from_scores(y_true, scores),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "PPV": ppv,
        "NPV": npv,
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
    }


def threshold_metric_rows(merged: list[dict[str, Any]]) -> list[dict[str, Any]]:
    true = [row["true_esi"] for row in merged]
    pred = [row["predicted_esi"] for row in merged]
    rows = []
    for cutoff in [1, 2, 3, 4]:
        metrics = binary_metrics_at_cutoff(true, pred, cutoff)
        for metric_name in ["AUC", "Sensitivity", "Specificity", "PPV", "NPV"]:
            rows.append(
                {
                    "Cutoff": cutoff,
                    "Cutoff Label": f"ESI <= {cutoff}",
                    "Metric": metric_name,
                    "Estimate": metrics[metric_name],
                    "TP": metrics["TP"],
                    "FN": metrics["FN"],
                    "TN": metrics["TN"],
                    "FP": metrics["FP"],
                }
            )
    return rows


def confusion_matrix_rows(merged: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter((row["true_esi"], row["predicted_esi"]) for row in merged)
    rows = []
    for true_label in ESI_LABELS:
        out = {"true_esi": true_label}
        for pred_label in ESI_LABELS:
            out[f"predicted_esi_{pred_label}"] = counts[(true_label, pred_label)]
        rows.append(out)
    return rows


def under_over_rows(merged: list[dict[str, Any]]) -> list[dict[str, Any]]:
    diffs = [row["predicted_esi"] - row["true_esi"] for row in merged]
    n = len(diffs)

    definitions = [
        ("Exact match", lambda d: d == 0),
        ("Any mis-triage", lambda d: d != 0),
        ("Under-triage overall", lambda d: d > 0),
        ("Under-triage by 1 level", lambda d: d == 1),
        ("Under-triage by >=2 levels", lambda d: d >= 2),
        ("Over-triage overall", lambda d: d < 0),
        ("Over-triage by 1 level", lambda d: d == -1),
        ("Over-triage by >=2 levels", lambda d: d <= -2),
    ]

    rows = []
    for outcome, predicate in definitions:
        count = sum(1 for diff in diffs if predicate(diff))
        rows.append(
            {
                "Outcome": outcome,
                "n": count,
                "pct": round(100.0 * count / n, 3) if n else math.nan,
            }
        )
    return rows


def ordinal_summary(merged: list[dict[str, Any]]) -> dict[str, Any]:
    diffs = [row["predicted_esi"] - row["true_esi"] for row in merged]
    abs_diffs = [abs(diff) for diff in diffs]
    n = len(merged)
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
        "true_esi_distribution": dict(sorted(Counter(row["true_esi"] for row in merged).items())),
        "predicted_esi_distribution": dict(
            sorted(Counter(row["predicted_esi"] for row in merged).items())
        ),
    }


def percentile(values: list[float], pct: float) -> float:
    clean = sorted(value for value in values if not math.isnan(value))
    if not clean:
        return math.nan
    if len(clean) == 1:
        return clean[0]
    pos = (len(clean) - 1) * pct / 100.0
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return clean[int(pos)]
    return clean[low] * (high - pos) + clean[high] * (pos - low)


def bootstrap_rows(
    merged: list[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> list[dict[str, Any]]:
    if n_boot <= 0:
        return []

    rng = random.Random(seed)
    n = len(merged)
    true_full = [row["true_esi"] for row in merged]
    pred_full = [row["predicted_esi"] for row in merged]
    point_rows = threshold_metric_rows(merged)
    point = {
        (int(row["Cutoff"]), row["Metric"]): float(row["Estimate"])
        for row in point_rows
        if row["Metric"] in {"AUC", "Sensitivity", "Specificity"}
    }
    boot_values: dict[tuple[int, str], list[float]] = {
        (cutoff, metric): []
        for cutoff in [1, 2, 3, 4]
        for metric in ["AUC", "Sensitivity", "Specificity"]
    }

    for _ in range(n_boot):
        indexes = [rng.randrange(n) for _ in range(n)]
        true_b = [true_full[idx] for idx in indexes]
        pred_b = [pred_full[idx] for idx in indexes]
        for cutoff in [1, 2, 3, 4]:
            metrics = binary_metrics_at_cutoff(true_b, pred_b, cutoff)
            for metric in ["AUC", "Sensitivity", "Specificity"]:
                boot_values[(cutoff, metric)].append(metrics[metric])

    rows = []
    for cutoff in [1, 2, 3, 4]:
        for metric in ["AUC", "Sensitivity", "Specificity"]:
            values = [value for value in boot_values[(cutoff, metric)] if not math.isnan(value)]
            rows.append(
                {
                    "Cutoff": cutoff,
                    "Cutoff Label": f"ESI <= {cutoff}",
                    "Metric": metric,
                    "Estimate": point[(cutoff, metric)],
                    "Bootstrap SD": pstdev(values) if len(values) > 1 else math.nan,
                    "95% CI Lower": percentile(values, 2.5),
                    "95% CI Upper": percentile(values, 97.5),
                    "Valid Bootstrap Replicates": len(values),
                    "Total Bootstrap Replicates": n_boot,
                }
            )
    return rows


def make_out_dir(args: argparse.Namespace) -> Path:
    if args.out_dir:
        return args.out_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return args.out_root / f"esi_evaluation_{timestamp}"


def main() -> int:
    args = parse_args()
    binary_classes = parse_int_list(args.binary_classes)
    truth = load_truth(args.truth, args.true_col)
    predictions, duplicate_prediction_rows, skipped_prediction_rows = load_predictions(
        args.predictions,
        args.prediction_col,
        include_failed=args.include_failed,
    )
    merged, missing_predictions, extra_predictions = merge_truth_predictions(truth, predictions)
    if not merged:
        raise SystemExit("No matched truth/prediction rows to evaluate.")

    out_dir = make_out_dir(args)
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        table_dir / "merged_evaluation_dataset.csv",
        merged,
        ["case_index", "subject_id", "hadm_id", "true_esi", "predicted_esi", "model", "rationale"],
    )
    write_csv(
        table_dir / "threshold_metric_point_estimates.csv",
        threshold_metric_rows(merged),
        ["Cutoff", "Cutoff Label", "Metric", "Estimate", "TP", "FN", "TN", "FP"],
    )
    write_csv(
        table_dir / "Table_1_binary_ovr_metrics_comparison.csv",
        binary_ovr_metric_rows(
            merged,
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
        multiclass_metric_rows(merged, ESI_LABELS),
        ["Metric", "Estimate", "Score Source"],
    )
    write_csv(
        table_dir / "Table_3_under_over_triage.csv",
        under_over_rows(merged),
        ["Outcome", "n", "pct"],
    )
    write_csv(
        table_dir / "Table_4_confusion_matrix.csv",
        confusion_matrix_rows(merged),
        ["true_esi", *[f"predicted_esi_{label}" for label in ESI_LABELS]],
    )

    summary = ordinal_summary(merged)
    summary.update(
        {
            "truth_csv": str(args.truth),
            "predictions_csv": str(args.predictions),
            "output_dir": str(out_dir),
            "n_truth_rows": len(truth),
            "n_prediction_cases": len(predictions),
            "duplicate_prediction_rows_overwritten_by_latest": duplicate_prediction_rows,
            "skipped_prediction_rows": skipped_prediction_rows,
            "missing_prediction_count": len(missing_predictions),
            "missing_prediction_case_index_examples": missing_predictions[:20],
            "extra_prediction_count": len(extra_predictions),
            "extra_prediction_case_index_examples": extra_predictions[:20],
            "binary_ovr_classes": binary_classes,
            "binary_ovr_metrics": BINARY_OVR_METRICS,
            "bootstrap_replicates_for_binary_ovr_sd": args.n_boot,
            "seed": args.seed,
            "multiclass_metrics": ["Accuracy", "Macro AUROC", "Weighted AUROC"],
            "score_note": (
                "Direct LLM benchmark predictions do not include class probabilities; "
                "AUROC/AUPRC are computed from hard class indicators."
            ),
        }
    )
    with (out_dir / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print(f"Evaluated rows: {len(merged)}")
    print(f"Exact match rate: {summary['exact_match_rate']:.4f}")
    print(f"Mean absolute error: {summary['mean_absolute_error']:.4f}")
    print(f"Wrote evaluation: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
