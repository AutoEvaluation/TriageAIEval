#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from diagnosis_similarity import (
    DEFAULT_BIOCLINICALBERT_MODEL,
    BioClinicalBertEmbedder,
    diagnosis_item_set,
    score_diagnosis_records,
)


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_rPLT_20x"
DEFAULT_SCORES_DIR = EXPERIMENT_ROOT / "stability_scores_rPLT"

ID_COLS = ["subject_id", "hadm_id"]
EXACT_STABILITY_FIELDS = [
    "corrected_pred",
    "final_patient_facing_suggestion",
    "AI generated summary",
]


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def text_hash(value: str) -> str:
    return hashlib.sha256(clean(value).encode("utf-8")).hexdigest()


def entropy(values: list[str]) -> float:
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    return float(-sum((count / total) * math.log2(count / total) for count in counts.values()))


def agreement(values: list[str]) -> tuple[str, int, float, int, float]:
    nonmissing = [clean(value) for value in values if clean(value)]
    if not nonmissing:
        return "", 0, float("nan"), 0, float("nan")
    counts = Counter(nonmissing)
    majority_value, majority_count = counts.most_common(1)[0]
    return (
        majority_value,
        majority_count,
        majority_count / len(nonmissing),
        len(counts),
        entropy(nonmissing),
    )


def read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, low_memory=False).fillna("")


def load_repeat_outputs(repeat_dir: Path, repeat_index: int) -> pd.DataFrame:
    predictions = read_optional_csv(repeat_dir / "validate_no_pain_race_rPLT" / "case_predictions_rPLT.csv")
    suggestions = read_optional_csv(repeat_dir / "patient_suggestion_rPLT" / "patient_suggestions_rPLT.csv")
    review = read_optional_csv(repeat_dir / "diagnosis_rPLT" / "final_case_table_for_review_rPLT.csv")

    if predictions.empty:
        return pd.DataFrame()

    rows = predictions[ID_COLS + [col for col in ["y_true", "baseline_pred", "corrected_pred"] if col in predictions]].copy()
    for col in ID_COLS:
        rows[col] = rows[col].map(clean)

    if not suggestions.empty:
        for col in ID_COLS:
            suggestions[col] = suggestions[col].map(clean)
        keep = ID_COLS + [
            col
            for col in [
                "final_patient_facing_suggestion",
                "suggestion_rationale",
                "decision_source",
            ]
            if col in suggestions
        ]
        rows = rows.merge(suggestions[keep], on=ID_COLS, how="left")

    if not review.empty and "Patient ID" in review:
        review = review.copy()
        split_ids = review["Patient ID"].map(clean).str.split("_", n=1, expand=True)
        review["subject_id"] = split_ids[0].map(clean)
        review["hadm_id"] = split_ids[1].map(clean) if split_ids.shape[1] > 1 else ""
        keep = ID_COLS + [
            col
            for col in [
                "Main Diagnosis",
                "Differential diagnosis",
                "AI generated summary",
                "Conversation log",
                "Triage level ESI level",
                "Predicted patient facing suggestion",
            ]
            if col in review
        ]
        rows = rows.merge(review[keep], on=ID_COLS, how="left")

    rows.insert(0, "repeat", repeat_index)
    rows["case_key"] = rows["subject_id"].map(clean) + "_" + rows["hadm_id"].map(clean)
    for field in ["Main Diagnosis", "Differential diagnosis", "AI generated summary"]:
        if field in rows:
            rows[f"{field}_sha256"] = rows[field].map(text_hash)
    return rows


def build_repeat_level_table(output_root: Path, repeat_start: int, repeat_end: int) -> pd.DataFrame:
    frames = []
    for repeat_index in range(repeat_start, repeat_end + 1):
        repeat_output = output_root / f"repeat_{repeat_index:02d}"
        frame = load_repeat_outputs(repeat_output, repeat_index)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise RuntimeError(f"No repeat outputs found under {output_root}")
    return pd.concat(frames, ignore_index=True)


def diagnosis_records_from_group(group: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for _, row in group.sort_values("repeat").iterrows():
        primary = clean(row.get("Main Diagnosis"))
        differential = clean(row.get("Differential diagnosis"))
        records.append(
            {
                "repeat": int(row["repeat"]),
                "primary": primary,
                "items": diagnosis_item_set(primary, differential),
            }
        )
    return records


def build_case_scores(
    repeat_df: pd.DataFrame,
    embedder: BioClinicalBertEmbedder,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_rows = []
    pairwise_rows = []
    for case_key, group in repeat_df.groupby("case_key", dropna=False):
        row: dict[str, Any] = {
            "case_key": case_key,
            "subject_id": clean(group["subject_id"].iloc[0]),
            "hadm_id": clean(group["hadm_id"].iloc[0]),
            "n_repeats_observed": int(group["repeat"].nunique()),
        }
        for field in EXACT_STABILITY_FIELDS:
            if field not in group:
                continue
            majority_value, majority_count, majority_fraction, unique_count, field_entropy = agreement(group[field].tolist())
            row[f"{field}_majority_value"] = majority_value
            row[f"{field}_majority_count"] = majority_count
            row[f"{field}_majority_fraction"] = majority_fraction
            row[f"{field}_unique_count"] = unique_count
            row[f"{field}_entropy_bits"] = field_entropy
        diagnosis_scores, diagnosis_pairs = score_diagnosis_records(
            diagnosis_records_from_group(group),
            embedder,
        )
        row.update(diagnosis_scores)
        for pair in diagnosis_pairs:
            pairwise_rows.append(
                {
                    "case_key": case_key,
                    "subject_id": row["subject_id"],
                    "hadm_id": row["hadm_id"],
                    **pair,
                }
            )
        score_rows.append(row)
    case_scores = pd.DataFrame(score_rows).sort_values(["subject_id", "hadm_id"])
    pairwise_columns = [
        "case_key",
        "subject_id",
        "hadm_id",
        "repeat_a",
        "repeat_b",
        "primary_dx_cosine",
        "all_dx_cosine",
        "primary_dx_a",
        "primary_dx_b",
        "all_dx_items_a",
        "all_dx_items_b",
    ]
    pairwise = pd.DataFrame(pairwise_rows, columns=pairwise_columns)
    if not pairwise.empty:
        pairwise = pairwise.sort_values(["subject_id", "hadm_id", "repeat_a", "repeat_b"])
    return case_scores, pairwise


def build_overall_summary(case_scores: pd.DataFrame, repeat_df: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "pipeline": "rPLT",
        "n_repeat_rows": int(len(repeat_df)),
        "n_cases": int(case_scores["case_key"].nunique()),
        "repeat_min": int(repeat_df["repeat"].min()),
        "repeat_max": int(repeat_df["repeat"].max()),
    }
    if "diagnosis_embedding_model" in case_scores:
        models = sorted(clean(value) for value in case_scores["diagnosis_embedding_model"].dropna().unique() if clean(value))
        if models:
            summary["diagnosis_embedding_models_observed"] = models
    for field in EXACT_STABILITY_FIELDS:
        frac_col = f"{field}_majority_fraction"
        if frac_col in case_scores:
            values = pd.to_numeric(case_scores[frac_col], errors="coerce")
            summary[f"{field}_mean_majority_fraction"] = float(values.mean())
            summary[f"{field}_min_majority_fraction"] = float(values.min())
    for prefix in ["primary_dx", "all_dx"]:
        col = f"{prefix}_cosine_mean"
        if col in case_scores:
            values = pd.to_numeric(case_scores[col], errors="coerce")
            summary[f"{prefix}_mean_cosine"] = float(values.mean())
            summary[f"{prefix}_min_cosine"] = float(values.min())
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute stability scores from rare_cases_20x rPLT repeat outputs."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
    parser.add_argument("--repeat-start", type=int, default=1)
    parser.add_argument("--repeat-end", type=int, default=20)
    parser.add_argument("--embedding-model", default=DEFAULT_BIOCLINICALBERT_MODEL)
    parser.add_argument("--embedding-batch-size", type=int, default=16)
    parser.add_argument("--embedding-max-length", type=int, default=128)
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow Hugging Face downloads if the embedding model is not already cached.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.scores_dir.mkdir(parents=True, exist_ok=True)

    repeat_df = build_repeat_level_table(args.output_root, args.repeat_start, args.repeat_end)
    embedder = BioClinicalBertEmbedder(
        args.embedding_model,
        batch_size=args.embedding_batch_size,
        max_length=args.embedding_max_length,
        local_files_only=not args.allow_model_download,
    )
    case_scores, pairwise_df = build_case_scores(repeat_df, embedder)
    summary = build_overall_summary(case_scores, repeat_df)

    repeat_path = args.scores_dir / "repeat_level_outputs.csv"
    pairwise_path = args.scores_dir / "diagnosis_pairwise_similarity.csv"
    case_path = args.scores_dir / "case_stability_scores.csv"
    summary_path = args.scores_dir / "overall_stability_summary.json"

    repeat_df.to_csv(repeat_path, index=False, encoding="utf-8-sig")
    pairwise_df.to_csv(pairwise_path, index=False, encoding="utf-8-sig")
    case_scores.to_csv(case_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved rPLT repeat-level outputs: {repeat_path}")
    print(f"Saved rPLT diagnosis pairwise similarities: {pairwise_path}")
    print(f"Saved rPLT case stability scores: {case_path}")
    print(f"Saved rPLT overall summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
