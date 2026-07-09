#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from diagnosis_similarity import DEFAULT_BIOCLINICALBERT_MODEL, BioClinicalBertEmbedder
from stability_common import (
    ID_COLS,
    add_stability_hashes,
    build_case_scores,
    build_overall_summary,
    clean,
    clean_esi,
    clean_id,
    column_or_empty,
    first_existing,
    normalize_id_columns,
    read_optional_csv,
    write_score_outputs,
)


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_rPLT_20x"
DEFAULT_SCORES_DIR = EXPERIMENT_ROOT / "stability_scores_rPLT"


def load_predictions(repeat_dir: Path) -> pd.DataFrame:
    path = first_existing(
        [
            repeat_dir / "validate_no_pain_race_rPLT" / "case_predictions_rPLT.csv",
            repeat_dir / "validate_no_pain_race_Agent" / "case_predictions_Agent.csv",
        ]
    )
    if path is None:
        return pd.DataFrame()
    predictions = normalize_id_columns(read_optional_csv(path))
    if predictions.empty:
        return predictions
    predictions["predicted_esi"] = column_or_empty(predictions, "corrected_pred").map(clean_esi)
    predictions["prediction_csv_path"] = str(path)
    return predictions


def load_suggestions(repeat_dir: Path) -> pd.DataFrame:
    path = first_existing(
        [
            repeat_dir / "patient_suggestion_rPLT" / "patient_suggestions_rPLT.csv",
            repeat_dir / "patient_suggestion_Agent" / "patient_suggestions_Agent.csv",
        ]
    )
    if path is None:
        return pd.DataFrame()
    suggestions = normalize_id_columns(read_optional_csv(path))
    if suggestions.empty:
        return suggestions
    if "patient_triage_recommendation" not in suggestions:
        for col in [
            "final_patient_facing_suggestion",
            "patient_facing_advice",
            "Predicted patient facing suggestion",
        ]:
            if col in suggestions:
                suggestions["patient_triage_recommendation"] = suggestions[col].map(clean)
                break
    suggestions["suggestions_csv_path"] = str(path)
    return suggestions


def load_diagnoses(repeat_dir: Path) -> pd.DataFrame:
    path = first_existing(
        [
            repeat_dir / "diagnosis_rPLT" / "case_diagnoses_rPLT.csv",
            repeat_dir / "diagnosis_Agent" / "case_diagnoses_Agent.csv",
            repeat_dir / "diagnosis_rPLT" / "final_case_table_for_review_rPLT.csv",
            repeat_dir / "diagnosis_Agent" / "final_case_table_for_review_Agent.csv",
        ]
    )
    if path is None:
        return pd.DataFrame()
    diagnoses = read_optional_csv(path)
    if diagnoses.empty:
        return diagnoses
    if "subject_id" not in diagnoses or "hadm_id" not in diagnoses:
        if "Patient ID" in diagnoses:
            split_ids = diagnoses["Patient ID"].map(clean).str.split("_", n=1, expand=True)
            diagnoses["subject_id"] = split_ids[0].map(clean_id)
            diagnoses["hadm_id"] = split_ids[1].map(clean_id) if split_ids.shape[1] > 1 else ""
    diagnoses = normalize_id_columns(diagnoses)
    diagnoses["primary_diagnosis"] = column_or_empty(diagnoses, "Main Diagnosis")
    diagnoses["differential_diagnoses"] = column_or_empty(diagnoses, "Differential diagnosis")
    diagnoses["diagnosis_csv_path"] = str(path)
    return diagnoses


def load_repeat_outputs(repeat_dir: Path, repeat_index: int) -> pd.DataFrame:
    predictions = load_predictions(repeat_dir)
    if predictions.empty:
        return pd.DataFrame()

    keep_pred = ID_COLS + [
        col
        for col in [
            "y_true",
            "baseline_pred",
            "corrected_pred",
            "corrected_expected_esi",
            "predicted_esi",
            "prediction_csv_path",
        ]
        if col in predictions
    ]
    rows = predictions[keep_pred].copy()
    if "y_true" in rows:
        rows["ground_truth_esi"] = rows["y_true"].map(clean_esi)

    suggestions = load_suggestions(repeat_dir)
    if not suggestions.empty:
        keep = ID_COLS + [
            col
            for col in [
                "patient_triage_recommendation",
                "final_patient_facing_suggestion",
                "suggestion_rationale",
                "decision_source",
                "suggestions_csv_path",
            ]
            if col in suggestions
        ]
        rows = rows.merge(suggestions[keep], on=ID_COLS, how="left")

    diagnoses = load_diagnoses(repeat_dir)
    if not diagnoses.empty:
        keep = ID_COLS + [
            col
            for col in [
                "primary_diagnosis",
                "differential_diagnoses",
                "diagnosis_csv_path",
            ]
            if col in diagnoses
        ]
        rows = rows.merge(diagnoses[keep], on=ID_COLS, how="left")

    rows.insert(0, "repeat", repeat_index)
    rows["case_key"] = rows["subject_id"].map(clean_id) + "_" + rows["hadm_id"].map(clean_id)
    rows = rows.drop_duplicates(subset=ID_COLS, keep="last").copy()
    return add_stability_hashes(rows)


def build_repeat_level_table(output_root: Path, repeat_start: int, repeat_end: int) -> pd.DataFrame:
    frames = []
    for repeat_index in range(repeat_start, repeat_end + 1):
        frame = load_repeat_outputs(output_root / f"repeat_{repeat_index:02d}", repeat_index)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise RuntimeError(f"No rPLT conversation repeat outputs found under {output_root}")
    return pd.concat(frames, ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute stability scores from 40-case rPLT conversation repeats."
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
    repeat_df = build_repeat_level_table(args.output_root, args.repeat_start, args.repeat_end)
    embedder = BioClinicalBertEmbedder(
        args.embedding_model,
        batch_size=args.embedding_batch_size,
        max_length=args.embedding_max_length,
        local_files_only=not args.allow_model_download,
    )
    case_scores, pairwise_df = build_case_scores(repeat_df, embedder)
    summary = build_overall_summary(
        pipeline="rPLT",
        repeat_df=repeat_df,
        case_scores=case_scores,
        repeat_start=args.repeat_start,
        repeat_end=args.repeat_end,
    )
    write_score_outputs(
        repeat_df=repeat_df,
        pairwise_df=pairwise_df,
        case_scores=case_scores,
        summary=summary,
        scores_dir=args.scores_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
