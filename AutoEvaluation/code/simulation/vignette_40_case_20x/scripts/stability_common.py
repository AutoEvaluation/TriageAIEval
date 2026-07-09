from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from diagnosis_similarity import (
    BioClinicalBertEmbedder,
    diagnosis_item_set,
    score_diagnosis_records,
)


ID_COLS = ["subject_id", "hadm_id"]
EXACT_STABILITY_FIELDS = [
    "predicted_esi",
    "patient_triage_recommendation",
]
STABILITY_FIELDS = EXACT_STABILITY_FIELDS + ["primary_dx", "all_dx"]


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def clean_id(value: Any) -> str:
    text = clean(value)
    if not text:
        return ""
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def clean_esi(value: Any) -> str:
    text = clean(value)
    if not text:
        return ""
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def join_list(value: Any) -> str:
    if isinstance(value, list):
        return " | ".join(clean(item) for item in value if clean(item))
    return clean(value)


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


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def column_or_empty(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df:
        return df[column].map(clean)
    return pd.Series([""] * len(df), index=df.index)


def normalize_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ID_COLS:
        if col not in df:
            df[col] = ""
        df[col] = df[col].map(clean_id)
    return df


def add_stability_hashes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for field in [
        "patient_triage_recommendation",
        "primary_diagnosis",
        "differential_diagnoses",
    ]:
        if field in df:
            df[f"{field}_sha256"] = df[field].map(text_hash)
    return df


def diagnosis_records_from_group(group: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    for _, row in group.sort_values("repeat").iterrows():
        primary = clean(row.get("primary_diagnosis"))
        differential = clean(row.get("differential_diagnoses"))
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
            "subject_id": clean_id(group["subject_id"].iloc[0]),
            "hadm_id": clean_id(group["hadm_id"].iloc[0]),
            "n_repeats_observed": int(group["repeat"].nunique()),
        }
        if "ground_truth_esi" in group:
            row["ground_truth_esi"] = clean_esi(group["ground_truth_esi"].iloc[0])
        for field in EXACT_STABILITY_FIELDS:
            if field not in group:
                continue
            majority_value, majority_count, majority_fraction, unique_count, field_entropy = agreement(
                group[field].tolist()
            )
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


def build_overall_summary(
    *,
    pipeline: str,
    repeat_df: pd.DataFrame,
    case_scores: pd.DataFrame,
    repeat_start: int,
    repeat_end: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "pipeline": pipeline,
        "mode": "conversation",
        "n_repeat_rows": int(len(repeat_df)),
        "n_cases": int(case_scores["case_key"].nunique()) if "case_key" in case_scores else 0,
        "repeat_start_requested": int(repeat_start),
        "repeat_end_requested": int(repeat_end),
        "repeat_min_observed": int(repeat_df["repeat"].min()),
        "repeat_max_observed": int(repeat_df["repeat"].max()),
        "stability_fields": STABILITY_FIELDS,
    }
    if "model" in repeat_df:
        summary["models_observed"] = sorted(
            clean(value) for value in repeat_df["model"].dropna().unique() if clean(value)
        )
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


def write_score_outputs(
    *,
    repeat_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    case_scores: pd.DataFrame,
    summary: dict[str, Any],
    scores_dir: Path,
) -> None:
    scores_dir.mkdir(parents=True, exist_ok=True)
    repeat_path = scores_dir / "repeat_level_outputs.csv"
    pairwise_path = scores_dir / "diagnosis_pairwise_similarity.csv"
    case_path = scores_dir / "case_stability_scores.csv"
    summary_path = scores_dir / "overall_stability_summary.json"
    repeat_df.to_csv(repeat_path, index=False, encoding="utf-8-sig")
    pairwise_df.to_csv(pairwise_path, index=False, encoding="utf-8-sig")
    case_scores.to_csv(case_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved repeat-level outputs: {repeat_path}")
    print(f"Saved diagnosis pairwise similarities: {pairwise_path}")
    print(f"Saved case stability scores: {case_path}")
    print(f"Saved overall summary: {summary_path}")
