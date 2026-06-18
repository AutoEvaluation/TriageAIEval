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
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_PLT_20x"
DEFAULT_SCORES_DIR = EXPERIMENT_ROOT / "stability_scores_PLT"

ID_COLS = ["subject_id", "hadm_id"]
EXACT_STABILITY_FIELDS = [
    "predicted_esi",
    "suggestion_category",
    "generated_summary",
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


def session_sort_key(session: dict[str, Any]) -> str:
    return clean(session.get("ended_at")) or clean(session.get("started_at"))


def row_from_session(session: dict[str, Any], json_path: Path, repeat_index: int) -> dict[str, Any]:
    case_metadata = session.get("case_metadata") or {}
    final_result = session.get("final_result") or {}
    summary = final_result.get("generated_summary") or {}
    differentials = summary.get("differential_diagnoses") or []
    if not isinstance(differentials, list):
        differentials = [clean(differentials)]
    return {
        "repeat": repeat_index,
        "session_id": clean(session.get("session_id")),
        "status": clean(session.get("status")),
        "subject_id": clean(case_metadata.get("subject_id")),
        "hadm_id": clean(case_metadata.get("hadm_id")),
        "ground_truth_esi": clean(case_metadata.get("ground_truth_esi")),
        "predicted_esi": clean(final_result.get("esi_level")),
        "suggestion_category": clean(final_result.get("suggestion_category")),
        "assistant_question_turns": clean(final_result.get("assistant_question_turns")),
        "primary_diagnosis": clean(summary.get("primary_diagnosis")),
        "differential_diagnoses": " | ".join(clean(item) for item in differentials if clean(item)),
        "generated_summary": clean(summary.get("summary")),
        "turn_count": len(session.get("transcript") or []),
        "model": clean((session.get("config") or {}).get("model")),
        "json_path": str(json_path),
        "markdown_path": clean((session.get("artifacts") or {}).get("markdown")),
    }


def load_json_outputs(repeat_dir: Path, repeat_index: int) -> pd.DataFrame:
    sessions_by_case: dict[tuple[str, str], list[tuple[dict[str, Any], Path]]] = {}
    for json_path in sorted(repeat_dir.glob("*.json")):
        try:
            session = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not read {json_path}: {exc}")
            continue
        case_metadata = session.get("case_metadata") or {}
        subject_id = clean(case_metadata.get("subject_id"))
        hadm_id = clean(case_metadata.get("hadm_id"))
        if not subject_id or not hadm_id:
            continue
        sessions_by_case.setdefault((subject_id, hadm_id), []).append((session, json_path))

    rows = []
    for sessions in sessions_by_case.values():
        completed = [
            item
            for item in sessions
            if clean(item[0].get("status")) == "completed" and item[0].get("final_result")
        ]
        candidates = completed or sessions
        session, json_path = sorted(candidates, key=lambda item: session_sort_key(item[0]))[-1]
        rows.append(row_from_session(session, json_path, repeat_index))
    return pd.DataFrame(rows)


def load_batch_summary_outputs(repeat_dir: Path, repeat_index: int) -> pd.DataFrame:
    frames = []
    for summary_path in sorted(repeat_dir.glob("batch_summary_*.csv")):
        frame = read_optional_csv(summary_path)
        if frame.empty:
            continue
        frame.insert(0, "repeat", repeat_index)
        frame["batch_summary_path"] = str(summary_path)
        if "generated_summary" not in frame:
            frame["generated_summary"] = ""
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    rows = pd.concat(frames, ignore_index=True)
    for col in ID_COLS:
        rows[col] = rows[col].map(clean)
    return rows.drop_duplicates(subset=ID_COLS, keep="last")


def load_repeat_outputs(repeat_dir: Path, repeat_index: int) -> pd.DataFrame:
    rows = load_json_outputs(repeat_dir, repeat_index)
    if rows.empty:
        rows = load_batch_summary_outputs(repeat_dir, repeat_index)
    if rows.empty:
        return rows
    for col in ID_COLS:
        rows[col] = rows[col].map(clean)
    rows["case_key"] = rows["subject_id"].map(clean) + "_" + rows["hadm_id"].map(clean)
    for field in ["primary_diagnosis", "differential_diagnoses", "generated_summary"]:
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
        raise RuntimeError(f"No PLT repeat outputs found under {output_root}")
    return pd.concat(frames, ignore_index=True)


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
        "pipeline": "PLT",
        "n_repeat_rows": int(len(repeat_df)),
        "n_cases": int(case_scores["case_key"].nunique()),
        "repeat_min": int(repeat_df["repeat"].min()),
        "repeat_max": int(repeat_df["repeat"].max()),
    }
    if "model" in repeat_df:
        summary["models_observed"] = sorted(clean(value) for value in repeat_df["model"].dropna().unique() if clean(value))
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
        description="Compute stability scores from rare_cases_20x PLT repeat outputs."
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

    print(f"Saved PLT repeat-level outputs: {repeat_path}")
    print(f"Saved PLT diagnosis pairwise similarities: {pairwise_path}")
    print(f"Saved PLT case stability scores: {case_path}")
    print(f"Saved PLT overall summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
