#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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
    join_list,
    write_score_outputs,
)


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_PLT_20x"
DEFAULT_SCORES_DIR = EXPERIMENT_ROOT / "stability_scores_PLT"


def read_session(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def session_sort_key(session: dict[str, Any], path: Path) -> tuple[str, str]:
    return (clean(session.get("ended_at")) or clean(session.get("started_at")), str(path))


def load_repeat_outputs(repeat_dir: Path, repeat_index: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    sessions_by_case: dict[tuple[str, str], tuple[tuple[str, str], dict[str, Any], Path]] = {}
    for json_path in sorted(repeat_dir.glob("*.json")):
        session = read_session(json_path)
        if not session:
            continue
        metadata = session.get("case_metadata") or {}
        subject_id = clean_id(metadata.get("subject_id"))
        hadm_id = clean_id(metadata.get("hadm_id"))
        if not subject_id or not hadm_id:
            continue
        key = (subject_id, hadm_id)
        sort_key = session_sort_key(session, json_path)
        previous = sessions_by_case.get(key)
        if previous is None or sort_key >= previous[0]:
            sessions_by_case[key] = (sort_key, session, json_path)

    for (subject_id, hadm_id), (_, session, json_path) in sorted(sessions_by_case.items()):
        final_result = session.get("final_result") or {}
        generated_summary = final_result.get("generated_summary") or {}
        metadata = session.get("case_metadata") or {}
        artifacts = session.get("artifacts") or {}
        config = session.get("config") or {}
        rows.append(
            {
                "repeat": repeat_index,
                "case_key": f"{subject_id}_{hadm_id}",
                "subject_id": subject_id,
                "hadm_id": hadm_id,
                "ground_truth_esi": clean_esi(metadata.get("ground_truth_esi")),
                "predicted_esi": clean_esi(final_result.get("esi_level")),
                "patient_triage_recommendation": clean(final_result.get("suggestion_category")),
                "primary_diagnosis": clean(generated_summary.get("primary_diagnosis")),
                "differential_diagnoses": join_list(generated_summary.get("differential_diagnoses")),
                "assistant_question_turns": clean(final_result.get("assistant_question_turns")),
                "status": clean(session.get("status")),
                "model": clean(config.get("model")),
                "started_at": clean(session.get("started_at")),
                "ended_at": clean(session.get("ended_at")),
                "json_path": clean(artifacts.get("json")) or str(json_path),
                "markdown_path": clean(artifacts.get("markdown")),
            }
        )

    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    for col in ID_COLS:
        frame[col] = frame[col].map(clean_id)
    return add_stability_hashes(frame)


def build_repeat_level_table(output_root: Path, repeat_start: int, repeat_end: int) -> pd.DataFrame:
    frames = []
    for repeat_index in range(repeat_start, repeat_end + 1):
        frame = load_repeat_outputs(output_root / f"repeat_{repeat_index:02d}", repeat_index)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise RuntimeError(f"No PLT conversation session JSON files found under {output_root}")
    return pd.concat(frames, ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute stability scores from 40-case PLT conversation repeats."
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
        pipeline="PLT",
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
