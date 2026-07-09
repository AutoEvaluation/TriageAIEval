#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent

DEFAULT_RPLT_ARTIFACT_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_EVAL_ARTIFACT_ROOT")
    or os.environ.get("TRIAGE_PHASE8_V2_ROOT", EXPERIMENT_ROOT / "artifacts" / "rplt_evaluation_artifacts")
).expanduser()
DEFAULT_MODEL_INPUT_CSV = (
    DEFAULT_RPLT_ARTIFACT_ROOT / "data" / "processed" / "model_input_for_tree_40cases_v2.csv"
)
DEFAULT_RAW_CASE_CSV = DEFAULT_RPLT_ARTIFACT_ROOT / "data" / "cases_40final.csv"
DEFAULT_PIPELINE_SCRIPT = SCRIPT_DIR / "run_rplt_conversation_pipeline.py"
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_rPLT_20x"
DEFAULT_EXPECTED_CASES = 40


def repeat_dir(output_root: Path, repeat_index: int) -> Path:
    return output_root / f"repeat_{repeat_index:02d}"


def add_optional(cmd: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def csv_row_count(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def completion_marker_paths(output_dir: Path, stop_after: str) -> list[Path]:
    markers = {
        "prepare": [
            output_dir / "model_input_for_tree_rPLT.csv",
            output_dir / "model_input_for_tree_Agent.csv",
        ],
        "predict": [
            output_dir / "validate_no_pain_race_rPLT" / "case_predictions_rPLT.csv",
            output_dir / "validate_no_pain_race_Agent" / "case_predictions_Agent.csv",
        ],
        "suggest": [
            output_dir / "patient_suggestion_rPLT" / "patient_suggestions_rPLT.csv",
            output_dir / "patient_suggestion_Agent" / "patient_suggestions_Agent.csv",
        ],
        "conversation": [
            output_dir / "conversation_rPLT" / "conversation_log_rPLT.csv",
            output_dir / "conversation_Agent" / "conversation_log_Agent.csv",
        ],
        "sbar": [
            output_dir / "sbar_rPLT" / "phase8v2_sbar_summaries_rPLT.csv",
            output_dir / "sbar_Agent" / "phase8v2_sbar_summaries_Agent.csv",
        ],
        "diagnosis": [
            output_dir / "diagnosis_rPLT" / "final_case_table_for_review_rPLT.csv",
            output_dir / "diagnosis_Agent" / "final_case_table_for_review_Agent.csv",
        ],
    }
    return markers[stop_after]


def marker_is_complete(output_dir: Path, stop_after: str, expected_rows: int) -> bool:
    marker = first_existing(completion_marker_paths(output_dir, stop_after))
    if marker is None:
        return False
    try:
        return csv_row_count(marker) >= expected_rows
    except OSError:
        return False


def build_repeat_command(args: argparse.Namespace, repeat_index: int) -> list[str]:
    cmd = [
        sys.executable,
        str(args.pipeline_script),
        "--model-input-csv",
        str(args.model_input_csv),
        "--raw-case-csv",
        str(args.raw_case_csv),
        "--phase8-root",
        str(args.phase8_root),
        "--output-root",
        str(repeat_dir(args.output_root, repeat_index)),
        "--stop-after",
        args.stop_after,
        "--llm-request-interval-seconds",
        str(args.llm_request_interval_seconds),
        "--rate-limit-cooldown-seconds",
        str(args.rate_limit_cooldown_seconds),
        "--llm-max-retries",
        str(args.llm_max_retries),
    ]
    if args.resume:
        cmd.append("--resume")
    if args.suggestion_fallback_only:
        cmd.append("--suggestion-fallback-only")
    add_optional(cmd, "--limit", args.limit)
    add_optional(cmd, "--llm-model", args.llm_model)
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 40-case rPLT no_pain_race conversation pipeline 20 times."
    )
    parser.add_argument("--model-input-csv", type=Path, default=None)
    parser.add_argument("--raw-case-csv", type=Path, default=None)
    parser.add_argument("--phase8-root", type=Path, default=DEFAULT_RPLT_ARTIFACT_ROOT)
    parser.add_argument("--pipeline-script", type=Path, default=DEFAULT_PIPELINE_SCRIPT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--repeat-start", type=int, default=1)
    parser.add_argument("--repeat-end", type=int, default=20)
    parser.add_argument("--expected-cases", type=int, default=DEFAULT_EXPECTED_CASES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--stop-after",
        choices=["prepare", "predict", "suggest", "conversation", "sbar", "diagnosis"],
        default="diagnosis",
    )
    parser.add_argument("--suggestion-fallback-only", action="store_true")
    parser.add_argument("--llm-request-interval-seconds", type=float, default=8.0)
    parser.add_argument("--rate-limit-cooldown-seconds", type=float, default=90.0)
    parser.add_argument("--llm-max-retries", type=int, default=8)
    args = parser.parse_args()
    if args.model_input_csv is None:
        args.model_input_csv = (
            args.phase8_root / "data" / "processed" / "model_input_for_tree_40cases_v2.csv"
        )
    if args.raw_case_csv is None:
        args.raw_case_csv = args.phase8_root / "data" / "cases_40final.csv"
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.repeat_start < 1:
        raise ValueError("--repeat-start must be >= 1")
    if args.repeat_end < args.repeat_start:
        raise ValueError("--repeat-end must be >= --repeat-start")
    if args.repeat_end > 20:
        raise ValueError("--repeat-end must be <= 20 for this experiment")
    if not args.model_input_csv.exists():
        raise FileNotFoundError(f"Model input CSV not found: {args.model_input_csv}")
    if not args.raw_case_csv.exists():
        raise FileNotFoundError(f"Raw case CSV not found: {args.raw_case_csv}")
    if not args.pipeline_script.exists():
        raise FileNotFoundError(f"rPLT repeat script not found: {args.pipeline_script}")


def run_command(cmd: list[str], *, dry_run: bool, env: dict[str, str]) -> int:
    print("  " + shlex.join(cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=EXPERIMENT_ROOT, env=env).returncode


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    expected_cases = args.limit if args.limit is not None else args.expected_cases
    print(f"[rPLT 40x20 conversation] model_input_csv={args.model_input_csv}", flush=True)
    print(f"[rPLT 40x20 conversation] raw_case_csv={args.raw_case_csv}", flush=True)
    print(f"[rPLT 40x20 conversation] output_root={args.output_root}", flush=True)
    print(f"[rPLT 40x20 conversation] repeats={args.repeat_start}..{args.repeat_end}", flush=True)

    for repeat_index in range(args.repeat_start, args.repeat_end + 1):
        out_dir = repeat_dir(args.output_root, repeat_index)
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.resume and marker_is_complete(out_dir, args.stop_after, expected_cases):
            print(
                f"[rPLT 40x20 conversation] Repeat {repeat_index:02d}: "
                f"already complete through {args.stop_after}",
                flush=True,
            )
            continue
        env = os.environ.copy()
        env["CASES_40_20X_REPEAT"] = str(repeat_index)
        env["CASES_40_20X_PIPELINE"] = "rPLT"
        env["CASES_40_20X_MODE"] = "conversation"
        cmd = build_repeat_command(args, repeat_index)
        print(f"[rPLT 40x20 conversation] Repeat {repeat_index:02d} command:", flush=True)
        rc = run_command(cmd, dry_run=args.dry_run, env=env)
        if rc != 0:
            print(
                f"[rPLT 40x20 conversation] Repeat {repeat_index:02d} failed: exit {rc}",
                file=sys.stderr,
                flush=True,
            )
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
