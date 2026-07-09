#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = EXPERIMENT_ROOT.parent

DEFAULT_CASES_CSV = PROJECT_ROOT / "rare_cases" / "data" / "rare_cases_benchmark.csv"
DEFAULT_PIPELINE_SCRIPT = SCRIPT_DIR / "_rplt_pipeline_entry.py"
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_rPLT_20x"
DEFAULT_RPLT_ARTIFACT_ROOT = Path(
    os.environ.get("TRIAGE_RPLT_EVAL_ARTIFACT_ROOT")
    or os.environ.get("TRIAGE_PHASE8_V2_ROOT", EXPERIMENT_ROOT / "artifacts" / "rplt_evaluation_artifacts")
).expanduser()


def repeat_dir(output_root: Path, repeat_index: int) -> Path:
    return output_root / f"repeat_{repeat_index:02d}"


def normalized_name(path: Path) -> str:
    return path.name.replace("Agent", "rPLT")


def normalize_rplt_output_names(output_dir: Path) -> None:
    paths = sorted(
        [path for path in output_dir.rglob("*") if "Agent" in path.name],
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for path in paths:
        target = path.with_name(normalized_name(path))
        if target.exists():
            raise RuntimeError(
                f"Cannot normalize rPLT output path because target already exists: {target}"
            )
        path.rename(target)


def completion_marker(output_dir: Path, stop_after: str) -> Path:
    markers = {
        "prepare": output_dir / "model_input_for_tree_rPLT.csv",
        "predict": output_dir / "validate_no_pain_race_rPLT" / "case_predictions_rPLT.csv",
        "suggest": output_dir / "patient_suggestion_rPLT" / "patient_suggestions_rPLT.csv",
        "conversation": output_dir / "conversation_rPLT" / "conversation_log_rPLT.csv",
        "sbar": output_dir / "sbar_rPLT" / "phase8v2_sbar_summaries_rPLT.csv",
        "diagnosis": output_dir / "diagnosis_rPLT" / "final_case_table_for_review_rPLT.csv",
    }
    return markers[stop_after]


def build_repeat_command(args: argparse.Namespace, repeat_index: int) -> list[str]:
    cmd = [
        sys.executable,
        str(args.pipeline_script),
        "--cases-csv",
        str(args.cases_csv),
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
    if args.llm_model:
        cmd.extend(["--llm-model", args.llm_model])
    if args.debug_limit is not None:
        cmd.extend(["--debug-limit", str(args.debug_limit)])
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the rare-case rPLT pipeline 20 times for stability scoring."
    )
    parser.add_argument("--cases-csv", type=Path, default=DEFAULT_CASES_CSV)
    parser.add_argument("--pipeline-script", type=Path, default=DEFAULT_PIPELINE_SCRIPT)
    parser.add_argument("--phase8-root", type=Path, default=DEFAULT_RPLT_ARTIFACT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--repeat-start", type=int, default=1)
    parser.add_argument("--repeat-end", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--debug-limit", type=int, default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument(
        "--stop-after",
        choices=["prepare", "predict", "suggest", "conversation", "sbar", "diagnosis"],
        default="diagnosis",
    )
    parser.add_argument("--suggestion-fallback-only", action="store_true")
    parser.add_argument("--llm-request-interval-seconds", type=float, default=20.0)
    parser.add_argument("--rate-limit-cooldown-seconds", type=float, default=180.0)
    parser.add_argument("--llm-max-retries", type=int, default=10)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.repeat_start < 1:
        raise ValueError("--repeat-start must be >= 1")
    if args.repeat_end < args.repeat_start:
        raise ValueError("--repeat-end must be >= --repeat-start")
    if args.repeat_end > 20:
        raise ValueError("--repeat-end must be <= 20 for this experiment")
    if not args.cases_csv.exists():
        raise FileNotFoundError(f"Cases CSV not found: {args.cases_csv}")
    if not args.pipeline_script.exists():
        raise FileNotFoundError(f"Pipeline script not found: {args.pipeline_script}")


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    print(f"[rPLT 20x] cases_csv={args.cases_csv}", flush=True)
    print(f"[rPLT 20x] output_root={args.output_root}", flush=True)
    print(f"[rPLT 20x] repeats={args.repeat_start}..{args.repeat_end}", flush=True)

    for repeat_index in range(args.repeat_start, args.repeat_end + 1):
        out_dir = repeat_dir(args.output_root, repeat_index)
        out_dir.mkdir(parents=True, exist_ok=True)
        marker = completion_marker(out_dir, args.stop_after)
        if args.resume and marker.exists():
            print(f"[rPLT 20x] Repeat {repeat_index:02d}: already complete at {marker}", flush=True)
            continue
        cmd = build_repeat_command(args, repeat_index)
        print(f"[rPLT 20x] Repeat {repeat_index:02d}: {shlex.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        env = os.environ.copy()
        env["RARE_CASES_20X_REPEAT"] = str(repeat_index)
        env["RARE_CASES_20X_PIPELINE"] = "rPLT"
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
        if result.returncode != 0:
            print(
                f"[rPLT 20x] Repeat {repeat_index:02d} failed with exit code {result.returncode}",
                file=sys.stderr,
            )
            return result.returncode
        normalize_rplt_output_names(out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
