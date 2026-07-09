#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = EXPERIMENT_ROOT.parents[1]

DEFAULT_PLT_ROOT = Path(
    os.environ.get(
        "TRIAGE_PLT_BENCHMARK_ROOT",
        REPO_ROOT / "benchmarks" / "plt_conversation_benchmark",
    )
).expanduser()
DEFAULT_CASES_CSV = DEFAULT_PLT_ROOT / "data" / "cases_40_final.csv"
DEFAULT_PIPELINE_SCRIPT = DEFAULT_PLT_ROOT / "run_benchmark_chat.py"
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_PLT_20x"
DEFAULT_EXPECTED_CASES = 40


def clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def repeat_dir(output_root: Path, repeat_index: int) -> Path:
    return output_root / f"repeat_{repeat_index:02d}"


def add_optional(cmd: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def completed_case_count(output_dir: Path) -> int:
    seen: set[tuple[str, str]] = set()
    if not output_dir.exists():
        return 0
    for json_path in output_dir.glob("*.json"):
        try:
            session = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if clean(session.get("status")) != "completed":
            continue
        if not session.get("final_result"):
            continue
        metadata = session.get("case_metadata") or {}
        subject_id = clean(metadata.get("subject_id"))
        hadm_id = clean(metadata.get("hadm_id"))
        if subject_id and hadm_id:
            seen.add((subject_id, hadm_id))
    return len(seen)


def build_repeat_command(args: argparse.Namespace, repeat_index: int) -> list[str]:
    cmd = [
        sys.executable,
        str(args.pipeline_script),
        "--mode",
        "auto-batch",
        "--cases-csv",
        str(args.cases_csv),
        "--output-dir",
        str(repeat_dir(args.output_root, repeat_index)),
        "--max-auto-turns",
        str(args.max_auto_turns),
        "--min-question-turns",
        str(args.min_question_turns),
        "--target-question-turns-low",
        str(args.target_question_turns_low),
        "--target-question-turns-high",
        str(args.target_question_turns_high),
    ]
    if args.resume:
        cmd.append("--resume")
    add_optional(cmd, "--case-index", args.case_index)
    add_optional(cmd, "--subject-id", args.subject_id)
    add_optional(cmd, "--hadm-id", args.hadm_id)
    add_optional(cmd, "--limit", args.limit)
    add_optional(cmd, "--model", args.model)
    add_optional(cmd, "--reasoning-effort", args.reasoning_effort)
    add_optional(cmd, "--temperature", args.temperature)
    add_optional(cmd, "--max-output-tokens", args.max_output_tokens)
    add_optional(cmd, "--verbosity", args.verbosity)
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 40-case PLT automated conversation benchmark 20 times."
    )
    parser.add_argument("--plt-root", type=Path, default=DEFAULT_PLT_ROOT)
    parser.add_argument("--cases-csv", type=Path, default=None)
    parser.add_argument("--pipeline-script", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--repeat-start", type=int, default=1)
    parser.add_argument("--repeat-end", type=int, default=20)
    parser.add_argument("--expected-cases", type=int, default=DEFAULT_EXPECTED_CASES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-index", type=int, default=None)
    parser.add_argument("--subject-id", default=None)
    parser.add_argument("--hadm-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-auto-turns", type=int, default=16)
    parser.add_argument("--min-question-turns", type=int, default=10)
    parser.add_argument("--target-question-turns-low", type=int, default=12)
    parser.add_argument("--target-question-turns-high", type=int, default=16)
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--verbosity", default=None)
    args = parser.parse_args()
    if args.cases_csv is None:
        args.cases_csv = args.plt_root / "data" / "cases_40_final.csv"
    if args.pipeline_script is None:
        args.pipeline_script = args.plt_root / "run_benchmark_chat.py"
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.repeat_start < 1:
        raise ValueError("--repeat-start must be >= 1")
    if args.repeat_end < args.repeat_start:
        raise ValueError("--repeat-end must be >= --repeat-start")
    if args.repeat_end > 20:
        raise ValueError("--repeat-end must be <= 20 for this experiment")
    if not args.cases_csv.exists():
        raise FileNotFoundError(f"40-case CSV not found: {args.cases_csv}")
    if not args.pipeline_script.exists():
        raise FileNotFoundError(f"PLT benchmark script not found: {args.pipeline_script}")


def run_command(cmd: list[str], *, dry_run: bool, env: dict[str, str]) -> int:
    print("  " + shlex.join(cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=args_cwd(cmd), env=env).returncode


def args_cwd(cmd: list[str]) -> Path:
    script = Path(cmd[1]).resolve()
    return script.parent


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    expected_cases = args.limit if args.limit is not None else args.expected_cases
    print(f"[PLT 40x20 conversation] cases_csv={args.cases_csv}", flush=True)
    print(f"[PLT 40x20 conversation] output_root={args.output_root}", flush=True)
    print(f"[PLT 40x20 conversation] repeats={args.repeat_start}..{args.repeat_end}", flush=True)

    for repeat_index in range(args.repeat_start, args.repeat_end + 1):
        out_dir = repeat_dir(args.output_root, repeat_index)
        out_dir.mkdir(parents=True, exist_ok=True)
        completed = completed_case_count(out_dir)
        if args.resume and completed >= expected_cases:
            print(
                f"[PLT 40x20 conversation] Repeat {repeat_index:02d}: "
                f"already has {completed}/{expected_cases} completed cases",
                flush=True,
            )
            continue
        env = os.environ.copy()
        env["CASES_40_20X_REPEAT"] = str(repeat_index)
        env["CASES_40_20X_PIPELINE"] = "PLT"
        env["CASES_40_20X_MODE"] = "conversation"
        cmd = build_repeat_command(args, repeat_index)
        print(f"[PLT 40x20 conversation] Repeat {repeat_index:02d} command:", flush=True)
        rc = run_command(cmd, dry_run=args.dry_run, env=env)
        if rc != 0:
            print(
                f"[PLT 40x20 conversation] Repeat {repeat_index:02d} failed: exit {rc}",
                file=sys.stderr,
                flush=True,
            )
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
