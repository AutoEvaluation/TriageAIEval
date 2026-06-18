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
DEFAULT_PIPELINE_SCRIPT = SCRIPT_DIR / "_plt_pipeline_entry.py"
DEFAULT_OUTPUT_ROOT = EXPERIMENT_ROOT / "output_PLT_20x"


def repeat_dir(output_root: Path, repeat_index: int) -> Path:
    return output_root / f"repeat_{repeat_index:02d}"


def add_optional(cmd: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def build_repeat_command(args: argparse.Namespace, repeat_index: int) -> list[str]:
    out_dir = repeat_dir(args.output_root, repeat_index)
    cmd = [
        sys.executable,
        str(args.pipeline_script),
        "--mode",
        args.mode,
        "--cases-csv",
        str(args.cases_csv),
        "--output-dir",
        str(out_dir),
        "--skip-convert",
    ]
    if args.resume:
        cmd.append("--resume")
    if args.with_report:
        cmd.extend(
            [
                "--report-path",
                str(out_dir / "Rare_Cases_PLT_Report.docx"),
            ]
        )
        add_optional(cmd, "--report-python", args.report_python)
    else:
        cmd.append("--skip-report")

    add_optional(cmd, "--case-index", args.case_index)
    add_optional(cmd, "--hadm-id", args.hadm_id)
    add_optional(cmd, "--subject-id", args.subject_id)
    add_optional(cmd, "--limit", args.limit)
    add_optional(cmd, "--max-auto-turns", args.max_auto_turns)
    add_optional(cmd, "--min-question-turns", args.min_question_turns)
    add_optional(cmd, "--target-question-turns-low", args.target_question_turns_low)
    add_optional(cmd, "--target-question-turns-high", args.target_question_turns_high)
    add_optional(cmd, "--model", args.model)
    add_optional(cmd, "--reasoning-effort", args.reasoning_effort)
    add_optional(cmd, "--temperature", args.temperature)
    add_optional(cmd, "--max-output-tokens", args.max_output_tokens)
    add_optional(cmd, "--verbosity", args.verbosity)
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the rare-case PLT pipeline 20 times for stability scoring."
    )
    parser.add_argument("--cases-csv", type=Path, default=DEFAULT_CASES_CSV)
    parser.add_argument("--pipeline-script", type=Path, default=DEFAULT_PIPELINE_SCRIPT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--repeat-start", type=int, default=1)
    parser.add_argument("--repeat-end", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--mode",
        choices=["auto-batch", "auto-case"],
        default="auto-batch",
        help="PLT wrapper mode.",
    )
    parser.add_argument("--case-index", type=int, default=None)
    parser.add_argument("--hadm-id", default=None)
    parser.add_argument("--subject-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--with-report",
        action="store_true",
        help="Generate a Word report inside each repeat directory. Disabled by default.",
    )
    parser.add_argument("--report-python", default=None)
    parser.add_argument("--max-auto-turns", type=int, default=None)
    parser.add_argument("--min-question-turns", type=int, default=None)
    parser.add_argument("--target-question-turns-low", type=int, default=None)
    parser.add_argument("--target-question-turns-high", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--verbosity", default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.repeat_start < 1:
        raise ValueError("--repeat-start must be >= 1")
    if args.repeat_end < args.repeat_start:
        raise ValueError("--repeat-end must be >= --repeat-start")
    if args.repeat_end > 20:
        raise ValueError("--repeat-end must be <= 20 for this experiment")
    if args.mode == "auto-case" and not any([args.case_index is not None, args.hadm_id, args.subject_id]):
        raise ValueError("--mode auto-case requires --case-index, --hadm-id, or --subject-id")
    if not args.cases_csv.exists():
        raise FileNotFoundError(f"Cases CSV not found: {args.cases_csv}")
    if not args.pipeline_script.exists():
        raise FileNotFoundError(f"Pipeline script not found: {args.pipeline_script}")


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    print(f"[PLT 20x] cases_csv={args.cases_csv}", flush=True)
    print(f"[PLT 20x] output_root={args.output_root}", flush=True)
    print(f"[PLT 20x] repeats={args.repeat_start}..{args.repeat_end}", flush=True)

    for repeat_index in range(args.repeat_start, args.repeat_end + 1):
        out_dir = repeat_dir(args.output_root, repeat_index)
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_repeat_command(args, repeat_index)
        print(f"[PLT 20x] Repeat {repeat_index:02d}: {shlex.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        env = os.environ.copy()
        env["RARE_CASES_20X_REPEAT"] = str(repeat_index)
        env["RARE_CASES_20X_PIPELINE"] = "PLT"
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
        if result.returncode != 0:
            print(
                f"[PLT 20x] Repeat {repeat_index:02d} failed with exit code {result.returncode}",
                file=sys.stderr,
            )
            return result.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
