#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RARE_CASES_ROOT = SCRIPT_DIR.parent
SIMULATION_ROOT = RARE_CASES_ROOT.parent
PROJECT_ROOT = SIMULATION_ROOT.parent
BENCHMARK_ROOT = Path(
    os.environ.get(
        "TRIAGE_PLT_BENCHMARK_ROOT",
        PROJECT_ROOT / "benchmarks" / "plt_conversation_benchmark",
    )
).expanduser()
BENCHMARK_SCRIPT = BENCHMARK_ROOT / "run_benchmark_chat.py"
AGENT_PROMPT = BENCHMARK_ROOT / "prompts" / "ed_triage_benchmark_system_prompt.md"
PATIENT_PROMPT = BENCHMARK_ROOT / "prompts" / "patient_simulator_system_prompt.md"
DEFAULT_INPUT_DOCX = RARE_CASES_ROOT / "data" / "rare_disease cases.docx"
DEFAULT_CASES_CSV = RARE_CASES_ROOT / "data" / "rare_cases_benchmark.csv"
DEFAULT_OUTPUT_DIR = RARE_CASES_ROOT / "output"
DEFAULT_REPORT_PATH = DEFAULT_OUTPUT_DIR / "Rare_Cases_Report.docx"

sys.path.insert(0, str(SCRIPT_DIR))
from convert_rare_docx_to_cases_csv import convert_docx_to_csv  # noqa: E402


def add_optional(cmd: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        cmd.extend([flag, str(value)])


def build_benchmark_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        sys.executable,
        str(BENCHMARK_SCRIPT),
        "--mode",
        args.mode,
        "--cases-csv",
        str(args.cases_csv),
        "--output-dir",
        str(args.output_dir),
        "--prompt",
        str(AGENT_PROMPT),
        "--patient-prompt",
        str(PATIENT_PROMPT),
    ]
    add_optional(cmd, "--case-index", args.case_index)
    add_optional(cmd, "--hadm-id", args.hadm_id)
    add_optional(cmd, "--subject-id", args.subject_id)
    add_optional(cmd, "--limit", args.limit)
    add_optional(cmd, "--session-label", args.session_label)
    add_optional(cmd, "--max-auto-turns", args.max_auto_turns)
    add_optional(cmd, "--min-question-turns", args.min_question_turns)
    add_optional(cmd, "--target-question-turns-low", args.target_question_turns_low)
    add_optional(cmd, "--target-question-turns-high", args.target_question_turns_high)
    add_optional(cmd, "--model", args.model)
    add_optional(cmd, "--reasoning-effort", args.reasoning_effort)
    add_optional(cmd, "--temperature", args.temperature)
    add_optional(cmd, "--max-output-tokens", args.max_output_tokens)
    add_optional(cmd, "--verbosity", args.verbosity)
    if args.resume:
        cmd.append("--resume")
    return cmd


def python_can_import(python_executable: str, module_name: str) -> bool:
    result = subprocess.run(
        [python_executable, "-c", f"import {module_name}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def candidate_report_pythons(requested_python: str | None) -> list[str]:
    raw_candidates = [
        requested_python,
        sys.executable,
        "/usr/bin/python",
        "/usr/bin/python3",
        shutil.which("python"),
        shutil.which("python3"),
    ]
    candidates: list[str] = []
    for candidate in raw_candidates:
        if not candidate:
            continue
        if candidate in candidates:
            continue
        candidates.append(candidate)
    return candidates


def resolve_report_python(requested_python: str | None) -> str:
    candidates = candidate_report_pythons(requested_python)
    for candidate in candidates:
        if python_can_import(candidate, "docx"):
            return candidate

    if requested_python:
        raise RuntimeError(
            f"Requested --report-python cannot import python-docx: {requested_python}"
        )
    raise RuntimeError(
        "Could not find a Python executable with python-docx installed. "
        "Install python-docx in the current environment, pass --report-python "
        "pointing to a compatible Python, or use --skip-report."
    )


def build_report_command(args: argparse.Namespace, report_python: str) -> list[str]:
    return [
        report_python,
        str(SCRIPT_DIR / "generate_rare_cases_report.py"),
        "--sessions-dir",
        str(args.output_dir),
        "--output-path",
        str(args.report_path),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the ED triage benchmark pipeline on rare-case data."
    )
    parser.add_argument("--input-docx", type=Path, default=DEFAULT_INPUT_DOCX)
    parser.add_argument("--cases-csv", type=Path, default=DEFAULT_CASES_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--mode",
        choices=["auto-batch", "auto-case"],
        default="auto-batch",
        help="Rare-case wrapper supports automated benchmark modes.",
    )
    parser.add_argument("--case-index", type=int, default=None)
    parser.add_argument("--hadm-id", default=None)
    parser.add_argument("--subject-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--report-python",
        default=None,
        help=(
            "Python executable used only for Word report generation. "
            "It must have python-docx installed."
        ),
    )
    parser.add_argument("--session-label", default=None)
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


def main() -> int:
    args = parse_args()

    if not BENCHMARK_SCRIPT.exists():
        raise RuntimeError(f"Benchmark script not found: {BENCHMARK_SCRIPT}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_convert:
        if not args.cases_csv.exists():
            raise RuntimeError(f"--skip-convert was used but CSV is missing: {args.cases_csv}")
    else:
        rows = convert_docx_to_csv(args.input_docx, args.cases_csv)
        print(f"Prepared benchmark CSV: {args.cases_csv} ({len(rows)} cases)")

    benchmark_cmd = build_benchmark_command(args)
    report_cmd: list[str] | None = None
    if not args.skip_report:
        report_python = resolve_report_python(args.report_python)
        report_cmd = build_report_command(args, report_python)

    print("Benchmark command:")
    print("  " + shlex.join(benchmark_cmd))

    if report_cmd:
        print("Report command:")
        print("  " + shlex.join(report_cmd))

    if args.dry_run:
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required to run the benchmark pipeline.")

    result = subprocess.run(benchmark_cmd, cwd=SIMULATION_ROOT)
    if result.returncode != 0:
        return result.returncode

    if report_cmd:
        report_result = subprocess.run(report_cmd, cwd=SIMULATION_ROOT)
        return report_result.returncode

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
