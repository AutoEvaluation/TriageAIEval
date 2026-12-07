"""Run the non-GPT Claude sensitivity analysis using the final v5.2 rubric."""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

# Allow direct execution from a source checkout without installing the package.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from triage_evaluation.llm_evaluator.evaluator_triage_blockwise_claude_v5_2 import (
    DEFAULT_CLAUDE_MODEL,
    TriageClaudeEvaluatorBlockwiseV5_2,
)


MODES = ("plt_reference_free", "rplt_reference_free", "rplt_reference_based")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def build_combined_reference(case_id: str, reference_root: Path) -> Optional[str]:
    parts = []
    for folder_name, title in (
        ("hpf", "Clinician Reference A"),
        ("mahmoud", "Clinician Reference B"),
    ):
        path = reference_root / folder_name / f"{case_id}.txt"
        if path.exists():
            parts.append(f"{title}:\n{read_text(path).strip()}")
    return "\n\n".join(parts) if parts else None


def selected_modes(mode: str) -> Iterable[str]:
    return MODES if mode == "all" else (mode,)


def load_completed(raw_path: Path) -> set[tuple[str, str, int]]:
    if not raw_path.exists():
        return set()
    frame = pd.read_csv(raw_path, usecols=["mode", "case_id", "run_index"])
    return {
        (str(row.mode), str(row.case_id), int(row.run_index))
        for row in frame.itertuples(index=False)
    }


def append_record(raw_path: Path, record: Dict) -> None:
    frame = pd.DataFrame([record])
    frame.to_csv(raw_path, mode="a", header=not raw_path.exists(), index=False)


def aggregate_runs(raw_path: Path, output_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(raw_path, dtype={"case_id": str})
    score_columns = [column for column in raw.columns if column.endswith("_Score")]
    rows = []
    for (mode, case_id), group in raw.groupby(["mode", "case_id"], sort=True):
        row: Dict[str, object] = {
            "mode": mode,
            "case_id": case_id,
            "n_successful_runs": int(group["run_index"].nunique()),
            "provider": group["provider"].iloc[0],
            "model_name": group["model_name"].iloc[0],
            "prompt_version": group["prompt_version"].iloc[0],
            "gold_standard_used": bool(group["gold_standard_used"].iloc[0]),
        }
        for column in score_columns:
            values = pd.to_numeric(group[column], errors="coerce").dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            # Preserve the original score-column names so existing agreement code uses the medians.
            row[column] = float(np.median(values))
            row[f"{column}_mean"] = round(float(np.mean(values)), 3)
            row[f"{column}_std"] = round(float(np.std(values, ddof=0)), 3)
            row[f"{column}_min"] = float(np.min(values))
            row[f"{column}_max"] = float(np.max(values))
            row[f"{column}_raw"] = str(values.tolist())
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    return result


def mode_inputs(
    mode: str,
    root: Path,
    ehr_dir: str,
    plt_dir: str,
    rplt_dir: str,
    reference_root: str,
) -> Iterable[tuple[str, str, str, Optional[str]]]:
    ai_dir = root / (plt_dir if mode == "plt_reference_free" else rplt_dir)
    references = root / reference_root
    for ai_path in sorted(ai_dir.glob("*.txt")):
        ehr_path = root / ehr_dir / ai_path.name
        if not ehr_path.exists():
            print(f"[skip] Missing EHR case for {ai_path.stem}", flush=True)
            continue
        reference = (
            build_combined_reference(ai_path.stem, references)
            if mode == "rplt_reference_based"
            else None
        )
        if mode == "rplt_reference_based" and not reference:
            print(f"[skip] Missing clinician reference for {ai_path.stem}", flush=True)
            continue
        yield ai_path.stem, read_text(ehr_path), read_text(ai_path), reference


def evaluate_job(evaluator, job, max_attempts):
    mode, case_id, run_index, ehr_text, ai_text, reference = job
    for attempt in range(1, max_attempts + 1):
        try:
            record = evaluator.evaluate_case(case_id, ehr_text, ai_text, reference)
            record.update({"mode": mode, "run_index": run_index})
            return job, record, None
        except Exception as error:
            if attempt == max_attempts:
                return job, None, str(error)
            time.sleep(2 ** attempt)
    return job, None, "evaluation failed without an exception"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("TRIAGE_EVAL_ROOT", os.getcwd()))
    parser.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL))
    parser.add_argument("--mode", choices=("all",) + MODES, default="all")
    parser.add_argument("--n-runs", type=int, default=7)
    parser.add_argument("--ehr-dir", default="ehr_cases")
    parser.add_argument("--rplt-dir", default="external_ai_outputs/in_house")
    parser.add_argument("--plt-dir", default="external_ai_outputs/benchmark")
    parser.add_argument("--reference-root", default="gold_standard_outputs")
    parser.add_argument("--output-dir", default="claude_sensitivity/results")
    parser.add_argument("--case-limit", type=int, help="Limit cases per mode for a smoke test.")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent case-run evaluations.")
    args = parser.parse_args()

    if args.n_runs < 1:
        parser.error("--n-runs must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "claude_v5_2_repeated_raw.csv"
    aggregate_path = output_dir / "claude_v5_2_case_medians.csv"

    evaluator = TriageClaudeEvaluatorBlockwiseV5_2(model_name=args.model)
    completed = load_completed(raw_path)

    jobs = []
    for mode in selected_modes(args.mode):
        cases = list(
            mode_inputs(
                mode,
                root,
                args.ehr_dir,
                args.plt_dir,
                args.rplt_dir,
                args.reference_root,
            )
        )
        if args.case_limit is not None:
            cases = cases[: args.case_limit]

        for case_id, ehr_text, ai_text, reference in cases:
            for run_index in range(1, args.n_runs + 1):
                key = (mode, case_id, run_index)
                if key in completed:
                    print(f"[resume] {mode} {case_id} run {run_index}", flush=True)
                    continue
                jobs.append((mode, case_id, run_index, ehr_text, ai_text, reference))

    print(f"Scheduled {len(jobs)} pending case-runs with {args.workers} workers.", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_job, evaluator, job, args.max_attempts) for job in jobs]
        for future in as_completed(futures):
            job, record, error = future.result()
            mode, case_id, run_index, _, _, _ = job
            if error:
                print(f"[failed] {mode} {case_id} run {run_index}: {error}", flush=True)
                continue
            append_record(raw_path, record)
            completed.add((mode, case_id, run_index))
            print(f"[done] {mode} {case_id} run {run_index}/{args.n_runs}", flush=True)
            aggregate_runs(raw_path, aggregate_path)

    if raw_path.exists():
        result = aggregate_runs(raw_path, aggregate_path)
        print(f"Saved {len(result)} case-mode summaries to {aggregate_path}")
    else:
        print("No successful evaluations were recorded.")


if __name__ == "__main__":
    main()
