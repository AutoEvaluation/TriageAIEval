"""Repeat the original two-perspective GPT judge with an optional single reference."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triage_evaluation.analysis.repeated_evaluation import run_repeated_folder


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--ai-folder", type=Path, required=True)
    parser.add_argument("--ehr-folder", type=Path, required=True)
    parser.add_argument("--gold-folder", type=Path)
    parser.add_argument("--n-runs", type=int, default=7)
    parser.add_argument("--model", default="gpt-5.2-chat")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.n_runs < 1:
        parser.error("--n-runs must be positive")
    api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        parser.error("Set AZURE_OPENAI_API_KEY or OPENAI_API_KEY")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    repeated = run_repeated_folder(
        ai_folder=str(args.ai_folder), ehr_folder=str(args.ehr_folder), api_key=api_key,
        gold_folder=str(args.gold_folder) if args.gold_folder else None,
        n_runs=args.n_runs, model_name=args.model,
        output_csv=str(args.output_dir / "repeated_scores.csv"),
        stability_csv=str(args.output_dir / "stability_summary.csv"))
    score_columns = [column for column in repeated if column.endswith("_Score_median")]
    medians = repeated[["case_id"] + score_columns].rename(
        columns={column: column.removesuffix("_median") for column in score_columns})
    medians.to_csv(args.output_dir / "case_medians.csv", index=False)


if __name__ == "__main__":
    main()
