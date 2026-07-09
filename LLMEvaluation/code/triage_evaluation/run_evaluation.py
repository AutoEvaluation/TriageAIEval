"""
Main entry point for triage AI evaluation utilities.

Examples:

  python -m triage_evaluation.run_evaluation --mode auto --ai_folder ai_outputs_hadm/
  python -m triage_evaluation.run_evaluation --mode llm --ehr_folder ehr_cases/ --ai_folder ai_outputs_hadm/
  python -m triage_evaluation.run_evaluation --mode corr --human_csv human_scores.csv --llm_csv llm_eval_results.csv
"""

import os
import argparse
from getpass import getpass


def run_auto(args):
    try:
        from .auto_metrics.auto_metrics.auto_metrics import AutoEvaluator
    except ImportError:
        from auto_metrics.auto_metrics.auto_metrics import AutoEvaluator

    evaluator = AutoEvaluator()

    df = evaluator.evaluate_folder(
        ai_folder=args.ai_folder,
        gold_folder = getattr(args, "gold_folder", None),
        output_csv="auto_metrics_results.csv",
    )

    print("\nAuto metrics summary")
    summary_cols = ["case_id", "word_count", "perplexity",
                    "flesch_reading_ease", "medical_term_density", "gold_standard_used"]
    available = [c for c in summary_cols if c in df.columns]
    print(df[available].to_string(index=False))


def run_llm(args):
    api_key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("AZURE_OPENAI_API_KEY")
        or getpass("OpenAI API key: ")
    )
    os.environ["OPENAI_API_KEY"] = api_key

    raise NotImplementedError(
        "Batch LLM judging for the final manuscript is implemented in "
        "scripts/run_llm_judge_v5_2.py so reference-free and reference-based "
        "runs are labeled consistently."
    )

def run_corr(args):
    try:
        from .analysis.correlation_analysis import run_analysis
    except ImportError:
        from analysis.correlation_analysis import run_analysis
    run_analysis(args.human_csv, args.llm_csv)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Triage AI Evaluation Pipeline")
    parser.add_argument("--mode",        choices=["auto", "llm", "corr", "all"], required=True)
    parser.add_argument("--ai_folder",   default="ai_outputs_hadm/", help="Folder of AI output .txt files")
    parser.add_argument("--ehr_folder",  default="ehr_cases/",       help="Folder of EHR case .txt files")
    parser.add_argument("--gold_folder", default=None,               help="Folder of gold standard .txt files (optional)")
    parser.add_argument("--human_csv",   default="human_scores.csv",     help="Human evaluation scores CSV")
    parser.add_argument("--llm_csv",     default="llm_eval_results.csv", help="LLM evaluation scores CSV")
    parser.add_argument("--model",       default="gpt-5.2-chat", help="LLM judge model or deployment name")
    args = parser.parse_args()

    if args.mode == "auto":
        run_auto(args)
    elif args.mode == "llm":
        run_llm(args)
    elif args.mode == "corr":
        run_corr(args)
    elif args.mode == "all":
        run_auto(args)
        run_llm(args)
