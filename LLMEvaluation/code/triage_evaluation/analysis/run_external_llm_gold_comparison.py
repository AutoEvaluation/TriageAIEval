import os
from pathlib import Path

import pandas as pd

from triage_evaluation.llm_evaluator.evaluator_triage import TriageLLMEvaluator


def run_for_gold(gold_label: str) -> None:
    base = Path(os.environ.get("TRIAGE_EVAL_ROOT", Path.cwd())).resolve()
    ehr_folder = base / "ehr_cases"
    in_house_folder = base / "external_ai_outputs" / "in_house"
    benchmark_folder = base / "external_ai_outputs" / "benchmark"
    gold_folder = base / "gold_standard_outputs" / gold_label

    api_key = os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set AZURE_OPENAI_API_KEY or OPENAI_API_KEY before running this script.")

    evaluator = TriageLLMEvaluator(api_key=api_key)

    in_house = evaluator.evaluate_folder(
        ehr_folder=str(ehr_folder),
        ai_folder=str(in_house_folder),
        gold_folder=str(gold_folder),
        output_csv=str(base / f"in_house_llm_eval_results_{gold_label}.csv"),
    )
    benchmark = evaluator.evaluate_folder(
        ehr_folder=str(ehr_folder),
        ai_folder=str(benchmark_folder),
        gold_folder=str(gold_folder),
        output_csv=str(base / f"benchmark_llm_eval_results_{gold_label}.csv"),
    )

    score_cols = [c for c in in_house.columns if c.endswith("_Score")]
    summary_rows = []
    for name, df in [("in_house", in_house), ("benchmark", benchmark)]:
        for metric in score_cols:
            summary_rows.append({
                "dataset": name,
                "gold_standard": gold_label,
                "metric": metric,
                "mean": round(df[metric].mean(), 4),
                "std": round(df[metric].std(), 4),
                "min": round(df[metric].min(), 4),
                "max": round(df[metric].max(), 4),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(base / f"llm_dataset_summary_{gold_label}.csv", index=False)

    case_compare = in_house[["case_id"] + score_cols].merge(
        benchmark[["case_id"] + score_cols],
        on="case_id",
        suffixes=("_in_house", "_benchmark"),
    )
    for metric in score_cols:
        case_compare[f"{metric}_delta_in_house_minus_benchmark"] = (
            case_compare[f"{metric}_in_house"] - case_compare[f"{metric}_benchmark"]
        ).round(4)
    case_compare.to_csv(base / f"llm_case_comparison_{gold_label}.csv", index=False)

    pivot = summary.pivot(index="metric", columns="dataset", values="mean").reset_index()
    if {"in_house", "benchmark"}.issubset(pivot.columns):
        pivot["delta_in_house_minus_benchmark"] = (
            pivot["in_house"] - pivot["benchmark"]
        ).round(4)
    pivot.to_csv(base / f"llm_mean_comparison_{gold_label}.csv", index=False)

    print(f"Saved outputs for gold standard: {gold_label}")


def main() -> None:
    for gold_label in ["mahmoud", "hpf"]:
        run_for_gold(gold_label)


if __name__ == "__main__":
    main()
