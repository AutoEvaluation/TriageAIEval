"""
repeated_evaluation.py  —  Stability Analysis for LLM Evaluator
================================================================
Runs the LLM evaluator multiple times per case to assess score stability.
Mirrors the approach in ADS paper (npj Digital Medicine 2025):
  - Run GPT-5.2 Chat evaluator N times (default: 7)
  - Compute median score per dimension (used as final score)
  - Compute variance/std to assess consistency
  - Flag dimensions with high variance (unstable scoring)
"""

import os
import pandas as pd
import numpy as np
from datetime import date
from typing import Optional
from triage_evaluation.llm_evaluator.evaluator_triage import (
    DEFAULT_MODEL_NAME,
    TriageLLMEvaluator,
)


def run_repeated_evaluation(
    case_id: str,
    ehr_text: str,
    ai_text: str,
    evaluator: TriageLLMEvaluator,
    n_runs: int = 7,
    gold_text: Optional[str] = None,
) -> dict:
    """
    Run LLM evaluator n_runs times for a single case.
    Returns median, std, and all raw scores per dimension.
    """
    all_results = []

    for i in range(n_runs):
        try:
            result = evaluator.evaluate_case(
                case_id=case_id,
                ehr_case=ehr_text,
                ai_output=ai_text,
                gold_standard=gold_text,
            )
            all_results.append(result)
            print(f"    run {i+1}/{n_runs} done", flush=True)
        except Exception as e:
            print(f"    run {i+1}/{n_runs} failed: {e}", flush=True)

    if not all_results:
        return {"case_id": case_id, "error": "all_runs_failed"}

    # Get all score columns
    score_cols = [c for c in all_results[0].keys() if c.endswith("_Score")]

    summary = {"case_id": case_id, "n_runs": len(all_results)}

    for col in score_cols:
        values = [r[col] for r in all_results if r.get(col) is not None]
        if not values:
            continue
        arr = np.array(values, dtype=float)
        summary[f"{col}_median"] = round(float(np.median(arr)), 3)
        summary[f"{col}_mean"]   = round(float(np.mean(arr)),   3)
        summary[f"{col}_std"]    = round(float(np.std(arr)),    3)
        summary[f"{col}_min"]    = round(float(np.min(arr)),    3)
        summary[f"{col}_max"]    = round(float(np.max(arr)),    3)
        # Raw scores for inspection
        summary[f"{col}_raw"]    = str(values)

    return summary


def run_repeated_folder(
    ai_folder: str,
    ehr_folder: str,
    api_key: str,
    gold_folder: Optional[str] = None,
    n_runs: int = 7,
    output_csv: str = "repeated_eval_results.csv",
    stability_csv: str = "stability_analysis.csv",
    evaluation_date: Optional[str] = None,
    model_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run repeated evaluation for all cases in a folder.
    Saves both full results and a stability summary.
    """
    evaluation_date = evaluation_date or date.today().isoformat()
    model_name = model_name or DEFAULT_MODEL_NAME
    evaluator = TriageLLMEvaluator(api_key=api_key, model_name=model_name)
    records = []

    for fname in sorted(os.listdir(ai_folder)):
        if not fname.endswith(".txt"):
            continue

        case_id = fname.replace(".txt", "")
        print(f"\nCase: {case_id}", flush=True)

        ehr_path = os.path.join(ehr_folder, fname)
        if not os.path.exists(ehr_path):
            print(f"  [skip] no EHR file for {case_id}", flush=True)
            continue

        ehr_text = open(ehr_path, encoding="utf-8", errors="replace").read()
        ai_text  = open(os.path.join(ai_folder, fname),
                        encoding="utf-8", errors="replace").read()

        gold_text = None
        if gold_folder:
            gpath = os.path.join(gold_folder, fname)
            if os.path.exists(gpath):
                gold_text = open(gpath, encoding="utf-8", errors="replace").read()

        result = run_repeated_evaluation(
            case_id=case_id,
            ehr_text=ehr_text,
            ai_text=ai_text,
            evaluator=evaluator,
            n_runs=n_runs,
            gold_text=gold_text,
        )
        result["evaluation_date"] = evaluation_date
        result["model_name"] = model_name
        result["gold_standard_used"] = gold_text is not None
        result["gold_folder"] = gold_folder or ""
        records.append(result)
        pd.DataFrame(records).to_csv(output_csv, index=False)
        print(f"  interim results saved → {output_csv}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"\nFull results saved → {output_csv}", flush=True)

    # Stability summary — flag dimensions with std > 0.5 (unstable)
    stability = _compute_stability_summary(df)
    stability.to_csv(stability_csv, index=False)
    print(f"Stability summary saved → {stability_csv}", flush=True)

    return df


def _compute_stability_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize stability across all cases per dimension.
    Flags dimensions where mean std > 0.5 as unstable.
    """
    std_cols = [c for c in df.columns if c.endswith("_std")]
    rows = []

    for col in std_cols:
        dim = col.replace("_std", "")
        mean_std = df[col].mean()
        rows.append({
            "Dimension":    dim,
            "Mean_Std":     round(mean_std, 3),
            "Max_Std":      round(df[col].max(), 3),
            "Stable":       "✓" if mean_std <= 0.5 else "△ Unstable",
        })

    stability = pd.DataFrame(rows).sort_values("Mean_Std", ascending=False)
    if "evaluation_date" in df.columns:
        stability.insert(0, "evaluation_date", df["evaluation_date"].dropna().iloc[0])
    if "model_name" in df.columns:
        stability.insert(1, "model_name", df["model_name"].dropna().iloc[0])
    if "n_runs" in df.columns:
        stability.insert(2, "n_runs", int(df["n_runs"].dropna().max()))
    return stability


# ── Quick test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    api_key = os.environ.get("OPENAI_API_KEY") or input("OpenAI API key: ")

    evaluator = TriageLLMEvaluator(api_key=api_key, model_name=DEFAULT_MODEL_NAME)

    sample_ehr = "Patient: 45M with 2hr chest pain, pressure-like, radiating to left arm."
    sample_ai  = """
    AI: Can you describe the pain?
    Patient: Pressure-like, radiating to left arm.
    AI: This sounds serious. Please go to the ER immediately.
    ESI Level: 2
    SBAR Summary:
    Situation: 45M with acute chest pain.
    Background: 2hr history, pressure-like, left arm radiation.
    Assessment: Likely ACS.
    Recommendation: Immediate ED evaluation. ESI 2.
    """

    print("Running 3 repeated evaluations on sample case...")
    result = run_repeated_evaluation(
        case_id="test_001",
        ehr_text=sample_ehr,
        ai_text=sample_ai,
        evaluator=evaluator,
        n_runs=3,
    )

    print("\nStability results:")
    for k, v in result.items():
        if "_std" in k or "_median" in k:
            print(f"  {k}: {v}")
