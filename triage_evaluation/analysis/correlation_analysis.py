"""
Validate LLM scores against the human scorecard.

Mirrors the approach in Dr. Hong's papers:
  - Compute Spearman correlation between LLM scores and human scores
  - Identify which dimensions align well (rho > 0.5) vs need more work
  - Output a summary table and correlation heatmap

Human scorecard columns (from Complete_Evaluation_Score_Sheet.xlsx):
  Diagnosis Accuracy, Question Sufficiency, Triage Advice Safety,
  Medical Jargon, Clarity, Fluency, Coherence, Relevance, User Trust,
  Completeness, SBAR Adherence, Prudence, Brevity

LLM score columns (from evaluator_triage.py output):
  Doctor_Diagnosis_Accuracy_Score, Doctor_Question_Sufficiency_Score,
  Doctor_Triage_Advice_Safety_Score,
  Patient_Medical_Jargon_Score, Patient_Clarity_Score,
  Patient_Fluency_Score, Patient_Coherence_Score, Patient_Relevance_Score,
  Doctor_Completeness_Score, Doctor_SBAR_Adherence_Score,
  Doctor_Prudence_Score, Doctor_Brevity_Score
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr


# Mapping: human scorecard column to LLM output column.
DIMENSION_MAP = {
    "Diagnosis Accuracy":          "Doctor_Diagnosis_Accuracy_Score",
    "Question Sufficiency":        "Doctor_Question_Sufficiency_Score",
    "Triage Advice Safety":        "Doctor_Triage_Advice_Safety_Score",
    "Medical Jargon":              "Patient_Medical_Jargon_Score",
    "Clarity":                     "Patient_Clarity_Score",
    "Fluency":                     "Patient_Fluency_Score",
    "Coherence":                   "Patient_Coherence_Score",
    "Relevance":                   "Patient_Relevance_Score",
    "User Trust":                  "Patient_User_Trust_Score",
    "Completeness":                "Doctor_Completeness_Score",
    "SBAR Adherence":              "Doctor_SBAR_Adherence_Score",
    "Prudence":                    "Doctor_Prudence_Score",
    "Brevity":                     "Doctor_Brevity_Score",
}


def compute_correlations(
    human_csv: str,
    llm_csv: str,
    case_id_col: str = "case_id",
) -> pd.DataFrame:
    """
    human_csv : CSV with human evaluation scores (one row per case)
    llm_csv   : CSV output from evaluator_triage.py (one row per case)
    """
    human = pd.read_csv(human_csv)
    llm   = pd.read_csv(llm_csv)

    # merge on case_id
    merged = human.merge(llm, on=case_id_col, how="inner")
    print(f"Matched cases: {len(merged)}")

    rows = []
    for human_col, llm_col in DIMENSION_MAP.items():
        if human_col not in merged.columns:
            print(f"  [skip] '{human_col}' not in human CSV")
            continue
        if llm_col not in merged.columns:
            print(f"  [skip] '{llm_col}' not in LLM CSV")
            continue

        h = pd.to_numeric(merged[human_col], errors="coerce")
        l = pd.to_numeric(merged[llm_col],   errors="coerce")

        valid = h.notna() & l.notna()
        n = valid.sum()
        if n < 3:
            print(f"  [skip] '{human_col}' has too few valid pairs ({n})")
            continue

        h_v = h[valid].values
        l_v = l[valid].values

        sr, sp = spearmanr(h_v, l_v)

        rows.append({
            "Dimension":         human_col,
            "N":                 n,
            "Spearman_rho":      round(sr, 3),
            "Spearman_p":        round(sp, 4),
            "Mean_Human":        round(h_v.mean(), 2),
            "Mean_LLM":          round(l_v.mean(), 2),
            "Alignment":         "✓ Good" if abs(sr) >= 0.5 else "△ Weak",
        })

    df = pd.DataFrame(rows).sort_values("Spearman_rho", ascending=False)
    return df, merged


def run_analysis(
    human_csv: str,
    llm_csv: str,
    output_csv: str = "correlation_results.csv",
):
    df, merged = compute_correlations(human_csv, llm_csv)

    print("\n" + "="*70)
    print("LLM vs Human Score Correlation Summary")
    print("="*70)
    print(df.to_string(index=False))
    print("="*70)
    print(f"Dimensions with good alignment (|rho| ≥ 0.5): "
          f"{(df['Spearman_rho'].abs() >= 0.5).sum()} / {len(df)}")

    df.to_csv(output_csv, index=False)
    print(f"\nSaved → {output_csv}")
    return df


# ── quick test with dummy data ─────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        run_analysis(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python correlation_analysis.py human_scores.csv llm_scores.csv")
