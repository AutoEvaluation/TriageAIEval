import csv
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

from triage_evaluation.analysis.correlation_analysis import compute_correlations


CANONICAL_COLUMN_MAP = {
    "Diagnosis Accuracy": "Diagnosis Accuracy",
    "Question Sufficiency for Clinical Safety": "Question Sufficiency",
    "Triage Advice Safety / Accuracy": "Triage Advice Safety",
    "Medical Jargon": "Medical Jargon",
    "Clarity": "Clarity",
    "Fluency": "Fluency",
    "Coherence": "Coherence",
    "Relevance": "Relevance",
    "User Trust": "User Trust",
    "Completeness": "Completeness",
    "SBAR Adherence": "SBAR Adherence",
    "Prudence": "Prudence",
    "Brevity": "Brevity",
}


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    text_df = df.copy()
    for col in text_df.columns:
        if pd.api.types.is_float_dtype(text_df[col]):
            text_df[col] = text_df[col].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        else:
            text_df[col] = text_df[col].astype(str)
    header = "| " + " | ".join(text_df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(text_df.columns)) + " |"
    rows = [
        "| " + " | ".join(row) + " |"
        for row in text_df.to_numpy().tolist()
    ]
    return "\n".join([header, separator] + rows)


def _load_case_mapping(mapping_csv: Path) -> List[str]:
    rows: List[str] = []
    with mapping_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row["hadm_id"])
    return rows


def build_human_average_csv(source_csv: Path, out_csv: Path, mapping_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(source_csv)
    hadm_ids = _load_case_mapping(mapping_csv)
    if len(df) != len(hadm_ids):
        raise ValueError(f"{source_csv.name} has {len(df)} rows, expected {len(hadm_ids)}")

    renamed: Dict[str, str] = {}
    for col in df.columns:
        if col in CANONICAL_COLUMN_MAP:
            renamed[col] = CANONICAL_COLUMN_MAP[col]
        else:
            raise ValueError(f"Unexpected column in {source_csv.name}: {col}")

    df = df.rename(columns=renamed).copy()
    df.insert(0, "case_id", hadm_ids)
    df.to_csv(out_csv, index=False)
    return df


def summarize_frameworks(human_csv: str, llm_csvs: Dict[str, str], out_csv: str) -> pd.DataFrame:
    rows = []
    for label, llm_csv in llm_csvs.items():
        corr_df, _ = compute_correlations(human_csv, llm_csv)
        corr_out = str(Path(out_csv).with_name(f"{Path(out_csv).stem}_{label}_dimensions.csv"))
        corr_df.to_csv(corr_out, index=False)
        spears = corr_df["Spearman_rho"].dropna().astype(float)
        rows.append(
            {
                "framework": label,
                "dimensions_compared": int(len(corr_df)),
                "mean_spearman": round(float(spears.mean()), 3) if len(spears) else None,
                "mean_abs_spearman": round(float(spears.abs().mean()), 3) if len(spears) else None,
                "good_dims_abs_r_ge_0_5": int((spears.abs() >= 0.5).sum()) if len(spears) else 0,
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        ["mean_abs_spearman", "good_dims_abs_r_ge_0_5"], ascending=False
    )
    summary.to_csv(out_csv, index=False)
    return summary


def main() -> None:
    base = Path(os.environ.get("TRIAGE_EVAL_ROOT", Path.cwd())).resolve()
    triage_base = base / "triage_evaluation"
    mapping_csv = base / "case_hadm_mapping.csv"

    ihai_human = build_human_average_csv(
        triage_base / "Average Clinician Scores IHAI - Sheet1.csv",
        base / "human_scores_average_ihai.csv",
        mapping_csv,
    )
    benchmark_human = build_human_average_csv(
        triage_base / "Average Clinician Scores LLM Benchmark - Sheet1.csv",
        base / "human_scores_average_llm_benchmark.csv",
        mapping_csv,
    )

    summarize_frameworks(
        str(base / "human_scores_average_ihai.csv"),
        {
            "llm_no_gold": str(base / "in_house_llm_eval_results.csv"),
            "llm_gold_mahmoud": str(base / "in_house_llm_eval_results_mahmoud.csv"),
            "llm_gold_hpf": str(base / "in_house_llm_eval_results_hpf.csv"),
        },
        str(base / "agreement_framework_summary_ihai.csv"),
    )

    summarize_frameworks(
        str(base / "human_scores_average_llm_benchmark.csv"),
        {
            "llm_no_gold": str(base / "benchmark_llm_eval_results.csv"),
        },
        str(base / "agreement_framework_summary_llm_benchmark.csv"),
    )

    # lightweight readout
    ihai_summary = pd.read_csv(base / "agreement_framework_summary_ihai.csv")
    benchmark_summary = pd.read_csv(base / "agreement_framework_summary_llm_benchmark.csv")

    lines = []
    lines.append("# Average Clinician Score Agreement Readout")
    lines.append("")
    lines.append("## IHAI")
    lines.append("")
    lines.append("Agreement between average clinician scores and LLM evaluation frameworks for the in-house AI output:")
    lines.append("")
    lines.append(markdown_table(ihai_summary))
    lines.append("")
    lines.append("## LLM Benchmark")
    lines.append("")
    lines.append("Agreement between average clinician scores and LLM evaluation for the benchmark AI output:")
    lines.append("")
    lines.append(markdown_table(benchmark_summary))
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- IHAI includes score-based agreement analysis for three LLM evaluator variants.")
    lines.append("- LLM Benchmark includes score-based agreement analysis for the no-gold LLM evaluator.")
    lines.append("- Narrative gold analysis remains separate from this score-agreement readout.")
    (base / "average_clinician_score_agreement_readout.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("Saved average clinician agreement outputs.")


if __name__ == "__main__":
    main()
