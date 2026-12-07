import os
from pathlib import Path
from shutil import copyfile
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(os.environ.get("TRIAGE_EVAL_ROOT", Path.cwd())).resolve()
OUT_DIR = ROOT / "figure4"


DIMENSION_ORDER = [
    "Diagnosis Accuracy",
    "Triage Advice Safety",
    "Question Sufficiency",
    "Clarity",
    "Fluency",
    "Coherence",
    "Relevance",
    "Medical Jargon",
    "Completeness",
    "SBAR Adherence",
    "Prudence",
    "Brevity",
]

NONCLINICIAN_DIMENSION_ORDER = [
    "Medical Jargon",
    "Clarity",
    "Fluency",
    "Coherence",
    "Relevance",
]


AUTO_CANDIDATE_MAP = {
    "Medical Jargon": [("medical_term_density", -1), ("medical_term_count", -1)],
    "Clarity": [("flesch_reading_ease", 1)],
    "Fluency": [("perplexity", -1)],
    "Completeness": [("rougeLsum_f1", 1), ("meteor", 1), ("bertscore_recall", 1)],
    "Relevance": [("bertscore_f1", 1), ("bertscore_precision", 1)],
}


HUMAN_TO_LLM = {
    "Diagnosis Accuracy": "Doctor_Diagnosis_Accuracy_Score",
    "Question Sufficiency": "Doctor_Question_Sufficiency_Score",
    "Triage Advice Safety": "Doctor_Triage_Advice_Safety_Score",
    "Medical Jargon": "Patient_Medical_Jargon_Score",
    "Clarity": "Patient_Clarity_Score",
    "Fluency": "Patient_Fluency_Score",
    "Coherence": "Patient_Coherence_Score",
    "Relevance": "Patient_Relevance_Score",
    "Completeness": "Doctor_Completeness_Score",
    "SBAR Adherence": "Doctor_SBAR_Adherence_Score",
    "Prudence": "Doctor_Prudence_Score",
    "Brevity": "Doctor_Brevity_Score",
}


PRETTY_ROWS = {
    "Diagnosis Accuracy": "Diagnosis accuracy",
    "Triage Advice Safety": "Triage recommendation",
    "Question Sufficiency": "Question sufficiency",
    "Clarity": "Clarity",
    "Fluency": "Fluency",
    "Coherence": "Coherence",
    "Relevance": "Relevance",
    "Medical Jargon": "Medical terminology",
    "Completeness": "Summary completeness",
    "SBAR Adherence": "SBAR adherence",
    "Prudence": "Clinical prudence",
    "Brevity": "Brevity",
    "User Trust": "User trust",
}


def corr(h: pd.Series, x: pd.Series) -> float:
    valid = h.notna() & x.notna()
    if valid.sum() < 3:
        return np.nan
    return float(spearmanr(h[valid].astype(float), x[valid].astype(float))[0])


def average_case_level_csv(a_path: Path, b_path: Path) -> pd.DataFrame:
    a = pd.read_csv(a_path)
    b = pd.read_csv(b_path)
    merged = a.merge(b, on="case_id", suffixes=("_a", "_b"))
    out = pd.DataFrame({"case_id": merged["case_id"]})
    for col in a.columns:
        if col == "case_id":
            continue
        ca = f"{col}_a"
        cb = f"{col}_b"
        if ca in merged.columns and cb in merged.columns:
            if pd.api.types.is_numeric_dtype(merged[ca]) and pd.api.types.is_numeric_dtype(merged[cb]):
                out[col] = (merged[ca] + merged[cb]) / 2.0
            else:
                out[col] = merged[ca]
    return out


def load_nonclinician_scores(path: Path) -> pd.DataFrame:
    scores = pd.read_csv(path)
    mapping = pd.read_csv(ROOT / "case_hadm_mapping.csv")
    if len(scores) != len(mapping):
        raise ValueError(f"{path.name} has {len(scores)} rows, expected {len(mapping)}")
    scores = scores.copy()
    scores.insert(0, "case_id", mapping["hadm_id"])
    return scores


def build_heatmap_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rplt_human = pd.read_csv(ROOT / "human_scores_average_ihai.csv")
    plt_human = pd.read_csv(ROOT / "human_scores_average_llm_benchmark.csv")

    rplt_no_gold = pd.read_csv(ROOT / "in_house_llm_eval_results.csv")
    plt_no_gold = pd.read_csv(ROOT / "benchmark_llm_eval_results.csv")
    rplt_hm = average_case_level_csv(
        ROOT / "in_house_llm_eval_results_hpf.csv",
        ROOT / "in_house_llm_eval_results_mahmoud.csv",
    )
    rplt_auto_hm = average_case_level_csv(
        ROOT / "in_house_vs_hpf_auto_metrics.csv",
        ROOT / "in_house_vs_mahmoud_auto_metrics.csv",
    )
    plt_auto_hm = average_case_level_csv(
        ROOT / "benchmark_vs_hpf_auto_metrics.csv",
        ROOT / "benchmark_vs_mahmoud_auto_metrics.csv",
    )

    columns = [
        ("PLT\nReference-free\nLLM-judge", plt_human, plt_no_gold, "llm"),
        ("rPLT\nReference-free\nLLM-judge", rplt_human, rplt_no_gold, "llm"),
        ("rPLT\nReference-based\nLLM-judge", rplt_human, rplt_hm, "llm"),
        ("PLT\nautometric", plt_human, plt_auto_hm, "auto"),
        ("rPLT\nautometric", rplt_human, rplt_auto_hm, "auto"),
    ]

    matrix = pd.DataFrame(index=DIMENSION_ORDER)
    raw_matrix = pd.DataFrame(index=DIMENSION_ORDER)

    for col_label, human_df, eval_df, mode in columns:
        vals = []
        raw_vals = []
        merged = human_df.merge(eval_df, on="case_id", how="inner")
        for dim in DIMENSION_ORDER:
            if mode == "llm":
                llm_col = HUMAN_TO_LLM.get(dim)
                if llm_col is None or dim not in merged.columns or llm_col not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    r = corr(
                        pd.to_numeric(merged[dim], errors="coerce"),
                        pd.to_numeric(merged[llm_col], errors="coerce"),
                    )
                    raw_vals.append(r)
                    vals.append(abs(r) if pd.notna(r) else np.nan)
            else:
                if dim not in AUTO_CANDIDATE_MAP or dim not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    best_abs = -1.0
                    best_raw = np.nan
                    for metric, sign in AUTO_CANDIDATE_MAP[dim]:
                        if metric not in merged.columns:
                            continue
                        x = pd.to_numeric(merged[metric], errors="coerce") * sign
                        r = corr(pd.to_numeric(merged[dim], errors="coerce"), x)
                        if pd.notna(r) and abs(r) > best_abs:
                            best_abs = abs(r)
                            best_raw = r
                    vals.append(best_abs if best_abs >= 0 else np.nan)
                    raw_vals.append(best_raw)
        matrix[col_label] = vals
        raw_matrix[col_label] = raw_vals
    return matrix, raw_matrix


def build_nonclinician_heatmap_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rplt_nonclinician = load_nonclinician_scores(ROOT / "Average Scores Student IHAI - Sheet1.csv")
    plt_nonclinician = load_nonclinician_scores(ROOT / "Average Scores Student LLM  - Sheet1.csv")

    rplt_no_gold = pd.read_csv(ROOT / "in_house_llm_eval_results.csv")
    plt_no_gold = pd.read_csv(ROOT / "benchmark_llm_eval_results.csv")
    rplt_hm = average_case_level_csv(
        ROOT / "in_house_llm_eval_results_hpf.csv",
        ROOT / "in_house_llm_eval_results_mahmoud.csv",
    )
    rplt_auto_hm = average_case_level_csv(
        ROOT / "in_house_vs_hpf_auto_metrics.csv",
        ROOT / "in_house_vs_mahmoud_auto_metrics.csv",
    )
    plt_auto_hm = average_case_level_csv(
        ROOT / "benchmark_vs_hpf_auto_metrics.csv",
        ROOT / "benchmark_vs_mahmoud_auto_metrics.csv",
    )

    columns = [
        ("PLT\nReference-free\nLLM-judge", plt_nonclinician, plt_no_gold, "llm"),
        ("rPLT\nReference-free\nLLM-judge", rplt_nonclinician, rplt_no_gold, "llm"),
        ("rPLT\nReference-based\nLLM-judge", rplt_nonclinician, rplt_hm, "llm"),
        ("PLT\nautometric", plt_nonclinician, plt_auto_hm, "auto"),
        ("rPLT\nautometric", rplt_nonclinician, rplt_auto_hm, "auto"),
    ]

    matrix = pd.DataFrame(index=NONCLINICIAN_DIMENSION_ORDER)
    raw_matrix = pd.DataFrame(index=NONCLINICIAN_DIMENSION_ORDER)

    for col_label, nonclinician_df, eval_df, mode in columns:
        vals = []
        raw_vals = []
        merged = nonclinician_df.merge(eval_df, on="case_id", how="inner")
        for dim in NONCLINICIAN_DIMENSION_ORDER:
            if mode == "llm":
                llm_col = HUMAN_TO_LLM.get(dim)
                if llm_col is None or dim not in merged.columns or llm_col not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    r = corr(
                        pd.to_numeric(merged[dim], errors="coerce"),
                        pd.to_numeric(merged[llm_col], errors="coerce"),
                    )
                    raw_vals.append(r)
                    vals.append(abs(r) if pd.notna(r) else np.nan)
            else:
                if dim not in AUTO_CANDIDATE_MAP or dim not in merged.columns:
                    vals.append(np.nan)
                    raw_vals.append(np.nan)
                else:
                    best_abs = -1.0
                    best_raw = np.nan
                    for metric, sign in AUTO_CANDIDATE_MAP[dim]:
                        if metric not in merged.columns:
                            continue
                        x = pd.to_numeric(merged[metric], errors="coerce") * sign
                        r = corr(pd.to_numeric(merged[dim], errors="coerce"), x)
                        if pd.notna(r) and abs(r) > best_abs:
                            best_abs = abs(r)
                            best_raw = r
                    vals.append(best_abs if best_abs >= 0 else np.nan)
                    raw_vals.append(best_raw)
        matrix[col_label] = vals
        raw_matrix[col_label] = raw_vals

    return matrix, raw_matrix


def save_outputs(
    matrix: pd.DataFrame,
    raw_matrix: pd.DataFrame,
    stem: str,
    cbar_label: str,
    title: str,
    figsize: Tuple[float, float],
) -> None:
    import seaborn as sns

    OUT_DIR.mkdir(exist_ok=True)

    csv_path = OUT_DIR / f"{stem}_source.csv"
    raw_csv_path = OUT_DIR / f"{stem}_source_signed.csv"
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"

    matrix.to_csv(csv_path)
    raw_matrix.to_csv(raw_csv_path)

    plot_df = matrix.rename(index=PRETTY_ROWS)
    annot = plot_df.copy().astype(object)
    for r in plot_df.index:
        for c in plot_df.columns:
            v = plot_df.loc[r, c]
            annot.loc[r, c] = "NA" if pd.isna(v) else f"{v:.2f}"

    plt.figure(figsize=figsize)
    mask = plot_df.isna()
    ax = sns.heatmap(
        plot_df,
        mask=mask,
        annot=annot,
        fmt="",
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": cbar_label},
    )
    ax.set_facecolor("white")

    for i, _row in enumerate(plot_df.index):
        for j, _col in enumerate(plot_df.columns):
            if pd.isna(plot_df.iloc[i, j]):
                ax.text(j + 0.5, i + 0.5, "NA", ha="center", va="center", color="black", fontsize=10)

    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(pdf_path, bbox_inches="tight")


def save_alignment_summary(matrix: pd.DataFrame, raw_matrix: pd.DataFrame, stem: str) -> pd.DataFrame:
    rows = []
    for col in matrix.columns:
        abs_vals = pd.to_numeric(matrix[col], errors="coerce").dropna()
        raw_vals = pd.to_numeric(raw_matrix[col], errors="coerce").dropna()
        if len(abs_vals) == 0:
            rows.append(
                {
                    "evaluator": col.replace("\n", " "),
                    "dimensions_compared": 0,
                    "mean_spearman": np.nan,
                    "mean_abs_spearman": np.nan,
                    "good_dims_abs_r_ge_0_5": 0,
                    "top_dimension": "",
                    "top_abs_spearman": np.nan,
                }
            )
            continue

        top_dimension = abs_vals.idxmax()
        rows.append(
            {
                "evaluator": col.replace("\n", " "),
                "dimensions_compared": int(len(abs_vals)),
                "mean_spearman": round(float(raw_vals.mean()), 3) if len(raw_vals) else np.nan,
                "mean_abs_spearman": round(float(abs_vals.mean()), 3),
                "good_dims_abs_r_ge_0_5": int((abs_vals >= 0.5).sum()),
                "top_dimension": top_dimension,
                "top_abs_spearman": round(float(abs_vals.loc[top_dimension]), 3),
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / f"{stem}_alignment_summary.csv", index=False)
    return summary


def save_combined_heatmap(
    clinician_matrix: pd.DataFrame,
    nonclinician_matrix: pd.DataFrame,
) -> None:
    import seaborn as sns

    OUT_DIR.mkdir(exist_ok=True)

    clinician_plot = clinician_matrix.rename(index=PRETTY_ROWS)
    nonclinician_plot = nonclinician_matrix.rename(index=PRETTY_ROWS)

    fig = plt.figure(figsize=(11.2, 10.8))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[22, 0.7],
        height_ratios=[12, 5],
        hspace=0.55,
        wspace=0.08,
    )
    ax_clinician = fig.add_subplot(gs[0, 0])
    ax_nonclinician = fig.add_subplot(gs[1, 0])
    cbar_ax = fig.add_subplot(gs[:, 1])

    def annot_for(plot_df: pd.DataFrame) -> pd.DataFrame:
        annot = plot_df.copy().astype(object)
        for row in plot_df.index:
            for col in plot_df.columns:
                value = plot_df.loc[row, col]
                annot.loc[row, col] = "NA" if pd.isna(value) else f"{value:.2f}"
        return annot

    sns.heatmap(
        clinician_plot,
        mask=clinician_plot.isna(),
        annot=annot_for(clinician_plot),
        fmt="",
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar=True,
        cbar_ax=cbar_ax,
        cbar_kws={"label": "Absolute Spearman correlation"},
        ax=ax_clinician,
    )
    sns.heatmap(
        nonclinician_plot,
        mask=nonclinician_plot.isna(),
        annot=annot_for(nonclinician_plot),
        fmt="",
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar=False,
        ax=ax_nonclinician,
    )

    for ax, title in [
        (ax_clinician, "(a) Alignment with clinician ratings"),
        (ax_nonclinician, "(b) Alignment with non-clinician ratings"),
    ]:
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=12)
        ax.set_facecolor("white")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelrotation=35)
        ax.tick_params(axis="y", labelrotation=0)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")

        plot_df = clinician_plot if ax is ax_clinician else nonclinician_plot
        for i, _row in enumerate(plot_df.index):
            for j, _col in enumerate(plot_df.columns):
                if pd.isna(plot_df.iloc[i, j]):
                    ax.text(j + 0.5, i + 0.5, "NA", ha="center", va="center", color="black", fontsize=10)

    fig.savefig(OUT_DIR / "figure4_combined_spearman_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "figure4_combined_spearman_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_output_set(source_stem: str, alias_stem: str) -> None:
    for suffix in [".png", ".pdf", "_source.csv", "_source_signed.csv", "_alignment_summary.csv"]:
        copyfile(OUT_DIR / f"{source_stem}{suffix}", OUT_DIR / f"{alias_stem}{suffix}")


def main() -> None:
    nonclinician_matrix, nonclinician_raw_matrix = build_nonclinician_heatmap_tables()
    save_outputs(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_nonclinician_agreement_heatmap",
        "Absolute Spearman correlation with non-clinician ratings",
        "",
        (8.8, 5.4),
    )
    save_alignment_summary(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_nonclinician_agreement_heatmap",
    )
    save_outputs(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_agreement_heatmap",
        "Absolute Spearman correlation with non-clinician ratings",
        "",
        (8.8, 5.4),
    )
    save_alignment_summary(
        nonclinician_matrix,
        nonclinician_raw_matrix,
        "figure4_agreement_heatmap",
    )

    clinician_matrix, clinician_raw_matrix = build_heatmap_tables()
    save_outputs(
        clinician_matrix,
        clinician_raw_matrix,
        "figure4_clinician_agreement_heatmap",
        "Absolute Spearman correlation with clinician ratings",
        "",
        (10.5, 7.8),
    )
    save_alignment_summary(
        clinician_matrix,
        clinician_raw_matrix,
        "figure4_clinician_agreement_heatmap",
    )
    save_combined_heatmap(clinician_matrix, nonclinician_matrix)
    copy_output_set("figure4_nonclinician_agreement_heatmap", "figure4a_nonclinician_agreement_heatmap")
    copy_output_set("figure4_clinician_agreement_heatmap", "figure4b_clinician_agreement_heatmap")
    print("Saved figure4 outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
