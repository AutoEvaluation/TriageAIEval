"""Reproduce the non-GPT sensitivity tables and manuscript revision text."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr


HERE = Path(__file__).resolve().parent
MODES = ["plt_reference_free", "rplt_reference_free", "rplt_reference_based"]


def markdown_table(frame):
    values = frame.fillna("NA").astype(str)
    lines = ["| " + " | ".join(values.columns) + " |",
             "| " + " | ".join(["---"] * len(values.columns)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in values.values)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--claude-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    spec = importlib.util.spec_from_file_location(
        "figure4", HERE / "build_figure4_spearman_heatmaps.py")
    figure4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figure4)
    figure4.ROOT = root
    dimensions = figure4.HUMAN_TO_LLM
    scores = list(dimensions.values())
    raw = pd.read_csv(args.claude_results / "claude_v5_2_repeated_raw.csv")
    claude = pd.read_csv(args.claude_results / "claude_v5_2_case_medians.csv")
    assert len(raw) == 840 and len(claude) == 120
    assert not raw.duplicated(["mode", "case_id", "run_index"]).any()
    assert not claude.duplicated(["mode", "case_id"]).any()
    assert raw[scores].notna().all().all()
    assert raw[scores].apply(lambda x: x.between(1, 6)).all().all()
    recomputed = raw.groupby(["mode", "case_id"])[scores].median().sort_index()
    pd.testing.assert_frame_equal(
        recomputed.astype(float),
        claude.set_index(["mode", "case_id"])[scores].sort_index().astype(float))
    assert claude.n_successful_runs.eq(7).all()
    mapping = pd.read_csv(root / "case_hadm_mapping.csv")
    expected_ids = set(mapping.hadm_id)
    assert len(expected_ids) == 40
    for mode in MODES:
        assert set(claude.loc[claude["mode"].eq(mode), "case_id"]) == expected_ids

    clinicians = {
        "plt": pd.read_csv(root / "human_scores_average_llm_benchmark.csv"),
        "rplt": pd.read_csv(root / "human_scores_average_ihai.csv"),
    }
    students = {
        "plt": figure4.load_nonclinician_scores(root / "Average Scores Student LLM  - Sheet1.csv"),
        "rplt": figure4.load_nonclinician_scores(root / "Average Scores Student IHAI - Sheet1.csv"),
    }
    gpt = {
        MODES[0]: pd.read_csv(root / "benchmark_llm_eval_results.csv"),
        MODES[1]: pd.read_csv(root / "in_house_llm_eval_results.csv"),
        MODES[2]: figure4.average_case_level_csv(
            root / "in_house_llm_eval_results_hpf.csv",
            root / "in_house_llm_eval_results_mahmoud.csv"),
    }
    rows, summaries, profiles = [], [], []
    for mode in MODES:
        system = mode.split("_")[0]
        c = claude.loc[claude["mode"].eq(mode)]
        assert len(c) == 40
        for judge, evaluated in [("Claude", c), ("GPT manuscript comparator", gpt[mode])]:
            for dimension, column in dimensions.items():
                profiles.append(dict(judge=judge, mode=mode, dimension=dimension,
                                     mean_score=evaluated[column].mean()))
            for group, human in [("Clinician", clinicians[system]), ("Non-clinician", students[system])]:
                merged = human.merge(evaluated, on="case_id", validate="one_to_one")
                assert len(merged) == 40
                group_dimensions = list(dimensions) if group == "Clinician" else figure4.NONCLINICIAN_DIMENSION_ORDER
                correlations = []
                for dimension in group_dimensions:
                    x = pd.to_numeric(merged[dimension], errors="raise")
                    y = pd.to_numeric(merged[dimensions[dimension]], errors="raise")
                    valid = x.notna() & y.notna()
                    rho, p = (np.nan, np.nan)
                    if x[valid].nunique() > 1 and y[valid].nunique() > 1:
                        rho, p = spearmanr(x[valid], y[valid])
                    correlations.append(rho)
                    rows.append(dict(judge=judge, mode=mode, rater_group=group,
                                     dimension=dimension, n=int(valid.sum()), rho=rho,
                                     absolute_rho=abs(rho), p_value_exploratory=p))
                summaries.append(dict(judge=judge, mode=mode, rater_group=group,
                                      n_dimensions_defined=int(np.isfinite(correlations).sum()),
                                      mean_absolute_rho=np.nanmean(np.abs(correlations)),
                                      mean_signed_rho=np.nanmean(correlations)))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    correlations = pd.DataFrame(rows)
    summary = pd.DataFrame(summaries)
    profile = pd.DataFrame(profiles)
    score_table = profile.pivot(index="dimension", columns=["judge", "mode"], values="mean_score").round(3)
    score_table.columns = [" / ".join(column) for column in score_table.columns]
    correlations.to_csv(out / "dimension_spearman_correlations.csv", index=False)
    summary.to_csv(out / "alignment_summary.csv", index=False)
    profile.to_csv(out / "dimension_mean_scores.csv", index=False)
    tables = []
    for group in ["Clinician", "Non-clinician"]:
        frame = correlations.loc[correlations.rater_group.eq(group)].pivot(
            index="dimension", columns=["judge", "mode"], values="rho").round(3)
        frame.columns = [" / ".join(col) for col in frame.columns]
        tables.append("## " + group + " Ratings\n\n" + markdown_table(frame.reset_index()))
    (out / "supplementary_tables.md").write_text(
        "# Supplementary Sensitivity Analysis\n\n"
        "Each cell reports signed Spearman's rho across 40 matched cases. Claude scores are medians of seven runs. "
        "Clinician ratings are the existing two-clinician averages. Non-clinician scores use the existing average "
        "scorecards and their case-number mapping. Twelve common dimensions are included for clinicians and five "
        "for non-clinicians. User trust is excluded because it was not scored in the Claude protocol. "
        "NA denotes an undefined correlation due to constant scores. P-values in the CSV are exploratory and unadjusted.\n\n"
        + "\n\n".join(tables) + "\n\n## Aggregate Alignment\n\n"
        + markdown_table(summary.round(3)) + "\n\n## Dimension Mean Scores\n\n"
        + markdown_table(score_table.reset_index())
        + "\n", encoding="utf-8")

    overall = profile.groupby(["judge", "mode"]).mean(numeric_only=True).reset_index()
    overall.to_csv(out / "overall_mean_scores.csv", index=False)
    case_means = claude.assign(case_mean=claude[scores].mean(axis=1)).pivot(
        index="case_id", columns="mode", values="case_mean")
    differences = case_means[MODES[0]] - case_means[MODES[1]]
    positive = int((differences > 1e-12).sum())
    negative = int((differences < -1e-12).sum())
    sign_p = float(binomtest(positive, positive + negative).pvalue)
    run_sd = raw.groupby(["mode", "case_id"])[scores].std(ddof=0)
    run_sd.to_csv(out / "case_dimension_population_sd.csv")
    deltas = profile.loc[profile["mode"].isin(MODES[:2])].pivot(
        index="dimension", columns=["judge", "mode"], values="mean_score")
    direction = pd.DataFrame(index=deltas.index)
    for judge in ["Claude", "GPT manuscript comparator"]:
        direction[judge] = deltas[judge][MODES[0]] - deltas[judge][MODES[1]]
    direction["same_direction"] = np.sign(direction["Claude"]) == np.sign(direction["GPT manuscript comparator"])
    direction.to_csv(out / "between_tool_dimension_differences.csv")
    checks = pd.DataFrame([{
        "n_pairs": len(differences), "plt_higher": positive, "rplt_higher": negative,
        "ties": len(differences) - positive - negative, "two_sided_exact_sign_p": sign_p,
        "mean_paired_difference": differences.mean(),
        "mean_population_sd": run_sd.to_numpy().mean(),
        "case_dimensions_sd_above_0_5": int((run_sd > 0.5).to_numpy().sum()),
        "total_case_dimensions": int(run_sd.size),
        "dimensions_same_direction": int(direction.same_direction.sum()),
    }])
    checks.to_csv(out / "sensitivity_checks.csv", index=False)
    print(summary.to_string(index=False))
    print(checks.to_string(index=False))
    print(f"Verified {len(raw)} raw records and {len(claude)} aggregated records. Outputs at {out}")

if __name__ == "__main__":
    main()
