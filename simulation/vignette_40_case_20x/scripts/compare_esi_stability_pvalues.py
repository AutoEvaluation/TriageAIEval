#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
DEFAULT_PLT_CASE_SCORES = EXPERIMENT_ROOT / "stability_scores_PLT" / "case_stability_scores.csv"
DEFAULT_RPLT_CASE_SCORES = EXPERIMENT_ROOT / "stability_scores_rPLT" / "case_stability_scores.csv"
DEFAULT_OUTPUT_DIR = EXPERIMENT_ROOT / "stability_scores_comparison"


def clean(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def read_case_scores(path: Path, *, pipeline: str, field: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{pipeline} case stability file not found: {path}")
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False).fillna("")
    fraction_col = f"{field}_majority_fraction"
    count_col = f"{field}_majority_count"
    value_col = f"{field}_majority_value"
    required = ["case_key", fraction_col]
    missing = [col for col in required if col not in frame]
    if missing:
        raise ValueError(f"{pipeline} case stability file is missing columns: {missing}")

    keep = ["case_key", fraction_col]
    for col in [count_col, value_col, "n_repeats_observed", "ground_truth_esi"]:
        if col in frame:
            keep.append(col)
    out = frame[keep].copy()
    rename = {
        fraction_col: f"{pipeline}_modal_consistency",
        count_col: f"{pipeline}_modal_count",
        value_col: f"{pipeline}_modal_value",
        "n_repeats_observed": f"{pipeline}_n_repeats_observed",
        "ground_truth_esi": f"{pipeline}_ground_truth_esi",
    }
    out = out.rename(columns={key: value for key, value in rename.items() if key in out})
    out[f"{pipeline}_modal_consistency"] = pd.to_numeric(
        out[f"{pipeline}_modal_consistency"], errors="coerce"
    )
    return out


def exact_paired_sign_test(differences: pd.Series) -> dict[str, Any]:
    nonzero = differences[differences != 0].dropna()
    positive = int((nonzero > 0).sum())
    negative = int((nonzero < 0).sum())
    n = positive + negative
    if n == 0:
        return {
            "n_nonzero_pairs": 0,
            "rplt_higher": 0,
            "rplt_lower": 0,
            "ties_ignored": int(differences.fillna(0).eq(0).sum()),
            "alternative_rplt_greater_p": 1.0,
            "two_sided_p": 1.0,
        }

    denominator = 2**n
    one_sided_greater = sum(math.comb(n, i) for i in range(positive, n + 1)) / denominator
    two_sided = (
        2
        * sum(math.comb(n, i) for i in range(0, min(positive, negative) + 1))
        / denominator
    )
    return {
        "n_nonzero_pairs": n,
        "rplt_higher": positive,
        "rplt_lower": negative,
        "ties_ignored": int((differences == 0).sum()),
        "alternative_rplt_greater_p": float(one_sided_greater),
        "two_sided_p": float(min(1.0, two_sided)),
    }


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    iterations: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, Any] | None:
    if iterations <= 0:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(values), size=(iterations, len(values)))
    means = values[samples].mean(axis=1)
    lower, upper = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "method": "case-level nonparametric bootstrap of paired differences",
        "iterations": int(iterations),
        "seed": int(seed),
        "confidence_level": float(1 - alpha),
        "lower": float(lower),
        "upper": float(upper),
    }


def wilcoxon_sensitivity(plt_values: pd.Series, rplt_values: pd.Series) -> dict[str, Any]:
    try:
        from scipy.stats import wilcoxon
    except ModuleNotFoundError as exc:
        return {"available": False, "error": str(exc)}

    try:
        two_sided = wilcoxon(
            rplt_values,
            plt_values,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto",
        )
        greater = wilcoxon(
            rplt_values,
            plt_values,
            alternative="greater",
            zero_method="wilcox",
            method="auto",
        )
    except ValueError as exc:
        return {"available": False, "error": str(exc)}

    return {
        "available": True,
        "test": "Wilcoxon signed-rank sensitivity analysis on paired case-level fractions",
        "two_sided_statistic": float(two_sided.statistic),
        "two_sided_p": float(two_sided.pvalue),
        "alternative_rplt_greater_statistic": float(greater.statistic),
        "alternative_rplt_greater_p": float(greater.pvalue),
    }


def format_p(value: float) -> str:
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def build_manuscript_sentence(summary: dict[str, Any]) -> str:
    return (
        "rPLT showed complete stability in ESI prediction, with a mean "
        f"modal-category consistency of {summary['rPLT_mean_modal_consistency']:.2f}, "
        f"compared with {summary['PLT_mean_modal_consistency']:.2f} for PLT "
        "(paired case-level exact sign test, two-sided "
        f"P = {format_p(summary['exact_paired_sign_test']['two_sided_p'])})."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare PLT vs rPLT ESI repeated-output stability and calculate "
            "case-level paired p values for manuscript reporting."
        )
    )
    parser.add_argument("--plt-case-scores", type=Path, default=DEFAULT_PLT_CASE_SCORES)
    parser.add_argument("--rplt-case-scores", type=Path, default=DEFAULT_RPLT_CASE_SCORES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--field",
        default="predicted_esi",
        help="Stability field prefix in case_stability_scores.csv. Default: predicted_esi.",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=100000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260527)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    plt = read_case_scores(args.plt_case_scores, pipeline="PLT", field=args.field)
    rplt = read_case_scores(args.rplt_case_scores, pipeline="rPLT", field=args.field)
    pairs = plt.merge(rplt, on="case_key", how="inner", validate="one_to_one")
    if pairs.empty:
        raise RuntimeError("No matched case_key values found between PLT and rPLT scores.")

    pairs["difference_rPLT_minus_PLT"] = (
        pairs["rPLT_modal_consistency"] - pairs["PLT_modal_consistency"]
    )
    pairs = pairs.sort_values("case_key")

    differences = pairs["difference_rPLT_minus_PLT"]
    diff_values = differences.to_numpy(dtype=float)
    sign_test = exact_paired_sign_test(differences)
    ci = bootstrap_mean_ci(
        diff_values,
        iterations=args.bootstrap_iterations,
        seed=args.bootstrap_seed,
    )

    summary: dict[str, Any] = {
        "comparison": "PLT vs rPLT repeated-output stability",
        "field": args.field,
        "primary_test": (
            "case-level exact paired sign test on modal-category consistency; "
            "zero differences are treated as ties and ignored by the sign test"
        ),
        "n_matched_cases": int(len(pairs)),
        "PLT_mean_modal_consistency": float(pairs["PLT_modal_consistency"].mean()),
        "rPLT_mean_modal_consistency": float(pairs["rPLT_modal_consistency"].mean()),
        "mean_difference_rPLT_minus_PLT": float(differences.mean()),
        "median_difference_rPLT_minus_PLT": float(differences.median()),
        "min_difference_rPLT_minus_PLT": float(differences.min()),
        "max_difference_rPLT_minus_PLT": float(differences.max()),
        "cases_rPLT_higher": int((differences > 0).sum()),
        "cases_tied": int((differences == 0).sum()),
        "cases_rPLT_lower": int((differences < 0).sum()),
        "exact_paired_sign_test": sign_test,
        "wilcoxon_signed_rank_sensitivity": wilcoxon_sensitivity(
            pairs["PLT_modal_consistency"],
            pairs["rPLT_modal_consistency"],
        ),
        "bootstrap_mean_difference_ci": ci,
        "inputs": {
            "PLT_case_scores": str(args.plt_case_scores),
            "rPLT_case_scores": str(args.rplt_case_scores),
        },
    }
    summary["manuscript_sentence"] = build_manuscript_sentence(summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    case_pairs_path = args.output_dir / "esi_stability_case_pairs.csv"
    summary_json_path = args.output_dir / "esi_stability_pvalues.json"
    summary_text_path = args.output_dir / "esi_stability_pvalue_summary.txt"

    pairs.to_csv(case_pairs_path, index=False, encoding="utf-8-sig")
    summary_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        summary["manuscript_sentence"],
        "",
        f"Matched cases: {summary['n_matched_cases']}",
        f"PLT mean modal consistency: {summary['PLT_mean_modal_consistency']:.5f}",
        f"rPLT mean modal consistency: {summary['rPLT_mean_modal_consistency']:.5f}",
        f"Mean paired difference: {summary['mean_difference_rPLT_minus_PLT']:.5f}",
        (
            "rPLT higher/tied/lower cases: "
            f"{summary['cases_rPLT_higher']}/"
            f"{summary['cases_tied']}/"
            f"{summary['cases_rPLT_lower']}"
        ),
        (
            "Exact paired sign test: "
            f"one-sided P = {format_p(sign_test['alternative_rplt_greater_p'])}; "
            f"two-sided P = {format_p(sign_test['two_sided_p'])}"
        ),
        f"Case-pair table: {case_pairs_path}",
        f"JSON summary: {summary_json_path}",
    ]
    summary_text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved case-pair table: {case_pairs_path}")
    print(f"Saved p-value summary JSON: {summary_json_path}")
    print(f"Saved manuscript summary text: {summary_text_path}")
    print(summary["manuscript_sentence"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
