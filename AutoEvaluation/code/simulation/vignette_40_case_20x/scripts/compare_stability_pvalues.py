#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = SCRIPT_DIR.parent
DEFAULT_PLT_CASE_SCORES = EXPERIMENT_ROOT / "stability_scores_PLT" / "case_stability_scores.csv"
DEFAULT_RPLT_CASE_SCORES = EXPERIMENT_ROOT / "stability_scores_rPLT" / "case_stability_scores.csv"
DEFAULT_OUTPUT_DIR = EXPERIMENT_ROOT / "stability_scores_comparison"


@dataclass(frozen=True)
class EndpointSpec:
    key: str
    label: str
    column: str
    measure_label: str
    primary_test: str
    larger_is_more_stable: bool = True


ENDPOINTS = [
    EndpointSpec(
        key="predicted_esi",
        label="ESI prediction",
        column="predicted_esi_majority_fraction",
        measure_label="modal-category consistency",
        primary_test="exact_paired_sign_test",
    ),
    EndpointSpec(
        key="patient_triage_recommendation",
        label="patient-facing triage recommendation",
        column="patient_triage_recommendation_majority_fraction",
        measure_label="modal-category consistency",
        primary_test="exact_paired_sign_test",
    ),
    EndpointSpec(
        key="primary_dx",
        label="primary diagnosis",
        column="primary_dx_cosine_mean",
        measure_label="mean cosine similarity",
        primary_test="wilcoxon_signed_rank",
    ),
    EndpointSpec(
        key="all_dx",
        label="primary and differential diagnoses combined",
        column="all_dx_cosine_mean",
        measure_label="mean cosine similarity",
        primary_test="wilcoxon_signed_rank",
    ),
]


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


def format_p(value: float) -> str:
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def format_float(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def read_case_scores(path: Path, *, pipeline: str, endpoints: list[EndpointSpec]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{pipeline} case stability file not found: {path}")
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False).fillna("")
    required = ["case_key", *[endpoint.column for endpoint in endpoints]]
    missing = [col for col in required if col not in frame]
    if missing:
        raise ValueError(f"{pipeline} case stability file is missing columns: {missing}")

    keep = ["case_key", "subject_id", "hadm_id", "n_repeats_observed", "ground_truth_esi"]
    keep.extend(endpoint.column for endpoint in endpoints)
    keep = [col for col in keep if col in frame]
    out = frame[keep].copy()
    out = out.rename(
        columns={
            "subject_id": f"{pipeline}_subject_id",
            "hadm_id": f"{pipeline}_hadm_id",
            "n_repeats_observed": f"{pipeline}_n_repeats_observed",
            "ground_truth_esi": f"{pipeline}_ground_truth_esi",
            **{endpoint.column: f"{pipeline}_{endpoint.key}" for endpoint in endpoints},
        }
    )
    for endpoint in endpoints:
        out[f"{pipeline}_{endpoint.key}"] = pd.to_numeric(
            out[f"{pipeline}_{endpoint.key}"],
            errors="coerce",
        )
    return out


def exact_paired_sign_test(differences: pd.Series) -> dict[str, Any]:
    nonmissing = differences.dropna()
    nonzero = nonmissing[nonmissing != 0]
    positive = int((nonzero > 0).sum())
    negative = int((nonzero < 0).sum())
    n = positive + negative
    if n == 0:
        return {
            "available": True,
            "n_nonzero_pairs": 0,
            "rplt_higher": 0,
            "rplt_lower": 0,
            "ties_ignored": int((nonmissing == 0).sum()),
            "alternative_rplt_greater_p": 1.0,
            "alternative_rplt_less_p": 1.0,
            "two_sided_p": 1.0,
        }

    denominator = 2**n
    one_sided_greater = sum(math.comb(n, i) for i in range(positive, n + 1)) / denominator
    one_sided_less = sum(math.comb(n, i) for i in range(0, positive + 1)) / denominator
    two_sided = (
        2
        * sum(math.comb(n, i) for i in range(0, min(positive, negative) + 1))
        / denominator
    )
    return {
        "available": True,
        "n_nonzero_pairs": n,
        "rplt_higher": positive,
        "rplt_lower": negative,
        "ties_ignored": int((nonmissing == 0).sum()),
        "alternative_rplt_greater_p": float(one_sided_greater),
        "alternative_rplt_less_p": float(one_sided_less),
        "two_sided_p": float(min(1.0, two_sided)),
    }


def wilcoxon_signed_rank(plt_values: pd.Series, rplt_values: pd.Series) -> dict[str, Any]:
    try:
        from scipy.stats import wilcoxon
    except ModuleNotFoundError as exc:
        return {"available": False, "error": str(exc)}

    valid = pd.DataFrame({"PLT": plt_values, "rPLT": rplt_values}).dropna()
    if valid.empty:
        return {"available": False, "error": "No matched nonmissing values."}

    try:
        two_sided = wilcoxon(
            valid["rPLT"],
            valid["PLT"],
            alternative="two-sided",
            zero_method="wilcox",
            method="auto",
        )
        greater = wilcoxon(
            valid["rPLT"],
            valid["PLT"],
            alternative="greater",
            zero_method="wilcox",
            method="auto",
        )
        less = wilcoxon(
            valid["rPLT"],
            valid["PLT"],
            alternative="less",
            zero_method="wilcox",
            method="auto",
        )
    except ValueError as exc:
        return {"available": False, "error": str(exc)}

    return {
        "available": True,
        "test": "Wilcoxon signed-rank test on paired case-level scores",
        "two_sided_statistic": float(two_sided.statistic),
        "two_sided_p": float(two_sided.pvalue),
        "alternative_rplt_greater_statistic": float(greater.statistic),
        "alternative_rplt_greater_p": float(greater.pvalue),
        "alternative_rplt_less_statistic": float(less.statistic),
        "alternative_rplt_less_p": float(less.pvalue),
    }


def paired_t_test(plt_values: pd.Series, rplt_values: pd.Series) -> dict[str, Any]:
    try:
        from scipy.stats import ttest_rel
    except ModuleNotFoundError as exc:
        return {"available": False, "error": str(exc)}

    valid = pd.DataFrame({"PLT": plt_values, "rPLT": rplt_values}).dropna()
    if valid.empty:
        return {"available": False, "error": "No matched nonmissing values."}
    result = ttest_rel(valid["rPLT"], valid["PLT"], nan_policy="omit")
    return {
        "available": True,
        "test": "paired t-test on paired case-level scores",
        "two_sided_statistic": float(result.statistic),
        "two_sided_p": float(result.pvalue),
    }


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    iterations: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, Any] | None:
    values = values[~np.isnan(values)]
    if iterations <= 0 or len(values) == 0:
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


def primary_test_result(
    endpoint: EndpointSpec,
    sign_test: dict[str, Any],
    wilcoxon: dict[str, Any],
) -> dict[str, Any]:
    if endpoint.primary_test == "exact_paired_sign_test":
        return {
            "test": "case-level exact paired sign test",
            "two_sided_p": sign_test["two_sided_p"],
            "alternative_rplt_greater_p": sign_test["alternative_rplt_greater_p"],
            "alternative_rplt_less_p": sign_test["alternative_rplt_less_p"],
        }
    if endpoint.primary_test == "wilcoxon_signed_rank":
        return {
            "test": "case-level Wilcoxon signed-rank test",
            "two_sided_p": wilcoxon.get("two_sided_p") if wilcoxon.get("available") else None,
            "alternative_rplt_greater_p": (
                wilcoxon.get("alternative_rplt_greater_p") if wilcoxon.get("available") else None
            ),
            "alternative_rplt_less_p": (
                wilcoxon.get("alternative_rplt_less_p") if wilcoxon.get("available") else None
            ),
        }
    raise ValueError(f"Unknown primary test: {endpoint.primary_test}")


def compare_endpoint(
    pairs: pd.DataFrame,
    endpoint: EndpointSpec,
    *,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    plt_col = f"PLT_{endpoint.key}"
    rplt_col = f"rPLT_{endpoint.key}"
    values = pairs[["case_key", plt_col, rplt_col]].copy()
    values["difference_rPLT_minus_PLT"] = values[rplt_col] - values[plt_col]
    valid = values.dropna(subset=[plt_col, rplt_col, "difference_rPLT_minus_PLT"])
    differences = valid["difference_rPLT_minus_PLT"]
    sign_test = exact_paired_sign_test(differences)
    wilcoxon = wilcoxon_signed_rank(valid[plt_col], valid[rplt_col])
    t_test = paired_t_test(valid[plt_col], valid[rplt_col])
    primary = primary_test_result(endpoint, sign_test, wilcoxon)
    ci = bootstrap_mean_ci(
        differences.to_numpy(dtype=float),
        iterations=bootstrap_iterations,
        seed=bootstrap_seed,
    )

    return {
        "key": endpoint.key,
        "label": endpoint.label,
        "measure": endpoint.measure_label,
        "column": endpoint.column,
        "primary_test": primary,
        "n_matched_cases": int(len(valid)),
        "PLT_mean": float(valid[plt_col].mean()),
        "rPLT_mean": float(valid[rplt_col].mean()),
        "mean_difference_rPLT_minus_PLT": float(differences.mean()),
        "median_difference_rPLT_minus_PLT": float(differences.median()),
        "min_difference_rPLT_minus_PLT": float(differences.min()),
        "max_difference_rPLT_minus_PLT": float(differences.max()),
        "cases_rPLT_higher": int((differences > 0).sum()),
        "cases_tied": int((differences == 0).sum()),
        "cases_rPLT_lower": int((differences < 0).sum()),
        "exact_paired_sign_test": sign_test,
        "wilcoxon_signed_rank": wilcoxon,
        "paired_t_test_sensitivity": t_test,
        "bootstrap_mean_difference_ci": ci,
    }


def build_case_pair_table(pairs: pd.DataFrame, endpoints: list[EndpointSpec]) -> pd.DataFrame:
    out = pairs[["case_key"]].copy()
    for optional in [
        "PLT_subject_id",
        "PLT_hadm_id",
        "PLT_n_repeats_observed",
        "rPLT_n_repeats_observed",
        "PLT_ground_truth_esi",
        "rPLT_ground_truth_esi",
    ]:
        if optional in pairs:
            out[optional] = pairs[optional]
    for endpoint in endpoints:
        plt_col = f"PLT_{endpoint.key}"
        rplt_col = f"rPLT_{endpoint.key}"
        out[plt_col] = pairs[plt_col]
        out[rplt_col] = pairs[rplt_col]
        out[f"{endpoint.key}_difference_rPLT_minus_PLT"] = pairs[rplt_col] - pairs[plt_col]
    return out.sort_values("case_key")


def build_manuscript_sentences(endpoint_results: dict[str, dict[str, Any]]) -> dict[str, str]:
    esi = endpoint_results["predicted_esi"]
    rec = endpoint_results["patient_triage_recommendation"]
    primary = endpoint_results["primary_dx"]
    all_dx = endpoint_results["all_dx"]
    return {
        "esi": (
            "rPLT showed complete stability in ESI prediction, with a mean "
            f"modal-category consistency of {esi['rPLT_mean']:.2f}, compared with "
            f"{esi['PLT_mean']:.2f} for PLT (paired case-level exact sign test, "
            f"two-sided P = {format_p(esi['primary_test']['two_sided_p'])})."
        ),
        "patient_recommendation": (
            "Patient-facing triage recommendations were highly stable for both tools, "
            f"with similar modal-category consistency for rPLT and PLT "
            f"({rec['rPLT_mean']:.2f} vs {rec['PLT_mean']:.2f}; paired case-level exact "
            f"sign test, two-sided P = {format_p(rec['primary_test']['two_sided_p'])})."
        ),
        "primary_dx": (
            "PLT showed higher stability for the primary diagnosis than rPLT "
            f"(mean cosine similarity, {primary['PLT_mean']:.2f} vs "
            f"{primary['rPLT_mean']:.2f}; paired case-level Wilcoxon signed-rank test, "
            f"two-sided P = {format_p(primary['primary_test']['two_sided_p'])})."
        ),
        "all_dx": (
            "rPLT showed higher stability when the primary and differential diagnoses "
            f"were combined ({all_dx['rPLT_mean']:.2f} vs {all_dx['PLT_mean']:.2f}; "
            "paired case-level Wilcoxon signed-rank test, two-sided "
            f"P = {format_p(all_dx['primary_test']['two_sided_p'])})."
        ),
    }


def build_summary_lines(summary: dict[str, Any]) -> list[str]:
    lines = [
        "Repeated-output stability p-value summary",
        "",
        "Primary tests use paired case-level scores across matched cases.",
        "Categorical modal consistency endpoints use exact paired sign tests; diagnosis cosine endpoints use Wilcoxon signed-rank tests.",
        "",
    ]
    for result in summary["endpoint_results"].values():
        primary = result["primary_test"]
        p_value = primary["two_sided_p"]
        lines.extend(
            [
                f"{result['label']} ({result['measure']}):",
                (
                    f"  PLT mean = {result['PLT_mean']:.5f}; "
                    f"rPLT mean = {result['rPLT_mean']:.5f}; "
                    f"mean paired difference = {result['mean_difference_rPLT_minus_PLT']:.5f}"
                ),
                (
                    "  rPLT higher/tied/lower cases = "
                    f"{result['cases_rPLT_higher']}/{result['cases_tied']}/{result['cases_rPLT_lower']}"
                ),
                f"  Primary test: {primary['test']}, two-sided P = {format_p(p_value)}",
                "",
            ]
        )

    lines.append("Manuscript-ready sentences:")
    for sentence in summary["manuscript_sentences"].values():
        lines.append(f"- {sentence}")
    lines.extend(
        [
            "",
            f"Case-pair table: {summary['outputs']['case_pairs_csv']}",
            f"JSON summary: {summary['outputs']['summary_json']}",
        ]
    )
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare PLT vs rPLT repeated-output stability and calculate paired "
            "case-level p values for categorical and diagnosis-text endpoints."
        )
    )
    parser.add_argument("--plt-case-scores", type=Path, default=DEFAULT_PLT_CASE_SCORES)
    parser.add_argument("--rplt-case-scores", type=Path, default=DEFAULT_RPLT_CASE_SCORES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-iterations", type=int, default=100000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260527)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    endpoints = ENDPOINTS

    plt = read_case_scores(args.plt_case_scores, pipeline="PLT", endpoints=endpoints)
    rplt = read_case_scores(args.rplt_case_scores, pipeline="rPLT", endpoints=endpoints)
    pairs = plt.merge(rplt, on="case_key", how="inner", validate="one_to_one")
    if pairs.empty:
        raise RuntimeError("No matched case_key values found between PLT and rPLT scores.")
    pairs = pairs.sort_values("case_key")

    endpoint_results = {
        endpoint.key: compare_endpoint(
            pairs,
            endpoint,
            bootstrap_iterations=args.bootstrap_iterations,
            bootstrap_seed=args.bootstrap_seed,
        )
        for endpoint in endpoints
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    case_pairs_path = args.output_dir / "stability_case_pairs.csv"
    summary_json_path = args.output_dir / "stability_pvalues.json"
    summary_text_path = args.output_dir / "stability_pvalue_summary.txt"

    case_pairs = build_case_pair_table(pairs, endpoints)
    summary: dict[str, Any] = {
        "comparison": "PLT vs rPLT repeated-output stability",
        "n_matched_cases": int(len(pairs)),
        "primary_unit": "case-level paired score",
        "primary_tests": {
            "categorical_modal_consistency": (
                "case-level exact paired sign test; zero differences are treated as ties "
                "and ignored by the sign test"
            ),
            "diagnosis_cosine_similarity": "case-level Wilcoxon signed-rank test",
        },
        "endpoint_results": endpoint_results,
        "manuscript_sentences": build_manuscript_sentences(endpoint_results),
        "inputs": {
            "PLT_case_scores": str(args.plt_case_scores),
            "rPLT_case_scores": str(args.rplt_case_scores),
        },
        "outputs": {
            "case_pairs_csv": str(case_pairs_path),
            "summary_json": str(summary_json_path),
            "summary_text": str(summary_text_path),
        },
    }

    case_pairs.to_csv(case_pairs_path, index=False, encoding="utf-8-sig")
    summary_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_text_path.write_text("\n".join(build_summary_lines(summary)) + "\n", encoding="utf-8")

    print(f"Saved case-pair table: {case_pairs_path}")
    print(f"Saved p-value summary JSON: {summary_json_path}")
    print(f"Saved manuscript summary text: {summary_text_path}")
    for sentence in summary["manuscript_sentences"].values():
        print(sentence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
