#!/usr/bin/env python3
"""Paired manuscript statistics for PLT vs rPLT triage evaluation.

This script compares PLT and rPLT on the same MIMIC-IV 10,030-case evaluation
set using case-level predictions already produced by evaluation_benchmark and
evaluation_agent.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Iterable

import pandas as pd

try:
    from scipy.stats import binomtest, wilcoxon
except Exception:  # pragma: no cover - fallback for minimal environments
    binomtest = None
    wilcoxon = None


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLT = Path(
    REPO_ROOT
    / "evaluation"
    / "plt_10k_direct_esi"
    / "outputs"
    / "evaluations"
    / "esi_evaluation_latest"
    / "tables"
    / "merged_evaluation_dataset.csv"
)
DEFAULT_RPLT = Path(
    REPO_ROOT
    / "evaluation"
    / "rplt_10k_agent_esi"
    / "outputs"
    / "evaluations"
    / "agent_esi_evaluation_latest"
    / "tables"
    / "merged_evaluation_dataset.csv"
)
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs"


@dataclass(frozen=True)
class BinaryMetric:
    name: str
    plt_values: list[int]
    rplt_values: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate paired PLT vs rPLT manuscript comparison tables."
    )
    parser.add_argument("--plt", type=Path, default=DEFAULT_PLT)
    parser.add_argument("--rplt", type=Path, default=DEFAULT_RPLT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260506)
    return parser.parse_args()


def percentile(values: list[float], pct: float) -> float:
    clean = sorted(value for value in values if not math.isnan(value))
    if not clean:
        return math.nan
    if len(clean) == 1:
        return clean[0]
    pos = (len(clean) - 1) * pct / 100.0
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return clean[low]
    return clean[low] * (high - pos) + clean[high] * (pos - low)


def format_p_value(p_value: float) -> str:
    if math.isnan(p_value):
        return ""
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.3f}"


def exact_mcnemar_p(discordant_a: int, discordant_b: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts."""
    n = discordant_a + discordant_b
    if n == 0:
        return 1.0
    smaller = min(discordant_a, discordant_b)
    if binomtest is not None:
        return float(binomtest(smaller, n=n, p=0.5, alternative="two-sided").pvalue)

    # Fallback: exact binomial tail on log scale.
    log_terms = []
    for k in range(smaller + 1):
        log_terms.append(
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            - n * math.log(2)
        )
    max_log = max(log_terms)
    lower_tail = math.exp(max_log) * sum(math.exp(term - max_log) for term in log_terms)
    return min(1.0, 2.0 * lower_tail)


def normal_approx_signed_rank_p(diffs: list[float]) -> float:
    nonzero = [abs(value) for value in diffs if value != 0]
    if not nonzero:
        return 1.0
    # Conservative fallback: sign test normal approximation.
    positives = sum(1 for value in diffs if value > 0)
    negatives = sum(1 for value in diffs if value < 0)
    n = positives + negatives
    if n == 0:
        return 1.0
    z = (min(positives, negatives) - n / 2) / math.sqrt(n / 4)
    return min(1.0, 2.0 * NormalDist().cdf(z))


def paired_bootstrap_diff_ci(
    plt_values: list[float],
    rplt_values: list[float],
    *,
    n_boot: int,
    seed: int,
    scale: float = 1.0,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(plt_values)
    diffs = [float(a) - float(b) for a, b in zip(plt_values, rplt_values)]
    boot = []
    for _ in range(n_boot):
        boot.append(scale * sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    return percentile(boot, 2.5), percentile(boot, 97.5)


def load_paired_data(plt_path: Path, rplt_path: Path) -> pd.DataFrame:
    plt = pd.read_csv(plt_path)
    rplt = pd.read_csv(rplt_path)

    needed = {"case_index", "true_esi", "predicted_esi"}
    missing_plt = needed.difference(plt.columns)
    missing_rplt = needed.difference(rplt.columns)
    if missing_plt:
        raise ValueError(f"PLT input missing columns: {sorted(missing_plt)}")
    if missing_rplt:
        raise ValueError(f"rPLT input missing columns: {sorted(missing_rplt)}")

    paired = (
        plt[["case_index", "true_esi", "predicted_esi"]]
        .rename(columns={"predicted_esi": "plt_predicted_esi"})
        .merge(
            rplt[["case_index", "true_esi", "predicted_esi"]].rename(
                columns={
                    "true_esi": "rplt_true_esi",
                    "predicted_esi": "rplt_predicted_esi",
                }
            ),
            on="case_index",
            how="inner",
            validate="one_to_one",
        )
        .sort_values("case_index")
        .reset_index(drop=True)
    )
    if not (paired["true_esi"] == paired["rplt_true_esi"]).all():
        raise ValueError("Truth labels differ between PLT and rPLT inputs.")
    return paired.drop(columns=["rplt_true_esi"])


def binary_metrics(df: pd.DataFrame) -> list[BinaryMetric]:
    true = df["true_esi"].astype(int)
    plt_pred = df["plt_predicted_esi"].astype(int)
    rplt_pred = df["rplt_predicted_esi"].astype(int)
    return [
        BinaryMetric("Exact accuracy", (plt_pred == true).astype(int).tolist(), (rplt_pred == true).astype(int).tolist()),
        BinaryMetric("Undertriage", (plt_pred > true).astype(int).tolist(), (rplt_pred > true).astype(int).tolist()),
        BinaryMetric("Overtriage", (plt_pred < true).astype(int).tolist(), (rplt_pred < true).astype(int).tolist()),
        BinaryMetric(
            "Acceptable accuracy",
            ((plt_pred == true) | (plt_pred == true - 1)).astype(int).tolist(),
            ((rplt_pred == true) | (rplt_pred == true - 1)).astype(int).tolist(),
        ),
    ]


def make_primary_rows(
    metrics: Iterable[BinaryMetric],
    *,
    n_boot: int,
    seed: int,
) -> list[dict[str, object]]:
    rows = []
    for offset, metric in enumerate(metrics):
        plt = metric.plt_values
        rplt = metric.rplt_values
        n = len(plt)
        plt_n = sum(plt)
        rplt_n = sum(rplt)
        plt_rate = 100.0 * plt_n / n
        rplt_rate = 100.0 * rplt_n / n
        diff = plt_rate - rplt_rate
        ci_low, ci_high = paired_bootstrap_diff_ci(
            plt,
            rplt,
            n_boot=n_boot,
            seed=seed + offset,
            scale=100.0,
        )
        plt_only = sum(1 for a, b in zip(plt, rplt) if a == 1 and b == 0)
        rplt_only = sum(1 for a, b in zip(plt, rplt) if a == 0 and b == 1)
        p_value = exact_mcnemar_p(plt_only, rplt_only)
        rows.append(
            {
                "Outcome": metric.name,
                "N": n,
                "PLT n": plt_n,
                "PLT %": round(plt_rate, 3),
                "rPLT n": rplt_n,
                "rPLT %": round(rplt_rate, 3),
                "Paired difference (PLT-rPLT), pp": round(diff, 3),
                "95% CI lower, pp": round(ci_low, 3),
                "95% CI upper, pp": round(ci_high, 3),
                "McNemar discordant PLT yes/rPLT no": plt_only,
                "McNemar discordant PLT no/rPLT yes": rplt_only,
                "McNemar p": p_value,
                "McNemar p formatted": format_p_value(p_value),
            }
        )
    return rows


def triage_breakdown_rows(df: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    specs = [
        ("Exact match", lambda pred, true: pred == true),
        ("Any mis-triage", lambda pred, true: pred != true),
        ("Under-triage overall", lambda pred, true: pred > true),
        ("Under-triage by 1 level", lambda pred, true: pred - true == 1),
        ("Under-triage by >=2 levels", lambda pred, true: pred - true >= 2),
        ("Over-triage overall", lambda pred, true: pred < true),
        ("Over-triage by 1 level", lambda pred, true: true - pred == 1),
        ("Over-triage by >=2 levels", lambda pred, true: true - pred >= 2),
        ("Acceptable accuracy", lambda pred, true: (pred == true) | (pred == true - 1)),
        ("Within 1 level", lambda pred, true: (pred - true).abs() <= 1),
    ]
    true = df["true_esi"].astype(int)
    for model, col in [("PLT", "plt_predicted_esi"), ("rPLT", "rplt_predicted_esi")]:
        pred = df[col].astype(int)
        for outcome, func in specs:
            values = func(pred, true).astype(int)
            n_events = int(values.sum())
            rows.append(
                {
                    "Model": model,
                    "Outcome": outcome,
                    "n": n_events,
                    "N": len(df),
                    "pct": round(100.0 * n_events / len(df), 3),
                }
            )
    return rows


def ordinal_rows(df: pd.DataFrame, *, n_boot: int, seed: int) -> list[dict[str, object]]:
    true = df["true_esi"].astype(int)
    plt_pred = df["plt_predicted_esi"].astype(int)
    rplt_pred = df["rplt_predicted_esi"].astype(int)
    metrics = [
        ("Mean absolute error", (plt_pred - true).abs().tolist(), (rplt_pred - true).abs().tolist()),
        ("Mean signed error (predicted - true)", (plt_pred - true).tolist(), (rplt_pred - true).tolist()),
    ]
    rows = []
    for offset, (name, plt_values, rplt_values) in enumerate(metrics):
        plt_mean = sum(plt_values) / len(plt_values)
        rplt_mean = sum(rplt_values) / len(rplt_values)
        diff = plt_mean - rplt_mean
        ci_low, ci_high = paired_bootstrap_diff_ci(
            plt_values,
            rplt_values,
            n_boot=n_boot,
            seed=seed + 100 + offset,
        )
        if wilcoxon is not None:
            p_value = float(wilcoxon(plt_values, rplt_values, zero_method="wilcox").pvalue)
        else:
            p_value = normal_approx_signed_rank_p([a - b for a, b in zip(plt_values, rplt_values)])
        rows.append(
            {
                "Outcome": name,
                "N": len(plt_values),
                "PLT mean": round(plt_mean, 6),
                "rPLT mean": round(rplt_mean, 6),
                "Paired difference (PLT-rPLT)": round(diff, 6),
                "95% CI lower": round(ci_low, 6),
                "95% CI upper": round(ci_high, 6),
                "Paired Wilcoxon p": p_value,
                "Paired Wilcoxon p formatted": format_p_value(p_value),
            }
        )
    return rows


def write_markdown_table(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    headers = list(rows[0].keys())

    def cell(value: object) -> str:
        if isinstance(value, float):
            if math.isnan(value):
                return ""
            if abs(value) < 0.001 and value != 0:
                return f"{value:.3e}"
            return f"{value:.6g}"
        return str(value)

    table = []
    table.append("| " + " | ".join(headers) + " |")
    table.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        table.append("| " + " | ".join(cell(row.get(header, "")) for header in headers) + " |")
    path.write_text("\n".join(table) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paired = load_paired_data(args.plt, args.rplt)
    paired.to_csv(args.out_dir / "paired_case_level_predictions.csv", index=False)

    primary = make_primary_rows(
        binary_metrics(paired),
        n_boot=args.n_boot,
        seed=args.seed,
    )
    primary_df = pd.DataFrame(primary)
    primary_df.to_csv(args.out_dir / "Table_paired_PLT_vs_rPLT_mcnemar.csv", index=False)
    write_markdown_table(primary, args.out_dir / "Table_paired_PLT_vs_rPLT_mcnemar.md")

    breakdown = triage_breakdown_rows(paired)
    pd.DataFrame(breakdown).to_csv(args.out_dir / "triage_outcome_breakdown.csv", index=False)
    write_markdown_table(breakdown, args.out_dir / "triage_outcome_breakdown.md")

    ordinal = ordinal_rows(paired, n_boot=args.n_boot, seed=args.seed)
    pd.DataFrame(ordinal).to_csv(args.out_dir / "ordinal_error_paired_comparison.csv", index=False)
    write_markdown_table(ordinal, args.out_dir / "ordinal_error_paired_comparison.md")

    summary = {
        "n_paired_cases": int(len(paired)),
        "plt_input": str(args.plt),
        "rplt_input": str(args.rplt),
        "n_boot": args.n_boot,
        "seed": args.seed,
        "outputs": {
            "primary_table_csv": str(args.out_dir / "Table_paired_PLT_vs_rPLT_mcnemar.csv"),
            "primary_table_markdown": str(args.out_dir / "Table_paired_PLT_vs_rPLT_mcnemar.md"),
            "breakdown_csv": str(args.out_dir / "triage_outcome_breakdown.csv"),
            "ordinal_csv": str(args.out_dir / "ordinal_error_paired_comparison.csv"),
            "paired_case_level_predictions": str(args.out_dir / "paired_case_level_predictions.csv"),
        },
    }
    (args.out_dir / "paired_model_comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
