#!/usr/bin/env python3
"""Paired old-representation versus ICPC-2 ESI comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def parse_predictions(path: Path, key: str, prediction_column: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={key: str})
    if "status" in df.columns:
        status = df["status"].fillna("").astype(str).str.lower()
        df = df[(status == "") | (status == "completed")].copy()
    df[prediction_column] = pd.to_numeric(df[prediction_column], errors="coerce")
    df = df[df[prediction_column].between(1, 5)].copy()
    df = df.drop_duplicates(key, keep="last")
    return df[[key, prediction_column]]


def paired_bootstrap_binary_diff(
    baseline: np.ndarray, treatment: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float]:
    diffs = treatment.astype(int) - baseline.astype(int)
    counts = np.array([(diffs == -1).sum(), (diffs == 0).sum(), (diffs == 1).sum()])
    probabilities = counts / counts.sum()
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(diffs), probabilities, size=n_boot)
    values = 100.0 * (draws[:, 2] - draws[:, 0]) / len(diffs)
    return tuple(np.percentile(values, [2.5, 97.5]).tolist())


def main(args: argparse.Namespace) -> None:
    gold = pd.read_csv(args.gold, dtype={args.key: str})[[args.key, "true_esi"]]
    gold["true_esi"] = pd.to_numeric(gold["true_esi"], errors="raise").astype(int)
    if gold[args.key].duplicated().any():
        raise ValueError("Duplicate gold keys")

    baseline = parse_predictions(args.baseline, args.key, args.prediction_column).rename(
        columns={args.prediction_column: "baseline_predicted_esi"}
    )
    treatment = parse_predictions(args.treatment, args.key, args.prediction_column).rename(
        columns={args.prediction_column: "icpc2_predicted_esi"}
    )
    paired = gold.merge(baseline, on=args.key, how="left", validate="one_to_one").merge(
        treatment, on=args.key, how="left", validate="one_to_one"
    )
    complete = paired.dropna(subset=["baseline_predicted_esi", "icpc2_predicted_esi"]).copy()
    complete["baseline_predicted_esi"] = complete["baseline_predicted_esi"].astype(int)
    complete["icpc2_predicted_esi"] = complete["icpc2_predicted_esi"].astype(int)
    true = complete["true_esi"].to_numpy()
    bp = complete["baseline_predicted_esi"].to_numpy()
    tp = complete["icpc2_predicted_esi"].to_numpy()

    metric_values = {
        "exact": (bp == true, tp == true),
        "acceptable": ((bp == true) | (bp == true - 1), (tp == true) | (tp == true - 1)),
        "undertriage": (bp > true, tp > true),
        "overtriage": (bp < true, tp < true),
    }
    rows: list[dict[str, object]] = []
    for offset, (metric, (base_values, treatment_values)) in enumerate(metric_values.items()):
        base_only = int((base_values & ~treatment_values).sum())
        treatment_only = int((~base_values & treatment_values).sum())
        discordant = base_only + treatment_only
        p_value = float(
            binomtest(min(base_only, treatment_only), discordant, 0.5, alternative="two-sided").pvalue
        ) if discordant else 1.0
        ci_low, ci_high = paired_bootstrap_binary_diff(
            base_values, treatment_values, args.n_boot, args.seed + offset
        )
        base_pct = 100.0 * float(base_values.mean())
        treatment_pct = 100.0 * float(treatment_values.mean())
        rows.append(
            {
                "metric": metric,
                "paired_n": len(complete),
                "baseline_count": int(base_values.sum()),
                "baseline_percent": base_pct,
                "icpc2_count": int(treatment_values.sum()),
                "icpc2_percent": treatment_pct,
                "difference_icpc2_minus_baseline_pp": treatment_pct - base_pct,
                "paired_bootstrap_95ci_low_pp": ci_low,
                "paired_bootstrap_95ci_high_pp": ci_high,
                "baseline_yes_icpc2_no": base_only,
                "baseline_no_icpc2_yes": treatment_only,
                "mcnemar_exact_p": p_value,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "paired_metric_comparison.csv", index=False)
    transition = pd.crosstab(
        complete["baseline_predicted_esi"],
        complete["icpc2_predicted_esi"],
        rownames=["baseline_predicted_esi"],
        colnames=["icpc2_predicted_esi"],
        dropna=False,
    ).reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    transition.to_csv(args.output_dir / "prediction_transition_matrix.csv")
    complete.to_csv(args.output_dir / "paired_case_level_predictions.csv", index=False)

    summary = {
        "comparison_version": "paired_representation_v1",
        "gold_n": len(gold),
        "paired_complete_n": len(complete),
        "baseline_missing_or_invalid": int(paired["baseline_predicted_esi"].isna().sum()),
        "icpc2_missing_or_invalid": int(paired["icpc2_predicted_esi"].isna().sum()),
        "bootstrap_replicates": args.n_boot,
        "seed": args.seed,
        "metrics": rows,
    }
    (args.output_dir / "paired_comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--key", default="case_index")
    parser.add_argument("--prediction-column", default="predicted_esi")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260710)
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
