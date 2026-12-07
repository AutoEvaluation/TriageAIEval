"""Compare an assigned ESI level with the predefined clinical-outcome mapping."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "downstream_outcomes_encounter_level.csv",
    )
    parser.add_argument("--esi-column", default="acuity")
    parser.add_argument("--mapping", type=Path, default=ROOT / "clinical_outcome_esi_mapping.csv")
    parser.add_argument("--label", default="mimic_esi")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    encounters = pd.read_csv(args.input, low_memory=False)
    mapping = pd.read_csv(args.mapping)
    if args.esi_column not in encounters:
        raise ValueError(f"Missing ESI column: {args.esi_column}")

    output = encounters.merge(
        mapping,
        left_on="outcome_category",
        right_on="clinical_outcome",
        how="left",
        validate="many_to_one",
    )
    output["assigned_esi"] = pd.to_numeric(output[args.esi_column], errors="coerce")
    evaluable = (
        output["assigned_esi"].between(1, 5)
        & output["esi_min"].notna()
        & output["esi_max"].notna()
    )
    output["esi_concordance"] = np.select(
        [
            evaluable & output["assigned_esi"].between(output["esi_min"], output["esi_max"]),
            evaluable & output["assigned_esi"].gt(output["esi_max"]),
            evaluable & output["assigned_esi"].lt(output["esi_min"]),
        ],
        ["Match", "Undertriage", "Overtriage"],
        default="Not evaluable",
    )

    evaluable_output = output.loc[evaluable].copy()
    overall = (
        evaluable_output["esi_concordance"].value_counts()
        .reindex(["Match", "Undertriage", "Overtriage"], fill_value=0)
        .rename("n")
        .rename_axis("classification")
        .reset_index()
    )
    overall["percent"] = overall["n"] / max(len(evaluable_output), 1) * 100
    overall.insert(0, "evaluator", args.label)

    by_outcome = (
        evaluable_output.groupby(["outcome_category", "esi_concordance"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for column in ["Match", "Undertriage", "Overtriage"]:
        if column not in by_outcome:
            by_outcome[column] = 0
    by_outcome["total"] = by_outcome[["Match", "Undertriage", "Overtriage"]].sum(axis=1)
    by_outcome["match_percent"] = by_outcome["Match"] / by_outcome["total"] * 100

    cross_tab = pd.crosstab(
        evaluable_output["outcome_category"],
        evaluable_output["assigned_esi"],
        margins=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_dir / f"{args.label}_esi_concordance_encounters.csv", index=False)
    overall.to_csv(args.output_dir / f"{args.label}_esi_concordance_overall.csv", index=False)
    by_outcome.to_csv(args.output_dir / f"{args.label}_esi_concordance_by_outcome.csv", index=False)
    cross_tab.to_csv(args.output_dir / f"{args.label}_outcome_by_esi_counts.csv")

    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
