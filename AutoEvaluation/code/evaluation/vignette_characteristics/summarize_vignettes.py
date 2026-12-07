"""Summarize the final vignette cohort and plot continuous-variable distributions."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot, shapiro


def read_cases(path):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    frame["hadm_id"] = pd.to_numeric(frame["hadm_id"], errors="raise").astype("int64")
    return frame


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--source-csv", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    mapping = read_cases(args.mapping)
    if len(mapping) != 40 or mapping.hadm_id.nunique() != 40:
        raise ValueError("The mapping must contain exactly 40 unique final encounters")
    source = pd.concat([read_cases(path) for path in args.source_csv], ignore_index=True)
    source = source.loc[source.hadm_id.isin(mapping.hadm_id)].copy()
    if source.hpi.isna().any():
        raise ValueError("Every selected encounter must have source HPI text")
    if source.groupby("hadm_id").hpi.nunique().gt(1).any():
        raise ValueError("Conflicting source HPI text across files")
    selected = mapping.merge(source[["hadm_id", "hpi"]].drop_duplicates("hadm_id"),
                             on="hadm_id", how="left", validate="one_to_one")
    if selected.hpi.isna().any():
        raise ValueError("Source HPI is missing for a mapped encounter")
    values = {
        "Age, years": pd.to_numeric(selected.age, errors="raise").to_numpy(),
        "Full source HPI word count": selected.hpi.map(lambda text: len(text.split())).to_numpy(),
    }
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for index, (label, array) in enumerate(values.items()):
        q1, median, q3 = np.quantile(array, [.25, .5, .75])
        w, p = shapiro(array)
        rounded = lambda number: str(Decimal(str(number)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
        rows.append(dict(variable=label, n=len(array), median=median, q1=q1, q3=q3,
                         minimum=array.min(), maximum=array.max(), mean=array.mean(),
                         shapiro_W=w, shapiro_p=p,
                         median_iqr=f"{rounded(median)} ({rounded(q1)}-{rounded(q3)})"))
        ax = axes[index, 0]
        ax.hist(array, bins=8, color="#4878A8", edgecolor="white")
        ax.axvspan(q1, q3, color="#B5CEE3", alpha=.3)
        ax.axvline(median, color="#B63A3A")
        ax.set(xlabel=label, ylabel="Number of cases")
        probplot(array, dist="norm", plot=axes[index, 1])
        axes[index, 1].set_title(label + " Q-Q plot")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "continuous_variable_summary.csv", index=False)
    fig.savefig(args.output_dir / "continuous_variable_distributions.png", dpi=300)
    fig.savefig(args.output_dir / "continuous_variable_distributions.pdf")
    plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
