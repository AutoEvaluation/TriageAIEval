import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("TRIAGE_EVAL_ROOT", Path.cwd())).resolve()
OUT = ROOT / "figure2-v7"

COLORS = {
    "Clinician evaluation": "#2ca25f",
    "Non-clinician evaluation": "#3182bd",
    "Reference-free LLM-judge": "#de2d26",
    "Reference-based LLM-judge": "#756bb1",
}

PRETTY_LABELS = {
    "Question Sufficiency": "Information elicitation",
}

PANELS = [
    (
        "A. rPLT clinical and summary quality",
        OUT / "figure2_v7_source_medical_outcome_summary.csv",
        ["Clinician evaluation", "Reference-free LLM-judge", "Reference-based LLM-judge"],
    ),
    (
        "B. rPLT interaction quality",
        OUT / "figure2_v7_source_patient_interaction.csv",
        [
            "Clinician evaluation",
            "Non-clinician evaluation",
            "Reference-free LLM-judge",
            "Reference-based LLM-judge",
        ],
    ),
    (
        "C. PLT clinical and summary quality",
        OUT / "figure2_v7_plt_source_medical_outcome_summary.csv",
        ["Clinician evaluation", "Reference-free LLM-judge"],
    ),
    (
        "D. PLT interaction quality",
        OUT / "figure2_v7_plt_source_patient_interaction.csv",
        ["Clinician evaluation", "Non-clinician evaluation", "Reference-free LLM-judge"],
    ),
]


def draw_radar(ax, df: pd.DataFrame, series_cols) -> None:
    labels = [PRETTY_LABELS.get(label, label) for label in df["dimension"].tolist()]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for col in series_cols:
        values = pd.to_numeric(df[col], errors="coerce").tolist()
        vals = values + values[:1]
        ax.plot(angles, vals, linewidth=2.0, color=COLORS[col], label=col)
        ax.fill(angles, vals, color=COLORS[col], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(1, 6)
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_yticklabels(["1", "2", "3", "4", "5", "6"], fontsize=8)
    ax.grid(color="#b8b8b8", linewidth=0.8)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, subplot_kw={"polar": True}, figsize=(13.5, 11.5))

    for ax, (title, csv_path, series_cols) in zip(axes.ravel(), PANELS):
        df = pd.read_csv(csv_path)
        draw_radar(ax, df, series_cols)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=18)

    handles = [
        plt.Line2D([0], [0], color=color, lw=3, label=label)
        for label, color in COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.015),
        fontsize=11,
    )

    fig.subplots_adjust(left=0.06, right=0.96, top=0.95, bottom=0.10, wspace=0.30, hspace=0.34)
    fig.savefig(OUT / "figure2_v7_combined_radar_plots_native.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figure2_v7_combined_radar_plots_native.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
