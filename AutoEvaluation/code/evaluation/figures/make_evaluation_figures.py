#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / "output" / ".mplconfig"),
)

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PLT_DATA = Path(
    os.environ.get(
        "TRIAGE_PLT_EVAL_TABLE",
        str(
            REPO_ROOT
            / "evaluation"
            / "plt_10k_direct_esi"
            / "outputs"
            / "evaluations"
            / "esi_evaluation_latest"
            / "tables"
            / "merged_evaluation_dataset.csv"
        ),
    )
)
RPLT_DATA = Path(
    os.environ.get(
        "TRIAGE_RPLT_EVAL_TABLE",
        str(
            REPO_ROOT
            / "evaluation"
            / "rplt_10k_agent_esi"
            / "outputs"
            / "evaluations"
            / "agent_esi_evaluation_latest"
            / "tables"
            / "merged_evaluation_dataset.csv"
        ),
    )
)

LABELS = [1, 2, 3, 4, 5]
MODEL_FILES = {
    "PLT": PLT_DATA,
    "rPLT": RPLT_DATA,
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 11,
            "axes.linewidth": 1.0,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
        }
    )


def read_eval_rows(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation data not found: {path}")
    df = pd.read_csv(path)
    for col in ("true_esi", "predicted_esi"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    return df


def confusion_matrix(df: pd.DataFrame) -> pd.DataFrame:
    matrix = pd.crosstab(df["true_esi"], df["predicted_esi"])
    matrix = matrix.reindex(index=LABELS, columns=LABELS, fill_value=0)
    return matrix


def triage_outcome_counts(df: pd.DataFrame) -> dict[str, int]:
    diff = df["predicted_esi"] - df["true_esi"]
    return {
        "Exact match": int((diff == 0).sum()),
        "Overtriage by 1": int((diff == -1).sum()),
        "Overtriage by 2+": int((diff <= -2).sum()),
        "Undertriage by 1": int((diff == 1).sum()),
        "Undertriage by 2+": int((diff >= 2).sum()),
    }


def save_figure(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg", "png"):
        kwargs = {"dpi": 600} if ext == "png" else {}
        fig.savefig(OUT_DIR / f"{stem}.{ext}", **kwargs)


def draw_heatmap(ax: plt.Axes, matrix: pd.DataFrame, model_name: str, vmax: int) -> mpl.image.AxesImage:
    colors = ["#f7fbff", "#d6e6f4", "#8bbbdc", "#3f82b7", "#0b3c6d"]
    cmap = LinearSegmentedColormap.from_list("journal_blues", colors)
    image = ax.imshow(matrix.values, cmap=cmap, vmin=0, vmax=vmax, aspect="equal")

    ax.set_xlabel("Predicted ESI level")
    ax.set_ylabel(f"{model_name}\nTrue ESI level")
    ax.set_xticks(np.arange(len(LABELS)), labels=LABELS)
    ax.set_yticks(np.arange(len(LABELS)), labels=LABELS)

    ax.set_xticks(np.arange(-0.5, len(LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(LABELS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i, true_esi in enumerate(matrix.index):
        acceptable_predictions = {true_esi}
        if true_esi > min(LABELS):
            acceptable_predictions.add(true_esi - 1)
        for pred_esi in acceptable_predictions:
            if pred_esi not in matrix.columns:
                continue
            j = matrix.columns.get_loc(pred_esi)
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#111827",
                    linewidth=1.6,
                    zorder=3,
                )
            )

    threshold = vmax * 0.52
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix.iloc[i, j])
            color = "white" if value > threshold else "#1f2933"
            ax.text(j, i, f"{value:,}", ha="center", va="center", color=color, fontsize=7.5)

    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def _label_segment(
    ax: plt.Axes,
    x_left: float,
    width: float,
    y: float,
    label: str,
    *,
    outside_side: str,
    text_color: str = "#111827",
) -> None:
    if width <= 0:
        return
    if width >= 3.0:
        ax.text(
            x_left + width / 2,
            y,
            label,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=text_color,
        )
        return

    offset = 1.1
    if outside_side == "left":
        ax.text(
            x_left - offset,
            y,
            label,
            ha="right",
            va="center",
            fontsize=7.5,
            color="#111827",
        )
    else:
        ax.text(
            x_left + width + offset,
            y,
            label,
            ha="left",
            va="center",
            fontsize=7.5,
            color="#111827",
        )


def make_confusion_heatmap(data: dict[str, pd.DataFrame]) -> None:
    matrices = {name: confusion_matrix(df) for name, df in data.items()}
    vmax = max(int(matrix.values.max()) for matrix in matrices.values())

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.75), constrained_layout=True)
    last_image = None
    for ax, (name, matrix) in zip(axes, matrices.items(), strict=True):
        last_image = draw_heatmap(ax, matrix, name, vmax)

    cbar = fig.colorbar(last_image, ax=axes.ravel().tolist(), shrink=0.86, pad=0.025)
    cbar.set_label("Number of cases")
    save_figure(fig, "figure_1_confusion_matrix_heatmap_plt_vs_rplt")
    plt.close(fig)


def make_accuracy_outcome_barplot(data: dict[str, pd.DataFrame]) -> None:
    counts = {name: triage_outcome_counts(df) for name, df in data.items()}
    order = [name for name in ("rPLT", "PLT") if name in counts]
    order.extend(name for name in counts if name not in order)

    colors = {
        "Undertriage by 2+": "#b2182b",
        "Undertriage by 1": "#ef8a8a",
        "Exact match": "#0b3c6d",
        "Overtriage by 1": "#3f82b7",
        "Overtriage by 2+": "#d6e6f4",
    }

    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    y_positions = np.arange(len(order))
    bar_height = 0.42

    for y, name in zip(y_positions, order, strict=True):
        n = len(data[name])
        pct = {key: 100 * value / n for key, value in counts[name].items()}

        under_2 = pct["Undertriage by 2+"]
        under_1 = pct["Undertriage by 1"]
        exact = pct["Exact match"]
        over_1 = pct["Overtriage by 1"]
        over_2 = pct["Overtriage by 2+"]

        left = -(under_2 + under_1)
        ax.barh(
            y,
            under_2,
            left=left,
            height=bar_height,
            color=colors["Undertriage by 2+"],
            edgecolor="white",
            linewidth=0.6,
        )
        _label_segment(ax, left, under_2, y, f"{under_2:.1f}%", outside_side="left", text_color="#111827")

        left += under_2
        ax.barh(
            y,
            under_1,
            left=left,
            height=bar_height,
            color=colors["Undertriage by 1"],
            edgecolor="white",
            linewidth=0.6,
        )
        _label_segment(ax, left, under_1, y, f"{under_1:.1f}%", outside_side="left")

        right = 0.0
        for category, width, text_color in [
            ("Exact match", exact, "white"),
            ("Overtriage by 1", over_1, "white"),
            ("Overtriage by 2+", over_2, "#111827"),
        ]:
            ax.barh(
                y,
                width,
                left=right,
                height=bar_height,
                color=colors[category],
                edgecolor="white",
                linewidth=0.6,
            )
            _label_segment(ax, right, width, y, f"{width:.1f}%", outside_side="right", text_color=text_color)
            right += width

    ax.axvline(0, color="#111827", linewidth=1.0)
    ax.set_xlabel("Percentage of cases", labelpad=8)
    ax.set_yticks(y_positions, labels=order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(-35, 105)
    ax.set_xticks(np.arange(-30, 101, 10))
    ax.xaxis.grid(True, color="#d9dee3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        handles=[
            Patch(facecolor=colors["Undertriage by 2+"], edgecolor="white", label="Undertriage by 2+"),
            Patch(facecolor=colors["Undertriage by 1"], edgecolor="white", label="Undertriage by 1"),
            Patch(facecolor=colors["Exact match"], edgecolor="white", label="Exact"),
            Patch(facecolor=colors["Overtriage by 1"], edgecolor="white", label="Overtriage by 1"),
            Patch(facecolor=colors["Overtriage by 2+"], edgecolor="white", label="Overtriage by 2+"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.47),
        ncol=5,
        frameon=False,
        columnspacing=1.3,
        handlelength=1.5,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.44)
    save_figure(fig, "figure_2_esi_triage_classification_outcomes")
    plt.close(fig)


def write_summary(data: dict[str, pd.DataFrame]) -> None:
    rows = []
    for name, df in data.items():
        matrix = confusion_matrix(df)
        counts = triage_outcome_counts(df)
        n = int(len(df))
        rows.append(
            {
                "model": name,
                "n": n,
                "exact_match_n": counts["Exact match"],
                "exact_match_pct": 100 * counts["Exact match"] / n,
                "overtriage_by_1_n": counts["Overtriage by 1"],
                "overtriage_by_2plus_n": counts["Overtriage by 2+"],
                "undertriage_by_1_n": counts["Undertriage by 1"],
                "undertriage_by_2plus_n": counts["Undertriage by 2+"],
                "confusion_matrix_rows_true_cols_pred": matrix.to_json(orient="index"),
            }
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "figure_source_summary.csv", index=False)


def main() -> int:
    configure_style()
    data = {name: read_eval_rows(path) for name, path in MODEL_FILES.items()}
    make_confusion_heatmap(data)
    make_accuracy_outcome_barplot(data)
    write_summary(data)
    print(f"Wrote figures to: {OUT_DIR}")
    for path in sorted(OUT_DIR.glob("figure_*")):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
