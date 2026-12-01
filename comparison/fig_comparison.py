"""Comparison figure for the report: test F1 per cuisine, LightGBM (R5) vs PMI graph communities (R4).

Only the two methods, from comparison/comparison_per_class.csv (same formulas for both). Same style as R5's
figure: one row per cuisine, sorted by LightGBM's F1, a grey segment showing the gap.

Usage (repo root, after compare_cuisine_models.py): python comparison/fig_comparison.py
Outputs: comparison/comparison_figure.pdf (for Overleaf) and comparison_figure.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
SERIES = [  # column, label, colour, marker, size (LightGBM keeps R5's blue, the graph keeps its aqua)
    ("f1_lightgbm", "LightGBM", "#2a78d6", "o", 34),
    ("f1_pmi_graph", "PMI graph communities", "#1baf7a", "D", 26),
]


def main() -> None:
    per_class = pd.read_csv(HERE / "comparison_per_class.csv", index_col=0)
    order = per_class.sort_values("f1_lightgbm").index
    y = np.arange(len(order))
    values = per_class.loc[order, [col for col, *_ in SERIES]]

    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.hlines(y, values.min(axis=1), values.max(axis=1), color="#c3c2b7", lw=1.4, zorder=1)
    for z, (col, label, colour, marker, size) in enumerate(SERIES):
        ax.scatter(values[col], y, s=size, color=colour, marker=marker, edgecolor="white", lw=0.8,
                   label=label, zorder=3 - z)
    ax.set_yticks(y, [c.replace("southern-united-states", "southern-us") for c in order], fontsize=6.5)
    ax.set_xlim(0.2, 1)
    ax.set_xlabel("test F1", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e5e1", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.1,
              borderaxespad=0.2)
    ax.set_title("F1 per cuisine on the test set", fontsize=7.5, loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "comparison_figure.pdf")
    fig.savefig(HERE / "comparison_figure.png", dpi=250)
    plt.close(fig)
    print("saved comparison/comparison_figure.pdf and .png")


if __name__ == "__main__":
    main()
