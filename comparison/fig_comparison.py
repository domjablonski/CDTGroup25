"""Combined figure for the report: R5's LightGBM figure with the PMI graph added to panel (b).

(a) LightGBM confusion matrix, % of each row (same as lgbm/results/lgbm_figure, from R5's CSV)
(b) test F1 per cuisine for LightGBM, the logistic regression on all ingredients and the PMI graph
    communities (from comparison/comparison_per_class.csv, computed with the same formulas)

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
LGBM_RESULTS = HERE.parent / "lgbm" / "results"
SERIES = [  # column, label, colour, marker, size (same colours as R5's figure; the graph keeps its aqua)
    ("f1_lightgbm", "LightGBM", "#2a78d6", "o", 32),
    ("f1_logistic_regression", "logistic regression", "#eb6834", "s", 26),
    ("f1_pmi_graph", "PMI graph", "#1baf7a", "D", 24),
]


def short(name: str) -> str:
    return name.replace("southern-united-states", "southern-us")


def main() -> None:
    cm = pd.read_csv(LGBM_RESULTS / "lgbm_confusion_matrix.csv", index_col=0)
    per_class = pd.read_csv(HERE / "comparison_per_class.csv", index_col=0)
    classes = per_class.index.tolist()
    share = cm.to_numpy() / cm.to_numpy().sum(axis=1, keepdims=True)
    n = len(classes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax1.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(n):
        for j in range(n):
            if share[i, j] >= 0.005:
                ax1.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=6,
                         color="white" if share[i, j] > 0.55 else "black")
    ax1.set_xticks(range(n), [short(c) for c in classes], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.5)
    ax1.set_yticks(range(n), [short(c) for c in classes], fontsize=6.5)
    ax1.set_xlabel("predicted cuisine", fontsize=7)
    ax1.set_ylabel("true cuisine", fontsize=7)
    ax1.tick_params(length=0)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.set_title("(a) LightGBM confusion matrix, % of each row", fontsize=7.5, loc="left")

    order = per_class.sort_values("f1_lightgbm").index
    y = np.arange(n)
    values = per_class.loc[order, [col for col, *_ in SERIES]]
    ax2.hlines(y, values.min(axis=1), values.max(axis=1), color="#c3c2b7", lw=1.4, zorder=1)
    for z, (col, label, colour, marker, size) in enumerate(SERIES):
        ax2.scatter(values[col], y, s=size, color=colour, marker=marker, edgecolor="white", lw=0.8,
                    label=label, zorder=4 - z)
    ax2.set_yticks(y, [short(c) for c in order], fontsize=6.5)
    ax2.set_xlim(0.2, 1)
    ax2.set_xlabel("test F1", fontsize=7)
    ax2.tick_params(axis="x", labelsize=6.5)
    ax2.tick_params(axis="y", length=0)
    ax2.grid(axis="x", color="#e6e5e1", lw=0.6)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.1, borderaxespad=0.2)
    ax2.set_title("(b) F1 per cuisine", fontsize=7.5, loc="left")

    fig.tight_layout(w_pad=1.2)
    fig.savefig(HERE / "comparison_figure.pdf")
    fig.savefig(HERE / "comparison_figure.png", dpi=250)
    plt.close(fig)
    print("saved comparison/comparison_figure.pdf and .png")


if __name__ == "__main__":
    main()
