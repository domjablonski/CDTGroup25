"""Final comparison of the cuisine predictions: PMI graph communities (R4) vs LightGBM (R5).

Both models use the shared split (splits/cuisine_split.csv) and are evaluated once on the same 8,182 test
recipes. Every number is computed here with the same formulas for both models.

  1. R4: recompute the PMI graph model exactly as in graph/run_cuisine.py (graph from all recipes except
     test, Louvain at ~100 communities, seed 42, logistic regression refit on train + val) and save its
     test predictions to graph/results/cuisine_test_predictions.csv (same format as R5's file).
  2. R5: read lgbm/results/lgbm_test_predictions.csv (LightGBM and R5's tuned logistic regression).
  3. accuracy, macro-F1, per-cuisine F1, agreement between the models, and a paired bootstrap
     (2,000 resamples of the test recipes) for the macro-F1 differences.

Usage (repo root): python comparison/compare_cuisine_models.py
Outputs: comparison/comparison_test.csv, comparison_per_class.csv, comparison_bootstrap.csv,
comparison_per_class.png
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "graph"))
import cuisine  # noqa: E402
import graphs  # noqa: E402
from run_cuisine import SPLIT, fit_predict, profiles, resolution_for_k  # noqa: E402

R4_PREDICTIONS = REPO / "graph" / "results" / "cuisine_test_predictions.csv"
R5_PREDICTIONS = REPO / "lgbm" / "results" / "lgbm_test_predictions.csv"
N_BOOTSTRAP = 2000
MODELS = {"pred_pmi_graph": "PMI graph communities (R4)", "pred_lightgbm": "LightGBM (R5)",
          "pred_logistic_regression": "logistic regression, all ingredients (R5)", "pred_majority": "majority class"}

# Reference palette (light mode): PMI graph keeps its aqua from graph/, LightGBM gets the orange slot
COLOUR = {"pred_pmi_graph": "#1baf7a", "pred_lightgbm": "#eb6834"}
INK2, SURFACE, GRID, AXIS = "#52514e", "#fcfcfb", "#e1e0d9", "#c3c2b7"


def r4_predictions(t0) -> pd.DataFrame:
    recipes = graphs.load_recipes()
    split = pd.read_csv(SPLIT).merge(recipes[["id", "ingredients_v2"]], on="id")
    train_val = split[split["split"] != "test"].reset_index(drop=True)
    test = split[split["split"] == "test"].reset_index(drop=True)
    classes = sorted(split["cuisine"].unique())
    baskets = recipes.loc[~recipes["id"].isin(test["id"]), "ingredients_v2"]
    G = graphs.largest_component(cuisine.build_graph(baskets, weight="pmi"))
    res, k = resolution_for_k(G, 100)
    part = graphs.louvain(G, seed=graphs.SEED, resolution=res)
    X = profiles(part, {"train_val": train_val, "test": test})
    pred = fit_predict("logistic", X["train_val"], train_val["cuisine"].to_numpy(), X["test"], classes)
    print(f"R4 model: {G.number_of_nodes()} ingredients, {max(part.values()) + 1} communities "
          f"(resolution {res:.2f}) ({time.perf_counter() - t0:.0f} s)")
    out = pd.DataFrame({"id": test["id"], "cuisine": test["cuisine"], "pred_pmi_graph": pred})
    out.to_csv(R4_PREDICTIONS, index=False)
    return out


def macro_f1(y, p, classes):
    return f1_score(y, p, labels=classes, average="macro", zero_division=0)


def plot_per_class(per_class: pd.DataFrame, path: Path) -> None:
    d = per_class.sort_values("f1_lightgbm")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    h = 0.38
    for offset, col, key in ((h / 2, "f1_lightgbm", "pred_lightgbm"), (-h / 2, "f1_pmi_graph", "pred_pmi_graph")):
        ax.barh(y + offset, d[col], height=h - 0.04, color=COLOUR[key], label=MODELS[key])
    ax.set_yticks(y, d["cuisine"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 on the test recipes", fontsize=8, color=INK2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    r4 = r4_predictions(t0)
    r5 = pd.read_csv(R5_PREDICTIONS)
    df = r4.merge(r5, on="id", suffixes=("", "_r5"), validate="one_to_one")
    assert len(df) == len(r4) == len(r5), "the two prediction files do not cover the same test recipes"
    assert (df["cuisine"] == df["cuisine_r5"]).all(), "the two files disagree on the true cuisine"
    classes = sorted(df["cuisine"].unique())
    train_labels = pd.read_csv(SPLIT).query("split != 'test'")["cuisine"]
    df["pred_majority"] = train_labels.value_counts().idxmax()
    y = df["cuisine"].to_numpy()

    summary = pd.DataFrame([{"model": label, **cuisine.evaluate(y, df[col], classes)} for col, label in MODELS.items()])
    summary.insert(1, "n_test", len(df))
    summary.to_csv(HERE / "comparison_test.csv", index=False, float_format="%.4f")

    per_class = pd.DataFrame({"cuisine": classes, "n_test": [int((y == c).sum()) for c in classes]})
    for col in ("pred_pmi_graph", "pred_lightgbm", "pred_logistic_regression"):
        per_class["f1_" + col.removeprefix("pred_")] = f1_score(y, df[col], labels=classes, average=None, zero_division=0)
    per_class["lightgbm_minus_graph"] = per_class["f1_lightgbm"] - per_class["f1_pmi_graph"]
    per_class.to_csv(HERE / "comparison_per_class.csv", index=False, float_format="%.4f")
    plot_per_class(per_class, HERE / "comparison_per_class.png")

    rng = np.random.default_rng(graphs.SEED)
    pairs = [("pred_lightgbm", "pred_pmi_graph"), ("pred_logistic_regression", "pred_pmi_graph")]
    diffs = {p: [] for p in pairs}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(df), len(df))
        for a, b in pairs:
            diffs[(a, b)].append(macro_f1(y[idx], df[a].to_numpy()[idx], classes)
                                 - macro_f1(y[idx], df[b].to_numpy()[idx], classes))
    boot = pd.DataFrame([{"comparison": f"{MODELS[a]} - {MODELS[b]}", "metric": "macro_f1",
                          "difference": macro_f1(y, df[a], classes) - macro_f1(y, df[b], classes),
                          "ci95_low": np.quantile(d, 0.025), "ci95_high": np.quantile(d, 0.975), "n_bootstrap": N_BOOTSTRAP}
                         for (a, b), d in diffs.items()])
    boot.to_csv(HERE / "comparison_bootstrap.csv", index=False, float_format="%.4f")

    both_right = ((df["pred_pmi_graph"] == y) & (df["pred_lightgbm"] == y)).mean()
    only_lgbm = ((df["pred_pmi_graph"] != y) & (df["pred_lightgbm"] == y)).mean()
    only_graph = ((df["pred_pmi_graph"] == y) & (df["pred_lightgbm"] != y)).mean()
    agree = (df["pred_pmi_graph"] == df["pred_lightgbm"]).mean()
    print(summary.round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))
    print(f"agreement graph / LightGBM {agree:.1%} | both right {both_right:.1%} | only LightGBM right "
          f"{only_lgbm:.1%} | only graph right {only_graph:.1%}")
    print(per_class.round(3).to_string(index=False))
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
