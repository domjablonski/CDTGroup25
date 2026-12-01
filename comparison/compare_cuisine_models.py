"""Final comparison of the cuisine predictions: PMI graph communities (R4) vs LightGBM (R5). Only these two methods.

Both models use the shared split (splits/cuisine_split.csv) and are evaluated once on the same 8,182 test
recipes. Every number is computed here with the same formulas for both models.

  1. R4: the PMI graph model of graph/run_cuisine.py (graph from all recipes except test, Louvain at ~100
     communities, seed 42, logistic regression on the community profiles refit on train + val). Its test
     predictions are read from graph/results/cuisine_test_predictions.csv, or recomputed with --recompute.
  2. R5: LightGBM predictions read from lgbm/results/lgbm_test_predictions.csv.
  3. accuracy, macro-F1, per-cuisine F1, agreement between the two models, and a paired bootstrap
     (2,000 resamples of the test recipes) for the macro-F1 difference.

Usage (repo root): python comparison/compare_cuisine_models.py [--recompute]
Outputs: comparison/comparison_test.csv, comparison_per_class.csv, comparison_bootstrap.csv,
comparison_agreement.csv (figure: comparison/fig_comparison.py)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "graph"))
import cuisine  # noqa: E402
import graphs  # noqa: E402
from run_cuisine import SPLIT, fit_predict, profiles, resolution_for_k  # noqa: E402

R4_PREDICTIONS = REPO / "graph" / "results" / "cuisine_test_predictions.csv"
R5_PREDICTIONS = REPO / "lgbm" / "results" / "lgbm_test_predictions.csv"
N_BOOTSTRAP = 2000
MODELS = {"pred_pmi_graph": "PMI graph communities (R4)", "pred_lightgbm": "LightGBM (R5)"}


def r4_predictions(t0) -> pd.DataFrame:
    recipes = graphs.load_recipes()
    split = pd.read_csv(SPLIT).merge(recipes[["id", "ingredients_v2"]], on="id")
    train_val = split[split["split"] != "test"].reset_index(drop=True)
    test = split[split["split"] == "test"].reset_index(drop=True)
    classes = sorted(split["cuisine"].unique())
    baskets = recipes.loc[~recipes["id"].isin(test["id"]), "ingredients_v2"]
    G = graphs.largest_component(cuisine.build_graph(baskets, weight="pmi"))
    res, _ = resolution_for_k(G, 100)
    part = graphs.louvain(G, seed=graphs.SEED, resolution=res)
    X = profiles(part, {"train_val": train_val, "test": test})
    pred = fit_predict("logistic", X["train_val"], train_val["cuisine"].to_numpy(), X["test"], classes)
    print(f"R4 model recomputed: {G.number_of_nodes()} ingredients, {max(part.values()) + 1} communities "
          f"(resolution {res:.2f}) ({time.perf_counter() - t0:.0f} s)")
    out = pd.DataFrame({"id": test["id"], "cuisine": test["cuisine"], "pred_pmi_graph": pred})
    out.to_csv(R4_PREDICTIONS, index=False)
    return out


def macro_f1(y, p, classes):
    return f1_score(y, p, labels=classes, average="macro", zero_division=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recompute", action="store_true", help="recompute the R4 predictions (about 7 minutes)")
    args = parser.parse_args()
    t0 = time.perf_counter()
    r4 = r4_predictions(t0) if args.recompute or not R4_PREDICTIONS.exists() else pd.read_csv(R4_PREDICTIONS)
    r5 = pd.read_csv(R5_PREDICTIONS)[["id", "cuisine", "pred_lightgbm"]]
    df = r4.merge(r5, on="id", suffixes=("", "_r5"), validate="one_to_one")
    assert len(df) == len(r4) == len(r5), "the two prediction files do not cover the same test recipes"
    assert (df["cuisine"] == df["cuisine_r5"]).all(), "the two files disagree on the true cuisine"
    classes = sorted(df["cuisine"].unique())
    y = df["cuisine"].to_numpy()

    summary = pd.DataFrame([{"model": label, "n_test": len(df), **cuisine.evaluate(y, df[col], classes)}
                            for col, label in MODELS.items()])
    summary.to_csv(HERE / "comparison_test.csv", index=False, float_format="%.4f")

    per_class = pd.DataFrame({"cuisine": classes, "n_test": [int((y == c).sum()) for c in classes]})
    for col in MODELS:
        per_class["f1_" + col.removeprefix("pred_")] = f1_score(y, df[col], labels=classes, average=None, zero_division=0)
    per_class["lightgbm_minus_graph"] = per_class["f1_lightgbm"] - per_class["f1_pmi_graph"]
    per_class.to_csv(HERE / "comparison_per_class.csv", index=False, float_format="%.4f")

    rng = np.random.default_rng(graphs.SEED)
    g, l = df["pred_pmi_graph"].to_numpy(), df["pred_lightgbm"].to_numpy()
    diffs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(df), len(df))
        diffs.append(macro_f1(y[idx], l[idx], classes) - macro_f1(y[idx], g[idx], classes))
    boot = pd.DataFrame([{"comparison": "LightGBM (R5) - PMI graph communities (R4)", "metric": "macro_f1",
                          "difference": macro_f1(y, l, classes) - macro_f1(y, g, classes),
                          "ci95_low": np.quantile(diffs, 0.025), "ci95_high": np.quantile(diffs, 0.975),
                          "n_bootstrap": N_BOOTSTRAP}])
    boot.to_csv(HERE / "comparison_bootstrap.csv", index=False, float_format="%.4f")

    agreement = pd.DataFrame([{"same_prediction": (g == l).mean(), "both_right": ((g == y) & (l == y)).mean(),
                               "only_lightgbm_right": ((g != y) & (l == y)).mean(),
                               "only_graph_right": ((g == y) & (l != y)).mean(), "both_wrong": ((g != y) & (l != y)).mean()}])
    agreement.to_csv(HERE / "comparison_agreement.csv", index=False, float_format="%.4f")

    print(summary.round(3).to_string(index=False))
    print(boot.round(3).to_string(index=False))
    print(agreement.round(3).to_string(index=False))
    print(per_class.round(3).to_string(index=False))
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
