"""Reproduce all the results of the report with one command (02807 group 25, Food.com).

Every step runs the script of the method's owner, unchanged, and writes its numbers to a results file.
The steps follow the order of the report.

    python main.py --list            # list the steps, their report section, outputs and expected time
    python main.py                   # run every step of the report (about 1h30 on a laptop)
    python main.py --fast            # skip the slow steps (their committed results stay as they are)
    python main.py graph lgbm        # run only some steps (names from --list)
    python main.py --force preprocess  # redo the preprocessing even if recipes.parquet exists

Data (not in the repo, licence "Data files (c) Original Authors"): download RAW_recipes.csv and
RAW_interactions.csv from https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions
into data/raw/ inside the repo (or a data folder next to the repo), then run this script.
"""
import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent
PCY_HANDOFF = REPO / "data" / "processed" / "pcy_handoff"
RECIPES = "{recipes}"  # placeholder replaced by the path of recipes.parquet


@dataclass
class Step:
    name: str
    section: str
    owner: str
    what: str
    commands: list[list[str]]
    outputs: list[str]
    minutes: float
    slow: bool = False
    in_report: bool = True
    needs_data: bool = True
    extra: dict = field(default_factory=dict)


STEPS = [
    Step("preprocess", "2 Dataset", "Klaus",
         "clean the raw CSVs, add ingredients_v2 (and the ingredient embeddings)",
         [["preprocessing/preprocessing.py"]],
         ["data/.../processed/recipes.parquet", "interactions.parquet", "ingredient_embeddings.parquet"],
         5, needs_data=False),
    Step("merges", "2 Dataset", "Andreas, Rakibul",
         "evaluate the similarity measures for merging ingredient names (labelled pairs)",
         [["scripts/evaluate_ingredient_merges.py", "--val-csv", "pcy/ingredient_validation.csv",
           "--test-csv", "pcy/ingredient_test_set.csv", "--out-dir", "results"]],
         ["results/ingredient_merge_eval.csv", "results/ingredient_merge_errors.csv"], 1, needs_data=False),
    Step("pcy", "3.1 PCY", "Andreas, Rakibul",
         "PCY vs A-Priori benchmark (3 supports x 3 bucket counts) and association rules",
         [["scripts/benchmark_itemsets.py", "--recipes", RECIPES, "--out-dir", "results"]],
         ["results/itemsets_bench.csv", "results/rules_top.csv"], 25, slow=True),
    Step("pcy_pairs", "3.1 PCY -> 3.2 Graphs", "Rakibul",
         "frequent ingredient pairs at 0.1 % support with PCY, handed to the graph",
         [["scripts/export_pcy_pairs.py", "--recipes", RECIPES, "--out-dir", str(PCY_HANDOFF)]],
         ["data/processed/pcy_handoff/pairs.parquet"], 1),
    Step("lsh", "3 MinHash and LSH", "Dominik, Rakibul",
         "MinHash + LSH recipe search vs exact Jaccard on 5,000 recipes (bands x rows, latency)",
         [["scripts/benchmark_recipe_similarity.py", "--recipes", RECIPES, "--out-dir", "results"]],
         ["results/lsh_eval.csv", "results/search_latency.csv", "results/similar_examples.csv"], 10, slow=True),
    Step("graph", "3.2 Graphs", "Wassim",
         "PMI ingredient graph from the PCY pairs, Louvain and spectral, null models, AMI vs cuisines",
         [["graph/run_graph.py", "--pcy-dir", str(PCY_HANDOFF)]],
         ["graph/results/graph_eval.csv", "graph/results/communities.csv", "graph/figures/graph_pmi.png"], 1),
    Step("graph_robustness", "3.2 Graphs", "Wassim",
         "robustness of the graph results over 9 parameter settings",
         [["graph/sensitivity.py"]], ["graph/results/sensitivity.csv"], 2),
    Step("split", "3.2 Graphs, 3.3 LightGBM", "Wassim",
         "shared train / val / test split for cuisine prediction (deterministic, same file as committed)",
         [["splits/make_cuisine_split.py"]], ["splits/cuisine_split.csv"], 1),
    Step("graph_cuisine", "3.2 Graphs", "Wassim",
         "predict the cuisine from the graph communities (count vs PMI at equal size, test once)",
         [["graph/run_cuisine.py"]],
         ["graph/results/cuisine_test.csv", "graph/results/cuisine_per_class.csv", "graph/figures/cuisine_resolution.png"],
         8, slow=True),
    Step("graph_training", "3.2 Graphs", "Wassim",
         "does training on the labelled recipes help the graph? (validation only, with the no-graph control)",
         [["graph/train_graph_cuisine.py"]], ["graph/results/cuisine_trained_val.csv"], 12, slow=True),
    Step("lgbm", "3.3 LightGBM", "Raphael",
         "LightGBM on all ingredients: tuning on val, one evaluation on test, figure",
         [["lgbm/lgbm_cuisine.py", "tune"], ["lgbm/lgbm_cuisine.py", "test"], ["lgbm/lgbm_cuisine.py", "plot"]],
         ["lgbm/results/lgbm_test.csv", "lgbm/results/lgbm_test_predictions.csv", "lgbm/results/lgbm_figure.pdf"],
         15, slow=True),
    Step("compare", "4 Results and Discussion", "Wassim, Raphael",
         "PMI graph vs LightGBM on the same test recipes (same formulas, paired bootstrap, figure)",
         [["comparison/compare_cuisine_models.py", "--recompute"], ["comparison/fig_comparison.py"]],
         ["comparison/comparison_test.csv", "comparison/comparison_bootstrap.csv", "comparison/comparison_figure.pdf"],
         8),
    Step("tests", "all", "all", "unit tests on toy examples with known answers (graph, split, PCY, LSH, merges)",
         [["-m", "pytest", "-q", "-p", "no:cacheprovider", "graph", "splits", "tests"]], ["(pytest summary)"],
         2, needs_data=False),
    # not used in the report: kept so the earlier work can still be run
    Step("knn", "(not in the report)", "Klaus, Raphael",
         "near-duplicate removal with datasketch, then calorie-level kNN on LSH neighbours (first RQ4)",
         [["minhash/minhash.py"], ["minhash/KNN.py"]],
         ["minhash/deduped.parquet", "results/knn_results.csv"], 15, slow=True, in_report=False),
]
BY_NAME = {s.name: s for s in STEPS}


def find_recipes() -> Path | None:
    """processed/recipes.parquet in a data* folder inside the repo, else next to it (as preprocessing.py)."""
    for base in (REPO, REPO.parent):
        matches = sorted(p for d in base.glob("data*") if d.is_dir() for p in d.rglob("processed/recipes.parquet"))
        if matches:
            return matches[0]
    return None


def print_list() -> None:
    print(f"{'step':<17}{'report section':<27}{'owner':<18}{'min':>5}  what")
    for s in STEPS:
        flag = " (slow)" if s.slow else ""
        flag += " (not in report, run by name)" if not s.in_report else ""
        print(f"{s.name:<17}{s.section:<27}{s.owner:<18}{s.minutes:>5.0f}  {s.what}{flag}")
        print(f"{'':<67}-> {', '.join(s.outputs)}")


def run_step(step: Step, recipes: Path | None) -> float:
    t0 = time.perf_counter()
    for cmd in step.commands:
        args = [str(recipes) if a == RECIPES else a for a in cmd]
        full = [sys.executable, *args]
        print(f"\n>>> [{step.name}] python {' '.join(args)}", flush=True)
        result = subprocess.run(full, cwd=REPO)
        if result.returncode != 0:
            raise RuntimeError(f"step '{step.name}' failed (exit code {result.returncode}) on: python {' '.join(args)}")
    return time.perf_counter() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("steps", nargs="*", help="steps to run (default: every step of the report)")
    parser.add_argument("--list", action="store_true", help="list the steps and exit")
    parser.add_argument("--fast", action="store_true", help="skip the slow steps")
    parser.add_argument("--force", action="store_true", help="redo the preprocessing even if recipes.parquet exists")
    parser.add_argument("--keep-going", action="store_true", help="continue with the next steps after a failure")
    args = parser.parse_args()
    if args.list:
        print_list()
        return
    unknown = [n for n in args.steps if n not in BY_NAME]
    if unknown:
        parser.error(f"unknown step(s) {unknown}; choose from {list(BY_NAME)}")
    selected = [BY_NAME[n] for n in args.steps] if args.steps else [s for s in STEPS if s.in_report]
    if args.fast:
        selected = [s for s in selected if not s.slow]

    recipes = find_recipes()
    if recipes is not None and BY_NAME["preprocess"] in selected and not args.force:
        print(f"recipes.parquet already exists ({recipes}): preprocessing skipped (use --force to redo it)")
        selected = [s for s in selected if s.name != "preprocess"]
    if recipes is None and BY_NAME["preprocess"] not in selected and any(s.needs_data for s in selected):
        sys.exit("processed/recipes.parquet not found: put the Kaggle CSVs in data/raw/ and run "
                 "'python main.py preprocess' first")

    print("steps: " + ", ".join(s.name for s in selected) + f"  (about {sum(s.minutes for s in selected):.0f} min)")
    done, failed = [], []
    for step in selected:
        try:
            seconds = run_step(step, recipes)
            done.append((step, seconds))
            if step.name == "preprocess":
                recipes = find_recipes()
        except RuntimeError as err:
            failed.append((step, str(err)))
            print(f"\n!!! {err}")
            if not args.keep_going:
                break

    print("\n" + "=" * 78 + "\nsummary")
    for step, seconds in done:
        print(f"  ok      {step.name:<17}{seconds / 60:5.1f} min  {step.section:<27}-> {', '.join(step.outputs)}")
    for step, err in failed:
        print(f"  FAILED  {step.name:<17}{err}")
    skipped = [s.name for s in selected if s not in [d[0] for d in done] + [f[0] for f in failed]]
    if skipped:
        print(f"  not run: {', '.join(skipped)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
