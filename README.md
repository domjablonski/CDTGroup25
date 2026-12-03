# Ingredient pairing and recipe similarity on Food.com

02807 Computational Tools for Data Science, DTU, autumn 2026, group 25.
Andreas Hein, Dominik Sebastian Jablonski, Rakibul Islam, Raphael A. Awortwi-Mensah, Wassim Achour Abad.

**Notebook:** [`notebooks/final_notebook.ipynb`](notebooks/final_notebook.ipynb) walks through the whole project
(data, PCY, MinHash/LSH, PMI graph, cuisine prediction, comparison) with the tables and figures of the report.
It runs without the data, from the results committed in the repo; with the data in `data/raw/`, it also re-checks the
counts on the raw files. How to run it: section 3 below.

**One command reproduces every number of the report:** `python main.py` (see below). Each step runs the script of
the method, unchanged, and writes its numbers to a CSV file in the repo.

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
```

## 2. Data

[Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)
(Majumder, Li, Ni, McAuley, EMNLP 2019): 231,637 recipes and 1,132,367 reviews. The licence ("Data files © Original
Authors") does not allow us to republish the data, so it is **not in the repo**. Download `RAW_recipes.csv` and
`RAW_interactions.csv` from Kaggle into `data/raw/` inside the repo (a `data` folder next to the repo also works).

## 3. Reproduce the results

```bash
python main.py --list      # the steps, their report section, outputs and expected time
python main.py             # everything in the report, in the report's order (about 1h30 on a laptop)
python main.py --fast      # only the fast steps (about 15 min); the slow ones keep their committed results
python main.py graph lgbm  # only some steps
```

Notebook: from the repo root, with the environment above active, run `jupyter lab notebooks/final_notebook.ipynb`
and choose **Kernel > Restart Kernel and Run All Cells** (it finds the repo by itself; otherwise set `PROJECT_DIR` in
its first code cell). Without a browser: `jupyter nbconvert --to notebook --execute notebooks/final_notebook.ipynb`.

| Step | Report section | What it computes | Code | Results |
|---|---|---|---|---|
| `preprocess` | 2 Dataset | cleaning, normalised ingredients `ingredients_v2` | `preprocessing/preprocessing.py` | `data/.../processed/recipes.parquet` |
| `merges` | 2 Dataset | similarity measures for merging ingredient names, on labelled pairs | `scripts/evaluate_ingredient_merges.py` | `results/ingredient_merge_eval.csv` |
| `pcy` | 3.1 PCY | PCY vs A-Priori (memory, time, exact match), association rules | `scripts/benchmark_itemsets.py` | `results/itemsets_bench.csv`, `results/rules_top.csv` |
| `pcy_pairs` | 3.1 to 3.2 | frequent pairs at 0.1 % support with PCY, input of the graph | `scripts/export_pcy_pairs.py` | `data/processed/pcy_handoff/` |
| `lsh` | MinHash and LSH | MinHash + LSH search vs exact Jaccard, bands and rows, latency | `scripts/benchmark_recipe_similarity.py`, `scripts/rq2_similarity.py` | `results/lsh_eval.csv`, `results/search_latency.csv` |
| `graph` | 3.2 Graphs | PMI ingredient graph, Louvain and spectral, null models, AMI vs cuisines | `graph/run_graph.py`, `graph/graphs.py` | `graph/results/graph_eval.csv`, `communities.csv` |
| `graph_robustness` | 3.2 Graphs | the graph results over 9 parameter settings | `graph/sensitivity.py` | `graph/results/sensitivity.csv` |
| `split` | 3.2 and 3.3 | shared train / val / test split for cuisine prediction | `splits/make_cuisine_split.py` | `splits/cuisine_split.csv` |
| `graph_cuisine` | 3.2 Graphs | cuisine prediction from the graph communities | `graph/run_cuisine.py`, `graph/cuisine.py` | `graph/results/cuisine_test.csv` |
| `graph_training` | 3.2 Graphs | does training on the labels help the graph? (validation) | `graph/train_graph_cuisine.py` | `graph/results/cuisine_trained_val.csv` |
| `lgbm` | 3.3 LightGBM | LightGBM on all ingredients, tuned on val, tested once | `lgbm/lgbm_cuisine.py` | `lgbm/results/lgbm_test.csv` |
| `compare` | 4 Results | PMI graph vs LightGBM on the same test recipes | `comparison/compare_cuisine_models.py` | `comparison/comparison_test.csv` |
| `tests` | all | unit tests on toy examples with known answers | `graph/`, `splits/`, `tests/` | pytest summary |

Each folder has its own README with the method, the choices and the detailed results:
[graph/](graph/README.md), [lgbm/](lgbm/README.md), [splits/](splits/README.md), [comparison/](comparison/README.md).

## 4. Main results

| Question | Result |
|---|---|
| PCY vs A-Priori (0.1 % support) | same 5,203 frequent pairs; PCY counts 27,211 candidate pairs instead of 279,315 and uses 4.4 MB instead of 30.9 MB |
| MinHash + LSH vs exact Jaccard | 32 bands x 4 rows: 0.26 % of the pairs as candidates, recall 0.92 at Jaccard 0.5 and 1.0 at 0.7, about 100x faster |
| Do PMI graph communities match cuisines? | AMI 0.47 with PMI against 0.23 with raw counts; PMI wins in all 9 robustness settings |
| Cuisine prediction (11 cuisines, test set) | LightGBM macro-F1 0.653, PMI graph communities 0.465 (difference 0.188, 95 % CI 0.175 to 0.200) |

## 5. Repository layout

```
main.py              runs every step of the report
preprocessing/       data cleaning and ingredients_v2                      (Klaus)
pcy/                 first PCY implementation, ingredient merging study    (Andreas)
scripts/             PCY vs A-Priori benchmark, MinHash/LSH search, merges (Rakibul, Andreas, Dominik)
minhash/             near-duplicate removal and calorie kNN (first idea, not in the report)  (Klaus, Raphael)
graph/               PMI ingredient graph, Louvain, cuisine prediction from communities      (Wassim)
splits/              shared train / val / test split for cuisine prediction                  (Wassim)
lgbm/                LightGBM cuisine prediction                                              (Raphael)
comparison/          PMI graph vs LightGBM                                                    (Wassim, Raphael)
results/             results of the scripts/ benchmarks
src/foodcom/, tests/ shared package and tests of the project skeleton
notebooks/           final_notebook.ipynb (the project walkthrough) and exploration notebooks
docs/, report/       shared contract and report outline
```
