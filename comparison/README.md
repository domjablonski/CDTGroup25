# comparison/: PMI graph communities (R4) vs LightGBM (R5) on cuisine prediction

Both models use `splits/cuisine_split.csv` and are evaluated once on the same 8,182 test recipes.
`compare_cuisine_models.py` recomputes the R4 predictions (saved to `graph/results/cuisine_test_predictions.csv`),
reads R5's `lgbm/results/lgbm_test_predictions.csv`, and computes everything with the same formulas.

| Model (test) | Accuracy | Macro-F1 |
|---|---|---|
| PMI graph communities, ~100 communities (R4) | 0.522 | 0.465 |
| LightGBM on all ingredients (R5) | 0.710 | 0.653 |
| logistic regression on all ingredients (R5) | 0.681 | 0.629 |
| majority class | 0.179 | 0.028 |

LightGBM - graph: +0.188 macro-F1, 95 % paired bootstrap interval [0.175, 0.200]. The two models agree on 60 % of
the recipes; LightGBM alone is right on 24 %, the graph alone on 5.5 %. The gap is smallest for Chinese (0.53 vs
0.51), where both mix up Chinese and "asian" recipes in opposite directions (LightGBM labels 37 % of the Chinese
recipes "asian"; half of the graph's "chinese" predictions are "asian" recipes), and largest for Caribbean (0.56 vs 0.28)
and Greek (0.72 vs 0.46).

```bash
python comparison/compare_cuisine_models.py   # about 7 minutes
```
Outputs: `comparison_test.csv`, `comparison_per_class.csv`, `comparison_bootstrap.csv`, `comparison_per_class.png`.

`fig_comparison.py` draws the figure for the report, `comparison_figure.pdf` / `.png`: R5's LightGBM figure with the PMI graph
added to panel (b), (a) LightGBM confusion matrix in % of each row and (b) test F1 per cuisine for LightGBM, the logistic
regression and the PMI graph communities. It can replace `lgbm/results/lgbm_figure.pdf` in the Overleaf (same layout and size).

```bash
python comparison/fig_comparison.py   # a few seconds, after compare_cuisine_models.py
```
