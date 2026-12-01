# comparison/: PMI graph communities (R4) vs LightGBM (R5) on cuisine prediction

Only the two methods are compared. Both use `splits/cuisine_split.csv` and are evaluated once on the same 8,182
test recipes, with the same formulas. `compare_cuisine_models.py` reads the R4 predictions
(`graph/results/cuisine_test_predictions.csv`, recomputed with `--recompute`) and R5's LightGBM predictions
(`lgbm/results/lgbm_test_predictions.csv`).

| Model (test) | Accuracy | Macro-F1 |
|---|---|---|
| PMI graph communities, ~100 communities (R4) | 0.522 | 0.465 |
| LightGBM on all ingredients (R5) | 0.710 | 0.653 |

LightGBM - graph: +0.188 macro-F1, 95 % paired bootstrap interval [0.175, 0.200]. The two models give the same
prediction for 60 % of the recipes; both are right on 47 %, LightGBM alone on 24 %, the graph alone on 5.5 %. The gap
is smallest for Chinese (0.53 vs 0.51) and largest for Caribbean (0.56 vs 0.28) and Greek (0.72 vs 0.46).

```bash
python comparison/compare_cuisine_models.py   # seconds (about 7 minutes with --recompute)
python comparison/fig_comparison.py           # figure for the report
```
Outputs: `comparison_test.csv`, `comparison_per_class.csv`, `comparison_bootstrap.csv`, `comparison_agreement.csv`, and
`comparison_figure.pdf` / `.png` (test F1 per cuisine, LightGBM vs PMI graph communities).
