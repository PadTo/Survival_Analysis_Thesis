# R scripts

Run from the repository root.

The scripts cover M0 (Cox, linear covariates), M1 (Cox with natural cubic splines, three degrees of freedom), M2a (grouped complementary log-log, linear), M2b (the same link with those splines), M3 (full-sample time-varying terms, not scored out of fold), and M4 (gradient-boosted trees, stored as XGB).

1. `source("R/survival_testing.R")` fits M0–M3 and writes `oof_predictions.csv` and the test tables.
2. Leave R, run notebook `04_xgboost.ipynb` (writes `oof_predictions_xgboost.csv`; SHAP plots go to `Output/04_xgboost` and the copies in `figures/shap_importance.png` and `figures/shap_summary.png`), then return to the same R session.
3. In that session, `source("R/metrics.R")`, then `source("R/figure.R")`.

`metrics.R` writes `metrics_per_fold.csv`, `metrics_summary.csv`, and `model_comparison.csv`.

`figure.R` writes:

- `figures/ph_test_transforms.png`
- `figures/coefficients_m0.png`
- `figures/tie_agreement.png`
- `figures/calibration.png`
- `figures/auc_by_fold.png`

The first three need the objects still in that R session; the last two read the CSVs.

`export_inference_tables.R` rewrites full-sample tables.

`sensitivity_m2b_28day.R` refits M2b on the 28-day feature file; the `*m2b_28day*` CSVs already in `final/` are an older 14-day dump, not that refit.

Packages: `survival` 3.8.6, `tidyverse`. `splines` is base R.
