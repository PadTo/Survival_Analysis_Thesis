# Testing What Is Usually Assumed

**Proportional hazards and linearity in a counting-process model of customer churn.**

Master's thesis by Tomas Padegimas, Data Science, Statistics, and Decision Analysis, Department of Computer and Systems Sciences, autumn 2026. Full text: [thesis.pdf](thesis.pdf).

Churn studies usually fit a Cox model and assume its two conditions hold: that each covariate's effect is constant over time (proportional hazards) and that it is a straight line (linearity). This thesis tests both on real app logs, then measures what relaxing them is worth on customers the models never saw.

> One assumption fails clearly, and fixing it changes prediction by almost nothing. Model choice moved AUC by 0.005. The contribution is the process that makes that comparison fair, not any one model.

## Contribution

1. **Tests the two assumptions separately.** Proportional hazards and linearity each get their own test, in a churn model whose covariates change over follow-up.
2. **Measures what relaxing them buys.** Six models, each differing from another in one respect, fitted on the same rows; five are scored on the same held-out customers.
3. **Builds the problem from raw logs.** The churn event and the customer segment are derived from unlabelled activity logs, and every step is stated.

None of the churn studies reviewed in the thesis does the first two together. The practical conclusion: an assumption can fail with little effect on prediction and still change how the hazard ratios read, so test it and report the size of the departure instead of assuming it.

## Result

Out-of-fold, mean of five folds (standard deviation in brackets).

| Model | What it is | AUC | Brier | Calibration slope |
|---|---|---|---|---|
| M0 | Cox, linear | 0.6803 (0.0102) | 0.021536 | 0.919 (0.080) |
| M1 | Cox, splines | 0.6822 (0.0099) | 0.021534 | 0.893 (0.080) |
| M2a | Cloglog, linear | 0.6804 (0.0108) | 0.021536 | 0.934 (0.081) |
| M2b | Cloglog, splines | 0.6826 (0.0106) | 0.021533 | 0.907 (0.079) |
| M4 | XGBoost | 0.6856 (0.0121) | 0.021517 | 0.981 (0.092) |

Predicting the base rate for every row gives a Brier score of 0.02174.

| Assumption | Test | Verdict | Out-of-fold gain from relaxing it |
|---|---|---|---|
| Proportional hazards | Schoenfeld residuals, four time transforms | Not rejected (χ² 22.6 to 28.7 on 27 df) | n/a |
| Linearity | Likelihood ratio, linear against splines | Rejected (χ² 109.85 and 111.61 on 36 df, p < 10⁻⁸) | AUC +0.0019 |

Linearity fails the test and still barely matters for prediction.

Proportional hazards is not rejected overall, but one covariate was flagged on its own. M3 measures the size: the hazard ratio per standard deviation of the one-click app proportion is 0.890 early in follow-up and may rise above 1 late (1.105 at the last event time, interval 0.930 to 1.313). M0's single hazard ratio of 0.924 averages the two.

All models discriminate only moderately (AUC 0.680 to 0.686). The gap between the best and the worst model, 0.0053, is about half the standard deviation across folds (0.010 to 0.012).

## Process

```mermaid
flowchart LR
    A[Raw logs<br/>activity, user, vehicle] --> B[Merge and clean]
    B --> C[Segment<br/>personal vs professional]
    C --> D[Define churn<br/>160 days inactive]
    D --> E[14-day<br/>person-interval rows]
    E --> F[Five folds<br/>by customer]
    F --> G[M0 to M3<br/>R]
    F --> H[M4<br/>Python]
    G --> I[Score out of fold<br/>AUC, Brier, calibration]
    H --> I
```

| Step | Rule | Code |
|---|---|---|
| Segment | No label in the data; built from how activity spreads across vehicles. Only personal customers are modelled. | `notebooks/02` |
| Churn | A 160-day gap, dated at the last active day before it. Customers still active 160 days before the data end are censored. | `notebooks/02` |
| Rows | 14-day intervals, covariates are rolling 28- and 56-day aggregates, outcome is churn in the next 14 days. | `notebooks/03` |
| Sample | Spans under 56 days dropped. 6,000 customers, 124,783 rows, 2,774 events (2.22% of rows), 27 covariates. | `notebooks/03` |
| Folds | 1,200 customers each, fixed in one file, so no model is scored on a customer it was fitted on. | `notebooks/03` |

## Models

```mermaid
flowchart LR
    M0[M0<br/>Cox, linear] -->|add splines| M1[M1]
    M0 -->|cloglog link| M2a[M2a]
    M2a -->|add splines| M2b[M2b]
    M0 -->|time-varying terms| M3[M3]
    M4[M4<br/>XGBoost]
```

M0 is the Cox model, and M2a is its grouped-time counterpart with one intercept per 14-day interval:

$$\lambda(t \mid x) = \lambda_0(t)\,\exp(x^\top\beta)$$

$$\log\bigl(-\log(1 - h_j)\bigr) = \gamma_j + x^\top\beta$$

Both estimate the same $\beta$. M1 and M2b replace the linear terms with restricted cubic splines, and M3 lets $\beta$ change with time for the covariates the residual test flags.

| Comparison | What it tests |
|---|---|
| M0 against M1, M2a against M2b | Linearity |
| M0 against M2a | Handling of tied churn times |
| M0 against M3 | Size of any departure from proportional hazards (full sample only) |
| M4 | Assumes neither; the performance benchmark |

## Figures

![Out-of-fold AUC by fold for the five models](https://app.devin.ai/attachments/1c544f1e-aac9-4968-969d-d4b3f5ea9152/auc_by_fold.png#w=2040&h=1320)

![Calibration of the five models](https://app.devin.ai/attachments/38285f55-d048-4f9f-a7e4-6341c1f495da/calibration.png#w=2280&h=1050)

The rest are in [`figures/`](figures/): proportional hazards tests, M0 hazard ratios, M0 against M2a coefficients, M1 spline curves, and SHAP values for M4.

## Known issue: usage concentration

Usage concentration is the share of an interval's actions on the most-used vehicle. Intervals with no activity are coded as 0, so the value 0 means "inactive", not "spread across many cars". Real values start near 0.3, and the M1 spline curve for this covariate dips across a range that holds almost no rows.

Usage concentration is also one of the four covariates that reject linearity when tested one at a time, so part of the linearity rejection comes from this coding.

The thesis numbers are frozen as submitted and include this coding. Read the usage concentration coefficient and its spline curve with that in mind.

## Layout

```
src/         data cleaning, feature building, plotting (Python)
notebooks/   01 explore, 02 clean, 03 build rows and folds, 04 XGBoost
R/           M0 to M3, tests, metrics, figures
data/        raw, interim, final (CSV files are not in git)
figures/     figures used in the thesis
archive/     drafts, notes, unused notebooks
```

## Reproduce

Run from the repository root. The logs belong to OBDeleven and cannot be shared; place `activity.csv`, `user.csv` and `vehicle.csv` in `data/raw/`.

```
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

1. Notebooks: 02 up to the raw save, then 01, then the rest of 02, then 03.
2. R: `source("R/survival_testing.R")`.
3. Notebook 04.
4. Same R session: `source("R/metrics.R")`, then `source("R/figure.R")`.

Versions: R `survival` 3.8.6 with `tidyverse`, Python `xgboost` 3.4.1. More detail in [`R/README.md`](R/README.md) and [`data/README.md`](data/README.md).
