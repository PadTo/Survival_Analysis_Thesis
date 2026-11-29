# Testing What Is Usually Assumed

**Proportional hazards and linearity in a counting-process model of customer churn**

Master's thesis · Tomas Padegimas · 2026 · [Read the thesis (PDF)](thesis.pdf)

> Churn studies fit a Cox model and assume its two conditions hold. I tested both. One fails clearly, and fixing it changes prediction by almost nothing.

## Contribution

1. **Test, don't assume.** Proportional hazards and linearity are each tested on their own.
2. **Measure what it buys.** Six models, one change at a time, scored on the same held-out customers.
3. **Start from raw logs.** Churn and customer segment are built from unlabelled activity logs.

## The two assumptions

The Cox model gives each covariate one number, $\beta$, for its effect on churn risk:

```math
\lambda(t \mid x) = \lambda_0(t) \exp(x^\top\beta)
```

| Assumption | Plain meaning | If it fails |
|---|---|---|
| **Linearity** | Each extra unit of a covariate changes risk by the same amount everywhere: a straight line. | The effect bends, e.g. strong at low mileage, flat at high mileage. |
| **Proportional hazards** | The effect is the same on day 50 and on day 500. | The effect drifts over time, and can even reverse. |

## Models

M0 is the standard model. Every other model changes one thing.

| | Model | Changes | Tests |
|---|---|---|---|
| **M0** | Cox | Nothing: straight-line, constant effects | Baseline |
| **M1** | Cox + splines | Effects may bend | Linearity |
| **M2a** | Cloglog | Time in 14-day steps, no assumption on tied events | Whether ties matter |
| **M2b** | Cloglog + splines | Effects may bend | Linearity again |
| **M3** | Cox + time-varying effects | Effects may drift over time | Proportional hazards |
| **M4** | XGBoost | Assumes neither | Benchmark |

M3 is fitted on the full sample to measure the drift; it is not scored on held-out customers.

## Result

| Model | | AUC | Calibration slope |
|---|---|---|---|
| M0 | Cox, linear | 0.680 | 0.919 |
| M1 | Cox + splines | 0.682 | 0.893 |
| M2a | Cloglog, linear | 0.680 | 0.934 |
| M2b | Cloglog + splines | 0.683 | 0.907 |
| M4 | XGBoost | 0.686 | 0.981 |

The gap between best and worst (0.005) is half the spread between folds (0.010).

| Assumption | Verdict | Effect of relaxing it |
|---|---|---|
| Linearity | Rejected, p < 10⁻⁸ | AUC +0.002 |
| Proportional hazards | Not rejected | One effect may reverse over time: hazard ratio 0.89 early, 1.11 late |

**Takeaway:** an assumption can fail without hurting prediction and still change how a coefficient reads. Test it and report the size.

## Process

<p align="center">
  <img src="figures/sample_construction.png" alt="From raw logs to the modelling sample" width="37%">
  &nbsp;&nbsp;
  <img src="figures/cross_validation.png" alt="Five folds by customer, same metrics for every model" width="58%">
</p>

**Left:** raw logs to 6,000 customers. **Right:** every model scored on the same held-out customers.

## Tests

<p align="center">
  <img src="figures/ph_test_design.png" alt="Proportional hazards test design" width="47%">
  &nbsp;&nbsp;
  <img src="figures/linearity_test_design.png" alt="Linearity test design" width="50%">
</p>

## Performance

<p align="center">
  <img src="figures/auc_by_fold.png" alt="AUC by fold" width="46%">
  &nbsp;
  <img src="figures/calibration.png" alt="Calibration" width="51%">
</p>

More in [`figures/`](figures/).

> [!WARNING]
> **Usage concentration**  
> Coded 0 for intervals with no activity, so 0 means "inactive", not "spread across cars". Its spline curve bends through a range with almost no data. The submitted numbers include this.

## Repository

```
notebooks/   01 explore · 02 clean · 03 build rows and folds · 04 XGBoost
R/           M0 to M3, tests, metrics, figures
src/         Python helpers
data/        not in git (OBDeleven's logs are private)
figures/     thesis figures
archive/     drafts and unused notebooks
```

<details>
<summary>Reproduce</summary>

Place `activity.csv`, `user.csv` and `vehicle.csv` in `data/raw/`, then from the repository root:

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. Notebooks 02 (up to the raw save), 01, rest of 02, 03.
2. `source("R/survival_testing.R")`
3. Notebook 04.
4. `source("R/metrics.R")`, then `source("R/figure.R")`.

Details: [`R/README.md`](R/README.md), [`data/README.md`](data/README.md).

</details>
