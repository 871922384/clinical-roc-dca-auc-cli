# clinical-roc-dca

[![CI](https://github.com/871922384/clinical-roc-dca-auc-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-roc-dca-auc-cli/actions/workflows/ci.yml)
[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![R 4.6.1 parity](https://img.shields.io/badge/R%204.6.1%20parity-3.3e--13-brightgreen.svg)](#r-parity)

Empirical ROC curves, trapezoidal AUC, exact DeLong inference, risk
reclassification and decision curve analysis in pure Python + NumPy, with a
command-line interface and a self-contained SVG report.

`clinical-roc-dca` is designed for clinical prediction research: it reproduces
the numbers from the R reference implementations (`pROC`, `dcurves` and
`Hmisc::improveProb`, the engine behind `PredictABEL`) to machine precision,
without requiring R at runtime.

## Features

- **ROC and discrimination** — empirical ROC curve with pROC-compatible
  mid-point thresholds, trapezoidal AUC (identical to the Mann–Whitney
  statistic with mid-ranks for ties), exact DeLong placement variance and a
  normal 95% confidence interval.
- **Two-model comparison** — paired DeLong test (`ΔAUC`, SE, Z, p, CI,
  correlation) and the unpaired Welch version used by `pROC`.
- **Optimal cut-offs** — Youden index, closest-to-top-left and cost-weighted
  rules with sensitivity, specificity, PPV, NPV and accuracy.
- **Reclassification** — continuous and categorical NRI, and IDI, with the
  asymptotic standard errors, Z statistics, p values and confidence intervals
  of Pencina et al. / `Hmisc::improveProb`.
- **Decision curve analysis** — net benefit across threshold probabilities,
  Treat-All and Treat-None baselines, and the net reduction in interventions
  per patient and per 100 patients.
- **Reporting** — JSON, Markdown and CSV output, plus a dependency-free
  two-panel SVG (ROC + DCA) with no plotting library.
- **Demo cohort** — a reproducible synthetic dataset with an outcome and two
  risk models, so every example runs out of the box.

## Installation

```bash
pip install clinical-roc-dca          # once published
# or from a checkout
pip install -e .
```

Python 3.10–3.12 are supported. The only runtime dependency is NumPy.

## Quick start

### Python

```python
from clinical_roc_dca import demo_cohort, roc_curve, delong_test, decision_curve

cohort = demo_cohort(n=400, seed=20240601)

old = roc_curve(cohort.outcome, cohort.old_risk)
new = roc_curve(cohort.outcome, cohort.new_risk)

print(new.auc, new.ci())                    # AUC and DeLong 95% CI
print(delong_test(old, new).p_value)        # paired DeLong test

dca = decision_curve(
    cohort.outcome, {"old": cohort.old_risk, "new": cohort.new_risk}
)
print(dca.at(0.20, name="new"))             # net benefit at a 20% threshold
```

### Command line

```bash
# Write the synthetic cohort
clinical-roc-dca demo --n 400 --output cohort.csv

# Full JSON report
clinical-roc-dca analyse cohort.csv --format json

# Markdown report, decision-curve CSV and a two-panel SVG
clinical-roc-dca analyse cohort.csv --format markdown --output report.md
clinical-roc-dca analyse cohort.csv --format csv      --output dca.csv
clinical-roc-dca analyse cohort.csv --format svg      --output figure.svg
```

The `analyse` command reads any delimited file with an outcome and predicted
risk columns (names or zero-based indices):

```bash
clinical-roc-dca analyse data.csv \
  --outcome outcome --old old_risk --new new_risk \
  --direction greater --alpha 0.05 --threshold-min 0.01 --threshold-max 0.60
```

Categorical NRI is available when risk-category columns are present:

```bash
clinical-roc-dca analyse data.csv \
  --old-category old_cat --new-category new_cat
```

## API

| Function | Purpose |
| --- | --- |
| `roc_curve(y_true, scores)` | Empirical ROC, AUC, DeLong variance, CI |
| `delong_test(roc_old, roc_new, paired=True)` | Two-ROC DeLong comparison |
| `delong_placements(roc)` | DeLong placement values |
| `youden_cutoff`, `closest_topleft_cutoff`, `cost_weighted_cutoff` | Optimal cut-offs |
| `cutoff_performance(y_true, scores, threshold)` | Operating characteristics |
| `nri_continuous(y_true, old, new)` | Continuous NRI |
| `nri_categorical(y_true, old_cat, new_cat, levels=None)` | Categorical NRI |
| `idi(y_true, old, new)` | Integrated discrimination improvement |
| `decision_curve(y_true, risks, thresholds=None)` | Net benefit and reduction |
| `net_benefit(y_true, risks, thresholds)` | Net benefit for one model |
| `demo_cohort(n, seed)` | Synthetic demo cohort |

All results are frozen dataclasses with a `to_dict()` method for JSON export.

### Methods

For a threshold `t`, net benefit is

```
NB(t) = TP(t)/n - FP(t)/n * t/(1 - t)
```

with Treat-All `π - (1 - π) t/(1 - t)` and Treat-None zero. Net reduction
relative to Treat-All is `(NB_model - NB_all) / (t/(1 - t))`.

DeLong's variance uses the placement values `v10` (cases) and `v01`
(controls):

```
Var(AUC) = Var(v10)/n_cases + Var(v01)/n_controls
```

and the paired comparison adds the covariance between the two models on the
same subjects. NRI and IDI follow the counts-based asymptotic formulas of
`Hmisc::improveProb`.

Note on directions: `direction="greater"` means larger scores indicate higher
risk. This corresponds to `pROC`'s `direction="<"`. The threshold grid is
ordered from the most inclusive threshold (everyone predicted positive) to the
strictest, matching `pROC`.

## R parity

Parity is verified by `tests/test_r_parity.py` (marker `r`) against R 4.6.1 on
four deterministic datasets, including one with many tied scores. 248
quantity-level comparisons are made; the maximum absolute difference is
**3.3e-13**, far below the required `1e-8`.

| Reference | Functions | Quantities compared | Max abs diff |
| --- | --- | --- | ---: |
| pROC 1.19.1 | `roc`, `ci.auc(method="delong")`, `coords` | AUC, DeLong variance/SE/CI, thresholds, sensitivity, specificity, PPV/NPV, Youden and closest-top-left cut-offs | 1.0e-15 |
| pROC 1.19.1 | `roc.test(method="delong")` | Paired and unpaired ΔAUC, Z, p, CI, Welch df | 3.3e-13 |
| dcurves 0.5.1 | `dca` | Net benefit, Treat-All, net reduction per 100, TP/FP counts | 2.1e-13 |
| Hmisc 5.3.2 | `improveProb` (PredictABEL engine) | Continuous NRI, IDI, SE, Z, p | 1.8e-15 |

Categorical NRI is additionally checked against the exact rank-difference
formula. `PredictABEL` itself is archived from CRAN; its NRI/IDI calculations
are a direct call to `Hmisc::improveProb`, which is what the parity suite uses.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest -q          # full suite
pytest -q -m r     # R parity only (requires Rscript + pROC, dcurves, Hmisc)
python -m build
twine check dist/*
```

The test suite contains **614 tests**, of which **259** are R parity tests.
CI runs Python 3.10, 3.11 and 3.12 with R 4.6.1, builds the wheel and sdist,
and publishes them to the GitHub release for tags.

## Disclaimer

This software is for research and educational use only. It is not a medical
device, has not been cleared or approved by any regulator, and must not be used
for clinical decision making or patient care.

## Citation

If you use this software, please cite it using [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
