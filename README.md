# KORYXA — Quantitative Credit Risk Simulation & Verified Data Analytics

[![CI](https://github.com/koryxa-ai/koryxa/actions/workflows/ci.yml/badge.svg)](https://github.com/koryxa-ai/koryxa/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-teal.svg)](https://github.com/koryxa-ai/koryxa/blob/main/LICENSE)
[![Typed: PEP 561](https://img.shields.io/badge/typing-PEP%20561%20strict-brightgreen.svg)](https://github.com/koryxa-ai/koryxa/blob/main/src/koryxa/py.typed)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/koryxa-ai/koryxa/blob/main/pyproject.toml)

**From Lomé, Togo to the World** — An open-source, 100% local, deterministic, strictly typed Python library uniting:

- **`Merqalor`** : Numerically stable loan structuring & amortization (`expm1`/`log1p`), analytical 12-month credit risk (**DTI, monotonic LTV, logistic PD, LGD, EAD, Expected Loss `EL = PD × LGD × EAD`, annualized Risk-Based Pricing**), combined stress-testing, Monte-Carlo capacity, **PD model validation & backtesting** (**Brier Score, Log-Loss, tie-aware ROC-AUC, Gini, KS, permutation-invariant Calibration Curve, ECE, Hosmer-Lemeshow**), and **correlated portfolio risk** (**One-Factor Gaussian Copula / Vasicek**, **Unexpected Loss**, **inverted-CDF VaR**, and exact **Rockafellar-Uryasev discrete Expected Shortfall**).
- **`Sana`** : Deterministic data quality agent with transparent **score breakdown**, declarative **schema validation**, safe multi-column **business constraints** (zero `eval`), **fuzzy near-duplicate detection**, **statistical data drift** (**PSI + KS / TVD**), and **cryptographically auditable cleaning** (SHA-256 V2 before/after).
- **`Vera`** : Verified quantitative analytics (**MAD/IQR robust stats, top Pearson & Spearman correlation pairs plus a complete symmetric Pearson matrix for up to 6 key variables, One-Way ANOVA with $\eta^2$, Kruskal-Wallis, Benjamini-Hochberg FDR, Peaks-Over-Threshold EVT/GPD with parametric bootstrap KS calibration, Percentile & BCa Bootstrap CI, and Transfer Entropy Monte Carlo permutation tests with Marschinski-Kantz effective TE**) with canonical **SHA-256 V2** auditability and **100% bilingual (EN/FR)** standalone HTML/SVG/JSON/PDF reporting.

> **Scope & Scientific Honesty**: `Merqalor` provides quantitative credit risk modeling and simulation using illustrative default scorecard coefficients. It is not a certified regulatory Basel IRB / IFRS 9 staging engine (lifetime PD, cash-flow discounting, and institutional empirical calibration are left to bank-specific calibration). See [docs/limitations.md](https://github.com/koryxa-ai/koryxa/blob/main/docs/limitations.md).

---

## Installation

```bash
pip install koryxa
```

*(Zero API keys, zero network calls, zero telemetry, 100% offline — runtime dependencies: `numpy`, `pandas`, `scipy` only.)*

---

## Quick Start (English & Français)

```python
import numpy as np
from koryxa import Merqalor, Sana, Vera

# 1. Credit structuring, analytical 12m risk & combined stress-testing
credit = Merqalor(capital=5_000_000, annual_rate=0.08, duration_months=36)
print(credit.summary())
print(credit.evaluate_risk(monthly_income=600_000, collateral_value=4_000_000))
print(credit.stress_test(monthly_income=600_000, collateral_value=4_000_000, income_shock=-0.20, rate_shock=0.03))

# 2. Generate a synthetic portfolio, simulate correlated portfolio risk & validate PD
cohort = Merqalor.generate_synthetic_cohort(n=1_000, seed=2026)
port_risk = Merqalor.simulate_portfolio_risk(cohort, asset_correlation=0.15, n_simulations=10_000, seed=2026)
rng = np.random.default_rng(2026)
y_defaults = (rng.random(len(cohort)) < cohort["pd"].to_numpy()).astype(int)
pd_val = Merqalor.validate_pd_model(y_defaults, cohort["pd"], n_bins=10)

# 3. Audit with SANA & generate a bilingual standalone HTML/JSON/PDF report with VERA
print(Sana(cohort).diagnose()["quality_score"])
vera = Vera(cohort)
evt = vera.extreme_value("expected_loss", threshold_quantile=0.90)
report = vera.report("koryxa_report.html", lang="en", evt=evt, portfolio_risk=port_risk, pd_validation=pd_val)
```

### Syntaxe française (alias & rapports 100 % français)

```python
from koryxa import Merqalor, Vera

credit = Merqalor(capital=5_000_000, taux=0.08, duree=36)
resultats = credit.simuler()

analyse = Vera(resultats)
print(analyse.statistiques())
analyse.visualiser("rapport_koryxa_fr.html")
```

---

## Reproducible Benchmarks (Up to 1,000,000 Credits)

From the source repository (or `sdist`):

```bash
python benchmarks/run_10k_benchmark.py
python benchmarks/run_scale_benchmark.py --volumes 10000 100000 1000000 --repeats 3
```

| Volume | Target | Median Total (`repeats=3`) | Min / Max | `tracemalloc` Peak | Process Peak RSS |
|---:|---:|---:|---:|---:|---:|
| **10,000 credits** | `< 1 s` | **`0.7501 s`** | `0.7358 s` / `0.7575 s` | `4.66 MiB` | `129.10 MiB` |
| **100,000 credits** | `< 10 s` | **`3.8844 s`** | `3.8595 s` / `3.9308 s` | `45.56 MiB` | `190.61 MiB` |
| **1,000,000 credits** | `< 120 s` | **`40.3828 s`** | `40.1310 s` / `40.6402 s` | `454.05 MiB` | `792.22 MiB` |

All benchmark datasets are 100% synthetic (zero client or proprietary data).

---

## Documentation

- [Getting Started](https://github.com/koryxa-ai/koryxa/blob/main/docs/getting-started.md) · [Interactive Notebook](https://github.com/koryxa-ai/koryxa/blob/main/examples/koryxa_quickstart.ipynb)
- [Mathematical Foundations & Bibliography](https://github.com/koryxa-ai/koryxa/blob/main/docs/mathematical-foundations.md)
- [MERQALOR Guide](https://github.com/koryxa-ai/koryxa/blob/main/docs/merqalor.md) · [SANA Guide](https://github.com/koryxa-ai/koryxa/blob/main/docs/sana.md) · [VERA Guide](https://github.com/koryxa-ai/koryxa/blob/main/docs/vera.md)
- [Independent Model Validation](https://github.com/koryxa-ai/koryxa/blob/main/docs/model-validation.md) · [Limitations](https://github.com/koryxa-ai/koryxa/blob/main/docs/limitations.md)
- [Performance Benchmarks](https://github.com/koryxa-ai/koryxa/blob/main/docs/benchmarks.md) · [API Reference & Stability](https://github.com/koryxa-ai/koryxa/blob/main/docs/api-reference.md)

## Governance, Citation & License

- **Author**: Yayra Junior LAMADOKOU — Founder & Lead AI Engineer, **KORYXA** (Lomé, Togo)
- **License**: Apache License 2.0 ([LICENSE](https://github.com/koryxa-ai/koryxa/blob/main/LICENSE))
- **Community & Security**: [CONTRIBUTING.md](https://github.com/koryxa-ai/koryxa/blob/main/CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](https://github.com/koryxa-ai/koryxa/blob/main/CODE_OF_CONDUCT.md) · [SECURITY.md](https://github.com/koryxa-ai/koryxa/blob/main/SECURITY.md) · [CHANGELOG.md](https://github.com/koryxa-ai/koryxa/blob/main/CHANGELOG.md) · [CITATION.cff](https://github.com/koryxa-ai/koryxa/blob/main/CITATION.cff)
