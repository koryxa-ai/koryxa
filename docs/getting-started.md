# Getting Started with KORYXA

**KORYXA** is a 100% local, offline, deterministic Python library uniting:

1. **`Merqalor`** — Quantitative credit structuring, analytical 12-month credit risk, deterministic stress-testing, Monte-Carlo capacity, PD model backtesting, and correlated portfolio loss simulation (One-Factor Gaussian Copula / Vasicek).
2. **`Sana`** — Deterministic data quality diagnostics with transparent score decomposition, declarative schema validation, safe multi-column business constraints (zero `eval`), fuzzy near-duplicate detection, statistical drift detection (PSI / KS / TVD), and auditable cleaning.
3. **`Vera`** — Verified quantitative analytics (robust MAD/IQR statistics, top Pearson/Spearman pairs plus a complete symmetric Pearson matrix for up to 6 key variables, One-Way ANOVA with $\eta^2$, Kruskal-Wallis, Benjamini-Hochberg FDR, Peaks-Over-Threshold EVT/GPD with parametric bootstrap KS calibration, BCa Bootstrap CI, and Transfer Entropy permutation tests) with canonical SHA-256 V2 auditability and bilingual (EN/FR) HTML/JSON/PDF reporting.

---

## Requirements & Installation

- **Python**: `>= 3.11`
- **Runtime dependencies**: `numpy >= 1.26.4`, `pandas >= 2.1.4`, `scipy >= 1.11.4`
- **Zero API keys, zero network calls, zero telemetry.**

```bash
pip install koryxa
```

For local development (including `pytest`, `pytest-cov`, `hypothesis`, `mypy`, `ruff`, `build`, `twine`):

```bash
git clone https://github.com/koryxa-ai/koryxa.git
cd koryxa
pip install -e ".[dev]"
```

---

## End-to-End Quick Start (English)

```python
import numpy as np
from koryxa import Merqalor, Sana, Vera

# 1. Loan structuring & analytical 12-month risk evaluation
loan = Merqalor(capital=5_000_000, annual_rate=0.08, duration_months=36)
print(loan.summary())
print(loan.evaluate_risk(monthly_income=600_000, collateral_value=4_000_000))

# 2. Generate a reproducible 1,000-loan synthetic credit portfolio
cohort = Merqalor.generate_synthetic_cohort(n=1_000, seed=2026)

# 3. Correlated portfolio credit risk (Gaussian Copula / Vasicek)
port_risk = Merqalor.simulate_portfolio_risk(
    cohort, asset_correlation=0.15, n_simulations=10_000, var_quantile=0.99, seed=2026
)
print(port_risk["portfolio_var"], port_risk["portfolio_expected_shortfall"])

# 4. PD model backtesting on synthetic default realizations
rng = np.random.default_rng(2026)
y_defaults = (rng.random(len(cohort)) < cohort["pd"].to_numpy()).astype(int)
pd_val = Merqalor.validate_pd_model(y_defaults, cohort["pd"], n_bins=10)
print(pd_val["roc_auc"], pd_val["gini"], pd_val["brier_score"])

# 5. Data quality audit (SANA) + verified analytics & bilingual HTML/JSON report (VERA)
sana_diag = Sana(cohort).diagnose()
vera = Vera(cohort)
evt = vera.extreme_value("expected_loss", threshold_quantile=0.90)
report = vera.report(
    "koryxa_report_en.html",
    lang="en",
    evt=evt,
    portfolio_risk=port_risk,
    pd_validation=pd_val,
)
report.to_json("koryxa_report_en.json")
```

## Démarrage rapide (Français)

```python
from koryxa import Merqalor, Vera

credit = Merqalor(capital=5_000_000, taux=0.08, duree=36)
echeancier = credit.simuler()

analyse = Vera(echeancier)
print(analyse.statistiques())
analyse.visualiser("rapport_koryxa_fr.html")  # Rapport 100 % français (lang="fr")
```

---

## Next Steps

- [Mathematical Foundations](mathematical-foundations.md)
- [MERQALOR Credit Risk Guide](merqalor.md)
- [SANA Data Quality Guide](sana.md)
- [VERA Quantitative Analytics Guide](vera.md)
- [Independent Model Validation](model-validation.md)
- [Scope & Limitations](limitations.md)
- [Performance Benchmarks](benchmarks.md)
- [API Reference & Stability Policy](api-reference.md)
