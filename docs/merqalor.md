# MERQALOR — Quantitative Credit Risk Engine

`Merqalor` provides deterministic loan structuring, analytical 12-month credit risk modeling, combined stress-testing, Monte-Carlo borrower capacity simulation, PD model backtesting, and correlated portfolio credit risk modeling.

---

## 1. Loan Structuring & Amortization

Supports English (`capital`, `annual_rate`, `duration_months`) and French (`taux`, `duree`) parameter aliases (contradictory aliases raise `ValidationError`).

```python
from koryxa import Merqalor

loan = Merqalor(capital=5_000_000, annual_rate=0.08, duration_months=36, currency="XOF")
summary = loan.summary()          # LoanSummary dataclass
schedule = loan.amortization_schedule()  # or loan.simuler()
```

- Exact `expm1/log1p` annuity stability even for ultra-small rates (`1e-16`).
- Final installment rounding reconciliation guarantees exact principal recovery and zero ending balance.

---

## 2. Analytical 12-Month Risk & Combined Stress-Testing

```python
risk = loan.evaluate_risk(
    monthly_income=600_000,
    existing_monthly_debt=50_000,
    collateral_value=4_000_000,
)
stress = loan.stress_test(
    monthly_income=600_000,
    collateral_value=4_000_000,
    income_shock=-0.20,
    rate_shock=0.03,
    collateral_shock=-0.25,
)
mc = loan.probabilistic_capacity(
    monthly_income=600_000,
    collateral_value=4_000_000,
    income_volatility=0.15,
    rate_volatility=0.015,
    n_simulations=5_000,
    seed=42,
)
```

- Monotonic LTV: unsecured credits (`collateral_value == 0`) receive `DEFAULT_LTV_CAP = 2.0`, and increasing collateral is monotonically non-increasing for LTV, LGD, PD, and Expected Loss (ceteris paribus, accounting for LTV caps and LGD floors).
- All pricing components (`funding_cost`, `operating_cost`, `expected_loss_rate`, `capital_margin`) are on a consistent 12-month annualized basis.

---

## 3. PD Model Validation & Backtesting

```python
validation = Merqalor.validate_pd_model(y_true, pd_pred, n_bins=10)
```

Returns a typed `PdValidationResult` containing:
- **Discrimination**: `roc_auc` (tie-aware Mann-Whitney U), `gini`, `ks_statistic`.
- **Proper scoring rules**: `brier_score`, `log_loss`.
- **Calibration**: tie-preserving, row-permutation-invariant `calibration_bins`, `ece`, `hosmer_lemeshow_stat`, and `hosmer_lemeshow_p_value`.

---

## 4. Correlated Portfolio Risk (One-Factor Gaussian Copula / Vasicek)

```python
cohort = Merqalor.generate_synthetic_cohort(n=1_000, seed=2026)
port_risk = Merqalor.simulate_portfolio_risk(
    cohort,
    asset_correlation=0.15,
    n_simulations=10_000,
    var_quantile=0.99,
    seed=2026,
)
```

Returns a typed `PortfolioRiskResult` containing:
- `analytical_expected_loss` vs `simulated_expected_loss`
- `unexpected_loss` (standard deviation of realized portfolio losses)
- `portfolio_var` (empirical inverted-CDF quantile)
- `portfolio_expected_shortfall` (exact Rockafellar-Uryasev discrete/mixed ES)
- `economic_capital` ($\max(0, \text{VaR} - \text{EL}_{\text{analytical}})$)
- `mean_default_rate` and `max_simulated_loss`

---

## 5. Dedicated Executive Credit Dossier (`KoryxaLoanReport`)

Individual loans produce their own banking credit dossier independent of `Vera`:

```python
dossier = loan.report(
    "credit_dossier.html",
    lang="en",  # or loan.rapport("dossier_credit.html") for French
    monthly_income=600_000,
    collateral_value=4_000_000,
)
dossier.to_json("credit_dossier.json")
```

Includes color-coded A–E risk grade badge, executive KPIs, SVG amortization curve and principal/interest breakdown, 12-month risk & pricing table, Base vs Stress-Test comparison chart and table, Monte-Carlo DTI survival gauge, amortization schedule preview, and dual SHA-256 integrity fingerprints.
