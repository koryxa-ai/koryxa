# Independent Model Validation Summary

Every quantitative estimator in **KORYXA** is validated against closed-form analytical solutions, arbitrary-precision decimal arithmetic, independent SciPy reference implementations, and property-based generative tests (**Hypothesis**).

---

## 1. Independent Numerical Benchmarks

| Domain | Reference Standard | Validation Result |
|---|---|---|
| **Annuity Formula** (`Merqalor`) | 50-digit `decimal.Decimal` closed-form present-value formula across rates $0\%$–$12\%$ and $10^{-16}$ | Relative tolerance $< 10^{-12}$, exact capital conservation on final installment |
| **PD Discrimination & Calibration** (`validate_pd_model`) | Direct pairwise ROC-AUC with $0.5$ tie credit, analytical Brier/Log-Loss/KS/HL, and 20 random row permutations | Exact match to 6 decimal places; strict invariance under all row permutations |
| **Discrete Expected Shortfall** (`simulate_portfolio_risk`) | Single-loan point mass ($\text{PD} = 0.5\%$, loss $= 100 \implies \text{VaR}_{99\%} = 0, \text{ES}_{99\%} = 50.00$) & 20-loan Binomial($20, 0.05$) ($\text{ES}_{99\%} = 429.40$) | Rockafellar-Uryasev formula converges within $< 0.1\%$ at $2\times 10^6$ scenarios |
| **Correlated Portfolio Copula** (`simulate_portfolio_risk`) | Analytical Vasicek Large Homogeneous Portfolio (LHP) quantile at $\rho = 0.20, q = 0.99$ | Asymptotic agreement within Monte-Carlo + finite-sample discretization bounds |
| **Bootstrap BCa CI** (`bootstrap_ci`) | `scipy.stats.bootstrap(..., method="BCa")` across `mean`, `median`, `std`, `mad`, `iqr` | Identical to 6 decimal places on reference lognormal sample |
| **Transfer Entropy** (`transfer_entropy_test`) | Analytical Shannon entropy sum on fair Bernoulli(0.5) shift register ($T = 1.0$ bit) and constant series ($T = 0.0$ bit) | Exact theoretical agreement; permutation p-value separates causal vs white noise |
| **EVT / GPD Goodness-of-Fit** (`evt_diagnostics`) | Parametric bootstrap KS re-estimation on synthetic $\text{GPD}(\xi = 0.2, \beta = 2)$ ($N = 20\,000$) | Calibrated bootstrap p-value eliminates optimistic bias of uncalibrated asymptotic KS |
| **Statistical Drift** (`Sana.detect_drift`) | Closed-form $\text{PSI} = 0.25 \ln(3) = 0.274653$, $\text{TVD} = 0.25$, and degenerate constant reference shift | Exact match to 6 decimal places; constant-reference break classified `significant` |
| **Canonical Hashing V2** (`_hashing.py`) | Consecutive `int64` $> 2^{53}$, `uint64`, `\x1f` delimiter injection, `None` vs `""`, `1` vs `"1"` | Zero collisions; native integer precision preserved |

---

## 2. Software Verification & Property-Based Testing

- **Static analysis**: `ruff check` (0 errors), `mypy --strict` (0 errors across all 8 source modules, PEP 561 `py.typed`).
- **Automated tests**: `150+` unit, regression, numerical reference, and **Hypothesis** generative property tests covering:
  - Capital conservation across arbitrary `(capital, annual_rate, duration_months)`.
  - Economic monotonicity of LTV, LGD, PD, and Expected Loss with respect to collateral.
  - Determinism and `[0, 100]` bounds of SANA quality scores.
  - Dominance of Benjamini-Hochberg FDR over Bonferroni.
  - Zero Transfer Entropy on constant sources and `[0, 1]` / `[-1, 1]` bounds of PD validation metrics.
- **Measured coverage**: `> 99%` line coverage and `> 93%` branch coverage enforced in CI (`--cov-fail-under=95`).
