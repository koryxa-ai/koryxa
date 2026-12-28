# Scientific Scope & Known Limitations

**KORYXA** is designed for transparent, reproducible quantitative modeling and data auditing. Users and model validators should carefully account for the following documented boundaries.

---

## 1. Credit Risk & Regulatory Scope (`Merqalor`)

- **Illustrative Default Scorecard**: The default logistic PD coefficients (`DEFAULT_PD_INTERCEPT = -6.2`, `dti: 5.0`, `ltv: 1.1`, `rate: 4.0`) are synthetic analytical defaults chosen to produce realistic A–E risk grade diversity. They are **not** calibrated on a specific bank's historical default ledger. Institutional deployments must supply empirically estimated parameters via `estimate_pd(..., intercept=..., coefficients=...)` and backtest with `validate_pd_model()`.
- **Not a Certified Basel IRB / IFRS 9 Staging Engine**: KORYXA implements analytical 12-month `EL = PD × LGD × EAD` and one-factor Gaussian Copula portfolio loss simulation. It does not implement IFRS 9 multi-stage transitions (Stage 1/2/3), lifetime PD term structures, EIR discounting of cash flows, or macroeconomic scenario probability weighting.
- **Single-Factor Gaussian Copula Tail Dependence**: `simulate_portfolio_risk()` models borrower asset correlation via a single Gaussian systematic factor ($\rho$). Gaussian copulas exhibit zero asymptotic upper tail dependence compared to Student-$t$ copulas; extreme systemic crises may require stress-testing higher $\rho$ values.
- **Scenario-Conditional EL vs Realized Portfolio Loss**: `probabilistic_capacity()` computes quantiles of *single-loan scenario-conditional Expected Loss* under income/rate shocks, whereas `simulate_portfolio_risk()` simulates *realized binary defaults* across a multi-loan portfolio.

---

## 2. Statistical Estimators (`Vera`)

- **Discrete Plug-in Transfer Entropy**: Finite-sample plug-in entropy estimators carry upward bias that grows with `bins` and shrinks with sample size $N$. Always inspect `transfer_entropy_test()` (`effective_te_raw_bits`, `effective_te_bits`, and permutation `p_value`). Individual permutations assume exchangeability of lagged source values; strongly autocorrelated series may benefit from block permutations in future releases.
- **EVT Threshold Selection Heuristic**: `evt_diagnostics()` selects `recommended_threshold_quantile` via a transparent multi-criteria score combining calibrated parametric bootstrap KS p-values, sample power ($\log(1 + N_u)$), and local stability of $(\hat{\xi}, \hat{\beta}^*)$. Analysts should always review the full `thresholds` table (Mean Residual Life, $\hat{\xi}$, modified scale $\hat{\beta}^*$).
- **Large-Sample BCa Jackknife**: For $n > 500$, `bootstrap_ci()` uses an order-invariant stratified 100-block jackknife (`grouped_stratified`) instead of $O(n^2)$ leave-one-out jackknife. While the jackknife acceleration is strictly permutation-invariant, the Monte-Carlo bootstrap resampling indices still depend on row ordering for a fixed seed.

---

## 3. Data Quality & Scale (`Sana` & `Reporting`)

- **Fuzzy Near-Duplicate Complexity**: `find_near_duplicates()` performs pairwise `SequenceMatcher` comparisons ($O(m^2)$ worst-case with exact length pre-filtering) and caps scanning at `max_rows = 2_000` by default. It is intended for entity/counterparty tables rather than million-row transaction logs.
- **Process Peak RSS Semantics**: `process_peak_rss_mb` in `benchmarks/run_scale_benchmark.py` measures the OS process high-water mark (`PeakWorkingSetSize` / `ru_maxrss`), which includes the Python interpreter, NumPy/pandas/SciPy libraries, and any peak reached earlier in the same process.
- **Canonical Hashing Format Versioning**: Format `KORYXA_DF_HASH_V2` (`_hashing.py`) supersedes earlier CSV-based hashes to preserve native 64-bit integer precision and distinguish `None`/`NaN` from empty strings `""`. Digests computed under V2 are intentionally not backward-compatible with pre-V2 hashes.
- **Optional Headless PDF Export**: `KoryxaReport.to_pdf()` invokes a locally installed Chromium/Edge/Chrome binary with `--disable-background-networking`. While KORYXA Python code makes zero network requests, complete network silence of an external browser binary cannot be guaranteed by Python alone.
