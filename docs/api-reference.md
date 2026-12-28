# API Reference & Stability Policy

All public APIs are fully type-annotated (`PEP 561` `py.typed`, verified with `mypy --strict`) and return explicit `TypedDict` or frozen `@dataclass` contracts.

---

## 1. Public Exports (`from koryxa import ...`)

| Symbol | Kind | Role |
|---|---|---|
| `Merqalor` | Class | Credit structuring, risk evaluation, stress-testing, Monte-Carlo, PD backtesting, portfolio copula |
| `LoanSummary` | Frozen Dataclass | Immutable summary of amortized loan cash flows |
| `Sana` | Class | Data quality diagnosis, schema/constraint validation, near-duplicates, drift detection, auditable cleaning |
| `Vera` | Class | Robust statistics, correlations, ANOVA/Kruskal, FDR, EVT/GPD + diagnostics, BCa bootstrap, Transfer Entropy |
| `KoryxaReport` | Dataclass | Bilingual (EN/FR) standalone HTML, Jupyter `_repr_html_()`, strict JSON, optional headless PDF (SANA + VERA + portfolio/PD) |
| `KoryxaLoanReport` | Dataclass | Bilingual (EN/FR) banking credit dossier for an individual `Merqalor` loan (HTML, Jupyter, JSON, optional PDF) |
| `KoryxaError` | Exception | Base class for all KORYXA errors |
| `ValidationError` | Exception | Domain/parameter violation (`KoryxaError`, `ValueError`) |
| `DataTypeError` | Exception | Invalid container/object type (`KoryxaError`, `TypeError`) |
| `InsufficientDataError` | Exception | Insufficient observations/groups (`KoryxaError`, `ValueError`) |
| `DegenerateStatisticError` | Exception | Undefined statistic / zero variance / failed fit (`KoryxaError`, `ValueError`) |
| `ExportError` | Exception | PDF browser missing, execution failed, or output incomplete (`KoryxaError`, `RuntimeError`) |

---

## 2. Core Methods Summary (EN / FR)

### `Merqalor`
- `Merqalor(capital, annual_rate=..., duration_months=..., *, taux=..., duree=..., currency="XOF")`
- `.monthly_payment(annual_rate=None) -> float`
- `.amortization_schedule(annual_rate=None) -> pd.DataFrame` *(FR alias: `.simuler()`)*
- `.summary() -> LoanSummary`
- `.evaluate_risk(*, monthly_income, existing_monthly_debt=0.0, collateral_value=0.0, ...) -> RiskEvaluationResult`
- `.stress_test(*, monthly_income, income_shock=-0.20, rate_shock=0.03, collateral_shock=-0.25, ...) -> StressTestResult`
- `.probabilistic_capacity(*, monthly_income, income_volatility=0.15, rate_volatility=0.015, ...) -> ProbabilisticCapacityResult`
- `.report(output_html=None, *, title=None, lang="en", monthly_income=None, ...) -> KoryxaLoanReport` *(FR alias: `.rapport(..., lang="fr")`)*
- `Merqalor.estimate_pd(features, intercept=..., coefficients=...) -> float`
- `Merqalor.calculate_expected_loss(pd_val, lgd, ead) -> ExpectedLossResult`
- `Merqalor.generate_synthetic_cohort(n=1_000, *, seed=42) -> pd.DataFrame`
- `Merqalor.validate_pd_model(y_true, pd_pred, *, n_bins=10) -> PdValidationResult`
- `Merqalor.simulate_portfolio_risk(portfolio, *, asset_correlation=0.15, n_simulations=10_000, var_quantile=0.99, seed=42) -> PortfolioRiskResult`

### `Sana`
- `Sana(df)`
- `.diagnose() -> SanaDiagnosisResult`
- `.validate_schema(rules) -> SchemaValidationResult`
- `.check_constraints(constraints) -> ConstraintCheckResult`
- `.find_near_duplicates(column, *, threshold=0.85, max_rows=2_000) -> NearDuplicatesResult`
- `.detect_drift(reference_df, *, columns=None, psi_bins=10) -> DriftReportResult`
- `.clean(*, drop_exact_duplicates=True) -> tuple[pd.DataFrame, list[str]]`
- `.clean_with_audit(*, drop_exact_duplicates=True, trim_strings=False, impute_numeric_median=False) -> tuple[pd.DataFrame, CleaningAuditResult]`

### `Vera`
- `Vera(data)` *(accepts `pd.DataFrame` or `Merqalor`)*
- `.data_sha256 -> str` *(dynamic canonical SHA-256 V2)*
- `.diagnose() -> SanaDiagnosisResult`
- `.analyze() -> VeraAnalysisResult` *(FR alias: `.statistiques()`)*
- `.anova(value_col, group_col) -> AnovaResult`
- `.kruskal(value_col, group_col) -> KruskalResult`
- `Vera.multiple_testing(p_values, *, method="fdr_bh", alpha=0.05) -> MultipleTestingResult`
- `.extreme_value(col, *, threshold_quantile=0.90, var_quantile=0.99) -> EvtResult`
- `.evt_diagnostics(col, *, threshold_quantiles=(0.80, 0.85, 0.90, 0.95), var_quantile=0.99, n_gof_bootstrap=199, seed=42) -> EvtDiagnosticsResult`
- `.bootstrap_ci(col, *, statistic="mean", confidence=0.95, n_resamples=2_000, seed=42) -> BootstrapCiResult`
- `.transfer_entropy(source_col, target_col, *, bins=5, lag=1) -> TransferEntropyResult`
- `.transfer_entropy_test(source_col, target_col, *, bins=5, lag=1, n_permutations=500, seed=42) -> TransferEntropyTestResult`
- `.report(output_html=None, *, title=None, lang="en", ...) -> KoryxaReport` *(FR alias: `.visualiser(..., lang="fr")`)*

---

## 3. Versioning, Compatibility & Deprecation Policy

KORYXA follows **Semantic Versioning (`MAJOR.MINOR.PATCH`)**:
- **0.x (Beta)**: Public APIs documented above are kept stable across patch releases; any breaking change in minor releases is documented in `CHANGELOG.md`.
- **1.0+ (Stable)**: Public method signatures, `TypedDict` required keys, and exception inheritance will not break within a major version. Deprecated features will emit `DeprecationWarning` for at least one minor release before removal.
- **Hash Format Compatibility**: Changes to canonical DataFrame serialization bump the explicit version prefix (currently `KORYXA_DF_HASH_V2`).
