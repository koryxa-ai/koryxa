# Changelog

All notable changes to **KORYXA** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — Unreleased (Pre-PyPI Candidate)

### Added

- **Architecture & Strict Typing (Phase 1)**
  - PEP 561 `py.typed` marker and 30+ strict `TypedDict` contracts in `koryxa.types` (verified with `mypy --strict`, zero issues).
  - Domain exception hierarchy in `koryxa.exceptions`: `KoryxaError`, `ValidationError`, `DataTypeError`, `InsufficientDataError`, `DegenerateStatisticError`, `ExportError`.
  - Property-based generative test suite (**Hypothesis**) and independent numerical reference tests (`> 98%` combined line+branch coverage).
- **MERQALOR — Quantitative Credit Risk Engine (Phases 1 & 2)**
  - Numerically stable loan structuring & amortization (`expm1`/`log1p`) with final-installment rounding reconciliation and EN/FR aliases.
  - Analytical 12-month credit risk (`evaluate_risk`), monotonic LTV/LGD, combined stress-testing (`stress_test`), Monte-Carlo borrower capacity (`probabilistic_capacity`), and calibrated A–E synthetic portfolio generator (`generate_synthetic_cohort`).
  - PD model backtesting (`validate_pd_model`): Brier Score, Log-Loss, tie-aware Mann-Whitney ROC-AUC, Gini, KS, row-permutation-invariant calibration curve, ECE, and Hosmer-Lemeshow test.
  - Correlated portfolio risk (`simulate_portfolio_risk`): One-Factor Gaussian Copula (Vasicek), Unexpected Loss, inverted-CDF VaR, exact Rockafellar-Uryasev discrete Expected Shortfall, and Economic Capital.
  - Dedicated bilingual (EN/FR) individual loan credit dossier (`KoryxaLoanReport` via `loan.report()` / `loan.rapport()`): color-coded A–E grade badge, SVG amortization curve & stress comparison, Monte-Carlo survival gauge, schedule preview, and dual SHA-256 fingerprints.
- **SANA — Data Quality & Drift Governance Agent (Phases 1 & 3)**
  - Deterministic `diagnose()` with transparent `score_breakdown` (structured `reason_code`/`reason_params`), MAD/IQR/zero-spread outlier detection, blank-string missingness, and non-blank duplicate key checks.
  - Declarative `validate_schema()`, safe zero-`eval` multi-column `check_constraints()`, exact-bound fuzzy `find_near_duplicates()`, statistical drift detection `detect_drift()` (PSI + KS / TVD with constant-reference protection), and cryptographically auditable `clean_with_audit()`.
- **VERA — Verified Quantitative Analytics & Bilingual Reporting (Phases 1–3)**
  - Canonical DataFrame hashing format V2 (`KORYXA_DF_HASH_V2` in `_hashing.py`) preserving native 64-bit integer precision, missingness masks, and injective string escaping.
  - Robust statistics, complete symmetric Pearson correlation matrices, One-Way ANOVA ($\eta^2$), Kruskal-Wallis, Benjamini-Hochberg FDR & Bonferroni.
  - Peaks-Over-Threshold EVT/GPD (`extreme_value`) + parametric bootstrap KS calibration and multi-criteria threshold selection (`evt_diagnostics`).
  - Deterministic Percentile & BCa Bootstrap CI (`bootstrap_ci`) with mid-rank ties matching SciPy and order-invariant stratified jackknife (`grouped_stratified` for $n > 500$).
  - Tie-preserving Transfer Entropy (`transfer_entropy`) and permutation significance test with signed & clamped Marschinski-Kantz effective TE (`transfer_entropy_test`).
  - 100% bilingual (EN/FR) standalone HTML/SVG/JSON/PDF reporting (`KoryxaReport`) with histograms + Tukey boxplots, full correlation heatmap, A–E risk grades, portfolio/EVT risk ladders, PD calibration plot, and JSON-auditable `chart_summaries`.
- **Benchmarks & Open-Source Governance (Phases 3 & 4)**
  - Reproducible multi-scale benchmark (`10k` / `100k` / `1M` credits) measuring wall-clock time (`--repeats`), `tracemalloc` peak, and OS process peak RSS, plus specialized Copula and EVT GOF benchmarks.
  - Complete scientific documentation in `docs/`, reproducible Jupyter notebook in `examples/koryxa_quickstart.ipynb`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, and PyPI Trusted Publishing workflow.
