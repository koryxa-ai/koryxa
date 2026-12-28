"""Phase 2 — Quantitative Excellence & Independent Mathematical Validation Tests.

Covers:
- 2A/2B: PD Model Validation & Backtesting (Brier, Log-Loss, ROC-AUC, Gini, KS, ECE, Hosmer-Lemeshow)
- 2C: Correlated Portfolio Credit Risk (One-Factor Gaussian Copula / Vasicek vs analytical benchmarks)
- 2D: Bootstrap Confidence Intervals (Percentile & BCa) & Transfer Entropy Permutation Tests
- 2E: EVT/GPD Goodness-of-Fit (KS test, Mean Residual Life, modified scale stability)
- Phase 1 minor polish checks (TypedDict native __optional_keys__ & subprocess ExportError wrapping)
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats as scipy_stats

from koryxa import (
    DataTypeError,
    DegenerateStatisticError,
    ExportError,
    InsufficientDataError,
    KoryxaReport,
    Merqalor,
    ValidationError,
    Vera,
)
from koryxa.types import EvtResult, SanaProposal

# --- Phase 1 polish verification ---


def test_typed_dict_native_optional_keys_introspection() -> None:
    assert "var_99" in EvtResult.__optional_keys__
    assert "expected_shortfall_99" in EvtResult.__optional_keys__
    assert "missing_ratio" in SanaProposal.__optional_keys__
    assert "method" in SanaProposal.__optional_keys__


def test_to_pdf_wraps_subprocess_error_as_export_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("koryxa.reporting._find_headless_browser", lambda: Path("fake-edge"))

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise subprocess.CalledProcessError(returncode=1, cmd="fake-edge")

    monkeypatch.setattr(subprocess, "run", _boom)
    rep = KoryxaReport(title="Crash", sana_diagnosis={}, vera_analysis={})
    with pytest.raises(ExportError, match="Headless PDF browser execution failed"):
        rep.to_pdf(tmp_path / "crash.pdf")


# --- 2B: MERQALOR PD Model Validation & Backtesting ---


def test_validate_pd_model_perfect_inverted_and_tied_classifiers() -> None:
    # 1. Perfect separation -> AUC = 1.0, Gini = 1.0, KS = 1.0, Brier = 0.0
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p_perfect = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    res = Merqalor.validate_pd_model(y, p_perfect, n_bins=4)
    assert res["roc_auc"] == 1.0
    assert res["gini"] == 1.0
    assert res["ks_statistic"] == 1.0
    assert res["brier_score"] == 0.0
    assert res["ece"] == 0.0
    assert res["hosmer_lemeshow_stat"] is None  # boundary probabilities 0/1 excluded from HL

    # 2. Completely inverted -> AUC = 0.0, Gini = -1.0
    p_inv = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1]
    res_inv = Merqalor.validate_pd_model(y, p_inv, n_bins=4)
    assert res_inv["roc_auc"] == 0.0
    assert res_inv["gini"] == -1.0

    # 3. Constant predictor (all ties) -> exact AUC = 0.5, Gini = 0.0, KS = 0.0
    res_tie = Merqalor.validate_pd_model(y, [0.5] * 8, n_bins=4)
    assert res_tie["roc_auc"] == 0.5
    assert res_tie["gini"] == 0.0
    assert res_tie["ks_statistic"] == 0.0
    assert res_tie["brier_score"] == 0.25


def test_validate_pd_model_calibrated_synthetic_backtest() -> None:
    """On true-probability Bernoulli draws, a well-calibrated PD model achieves high HL p-value & low ECE."""
    cohort = Merqalor.generate_synthetic_cohort(n=5_000, seed=2026)
    rng = np.random.default_rng(2026)
    pds = cohort["pd"].to_numpy(dtype=float)
    y_defaults = (rng.random(len(pds)) < pds).astype(int)

    val = Merqalor.validate_pd_model(y_defaults, pds, n_bins=10)
    assert val["n_observations"] == 5_000
    assert 0.60 < val["roc_auc"] < 0.90
    assert math.isclose(val["gini"], 2.0 * val["roc_auc"] - 1.0, abs_tol=1e-5)
    assert val["ece"] < 0.02
    assert val["hosmer_lemeshow_stat"] is not None
    assert val["hosmer_lemeshow_p_value"] is not None
    assert val["hosmer_lemeshow_p_value"] > 0.01
    assert len(val["calibration_bins"]) == 10


@pytest.mark.parametrize(
    ("y", "p", "n_bins", "exc_type"),
    [
        ([0, 1], [0.2, 0.8], 1, ValidationError),
        ([0, 1], [0.2, 0.8], True, ValidationError),
        ([0, 1], [0.2], 2, ValidationError),
        ([0], [0.2], 2, InsufficientDataError),
        ([0, 2], [0.2, 0.8], 2, ValidationError),
        ([0, 1], [-0.1, 0.8], 2, ValidationError),
        ([0, 1], [0.2, float("nan")], 2, ValidationError),
        ([0, 0, 0], [0.1, 0.2, 0.3], 2, DegenerateStatisticError),
        ([1, 1, 1], [0.1, 0.2, 0.3], 2, DegenerateStatisticError),
    ],
)
def test_validate_pd_model_errors(
    y: list[int], p: list[float], n_bins: int, exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        Merqalor.validate_pd_model(y, p, n_bins=n_bins)


# --- 2C: MERQALOR Correlated Portfolio Credit Risk (Vasicek / Gaussian Copula) ---


def test_portfolio_risk_zero_correlation_matches_binomial_exact() -> None:
    """For N homogeneous loans with rho=0, EL = N*p*LGD*EAD and UL = sqrt(N*p*(1-p))*LGD*EAD."""
    n_loans = 200
    pd_val, lgd_val, ead_val = 0.05, 0.50, 1_000.0
    port = pd.DataFrame({"pd": [pd_val] * n_loans, "lgd": [lgd_val] * n_loans, "ead": [ead_val] * n_loans})

    res = Merqalor.simulate_portfolio_risk(
        port, asset_correlation=0.0, n_simulations=8_000, var_quantile=0.99, seed=123
    )
    expected_el = n_loans * pd_val * lgd_val * ead_val
    expected_ul = math.sqrt(n_loans * pd_val * (1.0 - pd_val)) * lgd_val * ead_val

    assert res["analytical_expected_loss"] == expected_el
    assert math.isclose(res["simulated_expected_loss"], expected_el, rel_tol=0.05)
    assert math.isclose(res["unexpected_loss"], expected_ul, rel_tol=0.05)
    assert res["portfolio_expected_shortfall"] >= res["portfolio_var"] >= res["simulated_expected_loss"]
    assert res["economic_capital"] >= 0.0


def test_portfolio_risk_correlation_strictly_increases_tail_risk_and_vasicek_lhp() -> None:
    """Positive asset correlation rho > 0 increases UL and VaR, matching Vasicek LHP asymptotically."""
    n_loans = 400
    pd_val, lgd_val, ead_val, rho, q = 0.05, 0.45, 1_000.0, 0.20, 0.99
    port = pd.DataFrame({"pd": [pd_val] * n_loans, "lgd": [lgd_val] * n_loans, "ead": [ead_val] * n_loans})

    res_indep = Merqalor.simulate_portfolio_risk(
        port, asset_correlation=0.0, n_simulations=6_000, var_quantile=q, seed=42
    )
    res_corr = Merqalor.simulate_portfolio_risk(
        port, asset_correlation=rho, n_simulations=6_000, var_quantile=q, seed=42
    )
    assert res_corr["unexpected_loss"] > res_indep["unexpected_loss"] * 2.0
    assert res_corr["portfolio_var"] > res_indep["portfolio_var"] * 1.5

    # Vasicek Large Homogeneous Portfolio analytical quantile:
    # VaR_LHP(q) = Total_EAD * LGD * Phi((Phi^{-1}(PD) + sqrt(rho)*Phi^{-1}(q)) / sqrt(1-rho))
    z_pd = float(scipy_stats.norm.ppf(pd_val))
    z_q = float(scipy_stats.norm.ppf(q))
    vasicek_dr = float(scipy_stats.norm.cdf((z_pd + math.sqrt(rho) * z_q) / math.sqrt(1.0 - rho)))
    vasicek_var = n_loans * ead_val * lgd_val * vasicek_dr
    assert math.isclose(res_corr["portfolio_var"], vasicek_var, rel_tol=0.12)


def test_portfolio_risk_extreme_pds_zero_and_one() -> None:
    port = pd.DataFrame({"pd": [0.0, 1.0], "lgd": [0.5, 0.5], "ead": [1_000.0, 2_000.0]})
    res = Merqalor.simulate_portfolio_risk(port, asset_correlation=0.15, n_simulations=500, seed=1)
    assert res["analytical_expected_loss"] == 1_000.0
    assert res["simulated_expected_loss"] == 1_000.0
    assert res["unexpected_loss"] == 0.0
    assert res["portfolio_var"] == 1_000.0
    assert res["economic_capital"] == 0.0


def test_portfolio_risk_validation_errors() -> None:
    valid = pd.DataFrame({"pd": [0.05], "lgd": [0.4], "ead": [1000.0]})
    with pytest.raises(DataTypeError):
        Merqalor.simulate_portfolio_risk([1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="missing required"):
        Merqalor.simulate_portfolio_risk(pd.DataFrame({"pd": [0.05]}))
    with pytest.raises(InsufficientDataError):
        Merqalor.simulate_portfolio_risk(pd.DataFrame(columns=["pd", "lgd", "ead"]))
    with pytest.raises(ValidationError):
        Merqalor.simulate_portfolio_risk(valid, asset_correlation=1.0)
    with pytest.raises(ValidationError):
        Merqalor.simulate_portfolio_risk(valid, var_quantile=0.50)
    with pytest.raises(ValidationError):
        Merqalor.simulate_portfolio_risk(valid, n_simulations=10)
    with pytest.raises(ValidationError):
        Merqalor.simulate_portfolio_risk(valid, batch_size=0)
    with pytest.raises(ValidationError):
        Merqalor.simulate_portfolio_risk(pd.DataFrame({"pd": [1.2], "lgd": [0.4], "ead": [100.0]}))
    with pytest.raises(ValidationError):
        Merqalor.simulate_portfolio_risk(pd.DataFrame({"pd": [0.1], "lgd": [-0.1], "ead": [100.0]}))
    with pytest.raises(ValidationError):
        Merqalor.simulate_portfolio_risk(pd.DataFrame({"pd": [0.1], "lgd": [0.4], "ead": [-5.0]}))


# --- 2D: VERA Bootstrap Confidence Intervals (Percentile & BCa) ---


@pytest.mark.parametrize("stat", ["mean", "median", "std", "mad", "iqr"])
def test_vera_bootstrap_ci_all_statistics_and_deterministic(stat: str) -> None:
    rng = np.random.default_rng(77)
    df = pd.DataFrame({"x": rng.normal(loc=100.0, scale=15.0, size=120)})
    v = Vera(df)
    r1 = v.bootstrap_ci("x", statistic=stat, confidence=0.95, n_resamples=600, seed=42)  # type: ignore[arg-type]
    r2 = v.bootstrap_ci("x", statistic=stat, confidence=0.95, n_resamples=600, seed=42)  # type: ignore[arg-type]
    assert r1 == r2
    assert r1["percentile_ci"][0] <= r1["estimate"] <= r1["percentile_ci"][1]
    assert r1["bca_ci"][0] <= r1["bca_ci"][1]
    assert r1["bootstrap_se"] > 0.0


def test_vera_bootstrap_ci_theoretical_se_large_sample_and_constant() -> None:
    # Large sample (>500 triggers grouped jackknife) & theoretical SE = sigma / sqrt(n)
    rng = np.random.default_rng(99)
    n = 800
    sigma = 20.0
    df = pd.DataFrame({"x": rng.normal(loc=50.0, scale=sigma, size=n)})
    res = Vera(df).bootstrap_ci("x", statistic="mean", n_resamples=1_000, seed=10)
    theo_se = sigma / math.sqrt(n)
    assert math.isclose(res["bootstrap_se"], theo_se, rel_tol=0.15)
    assert res["bca_ci"][0] <= 50.0 <= res["bca_ci"][1]

    # Constant sample -> zero width CI without NaN
    df_c = pd.DataFrame({"c": [42.0] * 20})
    rc = Vera(df_c).bootstrap_ci("c", statistic="mean", n_resamples=300)
    assert rc["bootstrap_se"] == 0.0
    assert rc["percentile_ci"] == (42.0, 42.0)
    assert rc["bca_ci"] == (42.0, 42.0)


def test_vera_bootstrap_ci_validation_errors() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    v = Vera(df)
    with pytest.raises(ValidationError):
        v.bootstrap_ci("x", statistic="skew")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        v.bootstrap_ci("x", confidence=0.50)
    with pytest.raises(ValidationError):
        v.bootstrap_ci("x", n_resamples=50)
    with pytest.raises(InsufficientDataError):
        Vera(pd.DataFrame({"x": [1.0, 2.0, 3.0]})).bootstrap_ci("x")


# --- 2D: VERA Transfer Entropy Permutation Test ---


def test_vera_transfer_entropy_permutation_causal_vs_noise_vs_constant() -> None:
    rng = np.random.default_rng(2026)
    n = 600
    x = rng.normal(size=n)
    y_causal = np.zeros(n)
    for t in range(1, n):
        y_causal[t] = 0.8 * x[t - 1] + 0.2 * rng.normal()
    y_indep = rng.normal(size=n)

    df = pd.DataFrame({"x": x, "y_causal": y_causal, "y_indep": y_indep, "const": np.ones(n)})
    v = Vera(df)

    res_causal = v.transfer_entropy_test("x", "y_causal", bins=4, lag=1, n_permutations=150, seed=42)
    assert res_causal["significant_0_05"] is True
    assert res_causal["p_value"] < 0.02
    assert res_causal["effective_te_bits"] > 0.1

    res_indep = v.transfer_entropy_test("x", "y_indep", bins=4, lag=1, n_permutations=150, seed=42)
    assert res_indep["p_value"] > 0.05
    assert res_indep["effective_te_bits"] < 0.05

    res_const = v.transfer_entropy_test("const", "y_causal", bins=4, lag=1, n_permutations=100, seed=42)
    assert res_const["observed_te_bits"] == 0.0
    assert res_const["p_value"] == 1.0
    assert res_const["significant_0_05"] is False

    with pytest.raises(ValidationError):
        v.transfer_entropy_test("x", "y_causal", n_permutations=10)


# --- 2E: VERA EVT/GPD Goodness-of-Fit & Threshold Stability ---


def test_vera_evt_diagnostics_exponential_goodness_of_fit_and_errors() -> None:
    rng = np.random.default_rng(2026)
    df = pd.DataFrame({"loss": rng.exponential(scale=1_000.0, size=3_000)})
    v = Vera(df)

    diag = v.evt_diagnostics(
        "loss", threshold_quantiles=(0.80, 0.85, 0.90, 0.95), var_quantile=0.99, n_gof_bootstrap=99
    )
    assert diag["valid_thresholds_count"] == 4
    assert diag["recommended_threshold_quantile"] in (0.80, 0.85, 0.90, 0.95)
    assert diag["xi_stability_std"] is not None and diag["xi_stability_std"] < 0.15
    rec_row = next(
        d for d in diag["thresholds"] if d["threshold_quantile"] == diag["recommended_threshold_quantile"]
    )
    assert rec_row["ks_p_value"] > 0.10  # recommended threshold passes calibrated GOF
    assert sum(d["ks_p_value"] > 0.05 for d in diag["thresholds"]) >= 3
    for row in diag["thresholds"]:
        assert 0.0 <= row["ks_statistic"] <= 1.0
        assert 0.0 < row["ks_p_value"] <= 1.0
        assert 0.0 < row["ks_asymptotic_p_value"] <= 1.0
        assert row["mean_excess"] > 0.0

    # Validation & empty-valid-threshold handling
    with pytest.raises(ValidationError):
        v.evt_diagnostics("loss", threshold_quantiles=())
    with pytest.raises(ValidationError):
        v.evt_diagnostics("loss", var_quantile=0.40)
    with pytest.raises(ValidationError):
        v.evt_diagnostics("loss", threshold_quantiles=(0.995,), var_quantile=0.99)
    with pytest.raises(InsufficientDataError):
        Vera(pd.DataFrame({"loss": [1.0] * 10})).evt_diagnostics("loss")

    # Tied top values -> 0 valid thresholds cleanly handled
    df_tied = pd.DataFrame({"loss": [1.0] * 100})
    diag_none = Vera(df_tied).evt_diagnostics("loss", threshold_quantiles=(0.85, 0.90), var_quantile=0.99)
    assert diag_none["valid_thresholds_count"] == 0
    assert diag_none["recommended_threshold_quantile"] is None
    assert diag_none["xi_stability_std"] is None


# --- Hypothesis Property-Based Tests for Phase 2 ---


@given(
    probs=st.lists(
        st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False),
        min_size=6,
        max_size=40,
    )
)
@settings(max_examples=30, deadline=None)
def test_property_pd_validation_metrics_bounds(probs: list[float]) -> None:
    y = [0 if i < len(probs) // 2 else 1 for i in range(len(probs))]
    res = Merqalor.validate_pd_model(y, probs, n_bins=5)
    assert 0.0 <= res["brier_score"] <= 1.0
    assert 0.0 <= res["roc_auc"] <= 1.0
    assert -1.0 <= res["gini"] <= 1.0
    assert math.isclose(res["gini"], 2.0 * res["roc_auc"] - 1.0, abs_tol=1e-5)
    assert 0.0 <= res["ks_statistic"] <= 1.0
    assert 0.0 <= res["ece"] <= 1.0


# --- Codex Phase 2 Counterexample Regression Tests (Q1–Q7) ---


def test_q1_pd_calibration_order_invariant_with_ties() -> None:
    """Q1: Identical PD predictions must produce identical ECE and HL regardless of row order."""
    p = [0.5] * 200
    y_alternated = [0, 1] * 100
    y_grouped = [0] * 100 + [1] * 100

    r_alt = Merqalor.validate_pd_model(y_alternated, p, n_bins=10)
    r_grp = Merqalor.validate_pd_model(y_grouped, p, n_bins=10)
    assert r_alt == r_grp
    assert r_alt["ece"] == 0.0
    assert r_alt["hosmer_lemeshow_stat"] is None
    assert r_alt["hosmer_lemeshow_p_value"] is None
    assert len(r_alt["calibration_bins"]) == 1

    # Permutation invariance on 4-level tied PD dataset (400 rows)
    p4 = [0.10] * 100 + [0.30] * 100 + [0.60] * 100 + [0.80] * 100
    y4 = [1] * 12 + [0] * 88 + [1] * 20 + [0] * 80 + [1] * 65 + [0] * 35 + [1] * 83 + [0] * 17
    rng = np.random.default_rng(123)
    perm = rng.permutation(400)
    r_orig = Merqalor.validate_pd_model(y4, p4, n_bins=10)
    r_perm = Merqalor.validate_pd_model([y4[i] for i in perm], [p4[i] for i in perm], n_bins=10)
    assert r_orig == r_perm
    assert r_orig["ece"] == 0.05
    assert math.isclose(r_orig["hosmer_lemeshow_stat"] or 0.0, 6.810516, abs_tol=1e-4)


def test_q2_discrete_expected_shortfall_exact_point_mass() -> None:
    """Q2: Single loan (PD=0.5%, LGD*EAD=100) has VaR_99=0 and theoretical ES_99 = 50.0."""
    port = pd.DataFrame({"pd": [0.005], "lgd": [1.0], "ead": [100.0]})
    res = Merqalor.simulate_portfolio_risk(
        port, asset_correlation=0.0, n_simulations=100_000, var_quantile=0.99, seed=42
    )
    assert res["portfolio_var"] == 0.0
    assert 44.0 <= res["portfolio_expected_shortfall"] <= 56.0  # theoretical = 50.0 (not 0.49!)


def test_q3_q4_bca_midrank_ties_and_grouped_stratified_order_invariance() -> None:
    """Q3/Q4: BCa uses mid-rank ties and order-invariant stratified grouped jackknife for n > 500."""
    rng = np.random.default_rng(42)
    # Small sample -> exact jackknife
    vals_small = rng.exponential(scale=2.0, size=60)
    r_small = Vera(pd.DataFrame({"x": vals_small})).bootstrap_ci("x", statistic="median", n_resamples=800)
    assert r_small["jackknife_method"] == "exact"

    # Large sample (> 500) -> grouped_stratified jackknife must be invariant to row permutation
    vals_large = rng.exponential(scale=2.0, size=600)
    perm = rng.permutation(600)
    r1 = Vera(pd.DataFrame({"x": vals_large})).bootstrap_ci("x", statistic="mean", n_resamples=500, seed=7)
    r2 = Vera(pd.DataFrame({"x": vals_large[perm]})).bootstrap_ci(
        "x", statistic="mean", n_resamples=500, seed=7
    )
    assert r1["jackknife_method"] == "grouped_stratified"
    assert r2["jackknife_method"] == "grouped_stratified"
    # Same estimate and nearly identical BCa bounds (difference only from RNG index mapping)
    assert r1["estimate"] == r2["estimate"]
    assert abs(r1["bca_ci"][0] - r2["bca_ci"][0]) < 0.25


def test_q5_transfer_entropy_exposes_signed_raw_effective_te() -> None:
    """Q5: Independent noise exposes signed effective_te_raw_bits alongside clamped effective_te_bits."""
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"x": rng.normal(size=400), "y": rng.normal(size=400)})
    res = Vera(df).transfer_entropy_test("x", "y", bins=4, lag=1, n_permutations=100, seed=7)
    assert "effective_te_raw_bits" in res
    assert res["effective_te_bits"] == round(max(0.0, res["effective_te_raw_bits"]), 6)


def test_q6_q7_evt_parametric_bootstrap_ks_and_single_threshold_stability() -> None:
    """Q6/Q7: Parametric bootstrap KS calibration and xi_stability_std=None for a single threshold."""
    rng = np.random.default_rng(2026)
    df = pd.DataFrame({"loss": rng.exponential(scale=500.0, size=1_000)})
    v = Vera(df)

    with pytest.raises(ValidationError, match="n_gof_bootstrap"):
        v.evt_diagnostics("loss", n_gof_bootstrap=10)

    single = v.evt_diagnostics("loss", threshold_quantiles=(0.90,), var_quantile=0.99, n_gof_bootstrap=60)
    assert single["valid_thresholds_count"] == 1
    assert single["xi_stability_std"] is None
    assert single["recommended_threshold_quantile"] == 0.90
    row = single["thresholds"][0]
    assert 0.0 < row["ks_p_value"] <= 1.0
    assert 0.0 < row["ks_asymptotic_p_value"] <= 1.0

