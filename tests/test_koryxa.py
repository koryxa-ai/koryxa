"""Comprehensive quantitative & edge-case test suite for `koryxa` (MERQALOR + SANA + VERA)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from koryxa import KoryxaReport, Merqalor, Sana, Vera

# ---------------------------------------------------------------------------
# MERQALOR — Structuring, Stability, Risk Monotonicity, Stress & Monte-Carlo
# ---------------------------------------------------------------------------


def test_merqalor_amortization_and_french_aliases() -> None:
    credit = Merqalor(capital=5_000_000, taux=0.08, duree=36)
    summary = credit.summary()
    assert summary.monthly_payment == pytest.approx(156_681.83, abs=0.05)
    assert summary.total_interest == pytest.approx(640_545.78, abs=1.0)
    assert summary.total_repaid == pytest.approx(5_640_545.78, abs=1.0)

    sched = credit.simuler(annual_rate=0.08)
    assert len(sched) == 36
    assert sched.iloc[-1]["remaining_balance"] == 0.0
    assert round(float(sched["principal"].sum()), 2) == 5_000_000.0


def test_merqalor_zero_rate_and_tiny_rate_stability() -> None:
    # M2: capital=100 at 0% over 3 months must reconcile to exactly 100.00 (never 99.99)
    zero_loan = Merqalor(capital=100.0, annual_rate=0.0, duration_months=3)
    sched = zero_loan.amortization_schedule()
    assert round(float(sched["payment"].sum()), 2) == 100.0
    assert round(float(sched["principal"].sum()), 2) == 100.0
    assert sched.iloc[-1]["remaining_balance"] == 0.0

    # M1: tiny rate 1e-16 must not raise ZeroDivisionError
    tiny_loan = Merqalor(capital=10_000.0, annual_rate=1e-16, duration_months=12)
    pmt = tiny_loan.monthly_payment()
    assert math.isfinite(pmt)
    assert pmt == pytest.approx(10_000.0 / 12.0, rel=1e-9)


def test_merqalor_rejects_fractional_duration_and_conflicting_aliases() -> None:
    with pytest.raises(ValueError):
        Merqalor(capital=1000, annual_rate=0.05, duration_months=12.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Merqalor(capital=1000, annual_rate=0.05, duration_months=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Merqalor(capital=1000, annual_rate=0.05, taux=0.08, duration_months=12)
    with pytest.raises(ValueError):
        Merqalor(capital=1000, annual_rate=0.05, duration_months=12, duree=24)


def test_merqalor_ltv_and_pd_economic_monotonicity_with_collateral() -> None:
    # C2: adding collateral must NEVER increase LTV or PD
    loan = Merqalor(capital=10_000, annual_rate=0.08, duration_months=36)
    r0 = loan.evaluate_risk(monthly_income=2_000, collateral_value=0)
    r1 = loan.evaluate_risk(monthly_income=2_000, collateral_value=1)
    r_half = loan.evaluate_risk(monthly_income=2_000, collateral_value=5_000)
    r_full = loan.evaluate_risk(monthly_income=2_000, collateral_value=10_000)
    r_over = loan.evaluate_risk(monthly_income=2_000, collateral_value=20_000)

    assert r0["ltv"] >= r1["ltv"] >= r_half["ltv"] >= r_full["ltv"] >= r_over["ltv"]
    assert r0["pd"] >= r1["pd"] >= r_half["pd"] >= r_full["pd"] >= r_over["pd"]
    assert r0["expected_loss"] >= r1["expected_loss"] >= r_full["expected_loss"] >= r_over["expected_loss"]


def test_merqalor_validates_non_finite_and_out_of_range_inputs() -> None:
    loan = Merqalor(capital=10_000, annual_rate=0.08, duration_months=24)
    with pytest.raises(ValueError):
        Merqalor.calculate_expected_loss(0.1, 0.5, float("inf"))
    with pytest.raises(ValueError):
        loan.evaluate_risk(monthly_income=2_000, unsecured_lgd=1.5)
    with pytest.raises(ValueError):
        loan.evaluate_risk(monthly_income=2_000, collateral_haircut=-0.1)


def test_merqalor_stress_and_monte_carlo_including_zero_rate() -> None:
    # M4: Monte-Carlo with zero rate and zero rate volatility must not trigger division by zero
    zero_loan = Merqalor(capital=12_000, annual_rate=0.0, duration_months=12)
    mc0 = zero_loan.probabilistic_capacity(
        monthly_income=3_000,
        income_volatility=0.10,
        rate_volatility=0.0,
        n_simulations=500,
        seed=42,
    )
    assert math.isfinite(mc0["mean_expected_loss"])
    assert mc0["scenario_el_p99"] >= mc0["scenario_el_p95"] >= mc0["mean_expected_loss"]

    loan = Merqalor(capital=10_000_000, annual_rate=0.09, duration_months=48)
    stress = loan.stress_test(
        monthly_income=900_000,
        collateral_value=8_000_000,
        income_shock=-0.25,
        rate_shock=0.04,
        collateral_shock=-0.30,
    )
    assert stress["stressed"]["pd"] > stress["baseline"]["pd"]
    assert stress["delta_expected_loss"] > 0


def test_merqalor_synthetic_cohort_spans_all_five_grades() -> None:
    cohort = Merqalor.generate_synthetic_cohort(n=5_000, seed=2026)
    counts = cohort["risk_grade"].value_counts().to_dict()
    for grade in ("A", "B", "C", "D", "E"):
        assert counts.get(grade, 0) > 50, f"Grade {grade} under-represented: {counts}"


# ---------------------------------------------------------------------------
# SANA — Quality Diagnostics & Edge Cases
# ---------------------------------------------------------------------------


def test_sana_handles_integer_columns_empty_df_blank_strings_and_mad_zero() -> None:
    # M8: integer column names must not raise KeyError
    int_df = pd.DataFrame([[1, 2], [3, 4]])
    diag_int = Sana(int_df).diagnose()
    assert diag_int["rows"] == 2
    assert diag_int["quality_score"] == 100.0

    # m5: empty DataFrame must not score 100/100
    empty_diag = Sana(pd.DataFrame()).diagnose()
    assert empty_diag["status"] == "empty"
    assert empty_diag["quality_score"] == 0.0

    # Blank strings counted as missing + MAD == 0 fallback to IQR
    messy = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L1", "   "],
            "score": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 13.0, 14.0, 999.0],
        }
    )
    diag = Sana(messy).diagnose()
    assert diag["missing_cells"] == 1
    cats = {p["category"] for p in diag["proposals"]}
    assert {"duplicate_key", "missing_values", "outliers_mad"} <= cats


# ---------------------------------------------------------------------------
# VERA — Transfer Entropy, EVT Domain, ANOVA/Kruskal, FDR, Dynamic SHA-256
# ---------------------------------------------------------------------------


def test_vera_transfer_entropy_zero_on_constant_and_positive_on_lagged_causal_series() -> None:
    # C1: constant source must yield strictly 0.0 bits
    rng = np.random.default_rng(7)
    df_const = pd.DataFrame({"x": np.ones(100), "y": rng.normal(size=100)})
    te_const = Vera(df_const).transfer_entropy("x", "y", bins=5, lag=1)
    assert te_const["transfer_entropy_bits"] == 0.0

    # Real lagged time series: y[t] = 0.85 * x[t-1] + noise -> T(x -> y) > T(y -> x)
    n = 400
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.85 * x[t - 1] + 0.15 * rng.normal()
    df_ts = pd.DataFrame({"x": x, "y": y})
    te_xy = Vera(df_ts).transfer_entropy("x", "y", bins=4, lag=1)["transfer_entropy_bits"]
    te_yx = Vera(df_ts).transfer_entropy("y", "x", bins=4, lag=1)["transfer_entropy_bits"]
    assert te_xy > 0.3
    assert te_xy > te_yx


def test_vera_evt_enforces_domain_validity() -> None:
    # C3: threshold_quantile >= var_quantile must raise ValueError
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"loss": rng.pareto(a=3.0, size=2_000) * 100.0})
    vera = Vera(df)

    with pytest.raises(ValueError):
        vera.extreme_value("loss", threshold_quantile=0.995, var_quantile=0.99)

    res = vera.extreme_value("loss", threshold_quantile=0.90, var_quantile=0.99)
    assert res["var_99"] > res["threshold"]
    assert res["expected_shortfall_99"] is not None
    assert res["expected_shortfall_99"] >= res["var_99"]


def test_vera_anova_kruskal_degenerate_and_non_circular_test() -> None:
    # M6: constant data must raise ValueError instead of returning F=NaN
    df_deg = pd.DataFrame({"val": [5.0] * 10, "grp": ["A"] * 5 + ["B"] * 5})
    with pytest.raises(ValueError):
        Vera(df_deg).anova("val", "grp")
    with pytest.raises(ValueError):
        Vera(df_deg).kruskal("val", "grp")

    # Non-circular independent group difference
    rng = np.random.default_rng(99)
    df_ind = pd.DataFrame(
        {
            "val": np.concatenate([rng.normal(10, 1, 50), rng.normal(14, 1, 50), rng.normal(18, 1, 50)]),
            "grp": ["G1"] * 50 + ["G2"] * 50 + ["G3"] * 50,
        }
    )
    an = Vera(df_ind).anova("val", "grp")
    kr = Vera(df_ind).kruskal("val", "grp")
    assert an["p_value"] < 1e-10
    assert an["eta_squared"] > 0.7
    assert kr["p_value"] < 1e-10


def test_vera_fdr_validation_and_inclusive_boundary() -> None:
    # M7: NaN / out-of-range rejected, and adjusted == alpha is rejected (<= alpha)
    with pytest.raises(ValueError):
        Vera.multiple_testing([0.001, float("nan")])
    with pytest.raises(ValueError):
        Vera.multiple_testing([-0.01, 0.5])

    res = Vera.multiple_testing([0.05], method="fdr_bh", alpha=0.05)
    assert res["rejected"] == [True]


def test_vera_dynamic_sha256_updates_on_mutation() -> None:
    # M9: mutating vera.df must immediately change data_sha256
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    v = Vera(df)
    h1 = v.data_sha256
    v.df.loc[0, "a"] = 99.0
    h2 = v.data_sha256
    assert h1 != h2


def test_reporting_negative_svg_strict_json_and_visualiser_title(tmp_path: Path) -> None:
    df = pd.DataFrame({"pnl": [-150.0, -200.0, -50.0, 20.0], "rev": [100.0, 200.0, 300.0, 400.0]})
    rep = Vera(df).visualiser(tmp_path / "r.html", title="Custom Title")
    assert isinstance(rep, KoryxaReport)
    html = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Custom Title" in html
    assert "#dc2626" in html  # Negative mean bar visually distinguished in red

    jf = rep.to_json(tmp_path / "r.json")
    raw = jf.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    parsed = json.loads(raw)
    assert len(parsed["report_sha256"]) == 64


def test_transfer_entropy_unbalanced_binary_series() -> None:
    # N1: unbalanced binary series with bins=2 must preserve both modalities
    rng = np.random.default_rng(3)
    x = (rng.random(2_000) < 0.30).astype(int)
    y = np.roll(x, 1)
    te = Vera(pd.DataFrame({"x": x, "y": y})).transfer_entropy("x", "y", bins=2, lag=1)
    assert te["transfer_entropy_bits"] > 0.5


def test_evt_generic_quantile_keys_and_99_aliases() -> None:
    # N2: var_quantile=0.95 must return 'var'/'expected_shortfall', NOT 'var_99'
    rng = np.random.default_rng(11)
    df = pd.DataFrame({"loss": rng.exponential(scale=500.0, size=2_000)})
    v = Vera(df)
    res_95 = v.extreme_value("loss", threshold_quantile=0.90, var_quantile=0.95)
    assert "var" in res_95 and "expected_shortfall" in res_95
    assert "var_99" not in res_95 and "expected_shortfall_99" not in res_95
    assert res_95["var_quantile"] == 0.95

    res_99 = v.extreme_value("loss", threshold_quantile=0.90, var_quantile=0.99)
    assert res_99["var"] == res_99["var_99"]
    assert res_99["expected_shortfall"] == res_99["expected_shortfall_99"]
    assert res_99["var"] > res_95["var"]


def test_monte_carlo_high_rate_continuity() -> None:
    # N3: rate_volatility -> 0+ must be continuous even when annual_rate > 0.50
    c = Merqalor(10_000, 0.80, 36)
    mc0 = c.probabilistic_capacity(
        monthly_income=2_000, rate_volatility=0.0, income_volatility=0.0, n_simulations=1_000
    )
    mc_eps = c.probabilistic_capacity(
        monthly_income=2_000, rate_volatility=1e-10, income_volatility=0.0, n_simulations=1_000
    )
    assert abs(mc0["mean_dti"] - mc_eps["mean_dti"]) < 1e-6


def test_vera_typed_sha256_distinguishes_none_and_empty_string() -> None:
    # N4: None vs "" must produce distinct canonical SHA-256 fingerprints
    h_none = Vera(pd.DataFrame({"a": [None, "x"]})).data_sha256
    h_empty = Vera(pd.DataFrame({"a": ["", "x"]})).data_sha256
    assert h_none != h_empty


def test_sana_zero_spread_degenerate_outliers() -> None:
    # N5: [0]*9 + [1000] has MAD == 0 and IQR == 0; SANA must flag the extreme value
    df = pd.DataFrame({"v": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1000]})
    diag = Sana(df).diagnose()
    outlier_props = [p for p in diag["proposals"] if p["category"] == "outliers_mad"]
    assert len(outlier_props) == 1
    assert outlier_props[0]["method"] == "degenerate_zero_spread"
    assert outlier_props[0]["affected_rows"] == 1
