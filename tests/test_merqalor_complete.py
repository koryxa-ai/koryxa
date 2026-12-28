"""Comprehensive unit, boundary, exception, and Hypothesis property tests for MERQALOR."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from koryxa import KoryxaError, LoanSummary, Merqalor, ValidationError
from koryxa.merqalor import _assign_risk_grade, _compute_lgd, _compute_ltv, _stable_annuity


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"capital": 0, "annual_rate": 0.08, "duration_months": 12}, "capital"),
        ({"capital": -500, "annual_rate": 0.08, "duration_months": 12}, "capital"),
        ({"capital": float("nan"), "annual_rate": 0.08, "duration_months": 12}, "finite"),
        ({"capital": float("inf"), "annual_rate": 0.08, "duration_months": 12}, "finite"),
        ({"capital": True, "annual_rate": 0.08, "duration_months": 12}, "finite"),
        ({"capital": 1000, "annual_rate": -0.01, "duration_months": 12}, "between"),
        ({"capital": 1000, "annual_rate": 1.05, "duration_months": 12}, "between"),
        ({"capital": 1000, "annual_rate": 0.08, "duration_months": 0}, "positive integer"),
        ({"capital": 1000, "annual_rate": 0.08, "duration_months": -6}, "positive integer"),
        ({"capital": 1000, "annual_rate": 0.08, "duration_months": True}, "positive integer"),
        ({"capital": 1000, "annual_rate": 0.08, "duration_months": 12.5}, "positive integer"),
        ({"capital": 1000, "annual_rate": 0.08}, "required"),
        ({"capital": 1000, "duration_months": 12}, "required"),
        (
            {"capital": 1000, "annual_rate": 0.08, "taux": 0.09, "duration_months": 12},
            "Conflicting",
        ),
        (
            {"capital": 1000, "annual_rate": 0.08, "duration_months": 12, "duree": 24},
            "Conflicting",
        ),
    ],
)
def test_merqalor_init_validation_errors(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match) as exc_info:
        Merqalor(**kwargs)  # type: ignore[arg-type]
    assert isinstance(exc_info.value, KoryxaError)
    assert isinstance(exc_info.value, ValueError)


def test_merqalor_consistent_en_fr_aliases_allowed() -> None:
    c = Merqalor(capital=10_000, annual_rate=0.08, taux=0.08, duration_months=12, duree=12)
    assert c.annual_rate == 0.08
    assert c.duration_months == 12
    s = c.summary()
    assert isinstance(s, LoanSummary)
    assert s.currency == "XOF"


def test_merqalor_stable_annuity_edge_rates() -> None:
    assert _stable_annuity(1200.0, 0.0, 12) == 100.0
    assert math.isclose(_stable_annuity(1200.0, 1e-18, 12), 100.0, rel_tol=1e-12)
    assert math.isclose(_stable_annuity(1200.0, 1e-300, 12), 100.0, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("pd_val", "expected_grade"),
    [
        (0.005, "A"),
        (0.0199, "A"),
        (0.02, "B"),
        (0.0499, "B"),
        (0.05, "C"),
        (0.1199, "C"),
        (0.12, "D"),
        (0.2499, "D"),
        (0.25, "E"),
        (0.95, "E"),
    ],
)
def test_assign_risk_grade_all_boundaries(pd_val: float, expected_grade: str) -> None:
    assert _assign_risk_grade(pd_val) == expected_grade


def test_amortization_tiny_capital_rounding_caps_principal_at_balance() -> None:
    # Triggers principal > balance safeguard on small capital / high rounding
    c = Merqalor(capital=0.05, annual_rate=0.0, duration_months=5)
    sched = c.amortization_schedule()
    assert round(float(sched["principal"].sum()), 2) == 0.05
    assert float(sched["remaining_balance"].iloc[-1]) == 0.0
    assert (sched["remaining_balance"] >= 0.0).all()


def test_estimate_pd_validation_and_custom_scorecard() -> None:
    with pytest.raises(ValidationError, match="Missing PD feature"):
        Merqalor.estimate_pd({"dti": 0.3})
    with pytest.raises(ValidationError, match="finite"):
        Merqalor.estimate_pd({"dti": float("nan"), "ltv": 1.0, "rate": 0.08})

    pd_custom = Merqalor.estimate_pd({"x": 0.0}, intercept=0.0, coefficients={"x": 2.0})
    assert math.isclose(pd_custom, 0.5, abs_tol=1e-12)


def test_calculate_expected_loss_edge_cases() -> None:
    zero_ead = Merqalor.calculate_expected_loss(0.10, 0.45, 0.0)
    assert zero_ead["expected_loss"] == 0.0
    assert zero_ead["expected_loss_rate"] == 0.0

    with pytest.raises(ValidationError, match="non-negative"):
        Merqalor.calculate_expected_loss(0.10, 0.45, -1.0)
    with pytest.raises(ValidationError, match="between"):
        Merqalor.calculate_expected_loss(1.5, 0.45, 1000.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"monthly_income": 0.0},
        {"monthly_income": -100.0},
        {"monthly_income": 1000.0, "existing_monthly_debt": -5.0},
        {"monthly_income": 1000.0, "collateral_value": -1.0},
        {"monthly_income": 1000.0, "unsecured_lgd": 1.2},
        {"monthly_income": 1000.0, "collateral_haircut": -0.1},
        {"monthly_income": 1000.0, "annual_rate_override": 1.5},
    ],
)
def test_evaluate_risk_validation_errors(kwargs: dict[str, float]) -> None:
    c = Merqalor(10_000, 0.08, 24)
    with pytest.raises(ValidationError):
        c.evaluate_risk(**kwargs)


def test_probabilistic_capacity_validation_and_reproducibility() -> None:
    c = Merqalor(50_000, 0.09, 36)
    with pytest.raises(ValidationError):
        c.probabilistic_capacity(monthly_income=0.0)
    with pytest.raises(ValidationError):
        c.probabilistic_capacity(monthly_income=5_000, existing_monthly_debt=-1.0)
    with pytest.raises(ValidationError):
        c.probabilistic_capacity(monthly_income=5_000, n_simulations=50)
    with pytest.raises(ValidationError):
        c.probabilistic_capacity(monthly_income=5_000, n_simulations=True)

    r1 = c.probabilistic_capacity(monthly_income=5_000, n_simulations=300, seed=7)
    r2 = c.probabilistic_capacity(monthly_income=5_000, n_simulations=300, seed=7)
    assert r1 == r2
    assert math.isclose(r1["survival_probability"] + r1["breach_probability"], 1.0, abs_tol=1e-5)
    assert r1["scenario_el_p99"] >= r1["scenario_el_p95"] >= 0.0


def test_generate_synthetic_cohort_validation() -> None:
    with pytest.raises(ValidationError):
        Merqalor.generate_synthetic_cohort(n=0)
    with pytest.raises(ValidationError):
        Merqalor.generate_synthetic_cohort(n=-10)
    with pytest.raises(ValidationError):
        Merqalor.generate_synthetic_cohort(n=True)


# --- Hypothesis Property-Based Tests ---


@given(
    capital=st.floats(min_value=100.0, max_value=1e8, allow_nan=False, allow_infinity=False),
    annual_rate=st.floats(min_value=0.0, max_value=0.60, allow_nan=False, allow_infinity=False),
    months=st.integers(min_value=1, max_value=120),
)
@settings(max_examples=40, deadline=None)
def test_property_amortization_conserves_capital(
    capital: float, annual_rate: float, months: int
) -> None:
    loan = Merqalor(capital=capital, annual_rate=annual_rate, duration_months=months)
    sched = loan.amortization_schedule()
    assert len(sched) == months
    assert math.isclose(float(sched["principal"].sum()), round(capital, 2), abs_tol=0.02)
    assert float(sched["remaining_balance"].iloc[-1]) == 0.0
    assert (sched["interest"] >= 0.0).all()
    assert (sched["payment"] >= 0.0).all()


@given(
    capital=st.floats(min_value=1_000.0, max_value=1e7, allow_nan=False, allow_infinity=False),
    coll_low=st.floats(min_value=0.0, max_value=5e6, allow_nan=False, allow_infinity=False),
    coll_extra=st.floats(min_value=0.0, max_value=5e6, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_property_collateral_monotonicity_ltv_lgd_pd(
    capital: float, coll_low: float, coll_extra: float
) -> None:
    coll_high = coll_low + coll_extra
    assert _compute_ltv(capital, coll_high) <= _compute_ltv(capital, coll_low) + 1e-12
    assert _compute_lgd(capital, coll_high) <= _compute_lgd(capital, coll_low) + 1e-12
    loan = Merqalor(capital=capital, annual_rate=0.08, duration_months=36)
    r_low = loan.evaluate_risk(monthly_income=capital * 0.1, collateral_value=coll_low)
    r_high = loan.evaluate_risk(monthly_income=capital * 0.1, collateral_value=coll_high)
    assert r_high["pd"] <= r_low["pd"] + 1e-6
    assert r_high["expected_loss"] <= r_low["expected_loss"] + 0.02


@pytest.mark.parametrize(
    ("capital", "rate", "months"),
    [
        (100_000.0, 0.06, 12),
        (5_000_000.0, 0.08, 36),
        (250_000.0, 0.12, 60),
        (1_000_000.0, 0.00, 24),
        (10_000_000.0, 0.095, 84),
    ],
)
def test_merqalor_reference_annuity_benchmarks(
    capital: float, rate: float, months: int
) -> None:
    """Verify monthly payment against independent 50-digit Decimal closed-form formula."""
    from decimal import Decimal, getcontext

    getcontext().prec = 50
    c_dec = Decimal(str(capital))
    r_dec = Decimal(str(rate)) / Decimal(12)
    if r_dec == 0:
        expected = float(c_dec / Decimal(months))
    else:
        expected = float(c_dec * r_dec / (Decimal(1) - (Decimal(1) + r_dec) ** (-months)))

    actual = Merqalor(capital=capital, annual_rate=rate, duration_months=months).monthly_payment()
    assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-9)

