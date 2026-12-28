"""MERQALOR — Quantitative Credit Structuring, Analytical Risk Simulation & Stress-Testing Engine."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from koryxa._hashing import dataframe_sha256
from koryxa.exceptions import (
    DataTypeError,
    DegenerateStatisticError,
    InsufficientDataError,
    ValidationError,
)
from koryxa.reporting import KoryxaLoanReport
from koryxa.types import (
    CalibrationBin,
    ExpectedLossResult,
    LoanSchedulePoint,
    LoanSummaryDict,
    PdValidationResult,
    PortfolioRiskResult,
    ProbabilisticCapacityResult,
    RiskEvaluationResult,
    StressTestResult,
)

DEFAULT_LTV_CAP = 2.0
# Illustrative 12-month logistic PD scorecard (analytical / pedagogical default calibration)
DEFAULT_PD_INTERCEPT = -6.2
DEFAULT_PD_COEFFICIENTS: dict[str, float] = {
    "dti": 5.0,
    "ltv": 1.1,
    "rate": 4.0,
}


def _require_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValidationError(f"{name} must be a finite real number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValidationError(f"{name} must be a finite real number.")
    return fval


def _require_range(name: str, value: float, lo: float, hi: float) -> float:
    v = _require_finite(name, value)
    if v < lo or v > hi:
        raise ValidationError(f"{name} must be between {lo} and {hi} (got {v}).")
    return v


@overload
def _sigmoid(x: float) -> float: ...


@overload
def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]: ...


def _sigmoid(x: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    if isinstance(x, np.ndarray):
        clipped = np.clip(x, -35.0, 35.0)
        res: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-clipped))
        return res
    clipped_f = max(-35.0, min(35.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clipped_f))


def _compute_ltv(capital: float, collateral_value: float, ltv_cap: float = DEFAULT_LTV_CAP) -> float:
    """Economically monotonic LTV: unsecured loans (collateral == 0) carry maximum LTV (ltv_cap)."""
    if collateral_value <= 0.0:
        return ltv_cap
    return min(ltv_cap, capital / collateral_value)


def _compute_lgd(
    capital: float,
    collateral_value: float,
    *,
    unsecured_lgd: float = 0.65,
    collateral_haircut: float = 0.25,
) -> float:
    effective_collateral = collateral_value * (1.0 - collateral_haircut)
    secured_ratio = min(1.0, effective_collateral / capital)
    return max(0.05, min(1.0, unsecured_lgd * (1.0 - 0.70 * secured_ratio)))


def _assign_risk_grade(pd_12m: float) -> Literal["A", "B", "C", "D", "E"]:
    if pd_12m < 0.02:
        return "A"
    if pd_12m < 0.05:
        return "B"
    if pd_12m < 0.12:
        return "C"
    if pd_12m < 0.25:
        return "D"
    return "E"


def _stable_annuity(capital: float, annual_rate: float, duration_months: int) -> float:
    """Numerically stable monthly annuity using expm1(n * log1p(r)) for tiny rates."""
    r = annual_rate / 12.0
    if r <= 0.0:
        return capital / duration_months
    growth_minus_one = math.expm1(duration_months * math.log1p(r))
    if growth_minus_one <= 0.0:
        return capital / duration_months
    return capital * r * (1.0 + growth_minus_one) / growth_minus_one


@dataclass(frozen=True)
class LoanSummary:
    capital: float
    annual_rate: float
    duration_months: int
    monthly_payment: float
    total_interest: float
    total_repaid: float
    currency: str = "XOF"


class Merqalor:
    """Quantitative credit structuring, analytical 12-month risk (EL = PD * LGD * EAD),
    combined stress-testing, and Monte-Carlo capacity engine.

    Supports both English (`capital`, `annual_rate`, `duration_months`) and French
    aliases (`taux`, `duree`). Conflicting aliases are explicitly rejected.
    """

    def __init__(
        self,
        capital: float,
        annual_rate: float | None = None,
        duration_months: int | None = None,
        *,
        taux: float | None = None,
        duree: int | None = None,
        currency: str = "XOF",
    ) -> None:
        if annual_rate is not None and taux is not None and not math.isclose(float(annual_rate), float(taux)):
            raise ValidationError("Conflicting values provided for 'annual_rate' and 'taux'.")
        if duration_months is not None and duree is not None and duration_months != duree:
            raise ValidationError("Conflicting values provided for 'duration_months' and 'duree'.")

        rate = annual_rate if annual_rate is not None else taux
        months = duration_months if duration_months is not None else duree
        if rate is None or months is None:
            raise ValidationError("annual_rate (or taux) and duration_months (or duree) are required.")

        cap_val = _require_finite("capital", capital)
        if cap_val <= 0.0:
            raise ValidationError("capital must be strictly positive.")

        rate_val = _require_range("annual_rate", rate, 0.0, 1.0)

        if isinstance(months, bool) or not isinstance(months, (int, np.integer)):
            raise ValidationError("duration_months (or duree) must be a positive integer.")
        if int(months) <= 0:
            raise ValidationError("duration_months must be a positive integer.")

        self.capital = cap_val
        self.annual_rate = rate_val
        self.duration_months = int(months)
        self.currency = currency

    def monthly_payment(self, annual_rate: float | None = None) -> float:
        r_annual = (
            self.annual_rate
            if annual_rate is None
            else _require_range("annual_rate", annual_rate, 0.0, 1.0)
        )
        return _stable_annuity(self.capital, r_annual, self.duration_months)

    def amortization_schedule(self, annual_rate: float | None = None) -> pd.DataFrame:
        """Compute exact monthly amortization schedule with last-installment rounding reconciliation."""
        r_annual = (
            self.annual_rate
            if annual_rate is None
            else _require_range("annual_rate", annual_rate, 0.0, 1.0)
        )
        r = r_annual / 12.0
        pmt = round(self.monthly_payment(r_annual), 2)
        balance = round(self.capital, 2)
        rows: list[dict[str, float | int]] = []

        for month in range(1, self.duration_months + 1):
            interest = round(balance * r, 2)
            if month == self.duration_months:
                principal = round(balance, 2)
                actual_pmt = round(principal + interest, 2)
                balance = 0.0
            else:
                principal = round(pmt - interest, 2)
                if principal > balance:
                    principal = round(balance, 2)
                actual_pmt = round(principal + interest, 2)
                balance = round(max(0.0, balance - principal), 2)
            rows.append(
                {
                    "month": month,
                    "payment": actual_pmt,
                    "principal": principal,
                    "interest": interest,
                    "remaining_balance": balance,
                }
            )
        return pd.DataFrame(rows)

    def simuler(self, annual_rate: float | None = None) -> pd.DataFrame:
        """French alias for `amortization_schedule()`."""
        return self.amortization_schedule(annual_rate=annual_rate)

    def summary(self) -> LoanSummary:
        sched = self.amortization_schedule()
        total_repaid = round(float(sched["payment"].sum()), 2)
        total_interest = round(float(sched["interest"].sum()), 2)
        return LoanSummary(
            capital=self.capital,
            annual_rate=self.annual_rate,
            duration_months=self.duration_months,
            monthly_payment=round(self.monthly_payment(), 2),
            total_interest=total_interest,
            total_repaid=total_repaid,
            currency=self.currency,
        )

    @staticmethod
    def estimate_pd(
        features: dict[str, float],
        intercept: float = DEFAULT_PD_INTERCEPT,
        coefficients: dict[str, float] | None = None,
    ) -> float:
        """Illustrative 12-month logistic Probability of Default (PD) scorecard."""
        _require_finite("intercept", intercept)
        coefs = coefficients if coefficients is not None else DEFAULT_PD_COEFFICIENTS
        missing = [k for k in coefs if k not in features]
        if missing:
            raise ValidationError(f"Missing PD feature(s): {', '.join(missing)}")
        lin = float(intercept)
        for name, weight in coefs.items():
            w = _require_finite(f"coefficient[{name}]", weight)
            val = _require_finite(f"feature[{name}]", features[name])
            lin += w * val
        return _sigmoid(lin)

    @staticmethod
    def calculate_expected_loss(pd_val: float, lgd: float, ead: float) -> ExpectedLossResult:
        """Compute analytical 12-month Expected Loss: EL = PD_12m * LGD * EAD."""
        pd_c = _require_range("pd_val", pd_val, 0.0, 1.0)
        lgd_c = _require_range("lgd", lgd, 0.0, 1.0)
        ead_c = _require_finite("ead", ead)
        if ead_c < 0.0:
            raise ValidationError("ead must be non-negative.")
        el = pd_c * lgd_c * ead_c
        el_rate = 0.0 if ead_c == 0.0 else el / ead_c
        return {
            "pd": round(pd_c, 6),
            "lgd": round(lgd_c, 6),
            "ead": round(ead_c, 2),
            "expected_loss": round(el, 2),
            "expected_loss_rate": round(el_rate, 6),
        }

    def evaluate_risk(
        self,
        *,
        monthly_income: float,
        existing_monthly_debt: float = 0.0,
        collateral_value: float = 0.0,
        unsecured_lgd: float = 0.65,
        collateral_haircut: float = 0.25,
        funding_cost: float = 0.04,
        operating_cost: float = 0.015,
        capital_margin: float = 0.015,
        annual_rate_override: float | None = None,
    ) -> RiskEvaluationResult:
        """Evaluate DTI, monotonic LTV, 12m PD, LGD, initial EAD, 12m EL, and annualized pricing."""
        inc = _require_finite("monthly_income", monthly_income)
        if inc <= 0.0:
            raise ValidationError("monthly_income must be strictly positive.")
        debt = _require_finite("existing_monthly_debt", existing_monthly_debt)
        coll = _require_finite("collateral_value", collateral_value)
        if debt < 0.0 or coll < 0.0:
            raise ValidationError("existing_monthly_debt and collateral_value must be non-negative.")

        u_lgd = _require_range("unsecured_lgd", unsecured_lgd, 0.0, 1.0)
        haircut = _require_range("collateral_haircut", collateral_haircut, 0.0, 1.0)
        f_cost = _require_range("funding_cost", funding_cost, 0.0, 1.0)
        o_cost = _require_range("operating_cost", operating_cost, 0.0, 1.0)
        c_margin = _require_range("capital_margin", capital_margin, 0.0, 1.0)

        rate = (
            self.annual_rate
            if annual_rate_override is None
            else _require_range("annual_rate_override", annual_rate_override, 0.0, 1.0)
        )
        pmt = self.monthly_payment(rate)
        dti = (pmt + debt) / inc
        ltv = _compute_ltv(self.capital, coll)
        lgd = _compute_lgd(self.capital, coll, unsecured_lgd=u_lgd, collateral_haircut=haircut)

        pd_12m = self.estimate_pd({"dti": dti, "ltv": ltv, "rate": rate})
        el = self.calculate_expected_loss(pd_val=pd_12m, lgd=lgd, ead=self.capital)
        # All components on a consistent 12-month annualized basis
        risk_based_rate = f_cost + o_cost + el["expected_loss_rate"] + c_margin

        return {
            "horizon": "12m_analytical",
            "monthly_payment": round(pmt, 2),
            "dti": round(dti, 6),
            "ltv": round(ltv, 6),
            "pd": el["pd"],
            "lgd": el["lgd"],
            "ead": el["ead"],
            "expected_loss": el["expected_loss"],
            "expected_loss_rate": el["expected_loss_rate"],
            "risk_grade": _assign_risk_grade(pd_12m),
            "risk_based_rate": round(risk_based_rate, 6),
            "rate_adequacy_bps": round((rate - risk_based_rate) * 10_000, 1),
        }

    def stress_test(
        self,
        *,
        monthly_income: float,
        existing_monthly_debt: float = 0.0,
        collateral_value: float = 0.0,
        income_shock: float = -0.20,
        rate_shock: float = 0.03,
        collateral_shock: float = -0.25,
        dti_limit: float = 0.45,
    ) -> StressTestResult:
        """Run combined deterministic stress test (income + interest rate + collateral shocks)."""
        inc_s = _require_range("income_shock", income_shock, -0.99, 5.0)
        rate_s = _require_range("rate_shock", rate_shock, -1.0, 1.0)
        coll_s = _require_range("collateral_shock", collateral_shock, -1.0, 5.0)
        dti_lim = _require_range("dti_limit", dti_limit, 0.01, 2.0)

        base = self.evaluate_risk(
            monthly_income=monthly_income,
            existing_monthly_debt=existing_monthly_debt,
            collateral_value=collateral_value,
        )
        stressed_income = max(1.0, monthly_income * (1.0 + inc_s))
        stressed_rate = max(0.0, min(1.0, self.annual_rate + rate_s))
        stressed_collateral = max(0.0, collateral_value * (1.0 + coll_s))

        stressed = self.evaluate_risk(
            monthly_income=stressed_income,
            existing_monthly_debt=existing_monthly_debt,
            collateral_value=stressed_collateral,
            annual_rate_override=stressed_rate,
        )
        return {
            "shocks": {
                "income_shock": inc_s,
                "rate_shock": rate_s,
                "collateral_shock": coll_s,
            },
            "baseline": base,
            "stressed": stressed,
            "delta_expected_loss": round(stressed["expected_loss"] - base["expected_loss"], 2),
            "delta_pd": round(stressed["pd"] - base["pd"], 6),
            "survives_dti_limit": stressed["dti"] <= dti_lim,
        }

    def probabilistic_capacity(
        self,
        *,
        monthly_income: float,
        existing_monthly_debt: float = 0.0,
        collateral_value: float = 0.0,
        income_volatility: float = 0.15,
        rate_volatility: float = 0.015,
        dti_limit: float = 0.45,
        n_simulations: int = 5_000,
        seed: int = 42,
    ) -> ProbabilisticCapacityResult:
        """Monte-Carlo stochastic credit capacity & scenario-conditional Expected Loss quantiles."""
        inc = _require_finite("monthly_income", monthly_income)
        debt = _require_finite("existing_monthly_debt", existing_monthly_debt)
        coll = _require_finite("collateral_value", collateral_value)
        inc_vol = _require_range("income_volatility", income_volatility, 0.0, 2.0)
        rate_vol = _require_range("rate_volatility", rate_volatility, 0.0, 0.5)
        dti_lim = _require_range("dti_limit", dti_limit, 0.01, 2.0)
        if inc <= 0.0 or debt < 0.0 or coll < 0.0:
            raise ValidationError("monthly_income must be > 0 and debt/collateral >= 0.")
        if isinstance(n_simulations, bool) or not isinstance(n_simulations, int) or n_simulations < 100:
            raise ValidationError("n_simulations must be an integer >= 100.")

        rng = np.random.default_rng(seed)

        if inc_vol == 0.0:
            incomes = np.full(n_simulations, inc, dtype=float)
        else:
            sigma_ln = math.sqrt(math.log(1.0 + inc_vol**2))
            mu_ln = math.log(inc) - 0.5 * sigma_ln**2
            incomes = rng.lognormal(mean=mu_ln, sigma=sigma_ln, size=n_simulations)

        if rate_vol == 0.0:
            rates = np.full(n_simulations, self.annual_rate, dtype=float)
        else:
            rates = np.clip(rng.normal(self.annual_rate, rate_vol, size=n_simulations), 0.0, 1.0)

        r_m = rates / 12.0
        n = self.duration_months
        pmts = np.full(n_simulations, self.capital / n, dtype=float)
        pos = r_m > 0.0
        if np.any(pos):
            g_m1 = np.expm1(n * np.log1p(r_m[pos]))
            valid = g_m1 > 0.0
            pos_idx = np.flatnonzero(pos)[valid]
            pmts[pos_idx] = self.capital * r_m[pos_idx] * (1.0 + g_m1[valid]) / g_m1[valid]

        dtis = (pmts + debt) / incomes
        ltv = _compute_ltv(self.capital, coll)
        lgd = _compute_lgd(self.capital, coll)

        pds = _sigmoid(
            DEFAULT_PD_INTERCEPT
            + DEFAULT_PD_COEFFICIENTS["dti"] * dtis
            + DEFAULT_PD_COEFFICIENTS["ltv"] * ltv
            + DEFAULT_PD_COEFFICIENTS["rate"] * rates
        )
        els = pds * lgd * self.capital

        return {
            "metric_basis": "scenario_conditional_12m_expected_loss",
            "n_simulations": n_simulations,
            "seed": seed,
            "dti_limit": dti_lim,
            "survival_probability": round(float(np.mean(dtis <= dti_lim)), 6),
            "breach_probability": round(float(np.mean(dtis > dti_lim)), 6),
            "mean_dti": round(float(np.mean(dtis)), 6),
            "p95_dti": round(float(np.percentile(dtis, 95)), 6),
            "mean_expected_loss": round(float(np.mean(els)), 2),
            "scenario_el_p95": round(float(np.percentile(els, 95)), 2),
            "scenario_el_p99": round(float(np.percentile(els, 99)), 2),
            "var_95_expected_loss": round(float(np.percentile(els, 95)), 2),
            "var_99_expected_loss": round(float(np.percentile(els, 99)), 2),
        }

    @staticmethod
    def generate_synthetic_cohort(n: int = 1_000, *, seed: int = 42) -> pd.DataFrame:
        """Vectorized generator of 100% synthetic credit portfolios with realistic A-E grade diversity."""
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValidationError("n must be a positive integer.")
        rng = np.random.default_rng(seed)

        capitals = np.round(rng.lognormal(mean=math.log(5_000_000), sigma=0.65, size=n), -3)
        capitals = np.clip(capitals, 500_000.0, 80_000_000.0)
        rates = np.round(rng.uniform(0.055, 0.145, size=n), 4)
        durations = rng.choice([12, 24, 36, 48, 60, 84], size=n, p=[0.10, 0.20, 0.30, 0.18, 0.14, 0.08])

        r_m = rates / 12.0
        g_m1 = np.expm1(durations * np.log1p(r_m))
        pmts = capitals * r_m * (1.0 + g_m1) / g_m1

        # Realistic DTI spread spanning prime (0.12) to stressed (0.68) borrowers
        target_dtis = np.clip(rng.beta(2.2, 4.0, size=n) * 0.72 + 0.08, 0.08, 0.75)
        incomes = np.round(pmts / target_dtis, -2)

        # Mix of well-collateralized, partially collateralized, and unsecured (15%) loans
        unsecured_mask = rng.random(n) < 0.15
        coll_ratios = np.where(unsecured_mask, 0.0, rng.uniform(0.40, 1.80, size=n))
        collaterals = np.round(capitals * coll_ratios, -3)

        dtis = pmts / incomes
        ltvs = np.where(
            collaterals <= 0.0,
            DEFAULT_LTV_CAP,
            np.minimum(DEFAULT_LTV_CAP, capitals / np.maximum(collaterals, 1.0)),
        )
        secured = np.minimum(1.0, (collaterals * 0.75) / capitals)
        lgds = np.clip(0.65 * (1.0 - 0.70 * secured), 0.05, 1.0)
        pds = _sigmoid(
            DEFAULT_PD_INTERCEPT
            + DEFAULT_PD_COEFFICIENTS["dti"] * dtis
            + DEFAULT_PD_COEFFICIENTS["ltv"] * ltvs
            + DEFAULT_PD_COEFFICIENTS["rate"] * rates
        )
        els = pds * lgds * capitals

        sectors = rng.choice(["Commerce", "Agriculture", "Services", "Industrie", "BTP"], size=n)
        grades = np.where(
            pds < 0.02, "A",
            np.where(pds < 0.05, "B", np.where(pds < 0.12, "C", np.where(pds < 0.25, "D", "E"))),
        )

        return pd.DataFrame(
            {
                "loan_id": [f"KXY-{i:06d}" for i in range(1, n + 1)],
                "sector": sectors,
                "capital": capitals,
                "annual_rate": rates,
                "duration_months": durations,
                "monthly_payment": np.round(pmts, 2),
                "monthly_income": incomes,
                "collateral_value": collaterals,
                "dti": np.round(dtis, 6),
                "ltv": np.round(ltvs, 6),
                "pd": np.round(pds, 6),
                "lgd": np.round(lgds, 6),
                "ead": capitals,
                "expected_loss": np.round(els, 2),
                "risk_grade": grades,
            }
        )

    @staticmethod
    def validate_pd_model(
        y_true: Sequence[int] | NDArray[np.int_] | pd.Series[int],
        pd_pred: Sequence[float] | NDArray[np.float64] | pd.Series[float],
        *,
        n_bins: int = 10,
    ) -> PdValidationResult:
        """Backtest and validate a PD model: Brier, Log-Loss, ROC-AUC, Gini, KS, ECE, Hosmer-Lemeshow."""
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
            raise ValidationError("n_bins must be an integer >= 2.")

        y_arr = np.asarray(y_true, dtype=float)
        p_arr = np.asarray(pd_pred, dtype=float)
        if y_arr.ndim != 1 or p_arr.ndim != 1 or y_arr.size != p_arr.size:
            raise ValidationError("y_true and pd_pred must be 1D sequences of identical length.")
        n = int(y_arr.size)
        if n < 2:
            raise InsufficientDataError("At least 2 observations are required to validate a PD model.")
        if np.any(~np.isfinite(y_arr)) or np.any((y_arr != 0.0) & (y_arr != 1.0)):
            raise ValidationError("y_true must contain strictly binary 0/1 values.")
        if np.any(~np.isfinite(p_arr)) or np.any((p_arr < 0.0) | (p_arr > 1.0)):
            raise ValidationError("pd_pred must contain finite probabilities in [0, 1].")

        n_pos = int(np.sum(y_arr == 1.0))
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            raise DegenerateStatisticError(
                "Both default (1) and non-default (0) classes are required for PD discrimination metrics."
            )

        brier = float(np.mean((p_arr - y_arr) ** 2))
        p_clip = np.clip(p_arr, 1e-15, 1.0 - 1e-15)
        log_loss = float(-np.mean(y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip)))

        # Exact tie-aware Mann-Whitney U ROC-AUC
        ranks = np.asarray(stats.rankdata(p_arr, method="average"), dtype=float)
        sum_pos_ranks = float(np.sum(ranks[y_arr == 1.0]))
        roc_auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
        gini = 2.0 * roc_auc - 1.0
        ks_stat = float(stats.ks_2samp(p_arr[y_arr == 1.0], p_arr[y_arr == 0.0]).statistic)

        # Tie-preserving, row-permutation-invariant calibration bins, ECE, and Hosmer-Lemeshow
        # (chi-square df = valid_bins - 2; requires >= 3 interior bins)
        unique_p, inv_idx, grp_counts = np.unique(p_arr, return_inverse=True, return_counts=True)
        grp_defaults = np.bincount(inv_idx, weights=y_arr, minlength=unique_p.size)
        n_unique = int(unique_p.size)
        k_bins = min(n_bins, n_unique)

        merged_bins: list[tuple[int, float, float]] = []  # (count, sum_p, sum_y)
        if n_unique <= n_bins:
            for j in range(n_unique):
                c_j = int(grp_counts[j])
                merged_bins.append((c_j, float(unique_p[j]) * c_j, float(grp_defaults[j])))
        else:
            target = n / k_bins
            cur_cnt = 0
            cur_sum_p = 0.0
            cur_sum_y = 0.0
            for j in range(n_unique):
                c_j = int(grp_counts[j])
                sp_j = float(unique_p[j]) * c_j
                sy_j = float(grp_defaults[j])
                remaining_groups = n_unique - j
                remaining_bins = k_bins - len(merged_bins)
                if (
                    cur_cnt > 0
                    and remaining_bins > 1
                    and (
                        remaining_groups == remaining_bins - 1
                        or (cur_cnt >= target and abs(cur_cnt - target) <= abs(cur_cnt + c_j - target))
                    )
                ):
                    merged_bins.append((cur_cnt, cur_sum_p, cur_sum_y))
                    cur_cnt = c_j
                    cur_sum_p = sp_j
                    cur_sum_y = sy_j
                else:
                    cur_cnt += c_j
                    cur_sum_p += sp_j
                    cur_sum_y += sy_j
            if cur_cnt > 0:
                merged_bins.append((cur_cnt, cur_sum_p, cur_sum_y))

        cal_bins: list[CalibrationBin] = []
        ece = 0.0
        hl_stat = 0.0
        hl_valid_bins = 0

        for idx, (cnt, sum_p, sum_y) in enumerate(merged_bins, start=1):
            mean_p = sum_p / cnt
            obs_rate = sum_y / cnt
            abs_err = abs(mean_p - obs_rate)
            ece += (cnt / n) * abs_err
            cal_bins.append(
                {
                    "bin_index": idx,
                    "count": cnt,
                    "mean_predicted_pd": round(mean_p, 6),
                    "observed_default_rate": round(obs_rate, 6),
                    "abs_error": round(abs_err, 6),
                }
            )
            if 1e-12 < mean_p < 1.0 - 1e-12:
                exp_def = cnt * mean_p
                hl_stat += ((sum_y - exp_def) ** 2) / (exp_def * (1.0 - mean_p))
                hl_valid_bins += 1

        if hl_valid_bins >= 3:
            hl_out: float | None = round(hl_stat, 6)
            hl_p: float | None = float(stats.chi2.sf(hl_stat, df=hl_valid_bins - 2))
        else:
            hl_out = None
            hl_p = None

        return {
            "n_observations": n,
            "n_defaults": n_pos,
            "observed_default_rate": round(n_pos / n, 6),
            "mean_predicted_pd": round(float(np.mean(p_arr)), 6),
            "brier_score": round(brier, 6),
            "log_loss": round(log_loss, 6),
            "roc_auc": round(roc_auc, 6),
            "gini": round(gini, 6),
            "ks_statistic": round(ks_stat, 6),
            "ece": round(ece, 6),
            "hosmer_lemeshow_stat": hl_out,
            "hosmer_lemeshow_p_value": hl_p,
            "calibration_bins": cal_bins,
        }

    @staticmethod
    def simulate_portfolio_risk(
        portfolio: pd.DataFrame,
        *,
        asset_correlation: float = 0.15,
        n_simulations: int = 10_000,
        var_quantile: float = 0.99,
        seed: int = 42,
        batch_size: int = 2_000,
    ) -> PortfolioRiskResult:
        """One-Factor Gaussian Copula (Vasicek) correlated default & realized portfolio loss simulation."""
        if not isinstance(portfolio, pd.DataFrame):
            raise DataTypeError("portfolio must be a pandas DataFrame with 'pd', 'lgd', and 'ead' columns.")
        required_cols = {"pd", "lgd", "ead"}
        missing_cols = required_cols - set(portfolio.columns)
        if missing_cols:
            raise ValidationError(f"portfolio missing required column(s): {', '.join(sorted(missing_cols))}")
        n_loans = int(len(portfolio))
        if n_loans == 0:
            raise InsufficientDataError("portfolio cannot be empty.")

        rho = _require_range("asset_correlation", asset_correlation, 0.0, 0.99)
        q_var = _require_range("var_quantile", var_quantile, 0.50, 0.9999)
        if q_var <= 0.50:
            raise ValidationError("var_quantile must be strictly greater than 0.50.")
        if isinstance(n_simulations, bool) or not isinstance(n_simulations, int) or n_simulations < 100:
            raise ValidationError("n_simulations must be an integer >= 100.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValidationError("batch_size must be a positive integer.")

        pds = pd.to_numeric(portfolio["pd"], errors="coerce").to_numpy(dtype=float)
        lgds = pd.to_numeric(portfolio["lgd"], errors="coerce").to_numpy(dtype=float)
        eads = pd.to_numeric(portfolio["ead"], errors="coerce").to_numpy(dtype=float)
        if np.any(~np.isfinite(pds)) or np.any((pds < 0.0) | (pds > 1.0)):
            raise ValidationError("portfolio['pd'] must contain finite values in [0, 1].")
        if np.any(~np.isfinite(lgds)) or np.any((lgds < 0.0) | (lgds > 1.0)):
            raise ValidationError("portfolio['lgd'] must contain finite values in [0, 1].")
        if np.any(~np.isfinite(eads)) or np.any(eads < 0.0):
            raise ValidationError("portfolio['ead'] must contain finite non-negative values.")

        loss_given_default_amt = lgds * eads
        total_ead = float(np.sum(eads))
        analytical_el = float(np.sum(pds * loss_given_default_amt))

        # Exact default thresholds d_i = Phi^{-1}(PD_i)
        thresholds = np.full(n_loans, -np.inf, dtype=float)
        thresholds[pds >= 1.0] = np.inf
        mid = (pds > 0.0) & (pds < 1.0)
        if np.any(mid):
            thresholds[mid] = np.asarray(stats.norm.ppf(pds[mid]), dtype=float)

        sqrt_rho = math.sqrt(rho)
        sqrt_one_minus_rho = math.sqrt(1.0 - rho)
        rng = np.random.default_rng(seed)

        losses = np.empty(n_simulations, dtype=float)
        default_counts = np.empty(n_simulations, dtype=float)
        idx = 0
        while idx < n_simulations:
            b = min(batch_size, n_simulations - idx)
            z = rng.standard_normal(size=(b, 1))
            eps = rng.standard_normal(size=(b, n_loans))
            latent = sqrt_rho * z + sqrt_one_minus_rho * eps
            defaults = latent < thresholds[None, :]
            losses[idx : idx + b] = defaults @ loss_given_default_amt
            default_counts[idx : idx + b] = np.sum(defaults, axis=1)
            idx += b

        sim_el = float(np.mean(losses))
        ul = float(np.std(losses, ddof=1))
        # Exact discrete/mixed distribution VaR (inverted CDF) & Rockafellar-Uryasev Expected Shortfall:
        # ES_q = VaR_q + E[(L - VaR_q)+] / (1 - q)
        port_var = float(np.quantile(losses, q_var, method="inverted_cdf"))
        port_es = port_var + float(np.mean(np.maximum(losses - port_var, 0.0))) / (1.0 - q_var)
        econ_cap = max(0.0, port_var - analytical_el)

        return {
            "model": "gaussian_copula_one_factor",
            "n_loans": n_loans,
            "n_simulations": n_simulations,
            "seed": seed,
            "asset_correlation": round(rho, 6),
            "var_quantile": round(q_var, 6),
            "total_ead": round(total_ead, 2),
            "analytical_expected_loss": round(analytical_el, 2),
            "simulated_expected_loss": round(sim_el, 2),
            "unexpected_loss": round(ul, 2),
            "portfolio_var": round(port_var, 2),
            "portfolio_expected_shortfall": round(port_es, 2),
            "economic_capital": round(econ_cap, 2),
            "mean_default_rate": round(float(np.mean(default_counts)) / n_loans, 6),
            "max_simulated_loss": round(float(np.max(losses)), 2),
        }

    def report(
        self,
        output_html: str | Path | None = None,
        *,
        title: str | None = None,
        lang: Literal["en", "fr"] = "en",
        monthly_income: float | None = None,
        existing_monthly_debt: float = 0.0,
        collateral_value: float = 0.0,
        risk: RiskEvaluationResult | None = None,
        stress_test: StressTestResult | None = None,
        monte_carlo: ProbabilisticCapacityResult | None = None,
        income_shock: float = -0.20,
        rate_shock: float = 0.03,
        collateral_shock: float = -0.25,
        dti_limit: float = 0.45,
        n_simulations: int = 5_000,
        seed: int = 42,
    ) -> KoryxaLoanReport:
        """Build a dedicated bilingual (EN/FR) banking credit dossier for this individual loan.

        If ``monthly_income`` is supplied and any of ``risk``, ``stress_test``, or ``monte_carlo``
        is omitted, the corresponding quantitative evaluations are computed automatically.
        """
        if lang not in ("en", "fr"):
            raise ValidationError("lang must be 'en' or 'fr'.")
        resolved_title = title or (
            "MERQALOR — Dossier d'évaluation et stress-test crédit"
            if lang == "fr"
            else "MERQALOR — Credit Risk & Stress-Test Dossier"
        )
        sched = self.amortization_schedule()
        loan_summary = self.summary()
        summary_dict: LoanSummaryDict = {
            "capital": loan_summary.capital,
            "annual_rate": loan_summary.annual_rate,
            "duration_months": loan_summary.duration_months,
            "monthly_payment": loan_summary.monthly_payment,
            "total_interest": loan_summary.total_interest,
            "total_repaid": loan_summary.total_repaid,
            "currency": loan_summary.currency,
        }
        schedule_rows: list[LoanSchedulePoint] = [
            {
                "month": int(r["month"]),
                "payment": float(r["payment"]),
                "principal": float(r["principal"]),
                "interest": float(r["interest"]),
                "remaining_balance": float(r["remaining_balance"]),
            }
            for r in sched.to_dict(orient="records")
        ]

        resolved_risk = risk
        resolved_stress = stress_test
        resolved_mc = monte_carlo
        if monthly_income is not None:
            if resolved_risk is None:
                resolved_risk = self.evaluate_risk(
                    monthly_income=monthly_income,
                    existing_monthly_debt=existing_monthly_debt,
                    collateral_value=collateral_value,
                )
            if resolved_stress is None:
                resolved_stress = self.stress_test(
                    monthly_income=monthly_income,
                    existing_monthly_debt=existing_monthly_debt,
                    collateral_value=collateral_value,
                    income_shock=income_shock,
                    rate_shock=rate_shock,
                    collateral_shock=collateral_shock,
                    dti_limit=dti_limit,
                )
            if resolved_mc is None:
                resolved_mc = self.probabilistic_capacity(
                    monthly_income=monthly_income,
                    existing_monthly_debt=existing_monthly_debt,
                    collateral_value=collateral_value,
                    dti_limit=dti_limit,
                    n_simulations=n_simulations,
                    seed=seed,
                )

        rep = KoryxaLoanReport(
            title=resolved_title,
            summary=summary_dict,
            schedule_rows=schedule_rows,
            schedule_sha256=dataframe_sha256(sched),
            lang=lang,
            risk=resolved_risk,
            stress_test=resolved_stress,
            monte_carlo=resolved_mc,
        )
        if output_html is not None:
            rep.to_html(output_html)
        return rep

    def rapport(
        self,
        output_html: str | Path | None = None,
        *,
        title: str | None = None,
        lang: Literal["en", "fr"] = "fr",
        monthly_income: float | None = None,
        existing_monthly_debt: float = 0.0,
        collateral_value: float = 0.0,
        risk: RiskEvaluationResult | None = None,
        stress_test: StressTestResult | None = None,
        monte_carlo: ProbabilisticCapacityResult | None = None,
        income_shock: float = -0.20,
        rate_shock: float = 0.03,
        collateral_shock: float = -0.25,
        dti_limit: float = 0.45,
        n_simulations: int = 5_000,
        seed: int = 42,
    ) -> KoryxaLoanReport:
        """French alias for `report()` (defaults to French localization `lang='fr'`)."""
        return self.report(
            output_html=output_html,
            title=title,
            lang=lang,
            monthly_income=monthly_income,
            existing_monthly_debt=existing_monthly_debt,
            collateral_value=collateral_value,
            risk=risk,
            stress_test=stress_test,
            monte_carlo=monte_carlo,
            income_shock=income_shock,
            rate_shock=rate_shock,
            collateral_shock=collateral_shock,
            dti_limit=dti_limit,
            n_simulations=n_simulations,
            seed=seed,
        )
