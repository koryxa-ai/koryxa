"""Comprehensive unit, boundary, exception, and Hypothesis property tests for VERA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats as scipy_stats

from koryxa import (
    DataTypeError,
    DegenerateStatisticError,
    InsufficientDataError,
    KoryxaReport,
    Merqalor,
    ValidationError,
    Vera,
)


def test_vera_init_from_merqalor_and_type_rejection() -> None:
    v = Vera(Merqalor(10_000, 0.08, 12))
    assert len(v.df) == 12
    assert v.statistiques()["rows"] == 12

    with pytest.raises(DataTypeError):
        Vera([1, 2, 3])  # type: ignore[arg-type]


def test_vera_typed_sha256_covers_bool_index_and_signed_zero() -> None:
    df_pos = pd.DataFrame({"flag": [True, False], "x": [0.0, 1.0]}, index=[0, 1])
    df_neg = pd.DataFrame({"flag": [True, False], "x": [-0.0, 1.0]}, index=[0, 1])
    df_idx = pd.DataFrame({"flag": [True, False], "x": [0.0, 1.0]}, index=[10, 20])
    df_bool = pd.DataFrame({"flag": [False, False], "x": [0.0, 1.0]}, index=[0, 1])

    assert Vera(df_pos).data_sha256 == Vera(df_neg).data_sha256  # -0.0 normalized to +0.0
    assert Vera(df_pos).data_sha256 != Vera(df_idx).data_sha256  # index change changes hash
    assert Vera(df_pos).data_sha256 != Vera(df_bool).data_sha256  # bool change changes hash


def test_vera_analyze_edge_cases_all_nan_single_obs_and_constant_corr() -> None:
    df = pd.DataFrame(
        {
            "all_nan": [float("nan"), float("nan"), float("nan")],
            "one_val": [42.0, float("nan"), float("nan")],
            "const": [5.0, 5.0, 5.0],
            "x": [1.0, 2.0, 3.0],
            "y": [2.0, 4.0, 6.0],
        }
    )
    res = Vera(df).analyze()
    assert res["numeric_stats"]["all_nan"] == {"count": 0}
    assert res["numeric_stats"]["one_val"]["std"] is None
    assert res["numeric_stats"]["const"]["skewness"] is None
    # Only (x, y) should appear in correlations (const and <3-valid pairs skipped)
    assert len(res["top_correlations"]) == 1
    assert res["top_correlations"][0]["col_a"] == "x"
    assert res["top_correlations"][0]["col_b"] == "y"
    assert res["top_correlations"][0]["n_valid"] == 3


def test_vera_anova_and_kruskal_edge_cases_and_excluded_groups() -> None:
    # Fewer than 2 valid groups
    df_small = pd.DataFrame({"v": [1.0, 2.0, 3.0], "g": ["A", "A", "B"]})
    with pytest.raises(InsufficientDataError):
        Vera(df_small).anova("v", "g")
    with pytest.raises(InsufficientDataError):
        Vera(df_small).kruskal("v", "g")

    # Constant values -> DegenerateStatisticError
    df_const = pd.DataFrame({"v": [7.0, 7.0, 7.0, 7.0], "g": ["A", "A", "B", "B"]})
    with pytest.raises(DegenerateStatisticError):
        Vera(df_const).anova("v", "g")
    with pytest.raises(DegenerateStatisticError):
        Vera(df_const).kruskal("v", "g")

    # Zero within-group variance (perfectly separated constant groups -> F = inf)
    df_zero_within = pd.DataFrame({"v": [1.0, 1.0, 5.0, 5.0], "g": ["A", "A", "B", "B"]})
    with pytest.raises(DegenerateStatisticError):
        Vera(df_zero_within).anova("v", "g")

    # Valid with 1 singleton group excluded
    df_excl = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 99.0], "g": ["A", "A", "A", "B", "B", "B", "C"]}
    )
    a = Vera(df_excl).anova("v", "g")
    k = Vera(df_excl).kruskal("v", "g")
    assert a["excluded_groups_count"] == 1
    assert k["excluded_groups_count"] == 1
    assert a["significant_0_05"] is True
    assert k["significant_0_05"] is True


def test_vera_kruskal_degenerate_scipy_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0], "g": ["A", "A", "B", "B"]})
    monkeypatch.setattr(scipy_stats, "kruskal", lambda *args: (float("nan"), float("nan")))
    with pytest.raises(DegenerateStatisticError):
        Vera(df).kruskal("v", "g")


@pytest.mark.parametrize(
    ("p_vals", "method", "alpha"),
    [
        ([], "fdr_bh", 0.05),
        ([0.05], "fdr_bh", 0.0),
        ([0.05], "fdr_bh", 1.0),
        ([0.05], "fdr_bh", float("nan")),
        ([0.05, 1.2], "fdr_bh", 0.05),
        ([0.05], "unknown_method", 0.05),
    ],
)
def test_multiple_testing_validation_errors(
    p_vals: list[float], method: str, alpha: float
) -> None:
    with pytest.raises(ValidationError):
        Vera.multiple_testing(p_vals, method=method, alpha=alpha)


def test_multiple_testing_bonferroni_and_fdr_bh() -> None:
    bonf = Vera.multiple_testing([0.01, 0.04, 0.50], method="bonferroni", alpha=0.05)
    assert bonf["adjusted_p_values"] == [0.03, 0.12, 1.0]
    assert bonf["rejected"] == [True, False, False]

    bh = Vera.multiple_testing([0.005, 0.02, 0.04, 0.50], method="fdr_bh", alpha=0.05)
    assert bh["rejected"] == [True, True, False, False]


def test_evt_validation_insufficient_data_and_special_xi_regimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Too few observations (< 30)
    with pytest.raises(InsufficientDataError):
        Vera(pd.DataFrame({"x": list(range(20))})).extreme_value("x")

    # Too few exceedances strictly above threshold (< 5)
    vals_flat_top = [float(i) for i in range(40)] + [100.0] * 20
    with pytest.raises(InsufficientDataError):
        Vera(pd.DataFrame({"x": vals_flat_top})).extreme_value("x", threshold_quantile=0.90)

    # Empirical exceedance rate <= tail_prob (ties right at quantile)
    vals_tied = [1.0] * 94 + [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    with pytest.raises(ValidationError, match="exceedance rate"):
        Vera(pd.DataFrame({"x": vals_tied})).extreme_value(
            "x", threshold_quantile=0.90, var_quantile=0.92
        )

    # Mock GPD fit: xi == 0 (exponential limit)
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.exponential(100.0, size=500)})
    monkeypatch.setattr(scipy_stats.genpareto, "fit", lambda exc, floc=0.0: (0.0, 0.0, 50.0))
    res_exp = Vera(df).extreme_value("x", threshold_quantile=0.90, var_quantile=0.99)
    assert res_exp["shape_xi"] == 0.0
    assert res_exp["expected_shortfall"] is not None

    # Mock GPD fit: xi >= 1.0 (infinite ES -> None)
    monkeypatch.setattr(scipy_stats.genpareto, "fit", lambda exc, floc=0.0: (1.2, 0.0, 50.0))
    res_heavy = Vera(df).extreme_value("x", threshold_quantile=0.90, var_quantile=0.99)
    assert res_heavy["expected_shortfall"] is None

    # Mock GPD fit: invalid non-positive beta -> DegenerateStatisticError
    monkeypatch.setattr(scipy_stats.genpareto, "fit", lambda exc, floc=0.0: (0.1, 0.0, 0.0))
    with pytest.raises(DegenerateStatisticError):
        Vera(df).extreme_value("x", threshold_quantile=0.90, var_quantile=0.99)


def test_transfer_entropy_validation_and_edge_branches() -> None:
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0] * 20, "y": [3.0, 2.0, 1.0] * 20})
    v = Vera(df)
    with pytest.raises(ValidationError):
        v.transfer_entropy("x", "y", bins=1)
    with pytest.raises(ValidationError):
        v.transfer_entropy("x", "y", bins=True)
    with pytest.raises(ValidationError):
        v.transfer_entropy("x", "y", lag=0)
    with pytest.raises(ValidationError):
        v.transfer_entropy("x", "y", lag=True)
    with pytest.raises(InsufficientDataError):
        Vera(pd.DataFrame({"x": [1, 2, 3, 4], "y": [4, 3, 2, 1]})).transfer_entropy("x", "y")

    # _tie_preserving_bins on constant array directly
    zeros = Vera._tie_preserving_bins(np.array([5.0, 5.0, 5.0]), bins=3)
    assert np.all(zeros == 0)

    # Constant target also returns 0.0 bits
    df_ct = pd.DataFrame({"x": np.arange(50, dtype=float), "y": np.ones(50, dtype=float)})
    assert Vera(df_ct).transfer_entropy("x", "y")["transfer_entropy_bits"] == 0.0


def test_vera_report_without_writing_to_disk(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 3.0, 5.0, 8.0]})
    rep = Vera(df).report()
    assert isinstance(rep, KoryxaReport)
    assert "Verified Analytics Report" in rep.render_html()

    out = tmp_path / "out.html"
    Vera(df).report(out)
    assert out.is_file()


# --- Hypothesis Property-Based Tests ---


@given(
    p_values=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=25,
    )
)
@settings(max_examples=40, deadline=None)
def test_property_fdr_and_bonferroni_dominance(p_values: list[float]) -> None:
    bh = Vera.multiple_testing(p_values, method="fdr_bh", alpha=0.05)
    bonf = Vera.multiple_testing(p_values, method="bonferroni", alpha=0.05)
    for raw, adj_bh, adj_b in zip(
        p_values, bh["adjusted_p_values"], bonf["adjusted_p_values"], strict=True
    ):
        assert raw - 1e-8 <= adj_bh <= 1.0
        assert adj_bh <= adj_b + 1e-8 <= 1.0 + 1e-8


@given(
    vals=st.lists(
        st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=60,
    )
)
@settings(max_examples=25, deadline=None)
def test_property_constant_source_te_is_always_zero(vals: list[float]) -> None:
    df = pd.DataFrame({"const_src": [1.0] * len(vals), "target": vals})
    te = Vera(df).transfer_entropy("const_src", "target", bins=4, lag=1)
    assert te["transfer_entropy_bits"] == 0.0


def test_vera_reference_anova_closed_form_exact() -> None:
    """Verify ANOVA F-statistic and eta-squared against exact hand-computed values."""
    # Group A: [2, 4, 6] (mean 4, SS_w=8); Group B: [8, 10, 12] (mean 10, SS_w=8)
    # Grand mean = 7; SS_b = 3*9 + 3*9 = 54; SS_w = 16; MS_b = 54; MS_w = 4 -> F = 13.5, eta2 = 54/70
    df = pd.DataFrame({"v": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0], "g": ["A", "A", "A", "B", "B", "B"]})
    res = Vera(df).anova("v", "g")
    assert res["f_statistic"] == pytest.approx(13.5, abs=1e-6)
    assert res["eta_squared"] == pytest.approx(54.0 / 70.0, abs=1e-6)


def test_vera_reference_transfer_entropy_fair_binary_shift_is_one_bit() -> None:
    """For i.i.d. fair Bernoulli(0.5) X and Y_t = X_{t-1}, theoretical T(X->Y) = 1.0 bit."""
    rng = np.random.default_rng(2026)
    x = rng.integers(0, 2, size=20_000)
    y = np.roll(x, 1)
    te = Vera(pd.DataFrame({"x": x, "y": y})).transfer_entropy("x", "y", bins=2, lag=1)
    assert te["transfer_entropy_bits"] == pytest.approx(1.0, abs=0.01)


def test_vera_reference_benjamini_hochberg_exact() -> None:
    """Verify BH FDR adjusted p-values against manual step-up formula."""
    # p = [0.001, 0.008, 0.039, 0.041, 0.042] -> raw = [0.005, 0.020, 0.065, 0.05125, 0.042]
    # monotone suffix min -> [0.005, 0.020, 0.042, 0.042, 0.042]
    res = Vera.multiple_testing([0.001, 0.008, 0.039, 0.041, 0.042], method="fdr_bh", alpha=0.05)
    assert res["adjusted_p_values"] == [0.005, 0.02, 0.042, 0.042, 0.042]
    assert res["rejected"] == [True, True, True, True, True]

