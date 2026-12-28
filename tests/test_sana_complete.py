"""Comprehensive unit, boundary, exception, and Hypothesis property tests for SANA."""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from koryxa import DataTypeError, KoryxaError, Sana


@pytest.mark.parametrize("bad_input", [None, [1, 2, 3], {"a": [1, 2]}, "not a df", 42])
def test_sana_rejects_non_dataframe(bad_input: object) -> None:
    with pytest.raises(DataTypeError) as exc_info:
        Sana(bad_input)  # type: ignore[arg-type]
    assert isinstance(exc_info.value, KoryxaError)
    assert isinstance(exc_info.value, TypeError)


def test_sana_infers_all_four_column_roles() -> None:
    df = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L3"],
            "issue_date": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]),
            "amount": [100.0, 200.0, 300.0],
            "sector": ["Commerce", "Services", "BTP"],
            "is_active": [True, False, True],
        }
    )
    diag = Sana(df).diagnose()
    roles = {c["name"]: c["role"] for c in diag["schema"]}
    assert roles["loan_id"] == "identifier"
    assert roles["issue_date"] == "date"
    assert roles["amount"] == "measure"
    assert roles["sector"] == "dimension"
    assert roles["is_active"] == "dimension"
    assert diag["quality_score"] == 100.0


def test_sana_detects_exact_duplicates_and_clean_preserves_original() -> None:
    df = pd.DataFrame({"id": ["A", "A", "B"], "val": [10.0, 10.0, 20.0]})
    sana = Sana(df)
    diag = sana.diagnose()
    assert diag["exact_duplicate_rows"] == 1
    assert any(p["category"] == "duplicates" for p in diag["proposals"])

    cleaned, actions = sana.clean(drop_exact_duplicates=True)
    assert len(df) == 3  # original untouched
    assert len(cleaned) == 2
    assert len(actions) == 1

    unchanged, no_actions = sana.clean(drop_exact_duplicates=False)
    assert len(unchanged) == 3
    assert no_actions == []

    already_clean, empty_actions = Sana(cleaned).clean(drop_exact_duplicates=True)
    assert len(already_clean) == 2
    assert empty_actions == []


def test_sana_duplicate_keys_ignore_blanks_and_nans() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["C1", "C1", None, "", "   ", "C2"],
            "score": [1, 2, 3, 4, 5, 6],
        }
    )
    diag = Sana(df).diagnose()
    dup_props = [p for p in diag["proposals"] if p["category"] == "duplicate_key"]
    assert len(dup_props) == 1
    assert dup_props[0]["affected_rows"] == 1  # only "C1" duplicated, blanks/None excluded

    miss_props = [p for p in diag["proposals"] if p["category"] == "missing_values"]
    assert len(miss_props) == 1
    assert miss_props[0]["affected_rows"] == 3  # None + "" + "   "
    assert miss_props[0]["severity"] == "high"
    assert miss_props[0]["recommendation"] == "flag_missing"


def test_sana_missing_measure_medium_severity_and_median_recommendation() -> None:
    df = pd.DataFrame({"amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, None]})
    diag = Sana(df).diagnose()
    miss_props = [p for p in diag["proposals"] if p["category"] == "missing_values"]
    assert len(miss_props) == 1
    assert miss_props[0]["severity"] == "medium"
    assert miss_props[0]["recommendation"] == "median_imputation"


def test_sana_constant_column_flagged() -> None:
    df = pd.DataFrame({"const_col": [5, 5, 5, 5], "var_col": [1, 2, 3, 4]})
    diag = Sana(df).diagnose()
    const_props = [p for p in diag["proposals"] if p["category"] == "constant_column"]
    assert len(const_props) == 1
    assert const_props[0]["column"] == "const_col"


def test_sana_outlier_methods_mad_iqr_and_zero_spread() -> None:
    # 1. Standard MAD > 0 with extreme outlier
    df_mad = pd.DataFrame({"m": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 5000.0]})
    p_mad = [p for p in Sana(df_mad).diagnose()["proposals"] if p["category"] == "outliers_mad"]
    assert len(p_mad) == 1 and p_mad[0]["method"] == "mad"

    # 2. MAD == 0, IQR > 0 -> iqr_fallback
    df_iqr = pd.DataFrame({"m": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 100.0]})
    p_iqr = [p for p in Sana(df_iqr).diagnose()["proposals"] if p["category"] == "outliers_mad"]
    assert len(p_iqr) == 1 and p_iqr[0]["method"] == "iqr_fallback"

    # 3. MAD == 0, IQR == 0, constant -> 0 outliers
    df_zero = pd.DataFrame({"m": [0.0] * 10})
    p_zero = [p for p in Sana(df_zero).diagnose()["proposals"] if p["category"] == "outliers_mad"]
    assert len(p_zero) == 0


def test_sana_zero_column_dataframe() -> None:
    diag = Sana(pd.DataFrame(index=[0, 1, 2])).diagnose()
    assert diag["status"] == "empty"
    assert diag["quality_score"] == 0.0


# --- Hypothesis Property-Based Tests ---


@given(
    values=st.lists(
        st.one_of(st.none(), st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)),
        min_size=1,
        max_size=40,
    )
)
@settings(max_examples=35, deadline=None)
def test_property_sana_score_bounded_and_deterministic(values: list[float | None]) -> None:
    df = pd.DataFrame({"metric": values})
    d1 = Sana(df).diagnose()
    d2 = Sana(df).diagnose()
    assert d1 == d2
    assert 0.0 <= d1["quality_score"] <= 100.0
    assert d1["rows"] == len(values)
