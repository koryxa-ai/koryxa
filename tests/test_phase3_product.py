"""Phase 3 — Product Excellence Tests (Advanced SANA 3A & Bilingual Pro Reporting 3B)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from koryxa import (
    DataTypeError,
    InsufficientDataError,
    KoryxaReport,
    Merqalor,
    Sana,
    ValidationError,
    Vera,
)
from koryxa.reporting import (
    _svg_calibration_chart,
    _svg_correlation_heatmap,
    _svg_grade_distribution,
    _svg_histogram_and_boxplot,
)

# --- 3A: SANA Score Breakdown ---


def test_sana_score_breakdown_reconciles_quality_score() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["C1", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"],
            "const_flag": ["X"] * 10,
            "amount": [10.0, 10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, None, 5000.0],
        }
    )
    diag = Sana(df).diagnose()
    total_pen = sum(item["penalty"] for item in diag["score_breakdown"])
    expected_score = round(max(0.0, min(100.0, 100.0 - total_pen)), 1)
    assert math.isclose(diag["quality_score"], expected_score, abs_tol=0.11)
    cats = {item["category"] for item in diag["score_breakdown"]}
    assert {"duplicate_key", "missing_values", "constant_column", "outliers_mad"} <= cats


# --- 3A: SANA Declarative Schema Validation ---


def test_sana_validate_schema_passes_and_catches_all_rule_violations() -> None:
    df = pd.DataFrame(
        {
            "loan_id": ["L1", "L2", "L2"],
            "amount": [100.0, -5.0, 2_000.0],
            "grade": ["A", "B", "Z"],
            "active": [True, False, True],
            "created_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
            "note": ["ok", " ", "good"],
        }
    )
    sana = Sana(df)

    # All-pass schema
    ok = sana.validate_schema(
        {
            "active": {"dtype": "bool"},
            "created_date": {"dtype": "date"},
            "note": {"dtype": "string"},
            "optional_col": {"required": False},
        }
    )
    assert ok["passed"] is True
    assert ok["n_violations"] == 0

    # Multi-violation schema
    bad = sana.validate_schema(
        {
            "missing_req": {"required": True},
            "loan_id": {"dtype": "numeric", "unique": True},
            "amount": {"dtype": "numeric", "min_value": 0.0, "max_value": 1_000.0},
            "grade": {"allowed_values": ["A", "B", "C", "D", "E"]},
            "note": {"nullable": False},
        }
    )
    assert bad["passed"] is False
    violated_rules = {(v["column"], v["rule"]) for v in bad["violations"]}
    assert ("missing_req", "required") in violated_rules
    assert ("loan_id", "dtype") in violated_rules
    assert ("loan_id", "unique") in violated_rules
    assert ("amount", "min_value") in violated_rules
    assert ("amount", "max_value") in violated_rules
    assert ("grade", "allowed_values") in violated_rules
    assert ("note", "nullable") in violated_rules

    with pytest.raises(ValidationError):
        sana.validate_schema({})
    with pytest.raises(ValidationError, match="Unknown schema rule"):
        sana.validate_schema({"amount": {"unknown_key": 123}})


# --- 3A: SANA Multi-Column Business Constraints ---


def test_sana_check_constraints_expressions_callables_and_errors() -> None:
    df = pd.DataFrame(
        {
            "ead": [1000.0, 500.0, 200.0],
            "el": [50.0, 600.0, 20.0],
            "rate": [0.08, 0.08, 0.10],
            "zero": [0.0, 0.0, 0.0],
        }
    )
    sana = Sana(df)
    res = sana.check_constraints(
        {
            "el_le_ead": "el <= ead",
            "ead_pos": "ead > 0",
            "rate_lt_1": "rate < 1.0",
            "ead_ge_el": "ead >= el",
            "zero_eq": "zero == 0",
            "rate_ne_0": "rate != 0",
            "custom_ratio": lambda d: (d["el"] / d["ead"]) <= 0.20,
        }
    )
    assert res["passed"] is False
    assert res["n_rules"] == 7
    by_name = {r["name"]: r for r in res["results"]}
    assert by_name["el_le_ead"]["failed_rows"] == 1
    assert by_name["ead_pos"]["passed"] is True
    assert by_name["zero_eq"]["passed"] is True
    assert by_name["custom_ratio"]["failed_rows"] == 1

    with pytest.raises(ValidationError):
        sana.check_constraints({})
    with pytest.raises(ValidationError, match="Unsupported constraint"):
        sana.check_constraints({"bad": "__import__('os').system('echo hi')"})
    with pytest.raises(ValidationError, match="not found"):
        sana.check_constraints({"missing_col": "nope > 0"})
    with pytest.raises(ValidationError, match="Unknown column"):
        sana.check_constraints({"bad_rhs": "ead > nonexistent_col"})
    with pytest.raises(ValidationError, match="boolean Series"):
        sana.check_constraints({"bad_len": lambda d: pd.Series([True])})
    with pytest.raises(DataTypeError):
        sana.check_constraints({"bad_type": 123})  # type: ignore[dict-item]


# --- 3A: SANA Fuzzy Near-Duplicates ---


def test_sana_find_near_duplicates() -> None:
    df = pd.DataFrame(
        {
            "client_name": [
                "Koryxa Togo SARL",
                "koryxa  togo sarl ",  # normalized identical, different raw
                "Koryxa Togo SARLs",  # typo near-duplicate
                "Koryxa Togo SARL",  # exact raw duplicate -> excluded
                "Banque Atlantique",
                None,
                "   ",
            ]
        }
    )
    sana = Sana(df)
    res = sana.find_near_duplicates("client_name", threshold=0.85)
    assert res["matches_count"] >= 2
    assert res["matches"][0]["similarity"] == 1.0
    assert all(m["value_a"] != m["value_b"] for m in res["matches"])

    with pytest.raises(ValidationError):
        sana.find_near_duplicates("missing")
    with pytest.raises(ValidationError):
        sana.find_near_duplicates("client_name", threshold=0.30)
    with pytest.raises(ValidationError):
        sana.find_near_duplicates("client_name", max_rows=1)


# --- 3A: SANA Statistical Drift Detection (PSI + KS / TVD) ---


def test_sana_detect_drift_numeric_categorical_and_errors() -> None:
    rng = np.random.default_rng(2026)
    ref = pd.DataFrame(
        {
            "income": rng.normal(500.0, 50.0, size=1_000),
            "sector": rng.choice(["Commerce", "Services", "BTP"], size=1_000, p=[0.5, 0.3, 0.2]),
            "tiny": [1.0] * 1_000,
        }
    )
    # Identical distribution -> no drift
    same = Sana(ref.copy()).detect_drift(ref)
    assert same["drifted_columns"] == []
    assert same["max_psi"] < 0.01

    # Shifted distribution -> significant drift on both income and sector
    cur = pd.DataFrame(
        {
            "income": rng.normal(700.0, 50.0, size=1_000),
            "sector": rng.choice(["Commerce", "Services", "BTP"], size=1_000, p=[0.1, 0.2, 0.7]),
            "tiny": [1.0] * 1_000,
        }
    )
    shifted = Sana(cur).detect_drift(ref, columns=["income", "sector"], psi_bins=10)
    assert set(shifted["drifted_columns"]) == {"income", "sector"}
    by_col = {c["column"]: c for c in shifted["columns"]}
    assert by_col["income"]["severity"] == "significant"
    assert by_col["income"]["ks_p_value"] < 0.001
    assert by_col["sector"]["severity"] == "significant"
    assert by_col["sector"]["tvd"] > 0.3

    with pytest.raises(DataTypeError):
        Sana(cur).detect_drift([1, 2, 3])  # type: ignore[arg-type]
    with pytest.raises(InsufficientDataError):
        Sana(cur).detect_drift(pd.DataFrame())
    with pytest.raises(ValidationError):
        Sana(cur).detect_drift(ref, psi_bins=1)
    with pytest.raises(ValidationError):
        Sana(cur).detect_drift(ref, columns=["nonexistent"])
    with pytest.raises(ValidationError):
        Sana(pd.DataFrame({"z": [1, 2]})).detect_drift(ref)


# --- 3A: SANA Auditable Cleaning ---


def test_sana_clean_with_audit_sha256_and_actions() -> None:
    df = pd.DataFrame(
        {
            "name": [" Alice ", "Alice", "Bob"],
            "amount": [100.0, 100.0, None],
        }
    )
    cleaned, audit = Sana(df).clean_with_audit(
        drop_exact_duplicates=True, trim_strings=True, impute_numeric_median=True
    )
    assert audit["rows_before"] == 3
    assert audit["rows_after"] == 2  # after trimming " Alice " -> "Alice", row 1 becomes duplicate!
    assert audit["before_sha256"] != audit["after_sha256"]
    action_names = [a["action"] for a in audit["actions"]]
    assert action_names == ["trim_strings", "drop_exact_duplicates", "impute_numeric_median"]
    assert cleaned["amount"].isna().sum() == 0
    assert len(df) == 3  # original untouched


# --- 3B: Bilingual Professional Reporting & Rich SVGs ---


def test_bilingual_pro_report_en_fr_with_all_analytical_sections(tmp_path: Path) -> None:
    cohort = Merqalor.generate_synthetic_cohort(n=400, seed=2026)
    rng = np.random.default_rng(2026)
    y_def = (rng.random(len(cohort)) < cohort["pd"].to_numpy()).astype(int)

    v = Vera(cohort)
    anova = v.anova("expected_loss", "sector")
    kruskal = v.kruskal("expected_loss", "sector")
    evt = v.extreme_value("expected_loss", threshold_quantile=0.90)
    boot = v.bootstrap_ci("expected_loss", statistic="mean", n_resamples=300)
    port_risk = Merqalor.simulate_portfolio_risk(cohort.head(100), n_simulations=500, seed=2026)
    pd_val = Merqalor.validate_pd_model(y_def, cohort["pd"], n_bins=8)
    drift = Sana(cohort).detect_drift(cohort, columns=["capital", "sector"])

    # English report
    v.report(
        tmp_path / "pro_en.html",
        lang="en",
        anova=anova,
        kruskal=kruskal,
        evt=evt,
        bootstrap=boot,
        portfolio_risk=port_risk,
        pd_validation=pd_val,
        drift=drift,
    )
    html_en = (tmp_path / "pro_en.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in html_en
    assert "Credit Risk Grade Distribution" in html_en
    assert "Correlated Portfolio Credit Risk" in html_en
    assert "PD Model Validation" in html_en
    assert "Statistical Data Drift" in html_en
    assert "<polyline" in html_en  # calibration curve SVG

    # French report via visualiser()
    rep_fr = v.visualiser(
        tmp_path / "pro_fr.html",
        anova=anova,
        kruskal=kruskal,
        evt=evt,
        bootstrap=boot,
        portfolio_risk=port_risk,
        pd_validation=pd_val,
        drift=drift,
    )
    html_fr = (tmp_path / "pro_fr.html").read_text(encoding="utf-8")
    assert '<html lang="fr">' in html_fr
    assert "Distribution des classes de risque crédit" in html_fr
    assert "Risque de portefeuille corrélé" in html_fr
    assert "Validation du modèle PD" in html_fr
    assert "Dérive statistique des données" in html_fr
    # Strict JSON check with all attached analytics
    jf = rep_fr.to_json(tmp_path / "pro_fr.json")
    parsed = json.loads(jf.read_text(encoding="utf-8"))
    assert parsed["lang"] == "fr"
    assert "portfolio_risk" in parsed and "pd_validation" in parsed and "drift" in parsed

    # Edge cases on SVG helpers and invalid language
    assert _svg_histogram_and_boxplot([1.0, 2.0], "short") == ""
    assert _svg_histogram_and_boxplot([5.0] * 10, "const") == ""
    assert _svg_correlation_heatmap(None) == ""
    assert _svg_correlation_heatmap({"variables": ["a", "b"], "matrix": [[1.0, None], [None, 1.0]]}) != ""
    assert _svg_grade_distribution({}) == ""
    assert _svg_calibration_chart([], {"pred_pd": "x", "obs_dr": "y"}) == ""
    with pytest.raises(ValidationError):
        v.report(lang="es")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        KoryxaReport(title="Bad", sana_diagnosis={}, vera_analysis={}, lang="de")  # type: ignore[arg-type]


# --- Codex Phase 3 Counterexample Regression Tests (P1–P8) ---


def test_p1_constraints_reject_string_masks_misaligned_index_and_nan_not_equal() -> None:
    df = pd.DataFrame({"x": [1.0, float("nan"), 2.0, 3.0]}, index=[10, 20, 30, 40])
    sana = Sana(df)

    # NaN != 0 must FAIL the NaN row (1 failed row, not 0!)
    res = sana.check_constraints({"x_ne_0": "x != 0"})
    assert res["passed"] is False
    assert res["results"][0]["failed_rows"] == 1

    # String "False" series must raise ValidationError (never truthy-cast to True)
    with pytest.raises(ValidationError, match="strictly boolean"):
        sana.check_constraints({"str_mask": lambda d: pd.Series(["False"] * len(d), index=d.index)})

    # Misaligned index must raise ValidationError
    with pytest.raises(ValidationError, match="misaligned index"):
        sana.check_constraints({"bad_idx": lambda d: pd.Series([True] * len(d), index=[0, 1, 2, 3])})


def test_p2_near_duplicates_exact_sequence_matcher_upper_bound() -> None:
    df = pd.DataFrame({"name": ["Martin", "Martins", "Alice"]})
    res = Sana(df).find_near_duplicates("name", threshold=0.90)
    assert res["matches_count"] == 1
    assert res["matches"][0]["value_a"] == "Martin"
    assert res["matches"][0]["value_b"] == "Martins"
    assert res["matches"][0]["similarity"] == pytest.approx(12.0 / 13.0, abs=1e-4)


def test_p3_drift_detects_complete_shift_on_constant_reference() -> None:
    ref = pd.DataFrame({"x": [1] * 100})
    cur = pd.DataFrame({"x": [2] * 100})
    drift = Sana(cur).detect_drift(ref)
    assert drift["drifted_columns"] == ["x"]
    assert drift["columns"][0]["severity"] == "significant"
    assert drift["columns"][0]["psi"] > 0.25
    assert drift["columns"][0]["ks_statistic"] == 1.0


def test_p4_hashing_preserves_64bit_int_precision_and_rejects_delimiter_collisions() -> None:
    # Consecutive 64-bit ints above 2^53 (indistinguishable in float64)
    h1 = Vera(pd.DataFrame({"id": np.array([9_007_199_254_740_992], dtype=np.int64)})).data_sha256
    h2 = Vera(pd.DataFrame({"id": np.array([9_007_199_254_740_993], dtype=np.int64)})).data_sha256
    assert h1 != h2

    # Unsigned 64-bit ints
    hu1 = Vera(pd.DataFrame({"u": np.array([2**63 + 1], dtype=np.uint64)})).data_sha256
    hu2 = Vera(pd.DataFrame({"u": np.array([2**63 + 2], dtype=np.uint64)})).data_sha256
    assert hu1 != hu2

    # Embedded \x1f delimiter cannot cause collisions
    hs1 = Vera(pd.DataFrame({"s": ["a\x1fb", "c"]})).data_sha256
    hs2 = Vera(pd.DataFrame({"s": ["a", "b\x1fc"]})).data_sha256
    assert hs1 != hs2

    # Mixed object column distinguishes int 1 from str "1" and handles None
    ho1 = Vera(pd.DataFrame({"m": pd.Series([1, "x", None], dtype=object)})).data_sha256
    ho2 = Vera(pd.DataFrame({"m": pd.Series(["1", "x", None], dtype=object)})).data_sha256
    assert ho1 != ho2


def test_p5_p6_p7_p8_heatmap_fidelity_pure_french_evt_label_and_chart_sha(tmp_path: Path) -> None:
    cohort = Merqalor.generate_synthetic_cohort(n=500, seed=2026)
    v = Vera(cohort)
    analysis = v.analyze()

    # P5: Full correlation matrix matches pandas cell-by-cell (zero fake 0.00s)
    cm = analysis["correlation_matrix"]
    pd_corr = cohort[cm["variables"]].corr(method="pearson")
    for i, va in enumerate(cm["variables"]):
        for j, vb in enumerate(cm["variables"]):
            val = cm["matrix"][i][j]
            assert val is not None
            assert math.isclose(val, float(pd_corr.loc[va, vb]), abs_tol=1e-5)

    # P6: visualiser(lang="en") gets English default title; French report has zero raw English/tech tokens
    rep_en_via_vis = v.visualiser(lang="en")
    assert rep_en_via_vis.title == "KORYXA — Verified Analytics Report"

    evt = v.extreme_value("expected_loss", threshold_quantile=0.90)
    boot = v.bootstrap_ci("expected_loss", statistic="mean", n_resamples=250)
    pr = Merqalor.simulate_portfolio_risk(cohort.head(100), n_simulations=400, seed=2026)
    drift = Sana(cohort).detect_drift(cohort, columns=["capital", "sector"])

    rep_fr = v.visualiser(
        tmp_path / "fr_clean.html",
        evt=evt,
        bootstrap=boot,
        portfolio_risk=pr,
        drift=drift,
    )
    html_fr = (tmp_path / "fr_clean.html").read_text(encoding="utf-8")
    for forbidden in (
        "Unexpected Loss (UL)",
        "Economic Capital",
        "outliers_mad",
        "winsorize_or_review_extremes",
        "<td>numeric</td>",
        "<td>categorical</td>",
        "(mean)",
    ):
        assert forbidden not in html_fr

    # P7: EVT panel uses "Seuil POT (u)" rather than "Perte attendue (EL)"
    assert "Seuil POT (u)" in html_fr
    assert "Perte inattendue (UL)" in html_fr
    assert "Capital économique" in html_fr

    # P8: chart_summaries included in JSON and covered by report_sha256
    d1 = rep_fr.to_dict()
    assert "chart_summaries" in d1 and len(d1["chart_summaries"]) == 2
    sha1 = d1["report_sha256"]
    assert rep_fr.chart_summaries is not None
    rep_fr.chart_summaries[0]["median"] += 1.0
    sha2 = rep_fr.to_dict()["report_sha256"]
    assert sha1 != sha2

