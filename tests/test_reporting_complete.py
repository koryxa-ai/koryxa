"""Comprehensive unit, edge-case, and cross-platform PDF export tests for reporting."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from koryxa import ExportError, KoryxaError, KoryxaLoanReport, KoryxaReport, Merqalor, ValidationError
from koryxa.reporting import (
    _find_headless_browser,
    _sanitize_json,
    _svg_amortization_curve,
    _svg_bar_chart,
)


def test_sanitize_json_recursively_cleans_non_finite_values() -> None:
    raw = {
        "ok": 1.5,
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "nested": [1.0, float("nan"), (float("inf"), "txt")],
    }
    cleaned = _sanitize_json(raw)
    assert cleaned == {
        "ok": 1.5,
        "nan": None,
        "inf": None,
        "ninf": None,
        "nested": [1.0, None, [None, "txt"]],
    }
    dumped = json.dumps(cleaned, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped


def test_svg_bar_chart_empty_zero_and_mixed_signs() -> None:
    assert _svg_bar_chart([]) == ""
    svg_zero = _svg_bar_chart([("zero_col", 0.0)])
    assert "<svg" in svg_zero and "#0d9488" in svg_zero

    svg_mixed = _svg_bar_chart([("neg", -120.5), ("pos", 240.0)])
    assert "#dc2626" in svg_mixed
    assert "#0d9488" in svg_mixed
    assert "−120.50" in svg_mixed


def test_report_handles_zero_count_column_and_repr_html() -> None:
    rep = KoryxaReport(
        title="Edge <Report>",
        sana_diagnosis={"quality_score": 80.0, "missing_cells": 2, "proposals": []},
        vera_analysis={
            "rows": 3,
            "columns": 2,
            "data_sha256": "abc123",
            "numeric_stats": {
                "empty_col": {"count": 0},
                "single_col": {
                    "count": 1,
                    "mean": 10.0,
                    "median": 10.0,
                    "std": None,
                    "mad": 0.0,
                    "outliers_mad": 0,
                },
            },
            "top_correlations": [
                {"col_a": "a", "col_b": "b", "n_valid": 3, "pearson_r": 0.9, "spearman_rho": None}
            ],
        },
    )
    html = rep.render_html()
    assert rep._repr_html_() == html
    assert "Edge &lt;Report&gt;" in html  # HTML-escaped title
    assert "empty_col" not in html
    assert "single_col" in html


def test_find_headless_browser_windows_mac_linux_and_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Windows env path hit
    fake_win = tmp_path / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    fake_win.parent.mkdir(parents=True)
    fake_win.write_text("bin", encoding="utf-8")
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path))
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert _find_headless_browser() == fake_win

    # 2. Linux shutil.which hit when Windows/macOS paths absent
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/chromium" if cmd == "chromium" else None)
    assert _find_headless_browser() == Path("/usr/bin/chromium")

    # 3. macOS path hit
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda self: str(self).replace("\\", "/").endswith("Google Chrome"),
    )
    found_mac = _find_headless_browser()
    assert found_mac is not None and "Google Chrome" in str(found_mac)

    # 4. No browser anywhere -> None
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setattr(shutil, "which", lambda cmd: None)
    assert _find_headless_browser() is None


def test_to_pdf_missing_browser_raises_export_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("koryxa.reporting._find_headless_browser", lambda: None)
    rep = KoryxaReport(title="PDF Test", sana_diagnosis={}, vera_analysis={})
    with pytest.raises(ExportError, match="No local Edge/Chrome") as exc_info:
        rep.to_pdf(tmp_path / "out.pdf")
    assert isinstance(exc_info.value, KoryxaError)
    assert isinstance(exc_info.value, RuntimeError)


def test_to_pdf_incomplete_file_raises_export_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("koryxa.reporting._find_headless_browser", lambda: Path("fake-chrome"))
    out = tmp_path / "broken.pdf"

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out.write_bytes(b"%PDF-1.4 truncated")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    rep = KoryxaReport(title="Broken PDF", sana_diagnosis={}, vera_analysis={})
    with pytest.raises(ExportError, match="incomplete"):
        rep.to_pdf(out)


def test_to_pdf_valid_mock_and_optional_real_browser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rep = KoryxaReport(
        title="Valid PDF Test",
        sana_diagnosis={"quality_score": 100.0, "missing_cells": 0, "proposals": []},
        vera_analysis={"rows": 2, "columns": 1, "data_sha256": "0" * 64, "numeric_stats": {}},
    )

    # Mock valid PDF path
    out_mock = tmp_path / "mock.pdf"

    def _fake_valid_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_mock.write_bytes(b"%PDF-1.4\nbody\n%%EOF\n")
        return subprocess.CompletedProcess(cmd, 0)

    with monkeypatch.context() as mp:
        mp.setattr("koryxa.reporting._find_headless_browser", lambda: Path("fake-chrome"))
        mp.setattr(subprocess, "run", _fake_valid_run)
        result = rep.to_pdf(out_mock)
        assert result == out_mock and out_mock.is_file()

    # Also test real headless PDF if browser is available in CI/local host
    if _find_headless_browser() is not None and os.environ.get("KORYXA_SKIP_REAL_PDF") != "1":
        out_real = tmp_path / "real.pdf"
        res_real = rep.to_pdf(out_real)
        assert res_real == out_real
        raw = out_real.read_bytes()
        assert raw.startswith(b"%PDF-") and b"%%EOF" in raw[-1024:]


def test_merqalor_loan_report_bilingual_full_and_structuring_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loan = Merqalor(capital=5_000_000, annual_rate=0.08, duration_months=36, currency="XOF")

    # 1. Full French dossier via rapport() with auto-computed risk, stress_test, and monte_carlo
    fr_html_path = tmp_path / "dossier_fr.html"
    fr_json_path = tmp_path / "dossier_fr.json"
    rep_fr = loan.rapport(
        fr_html_path,
        monthly_income=600_000,
        existing_monthly_debt=25_000,
        collateral_value=4_000_000,
        n_simulations=500,
        seed=7,
    )
    assert isinstance(rep_fr, KoryxaLoanReport)
    assert fr_html_path.is_file()
    rep_fr.to_json(fr_json_path)
    fr_data = json.loads(fr_json_path.read_text(encoding="utf-8"))
    assert fr_data["engine"] == "MERQALOR"
    assert fr_data["lang"] == "fr"
    assert len(fr_data["schedule_preview"]) == 12
    assert len(fr_data["schedule_sha256"]) == 64
    assert len(fr_data["report_sha256"]) == 64
    assert "risk" in fr_data and "stress_test" in fr_data and "monte_carlo" in fr_data

    html_fr = fr_html_path.read_text(encoding="utf-8")
    assert rep_fr._repr_html_() == html_fr
    assert '<html lang="fr">' in html_fr
    assert "Structuration du prêt" in html_fr
    assert "Test de résistance combiné" in html_fr
    assert "Analyse stochastique de capacité" in html_fr
    assert "échéances intermédiaires masquées" in html_fr
    assert "Classe de risque" in html_fr
    # Zero English label leakage in French loan dossier
    for eng in (
        "Financed Capital",
        "Monthly Payment",
        "Within DTI limit",
        "DTI limit breached",
        "Remaining Principal Balance",
    ):
        assert eng not in html_fr

    # 2. Full English dossier with stressed DTI breach & negative rate adequacy
    tight_loan = Merqalor(capital=8_000_000, annual_rate=0.04, duration_months=24, currency="XOF")
    rep_en = tight_loan.report(
        monthly_income=450_000,
        collateral_value=0.0,
        income_shock=-0.35,
        rate_shock=0.05,
        n_simulations=300,
        seed=11,
        lang="en",
    )
    html_en = rep_en.render_html()
    assert '<html lang="en">' in html_en
    assert "Financed Capital" in html_en
    assert "DTI limit breached" in html_en
    assert "Combined Deterministic Stress-Test" in html_en
    assert "Stochastic Monte-Carlo Capacity Analysis" in html_en

    # 3. Structuring-only short loan (<= 12 months, zero interest, no ellipsis)
    zero_loan = Merqalor(capital=1_200_000, annual_rate=0.0, duration_months=6, currency="EUR")
    rep_short = zero_loan.report(lang="en")
    short_dict = rep_short.to_dict()
    assert "risk" not in short_dict
    assert "stress_test" not in short_dict
    assert "monte_carlo" not in short_dict
    assert len(short_dict["schedule_preview"]) == 6
    short_html = rep_short.render_html()
    assert "Total Repaid" in short_html
    assert "intermediate installments omitted" not in short_html

    # 4. Precomputed results passed explicitly with monthly_income also set (no recomputation branch)
    pre_risk = loan.evaluate_risk(monthly_income=600_000, collateral_value=4_000_000)
    pre_stress = loan.stress_test(monthly_income=600_000, collateral_value=4_000_000)
    pre_mc = loan.probabilistic_capacity(
        monthly_income=600_000, collateral_value=4_000_000, n_simulations=200, seed=5
    )
    rep_pre = loan.report(
        monthly_income=600_000,
        risk=pre_risk,
        stress_test=pre_stress,
        monte_carlo=pre_mc,
        lang="en",
    )
    assert rep_pre.to_dict()["risk"] == pre_risk
    assert rep_pre.to_dict()["stress_test"] == pre_stress
    assert rep_pre.to_dict()["monte_carlo"] == pre_mc

    # 5. Mock PDF export & validation edge cases
    pdf_out = tmp_path / "loan.pdf"

    def _fake_pdf_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pdf_out.write_bytes(b"%PDF-1.4\nloan\n%%EOF\n")
        return subprocess.CompletedProcess(cmd, 0)

    with monkeypatch.context() as mp:
        mp.setattr("koryxa.reporting._find_headless_browser", lambda: Path("fake-chrome"))
        mp.setattr(subprocess, "run", _fake_pdf_run)
        assert rep_fr.to_pdf(pdf_out) == pdf_out

    assert _svg_amortization_curve([], short_dict["summary"], "en") == ""
    with pytest.raises(ValidationError, match="lang"):
        loan.report(lang="es")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="lang"):
        KoryxaLoanReport(
            title="Invalid",
            summary=short_dict["summary"],
            schedule_rows=[],
            schedule_sha256="0" * 64,
            lang="de",  # type: ignore[arg-type]
        )
