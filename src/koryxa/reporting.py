"""Bilingual (EN/FR) standalone HTML (A4 print-ready + SVG), strict JSON, and optional PDF reporting."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from koryxa.exceptions import ExportError, ValidationError
from koryxa.types import (
    AnovaResult,
    BootstrapCiResult,
    CalibrationBin,
    CorrelationMatrix,
    DistributionSummary,
    DriftReportResult,
    EvtDiagnosticsResult,
    EvtResult,
    KruskalResult,
    LoanReportDict,
    LoanSchedulePoint,
    LoanSummaryDict,
    PdValidationResult,
    PortfolioRiskResult,
    ProbabilisticCapacityResult,
    ReportDict,
    RiskEvaluationResult,
    SanaDiagnosisResult,
    StressTestResult,
    VeraAnalysisResult,
)

_I18N: dict[Literal["en", "fr"], dict[str, str]] = {
    "en": {
        "subtitle": "Generated deterministically by KORYXA (MERQALOR + SANA + VERA)",
        "rows": "Rows",
        "columns": "Columns",
        "sana_quality": "SANA Quality",
        "missing_cells": "Missing Cells",
        "mean_overview": "Mean Distribution Overview",
        "distributions": "Distributions — Histogram & Boxplot",
        "grade_dist": "Credit Risk Grade Distribution (A–E)",
        "grade_prefix": "Grade",
        "robust_stats": "Robust Quantitative Statistics (VERA)",
        "col_hdr": "Column",
        "count_hdr": "Count",
        "mean_hdr": "Mean",
        "median_hdr": "Median",
        "std_hdr": "Std",
        "mad_hdr": "MAD",
        "outliers_hdr": "MAD Outliers",
        "correlations": "Top Correlations & Full Matrix Heatmap",
        "var_a": "Variable A",
        "var_b": "Variable B",
        "pearson": "Pearson r",
        "spearman": "Spearman ρ",
        "sana_findings": "SANA Data Quality Findings & Score Breakdown",
        "category": "Category",
        "severity": "Severity",
        "recommendation": "Recommendation",
        "penalty": "Penalty",
        "reason": "Reason",
        "hypothesis_tests": "Inferential Tests (ANOVA / Kruskal-Wallis)",
        "test_name": "Test",
        "statistic": "Statistic",
        "p_value": "p-value",
        "effect_size": "Effect Size (η²)",
        "significant": "Significant (α=0.05)",
        "yes": "Yes",
        "no": "No",
        "evt_section": "Extreme Value Theory (EVT / GPD Tail Risk)",
        "portfolio_section": "Correlated Portfolio Credit Risk (Gaussian Copula / Vasicek)",
        "pd_val_section": "PD Model Validation & Calibration Curve",
        "bootstrap_section": "Bootstrap Confidence Interval (Percentile & BCa)",
        "drift_section": "Statistical Data Drift (PSI & KS / TVD)",
        "metric": "Metric",
        "value": "Value",
        "type_hdr": "Type",
        "data_sha": "Data SHA-256",
        "report_sha": "Report JSON SHA-256",
        "pred_pd": "Predicted PD",
        "obs_dr": "Observed Default Rate",
        "el_lbl": "Expected Loss (EL)",
        "ul_lbl": "Unexpected Loss (UL)",
        "ec_lbl": "Economic Capital",
        "evt_threshold_lbl": "POT Threshold (u)",
        "var_lbl": "VaR",
        "es_lbl": "Expected Shortfall (ES)",
        "pct_ci_lbl": "Percentile CI",
        "bca_ci_lbl": "BCa CI",
        "se_lbl": "SE",
        "rho_sim_lbl": "Asset correlation ρ / Simulations",
    },
    "fr": {
        "subtitle": "Généré de manière déterministe par KORYXA (MERQALOR + SANA + VERA)",
        "rows": "Lignes",
        "columns": "Colonnes",
        "sana_quality": "Qualité SANA",
        "missing_cells": "Cellules manquantes",
        "mean_overview": "Vue d'ensemble des moyennes",
        "distributions": "Distributions — Histogramme et boîte à moustaches",
        "grade_dist": "Distribution des classes de risque crédit (A–E)",
        "grade_prefix": "Classe",
        "robust_stats": "Statistiques quantitatives robustes (VERA)",
        "col_hdr": "Colonne",
        "count_hdr": "Effectif",
        "mean_hdr": "Moyenne",
        "median_hdr": "Médiane",
        "std_hdr": "Écart-type",
        "mad_hdr": "MAD",
        "outliers_hdr": "Aberrantes MAD",
        "correlations": "Corrélations principales et matrice complète",
        "var_a": "Variable A",
        "var_b": "Variable B",
        "pearson": "Pearson r",
        "spearman": "Spearman ρ",
        "sana_findings": "Qualité des données SANA et décomposition du score",
        "category": "Catégorie",
        "severity": "Sévérité",
        "recommendation": "Recommandation",
        "penalty": "Pénalité",
        "reason": "Motif",
        "hypothesis_tests": "Tests inférentiels (ANOVA / Kruskal-Wallis)",
        "test_name": "Test",
        "statistic": "Statistique",
        "p_value": "Valeur p",
        "effect_size": "Taille d'effet (η²)",
        "significant": "Significatif (α=0,05)",
        "yes": "Oui",
        "no": "Non",
        "evt_section": "Théorie des valeurs extrêmes (EVT / GPD — Risque de queue)",
        "portfolio_section": "Risque de portefeuille corrélé (Copule gaussienne / Vasicek)",
        "pd_val_section": "Validation du modèle PD et courbe de calibration",
        "bootstrap_section": "Intervalle de confiance Bootstrap (Percentile et BCa)",
        "drift_section": "Dérive statistique des données (PSI et KS / TVD)",
        "metric": "Indicateur",
        "value": "Valeur",
        "type_hdr": "Type",
        "data_sha": "Empreinte SHA-256 des données",
        "report_sha": "Empreinte SHA-256 JSON du rapport",
        "pred_pd": "PD prédite",
        "obs_dr": "Taux de défaut observé",
        "el_lbl": "Perte attendue (EL)",
        "ul_lbl": "Perte inattendue (UL)",
        "ec_lbl": "Capital économique",
        "evt_threshold_lbl": "Seuil POT (u)",
        "var_lbl": "VaR",
        "es_lbl": "Perte extrême (ES)",
        "pct_ci_lbl": "IC Percentile",
        "bca_ci_lbl": "IC BCa",
        "se_lbl": "Erreur std",
        "rho_sim_lbl": "Corrélation d'actifs ρ / Simulations",
    },
}

_TOKEN_I18N: dict[Literal["en", "fr"], dict[str, str]] = {
    "en": {
        "duplicates": "Exact duplicates",
        "duplicate_key": "Duplicate identifier key",
        "missing_values": "Missing values",
        "constant_column": "Constant column",
        "outliers_mad": "Statistical outliers (MAD/IQR)",
        "empty_dataset": "Empty dataset",
        "flag_or_drop_exact_duplicates": "Flag or drop exact duplicates",
        "flag_duplicate_key": "Review duplicate identifier keys",
        "median_imputation": "Apply median imputation",
        "flag_missing": "Flag missing values",
        "review_or_drop_constant": "Review or drop constant column",
        "winsorize_or_review_extremes": "Review or winsorize extreme values",
        "review_zero_spread_extremes": "Review extremes in zero-spread distribution",
        "provide_non_empty_dataset": "Provide a non-empty dataset",
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "none": "None",
        "moderate": "Moderate",
        "significant": "Significant",
        "numeric": "Numeric",
        "categorical": "Categorical",
        "mean": "Mean",
        "median": "Median",
        "std": "Standard deviation",
        "mad": "MAD",
        "iqr": "IQR",
    },
    "fr": {
        "duplicates": "Doublons exacts",
        "duplicate_key": "Clé d'identifiant dupliquée",
        "missing_values": "Valeurs manquantes",
        "constant_column": "Colonne constante",
        "outliers_mad": "Valeurs atypiques (MAD/IQR)",
        "empty_dataset": "Jeu de données vide",
        "flag_or_drop_exact_duplicates": "Signaler ou supprimer les doublons exacts",
        "flag_duplicate_key": "Vérifier les clés d'identifiant dupliquées",
        "median_imputation": "Appliquer une imputation par la médiane",
        "flag_missing": "Signaler les valeurs manquantes",
        "review_or_drop_constant": "Examiner ou retirer la colonne constante",
        "winsorize_or_review_extremes": "Examiner ou winsoriser les valeurs extrêmes",
        "review_zero_spread_extremes": "Examiner les valeurs extrêmes à dispersion nulle",
        "provide_non_empty_dataset": "Fournir un jeu de données non vide",
        "low": "Faible",
        "medium": "Moyenne",
        "high": "Élevée",
        "none": "Aucune",
        "moderate": "Modérée",
        "significant": "Significative",
        "numeric": "Numérique",
        "categorical": "Catégorielle",
        "mean": "Moyenne",
        "median": "Médiane",
        "std": "Écart-type",
        "mad": "MAD",
        "iqr": "IQR",
    },
}


def _tr_token(lang: Literal["en", "fr"], token: str) -> str:
    return _TOKEN_I18N[lang].get(token, token)


def _format_penalty_reason(lang: Literal["en", "fr"], item: Mapping[str, Any]) -> str:
    """Render a fully localized EN/FR score penalty reason from structured reason_code/params."""
    code = str(item.get("reason_code") or "")
    params = item.get("reason_params") or {}
    if lang == "en" or not code:
        return str(item.get("reason", ""))
    col = str(params.get("column", item.get("column", "")))
    cnt = int(params.get("count", 0))
    if code == "empty_dataset":
        return "Le jeu de données ne contient aucune ligne ou aucune colonne."
    if code == "duplicates":
        plural = (
            "lignes strictement dupliquées détectées"
            if cnt > 1
            else "ligne strictement dupliquée détectée"
        )
        return f"{cnt} {plural}."
    if code == "duplicate_key":
        plural = "clés d'identifiant dupliquées" if cnt > 1 else "clé d'identifiant dupliquée"
        return f"{cnt} {plural} dans « {col} »."
    if code == "missing_values":
        pct_str = f"{float(params.get('pct', 0.0)):.1f}".replace(".", ",")
        plural = "cellules manquantes ou vides" if cnt > 1 else "cellule manquante ou vide"
        return f"{cnt} {plural} ({pct_str} %) dans « {col} »."
    if code == "constant_column":
        return f"La colonne « {col} » possède au plus une valeur distincte."
    if code == "outliers_mad":
        method_raw = str(params.get("method", "mad"))
        method_fr = {
            "mad": "la méthode MAD",
            "iqr_fallback": "la méthode IQR de repli",
            "degenerate_zero_spread": "détection à dispersion nulle",
        }.get(method_raw, method_raw)
        plural = "valeurs atypiques détectées" if cnt > 1 else "valeur atypique détectée"
        return f"{cnt} {plural} dans « {col} » par {method_fr}."
    return str(item.get("reason", ""))


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def build_distribution_summary(
    values: Sequence[float] | NDArray[np.float64],
    col_name: str,
    *,
    n_observations: int | None = None,
    bins: int = 16,
) -> DistributionSummary | None:
    """Compute privacy-preserving aggregated histogram & Tukey boxplot summary for JSON + SVG."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 5:
        return None
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if lo == hi:
        return None
    counts, edges = np.histogram(arr, bins=bins)
    q1, med, q3 = (float(x) for x in np.percentile(arr, [25.0, 50.0, 75.0]))
    iqr = q3 - q1
    w_lo = float(np.min(arr[arr >= q1 - 1.5 * iqr])) if iqr > 0.0 else lo
    w_hi = float(np.max(arr[arr <= q3 + 1.5 * iqr])) if iqr > 0.0 else hi
    return {
        "column": col_name,
        "n_observations": int(n_observations) if n_observations is not None else int(arr.size),
        "sample_size": int(arr.size),
        "min": round(lo, 6),
        "q1": round(q1, 6),
        "median": round(med, 6),
        "q3": round(q3, 6),
        "max": round(hi, 6),
        "whisker_low": round(w_lo, 6),
        "whisker_high": round(w_hi, 6),
        "histogram_edges": [round(float(e), 6) for e in edges],
        "histogram_counts": [int(c) for c in counts],
    }


def _svg_bar_chart(items: list[tuple[str, float]], *, width: int = 680) -> str:
    if not items:
        return ""
    max_val = max((abs(v) for _, v in items), default=1.0) or 1.0
    row_h = 28
    height = len(items) * row_h + 16
    bars: list[str] = []
    for idx, (label, val) in enumerate(items):
        y = 10 + idx * row_h
        bar_w = max(2.0, (abs(val) / max_val) * 300.0)
        color = "#dc2626" if val < 0 else "#0d9488"
        sign_prefix = "−" if val < 0 else ""
        bars.append(
            f'<text x="0" y="{y + 15}" fill="#1e293b" font-size="12" '
            f'font-family="Segoe UI,Arial">{escape(label[:26])}</text>'
            f'<rect x="210" y="{y + 3}" width="{bar_w:.1f}" height="16" rx="4" fill="{color}"/>'
            f'<text x="{218 + bar_w:.1f}" y="{y + 15}" fill="#334155" font-size="12" '
            f'font-family="Consolas,monospace">{sign_prefix}{abs(val):,.2f}</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="max-width:{width}px;">{"".join(bars)}</svg>'
    )


def _svg_histogram_and_boxplot_from_summary(summary: DistributionSummary, *, width: int = 410) -> str:
    """Render standalone SVG histogram + horizontal Tukey boxplot directly from aggregated summary."""
    counts = summary["histogram_counts"]
    lo, hi = summary["min"], summary["max"]
    if not counts or lo == hi:
        return ""
    max_c = max(counts) or 1
    plot_x, plot_w, hist_y, hist_h = 24.0, width - 48.0, 26.0, 90.0
    bw = plot_w / len(counts)
    parts: list[str] = [
        f'<text x="{plot_x}" y="16" fill="#0f172a" font-size="12" font-weight="600" '
        f'font-family="Segoe UI,Arial">{escape(summary["column"][:34])}</text>'
    ]
    for i, c in enumerate(counts):
        bh = (c / max_c) * hist_h
        x = plot_x + i * bw
        y = hist_y + hist_h - bh
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bw - 2):.1f}" '
            f'height="{bh:.1f}" rx="2" fill="#0d9488" opacity="0.82"/>'
        )

    def _sx(v: float) -> float:
        return plot_x + ((v - lo) / (hi - lo)) * plot_w

    by = hist_y + hist_h + 22.0
    parts.append(
        f'<line x1="{_sx(summary["whisker_low"]):.1f}" y1="{by:.1f}" '
        f'x2="{_sx(summary["whisker_high"]):.1f}" y2="{by:.1f}" stroke="#475569" stroke-width="1.5"/>'
        f'<rect x="{_sx(summary["q1"]):.1f}" y="{by - 8:.1f}" '
        f'width="{max(2.0, _sx(summary["q3"]) - _sx(summary["q1"])):.1f}" '
        f'height="16" rx="2" fill="#e2e8f0" stroke="#0f172a" stroke-width="1.2"/>'
        f'<line x1="{_sx(summary["median"]):.1f}" y1="{by - 8:.1f}" '
        f'x2="{_sx(summary["median"]):.1f}" y2="{by + 8:.1f}" stroke="#dc2626" stroke-width="2"/>'
        f'<text x="{plot_x}" y="{by + 22:.1f}" fill="#64748b" font-size="10" '
        f'font-family="Consolas,monospace">{lo:,.2f}</text>'
        f'<text x="{plot_x + plot_w:.1f}" y="{by + 22:.1f}" text-anchor="end" fill="#64748b" '
        f'font-size="10" font-family="Consolas,monospace">{hi:,.2f}</text>'
    )
    height = int(by + 30)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="max-width:{width}px; border:1px solid #e2e8f0; border-radius:8px;">'
        f'{"".join(parts)}</svg>'
    )


def _svg_histogram_and_boxplot(values: list[float], col_name: str, *, width: int = 410) -> str:
    """Convenience wrapper building a DistributionSummary and rendering its SVG."""
    summary = build_distribution_summary(values, col_name)
    if summary is None:
        return ""
    return _svg_histogram_and_boxplot_from_summary(summary, width=width)


def _svg_correlation_heatmap(corr_matrix: CorrelationMatrix | dict[str, Any] | None) -> str:
    """Symmetric SVG heatmap rendered from the complete Pearson correlation matrix (never fake zeros)."""
    if not corr_matrix:
        return ""
    vars_list = list(corr_matrix.get("variables") or [])
    matrix = list(corr_matrix.get("matrix") or [])
    k = len(vars_list)
    if k < 2 or len(matrix) != k:
        return ""
    cell = 54
    pad_l = 120
    pad_t = 32
    width = pad_l + k * cell + 12
    height = pad_t + k * cell + 12
    elems: list[str] = []
    for idx, name in enumerate(vars_list):
        short = escape(str(name)[:10])
        elems.append(
            f'<text x="{pad_l + idx * cell + cell / 2:.1f}" y="20" text-anchor="middle" '
            f'fill="#334155" font-size="10" font-family="Segoe UI,Arial">{short}</text>'
            f'<text x="{pad_l - 8}" y="{pad_t + idx * cell + cell / 2 + 4:.1f}" text-anchor="end" '
            f'fill="#334155" font-size="10" font-family="Segoe UI,Arial">{escape(str(name)[:16])}</text>'
        )
    for i in range(k):
        for j in range(k):
            val = matrix[i][j]
            x = pad_l + j * cell
            y = pad_t + i * cell
            if val is None:
                elems.append(
                    f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" rx="4" fill="#e2e8f0"/>'
                    f'<text x="{x + cell / 2 - 1:.1f}" y="{y + cell / 2 + 4:.1f}" text-anchor="middle" '
                    f'fill="#64748b" font-size="10.5" font-family="Consolas,monospace">—</text>'
                )
            else:
                fval = float(val)
                intensity = min(1.0, abs(fval))
                color = "#0d9488" if fval >= 0 else "#dc2626"
                opacity = 0.12 + 0.78 * intensity
                txt_color = "#ffffff" if opacity > 0.55 else "#0f172a"
                elems.append(
                    f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" rx="4" '
                    f'fill="{color}" fill-opacity="{opacity:.2f}"/>'
                    f'<text x="{x + cell / 2 - 1:.1f}" y="{y + cell / 2 + 4:.1f}" text-anchor="middle" '
                    f'fill="{txt_color}" font-size="10.5" font-family="Consolas,monospace">{fval:.2f}</text>'
                )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="max-width:{width}px;">{"".join(elems)}</svg>'
    )


def _svg_grade_distribution(grade_dist: dict[str, int], grade_prefix: str = "Grade") -> str:
    """Color-coded A–E credit risk grade distribution bar chart."""
    if not grade_dist:
        return ""
    palette = {"A": "#059669", "B": "#10b981", "C": "#f59e0b", "D": "#ea580c", "E": "#dc2626"}
    total = sum(grade_dist.values()) or 1
    max_cnt = max(grade_dist.values()) or 1
    row_h = 28
    width = 640
    height = len(grade_dist) * row_h + 16
    bars: list[str] = []
    for idx, (grade, cnt) in enumerate(grade_dist.items()):
        y = 10 + idx * row_h
        bw = max(4.0, (cnt / max_cnt) * 340.0)
        pct = 100.0 * cnt / total
        color = palette.get(grade, "#0d9488")
        bars.append(
            f'<text x="0" y="{y + 15}" fill="#0f172a" font-size="12" font-weight="600" '
            f'font-family="Segoe UI,Arial">{escape(grade_prefix)} {escape(grade)}</text>'
            f'<rect x="96" y="{y + 3}" width="{bw:.1f}" height="16" rx="4" fill="{color}"/>'
            f'<text x="{104 + bw:.1f}" y="{y + 15}" fill="#334155" font-size="12" '
            f'font-family="Consolas,monospace">{cnt:,} ({pct:.1f}%)</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="max-width:{width}px;">{"".join(bars)}</svg>'
    )


def _svg_var_es_panel(
    first_val: float,
    var_val: float,
    es_val: float | None,
    t: dict[str, str],
    *,
    first_label: str | None = None,
) -> str:
    """Horizontal risk-ladder SVG comparing a reference metric (EL or EVT threshold u), VaR, and ES."""
    items: list[tuple[str, float, str]] = [
        (first_label or t["el_lbl"], first_val, "#0d9488"),
        (t["var_lbl"], var_val, "#f59e0b"),
    ]
    if es_val is not None:
        items.append((t["es_lbl"], es_val, "#dc2626"))
    max_v = max((abs(v) for _, v, _ in items), default=1.0) or 1.0
    width, height = 640, len(items) * 30 + 14
    bars: list[str] = []
    for idx, (lbl, val, color) in enumerate(items):
        y = 10 + idx * 30
        bw = max(4.0, (abs(val) / max_v) * 310.0)
        bars.append(
            f'<text x="0" y="{y + 15}" fill="#1e293b" font-size="12" '
            f'font-family="Segoe UI,Arial">{escape(lbl)}</text>'
            f'<rect x="180" y="{y + 3}" width="{bw:.1f}" height="16" rx="4" fill="{color}"/>'
            f'<text x="{188 + bw:.1f}" y="{y + 15}" fill="#334155" font-size="12" '
            f'font-family="Consolas,monospace">{val:,.2f}</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="max-width:{width}px;">{"".join(bars)}</svg>'
    )


def _svg_calibration_chart(bins: list[CalibrationBin], t: dict[str, str]) -> str:
    """SVG calibration plot comparing predicted PD against observed default rate."""
    if not bins:
        return ""
    w, h, pad = 340, 240, 38
    pw, ph = w - 2 * pad, h - 2 * pad
    max_p = max(max(b["mean_predicted_pd"], b["observed_default_rate"]) for b in bins)
    scale = max(0.10, min(1.0, max_p * 1.15))

    def _px(v: float) -> float:
        return pad + (v / scale) * pw

    def _py(v: float) -> float:
        return pad + ph - (v / scale) * ph

    pts = " ".join(f"{_px(b['mean_predicted_pd']):.1f},{_py(b['observed_default_rate']):.1f}" for b in bins)
    dots = "".join(
        f'<circle cx="{_px(b["mean_predicted_pd"]):.1f}" '
        f'cy="{_py(b["observed_default_rate"]):.1f}" r="4" fill="#0d9488"/>'
        for b in bins
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px; border:1px solid #e2e8f0; border-radius:8px;">'
        f'<line x1="{pad}" y1="{pad + ph}" x2="{pad + pw}" y2="{pad}" '
        f'stroke="#94a3b8" stroke-dasharray="4 4" stroke-width="1.2"/>'
        f'<polyline fill="none" stroke="#0d9488" stroke-width="2" points="{pts}"/>'
        f"{dots}"
        f'<text x="{pad + pw / 2:.1f}" y="{h - 8}" text-anchor="middle" fill="#475569" '
        f'font-size="11" font-family="Segoe UI,Arial">{escape(t["pred_pd"])}</text>'
        f'<text x="12" y="{pad + ph / 2:.1f}" text-anchor="middle" fill="#475569" '
        f'font-size="11" font-family="Segoe UI,Arial" '
        f'transform="rotate(-90 12 {pad + ph / 2:.1f})">{escape(t["obs_dr"])}</text>'
        f"</svg>"
    )


def _find_headless_browser() -> Path | None:
    """Cross-platform lookup for headless Chromium/Edge/Chrome (Windows, macOS, Linux)."""
    for env_key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        base = os.environ.get(env_key)
        if not base:
            continue
        for sub in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            candidate = Path(base) / sub
            if candidate.is_file():
                return candidate

    mac_paths = (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    )
    for mp in mac_paths:
        if Path(mp).is_file():
            return Path(mp)

    for cmd in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(cmd)
        if found:
            return Path(found)
    return None


@dataclass
class KoryxaReport:
    """Bilingual (EN/FR) report renderable in HTML, Jupyter (`_repr_html_`), strict JSON, and PDF."""

    title: str
    sana_diagnosis: SanaDiagnosisResult | dict[str, Any]
    vera_analysis: VeraAnalysisResult | dict[str, Any]
    lang: Literal["en", "fr"] = "en"
    anova: AnovaResult | None = None
    kruskal: KruskalResult | None = None
    evt: EvtResult | None = None
    evt_diagnostics: EvtDiagnosticsResult | None = None
    bootstrap: BootstrapCiResult | None = None
    portfolio_risk: PortfolioRiskResult | None = None
    pd_validation: PdValidationResult | None = None
    drift: DriftReportResult | None = None
    grade_distribution: dict[str, int] | None = None
    chart_summaries: list[DistributionSummary] | None = None

    def __post_init__(self) -> None:
        if self.lang not in ("en", "fr"):
            raise ValidationError("lang must be 'en' or 'fr'.")

    def to_dict(self) -> ReportDict:
        raw: dict[str, Any] = {
            "title": self.title,
            "lang": self.lang,
            "sana": self.sana_diagnosis,
            "vera": self.vera_analysis,
        }
        optional_fields: dict[str, Any] = {
            "anova": self.anova,
            "kruskal": self.kruskal,
            "evt": self.evt,
            "evt_diagnostics": self.evt_diagnostics,
            "bootstrap": self.bootstrap,
            "portfolio_risk": self.portfolio_risk,
            "pd_validation": self.pd_validation,
            "drift": self.drift,
            "grade_distribution": self.grade_distribution,
            "chart_summaries": self.chart_summaries,
        }
        for key, val in optional_fields.items():
            if val is not None:
                raw[key] = val

        payload = cast(dict[str, Any], _sanitize_json(raw))
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        payload["report_sha256"] = hashlib.sha256(canonical).hexdigest()
        return cast(ReportDict, payload)

    def render_html(self) -> str:
        t = _I18N[self.lang]
        data = self.to_dict()
        sana = data["sana"]
        vera = data["vera"]
        stats_rows = ""
        chart_items: list[tuple[str, float]] = []

        for col, m in (vera.get("numeric_stats") or {}).items():
            if m.get("count", 0) == 0:
                continue
            chart_items.append((col, float(m["mean"])))
            std_txt = f"{m['std']:,.4f}" if m.get("std") is not None else "—"
            stats_rows += (
                f"<tr><td>{escape(col)}</td><td>{m['count']:,}</td><td>{m['mean']:,.4f}</td>"
                f"<td>{m['median']:,.4f}</td><td>{std_txt}</td><td>{m['mad']:,.4f}</td>"
                f"<td>{m['outliers_mad']}</td></tr>"
            )

        corr_list = list((vera.get("top_correlations") or [])[:8])
        corr_rows = "".join(
            f"<tr><td>{escape(c['col_a'])}</td><td>{escape(c['col_b'])}</td>"
            f"<td>{c.get('n_valid', '—')}</td><td>{c['pearson_r']:.4f}</td>"
            f"<td>{f'{sp:.4f}' if (sp := c.get('spearman_rho')) is not None else '—'}</td></tr>"
            for c in corr_list
        )
        heatmap_svg = _svg_correlation_heatmap(vera.get("correlation_matrix"))

        sana_rows = "".join(
            f"<tr><td>{escape(_tr_token(self.lang, str(p.get('category', ''))))}</td>"
            f"<td>{escape(str(p.get('column', '')))}</td>"
            f"<td>{escape(_tr_token(self.lang, str(p.get('severity', ''))))}</td>"
            f"<td>{p.get('affected_rows', 0):,}</td>"
            f"<td>{escape(_tr_token(self.lang, str(p.get('recommendation', ''))))}</td></tr>"
            for p in (sana.get("proposals") or [])[:12]
        )
        breakdown_rows = "".join(
            f"<tr><td>{escape(_tr_token(self.lang, str(b.get('category', ''))))}</td>"
            f"<td>{escape(str(b.get('column', '')))}</td>"
            f"<td>−{float(b.get('penalty', 0.0)):.2f}</td>"
            f"<td>{escape(_format_penalty_reason(self.lang, b))}</td></tr>"
            for b in (sana.get("score_breakdown") or [])[:12]
        )

        # Optional analytical visual blocks
        extra_sections: list[str] = []

        if self.chart_summaries:
            hists = [_svg_histogram_and_boxplot_from_summary(s) for s in self.chart_summaries[:2]]
            hists = [h for h in hists if h]
            if hists:
                extra_sections.append(
                    f"<h2>{escape(t['distributions'])}</h2>"
                    f'<div class="grid2">{"".join(hists)}</div>'
                )

        if self.grade_distribution:
            extra_sections.append(
                f"<h2>{escape(t['grade_dist'])}</h2>"
                f"{_svg_grade_distribution(self.grade_distribution, grade_prefix=t['grade_prefix'])}"
            )

        if self.anova is not None or self.kruskal is not None:
            test_rows = ""
            if self.anova is not None:
                sig = t["yes"] if self.anova["significant_0_05"] else t["no"]
                test_rows += (
                    f"<tr><td>ANOVA</td><td>F = {self.anova['f_statistic']:.4f}</td>"
                    f"<td>{self.anova['p_value']:.4g}</td>"
                    f"<td>{self.anova['eta_squared']:.4f}</td><td>{sig}</td></tr>"
                )
            if self.kruskal is not None:
                sig = t["yes"] if self.kruskal["significant_0_05"] else t["no"]
                test_rows += (
                    f"<tr><td>Kruskal-Wallis</td><td>H = {self.kruskal['h_statistic']:.4f}</td>"
                    f"<td>{self.kruskal['p_value']:.4g}</td><td>—</td><td>{sig}</td></tr>"
                )
            extra_sections.append(
                f"<h2>{escape(t['hypothesis_tests'])}</h2><table><thead><tr>"
                f"<th>{escape(t['test_name'])}</th><th>{escape(t['statistic'])}</th>"
                f"<th>{escape(t['p_value'])}</th><th>{escape(t['effect_size'])}</th>"
                f"<th>{escape(t['significant'])}</th></tr></thead>"
                f"<tbody>{test_rows}</tbody></table>"
            )

        if self.portfolio_risk is not None:
            pr = self.portfolio_risk
            panel = _svg_var_es_panel(
                pr["analytical_expected_loss"],
                pr["portfolio_var"],
                pr["portfolio_expected_shortfall"],
                t,
                first_label=t["el_lbl"],
            )
            extra_sections.append(
                f"<h2>{escape(t['portfolio_section'])}</h2>{panel}"
                f"<table><thead><tr><th>{escape(t['metric'])}</th><th>{escape(t['value'])}</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>{escape(t['rho_sim_lbl'])}</td>"
                f"<td>{pr['asset_correlation']:.2f} / {pr['n_simulations']:,}</td></tr>"
                f"<tr><td>{escape(t['el_lbl'])}</td><td>{pr['analytical_expected_loss']:,.2f}</td></tr>"
                f"<tr><td>{escape(t['ul_lbl'])}</td><td>{pr['unexpected_loss']:,.2f}</td></tr>"
                f"<tr><td>{escape(t['var_lbl'])} ({pr['var_quantile']:.1%})</td>"
                f"<td>{pr['portfolio_var']:,.2f}</td></tr>"
                f"<tr><td>{escape(t['es_lbl'])}</td><td>{pr['portfolio_expected_shortfall']:,.2f}</td></tr>"
                f"<tr><td>{escape(t['ec_lbl'])}</td><td>{pr['economic_capital']:,.2f}</td></tr>"
                f"</tbody></table>"
            )

        if self.pd_validation is not None:
            pv = self.pd_validation
            cal_svg = _svg_calibration_chart(pv["calibration_bins"], t)
            extra_sections.append(
                f"<h2>{escape(t['pd_val_section'])}</h2>{cal_svg}"
                f"<table><thead><tr><th>{escape(t['metric'])}</th><th>{escape(t['value'])}</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>ROC-AUC / Gini</td><td>{pv['roc_auc']:.4f} / {pv['gini']:.4f}</td></tr>"
                f"<tr><td>KS / Brier / ECE</td>"
                f"<td>{pv['ks_statistic']:.4f} / {pv['brier_score']:.4f} / {pv['ece']:.4f}</td></tr>"
                f"</tbody></table>"
            )

        if self.evt is not None:
            ev = self.evt
            es_txt = f"{ev['expected_shortfall']:,.2f}" if ev["expected_shortfall"] is not None else "—"
            panel = _svg_var_es_panel(
                ev["threshold"],
                ev["var"],
                ev["expected_shortfall"],
                t,
                first_label=t["evt_threshold_lbl"],
            )
            extra_sections.append(
                f"<h2>{escape(t['evt_section'])}</h2>{panel}"
                f"<table><thead><tr><th>{escape(t['metric'])}</th><th>{escape(t['value'])}</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>{escape(t['evt_threshold_lbl'])}</td><td>{ev['threshold']:,.2f}</td></tr>"
                f"<tr><td>ξ / β</td><td>{ev['shape_xi']:.4f} / {ev['scale_beta']:,.2f}</td></tr>"
                f"<tr><td>{escape(t['var_lbl'])} ({ev['var_quantile']:.1%})</td>"
                f"<td>{ev['var']:,.2f}</td></tr>"
                f"<tr><td>{escape(t['es_lbl'])}</td><td>{es_txt}</td></tr>"
                f"</tbody></table>"
            )

        if self.bootstrap is not None:
            bs = self.bootstrap
            stat_lbl = _tr_token(self.lang, bs["statistic"])
            extra_sections.append(
                f"<h2>{escape(t['bootstrap_section'])}</h2>"
                f"<table><thead><tr><th>{escape(t['metric'])}</th><th>{escape(t['value'])}</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>{escape(bs['column'])} ({escape(stat_lbl)})</td>"
                f"<td>{bs['estimate']:,.4f} ({escape(t['se_lbl'])}: {bs['bootstrap_se']:,.4f})</td></tr>"
                f"<tr><td>{escape(t['pct_ci_lbl'])} ({bs['confidence']:.0%})</td>"
                f"<td>[{bs['percentile_ci'][0]:,.4f} ; {bs['percentile_ci'][1]:,.4f}]</td></tr>"
                f"<tr><td>{escape(t['bca_ci_lbl'])} ({bs['confidence']:.0%})</td>"
                f"<td>[{bs['bca_ci'][0]:,.4f} ; {bs['bca_ci'][1]:,.4f}]</td></tr>"
                f"</tbody></table>"
            )

        if self.drift is not None:
            dr_rows = "".join(
                f"<tr><td>{escape(c['column'])}</td>"
                f"<td>{escape(_tr_token(self.lang, c['kind']))}</td>"
                f"<td>{c['psi']:.4f}</td>"
                f"<td>{escape(_tr_token(self.lang, c['severity']))}</td></tr>"
                for c in self.drift["columns"][:12]
            )
            extra_sections.append(
                f"<h2>{escape(t['drift_section'])}</h2>"
                f"<table><thead><tr><th>{escape(t['col_hdr'])}</th><th>{escape(t['type_hdr'])}</th>"
                f"<th>PSI</th><th>{escape(t['severity'])}</th></tr></thead>"
                f"<tbody>{dr_rows}</tbody></table>"
            )

        svg = _svg_bar_chart(chart_items[:8])
        corr_section = (
            f"<h2>{escape(t['correlations'])}</h2>{heatmap_svg}"
            f"<table><thead><tr><th>{escape(t['var_a'])}</th><th>{escape(t['var_b'])}</th>"
            f"<th>N</th><th>{escape(t['pearson'])}</th><th>{escape(t['spearman'])}</th></tr>"
            f"</thead><tbody>{corr_rows}</tbody></table>"
            if corr_rows
            else ""
        )
        sana_section = (
            f"<h2>{escape(t['sana_findings'])}</h2>"
            f"<table><thead><tr><th>{escape(t['category'])}</th><th>{escape(t['col_hdr'])}</th>"
            f"<th>{escape(t['severity'])}</th><th>{escape(t['rows'])}</th>"
            f"<th>{escape(t['recommendation'])}</th></tr></thead><tbody>{sana_rows}</tbody></table>"
            + (
                f"<table><thead><tr><th>{escape(t['category'])}</th><th>{escape(t['col_hdr'])}</th>"
                f"<th>{escape(t['penalty'])}</th><th>{escape(t['reason'])}</th></tr></thead>"
                f"<tbody>{breakdown_rows}</tbody></table>"
                if breakdown_rows
                else ""
            )
            if sana_rows or breakdown_rows
            else ""
        )

        return f"""<!doctype html>
<html lang="{self.lang}">
<head>
<meta charset="utf-8" />
<title>{escape(self.title)}</title>
<style>
@page {{ size: A4; margin: 16mm; }}
body {{
  font-family: 'Segoe UI', system-ui, Arial, sans-serif;
  color: #0f172a; background: #f8fafc; margin: 0; padding: 24px;
}}
.sheet {{
  max-width: 920px; margin: auto; background: #ffffff;
  border: 1px solid #e2e8f0; border-radius: 12px; padding: 28px 32px;
}}
h1 {{ margin: 0 0 6px; font-size: 22px; color: #0f172a; }}
h2 {{
  margin: 22px 0 10px; font-size: 14px; color: #0d9488;
  text-transform: uppercase; letter-spacing: 0.5px;
}}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }}
.grid2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin: 10px 0; }}
.kpi {{ background: #f1f5f9; border-radius: 8px; padding: 12px; }}
.kpi-label {{ font-size: 11px; color: #475569; text-transform: uppercase; }}
.kpi-val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
th, td {{ padding: 7px 9px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #0f172a; color: #ffffff; }}
.proof {{
  margin-top: 22px; padding-top: 12px; border-top: 1px solid #cbd5e1;
  font-family: Consolas, monospace; font-size: 11px; color: #475569; word-break: break-all;
}}
@media print {{ body {{ background: #fff; padding: 0; }} .sheet {{ border: none; padding: 0; }} }}
</style>
</head>
<body>
<div class="sheet">
  <h1>{escape(self.title)}</h1>
  <div style="color:#475569; font-size:13px;">{escape(t['subtitle'])}</div>
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-label">{escape(t['rows'])}</div>
      <div class="kpi-val">{vera.get('rows', 0):,}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">{escape(t['columns'])}</div>
      <div class="kpi-val">{vera.get('columns', 0)}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">{escape(t['sana_quality'])}</div>
      <div class="kpi-val">{sana.get('quality_score', 0)} / 100</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">{escape(t['missing_cells'])}</div>
      <div class="kpi-val">{sana.get('missing_cells', 0):,}</div>
    </div>
  </div>
  <h2>{escape(t['mean_overview'])}</h2>
  {svg}
  <h2>{escape(t['robust_stats'])}</h2>
  <table>
    <thead>
      <tr>
        <th>{escape(t['col_hdr'])}</th><th>{escape(t['count_hdr'])}</th>
        <th>{escape(t['mean_hdr'])}</th><th>{escape(t['median_hdr'])}</th>
        <th>{escape(t['std_hdr'])}</th><th>{escape(t['mad_hdr'])}</th>
        <th>{escape(t['outliers_hdr'])}</th>
      </tr>
    </thead>
    <tbody>{stats_rows}</tbody>
  </table>
  {corr_section}
  {"".join(extra_sections)}
  {sana_section}
  <div class="proof">
    {escape(t['data_sha'])}: {escape(str(vera.get('data_sha256', '')))}<br/>
    {escape(t['report_sha'])}: {escape(str(data['report_sha256']))}
  </div>
</div>
</body>
</html>"""

    def _repr_html_(self) -> str:
        """Jupyter Notebook native HTML rendering."""
        return self.render_html()

    def to_html(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.render_html(), encoding="utf-8")
        return out

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        return out

    def to_pdf(self, path: str | Path) -> Path:
        """Optional A4 PDF export using local headless Chromium/Edge/Chrome."""
        return _export_html_to_pdf(self.render_html(), path)


def _export_html_to_pdf(html_content: str, path: str | Path) -> Path:
    """Shared A4 PDF export using local headless Chromium/Edge/Chrome."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    browser = _find_headless_browser()
    if browser is None:
        raise ExportError(
            "No local Edge/Chrome/Chromium browser found for PDF export. Use to_html() instead."
        )

    with tempfile.TemporaryDirectory() as tmp:
        html_file = Path(tmp) / "report.html"
        profile_dir = Path(tmp) / "profile"
        html_file.write_text(html_content, encoding="utf-8")
        try:
            subprocess.run(
                [
                    str(browser),
                    "--headless",
                    "--disable-gpu",
                    "--disable-background-networking",
                    "--no-first-run",
                    "--no-pdf-header-footer",
                    f"--user-data-dir={profile_dir}",
                    f"--print-to-pdf={out.resolve()}",
                    html_file.resolve().as_uri(),
                ],
                check=True,
                timeout=60,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (subprocess.SubprocessError, OSError) as exc:
            raise ExportError(f"Headless PDF browser execution failed: {exc}") from exc
    if not out.is_file() or b"%%EOF" not in out.read_bytes()[-1024:]:
        raise ExportError(f"PDF export failed or produced an incomplete file: {out}")
    return out


_LOAN_I18N: dict[Literal["en", "fr"], dict[str, str]] = {
    "en": {
        "subtitle": "Quantitative credit dossier — Generated deterministically by KORYXA (MERQALOR)",
        "grade_prefix": "Risk Grade",
        "capital_lbl": "Financed Capital",
        "monthly_pmt_lbl": "Monthly Payment",
        "total_int_lbl": "Total Interest Cost",
        "total_repaid_lbl": "Total Repaid",
        "el_12m_lbl": "12m Expected Loss (EL)",
        "months_unit": "months",
        "annual_rate_short": "annual rate",
        "sec_structuring": "Loan Structuring & Amortization Profile",
        "chart_balance": "Remaining Principal Balance",
        "chart_split": "Principal vs Interest Breakdown",
        "principal_lbl": "Principal",
        "interest_lbl": "Interest",
        "sec_risk": "12-Month Credit Risk & Pricing Profile",
        "metric": "Indicator",
        "value": "Value",
        "dti_lbl": "Debt-to-Income Ratio (DTI)",
        "ltv_lbl": "Loan-to-Value Ratio (LTV)",
        "pd_lbl": "12-Month Probability of Default (PD)",
        "lgd_lbl": "Loss Given Default (LGD)",
        "ead_lbl": "Exposure at Default (EAD)",
        "el_rate_lbl": "12-Month Expected Loss Rate",
        "grade_lbl": "Internal Risk Grade",
        "rbp_lbl": "Risk-Based Pricing Rate (annualized)",
        "adequacy_lbl": "Contract Rate Adequacy",
        "bps_unit": "bps",
        "sec_stress": "Combined Deterministic Stress-Test",
        "shocks_lbl": "Applied shocks",
        "income_shock": "Income",
        "rate_shock": "Rate",
        "collateral_shock": "Collateral",
        "dti_ok": "Within DTI limit",
        "dti_breach": "DTI limit breached",
        "base_col": "Baseline",
        "stressed_col": "Stressed",
        "delta_col": "Change (Δ)",
        "sec_mc": "Stochastic Monte-Carlo Capacity Analysis",
        "survival_lbl": "DTI Survival Probability",
        "breach_lbl": "DTI Breach Probability",
        "sims_lbl": "Simulations / DTI Limit",
        "mean_dti_lbl": "Mean DTI / P95 DTI",
        "mean_el_lbl": "Mean Scenario-Conditional EL",
        "p95_el_lbl": "Scenario-Conditional EL (P95 / P99)",
        "sec_schedule": "Amortization Schedule Summary",
        "month_hdr": "Month",
        "pmt_hdr": "Payment",
        "princ_hdr": "Principal",
        "int_hdr": "Interest",
        "bal_hdr": "Remaining Balance",
        "omitted_rows": "intermediate installments omitted (available in full CSV schedule)",
        "total_row": "Total",
        "sched_sha": "Amortization Schedule SHA-256",
        "report_sha": "Report JSON SHA-256",
    },
    "fr": {
        "subtitle": (
            "Dossier quantitatif de risque crédit — Généré de manière déterministe par KORYXA (MERQALOR)"
        ),
        "grade_prefix": "Classe de risque",
        "capital_lbl": "Capital financé",
        "monthly_pmt_lbl": "Mensualité",
        "total_int_lbl": "Coût total des intérêts",
        "total_repaid_lbl": "Total remboursé",
        "el_12m_lbl": "Perte attendue 12 mois (EL)",
        "months_unit": "mois",
        "annual_rate_short": "taux annuel",
        "sec_structuring": "Structuration du prêt et profil d'amortissement",
        "chart_balance": "Capital restant dû",
        "chart_split": "Répartition Capital vs Intérêts",
        "principal_lbl": "Capital",
        "interest_lbl": "Intérêts",
        "sec_risk": "Profil de risque crédit 12 mois et tarification",
        "metric": "Indicateur",
        "value": "Valeur",
        "dti_lbl": "Taux d'endettement (DTI)",
        "ltv_lbl": "Ratio prêt / garantie (LTV)",
        "pd_lbl": "Probabilité de défaut à 12 mois (PD)",
        "lgd_lbl": "Perte en cas de défaut (LGD)",
        "ead_lbl": "Exposition au défaut (EAD)",
        "el_rate_lbl": "Taux de perte attendue à 12 mois",
        "grade_lbl": "Classe de risque interne",
        "rbp_lbl": "Taux de tarification au risque (annuel)",
        "adequacy_lbl": "Adéquation du taux contractuel",
        "bps_unit": "pb",
        "sec_stress": "Test de résistance combiné (Stress-Test)",
        "shocks_lbl": "Chocs appliqués",
        "income_shock": "Revenu",
        "rate_shock": "Taux",
        "collateral_shock": "Garantie",
        "dti_ok": "Conforme au plafond DTI",
        "dti_breach": "Plafond DTI dépassé",
        "base_col": "Situation de base",
        "stressed_col": "Scénario stressé",
        "delta_col": "Écart (Δ)",
        "sec_mc": "Analyse stochastique de capacité (Monte-Carlo)",
        "survival_lbl": "Probabilité de survie DTI",
        "breach_lbl": "Probabilité de dépassement DTI",
        "sims_lbl": "Simulations / Plafond DTI",
        "mean_dti_lbl": "DTI moyen / DTI P95",
        "mean_el_lbl": "Perte attendue moyenne (scénarios)",
        "p95_el_lbl": "Perte attendue scénarios (P95 / P99)",
        "sec_schedule": "Synthèse de l'échéancier d'amortissement",
        "month_hdr": "Mois",
        "pmt_hdr": "Mensualité",
        "princ_hdr": "Principal",
        "int_hdr": "Intérêts",
        "bal_hdr": "Capital restant",
        "omitted_rows": "échéances intermédiaires masquées (disponibles dans l'échéancier complet)",
        "total_row": "Total",
        "sched_sha": "Empreinte SHA-256 de l'échéancier",
        "report_sha": "Empreinte SHA-256 JSON du rapport",
    },
}

_GRADE_COLORS: dict[str, str] = {
    "A": "#059669",
    "B": "#10b981",
    "C": "#d97706",
    "D": "#ea580c",
    "E": "#dc2626",
}


def _fmt_num(val: float, lang: Literal["en", "fr"], decimals: int = 2) -> str:
    txt = f"{val:,.{decimals}f}"
    if lang == "fr":
        return txt.replace(",", "\u00a0").replace(".", ",")
    return txt


def _fmt_pct(val: float, lang: Literal["en", "fr"], decimals: int = 2, *, signed: bool = False) -> str:
    sign = "+" if signed and val > 0 else ("−" if val < 0 else "")
    num = _fmt_num(abs(val) * 100.0, lang, decimals=decimals)
    return f"{sign}{num}\u00a0%" if lang == "fr" else f"{sign}{num}%"


def _fmt_money(val: float, currency: str, lang: Literal["en", "fr"], *, signed: bool = False) -> str:
    sign = "+" if signed and val > 0 else ("−" if val < 0 else "")
    return f"{sign}{_fmt_num(abs(val), lang, decimals=2)} {currency}"


def _svg_amortization_curve(
    schedule_rows: Sequence[LoanSchedulePoint],
    summary: LoanSummaryDict,
    lang: Literal["en", "fr"],
) -> str:
    """Dual SVG panel: remaining principal balance curve + total principal vs interest split."""
    if not schedule_rows:
        return ""
    t = _LOAN_I18N[lang]
    w, h = 840, 210
    # Left panel: Remaining balance curve
    lx, ly, lw, lh = 56.0, 32.0, 460.0, 140.0
    n_m = len(schedule_rows)
    cap = max(float(summary["capital"]), 1.0)
    coords: list[tuple[float, float]] = [(lx, ly)]
    for pt in schedule_rows:
        px = lx + (pt["month"] / n_m) * lw
        py = ly + (1.0 - max(0.0, min(1.0, pt["remaining_balance"] / cap))) * lh
        coords.append((px, py))
    line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area_pts = f"{lx:.1f},{ly + lh:.1f} {line_pts} {lx + lw:.1f},{ly + lh:.1f}"
    mid_m = max(1, n_m // 2)

    # Right panel: Total Principal vs Total Interest bar split
    rx, ry, rw = 556.0, 44.0, 256.0
    tot_repaid = max(float(summary["total_repaid"]), 1.0)
    princ_ratio = max(0.0, min(1.0, float(summary["capital"]) / tot_repaid))
    int_ratio = max(0.0, min(1.0, float(summary["total_interest"]) / tot_repaid))
    princ_w = max(2.0, princ_ratio * rw)
    int_w = max(2.0, int_ratio * rw) if summary["total_interest"] > 0 else 0.0
    cur = escape(summary["currency"])

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px; border:1px solid #e2e8f0; border-radius:8px; background:#ffffff;">'
        f'<text x="{lx:.0f}" y="20" fill="#0f172a" font-size="12" font-weight="600" '
        f'font-family="Segoe UI,Arial">{escape(t["chart_balance"])}</text>'
        f'<line x1="{lx:.1f}" y1="{ly + lh:.1f}" x2="{lx + lw:.1f}" y2="{ly + lh:.1f}" '
        f'stroke="#cbd5e1" stroke-width="1"/>'
        f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx:.1f}" y2="{ly + lh:.1f}" '
        f'stroke="#cbd5e1" stroke-width="1"/>'
        f'<polygon points="{area_pts}" fill="#0d9488" fill-opacity="0.14"/>'
        f'<polyline fill="none" stroke="#0d9488" stroke-width="2.4" points="{line_pts}"/>'
        f'<text x="{lx - 6:.1f}" y="{ly + 4:.1f}" text-anchor="end" fill="#64748b" '
        f'font-size="10" font-family="Consolas,monospace">100%</text>'
        f'<text x="{lx - 6:.1f}" y="{ly + lh / 2 + 4:.1f}" text-anchor="end" fill="#64748b" '
        f'font-size="10" font-family="Consolas,monospace">50%</text>'
        f'<text x="{lx - 6:.1f}" y="{ly + lh + 4:.1f}" text-anchor="end" fill="#64748b" '
        f'font-size="10" font-family="Consolas,monospace">0%</text>'
        f'<text x="{lx:.1f}" y="{ly + lh + 18:.1f}" fill="#64748b" '
        f'font-size="10" font-family="Consolas,monospace">M0</text>'
        f'<text x="{lx + lw / 2:.1f}" y="{ly + lh + 18:.1f}" text-anchor="middle" fill="#64748b" '
        f'font-size="10" font-family="Consolas,monospace">M{mid_m}</text>'
        f'<text x="{lx + lw:.1f}" y="{ly + lh + 18:.1f}" text-anchor="end" fill="#64748b" '
        f'font-size="10" font-family="Consolas,monospace">M{n_m}</text>'
        f'<text x="{rx:.0f}" y="20" fill="#0f172a" font-size="12" font-weight="600" '
        f'font-family="Segoe UI,Arial">{escape(t["chart_split"])}</text>'
        f'<text x="{rx:.0f}" y="{ry + 12:.0f}" fill="#334155" font-size="11" '
        f'font-family="Segoe UI,Arial">{escape(t["principal_lbl"])} ({_fmt_pct(princ_ratio, lang, 1)})</text>'
        f'<rect x="{rx:.0f}" y="{ry + 18:.0f}" width="{princ_w:.1f}" height="18" rx="4" fill="#0d9488"/>'
        f'<text x="{rx:.0f}" y="{ry + 52:.0f}" fill="#475569" font-size="11" '
        f'font-family="Consolas,monospace">{_fmt_num(summary["capital"], lang)} {cur}</text>'
        f'<text x="{rx:.0f}" y="{ry + 84:.0f}" fill="#334155" font-size="11" '
        f'font-family="Segoe UI,Arial">{escape(t["interest_lbl"])} ({_fmt_pct(int_ratio, lang, 1)})</text>'
        f'<rect x="{rx:.0f}" y="{ry + 90:.0f}" width="{int_w:.1f}" height="18" rx="4" fill="#f59e0b"/>'
        f'<text x="{rx:.0f}" y="{ry + 124:.0f}" fill="#475569" font-size="11" '
        f'font-family="Consolas,monospace">{_fmt_num(summary["total_interest"], lang)} {cur}</text>'
        f"</svg>"
    )


def _svg_stress_comparison(
    stress_test: StressTestResult,
    currency: str,
    lang: Literal["en", "fr"],
) -> str:
    """Side-by-side Baseline vs Stressed comparison bars for DTI, PD 12m, and Expected Loss."""
    t = _LOAN_I18N[lang]
    base = stress_test["baseline"]
    st = stress_test["stressed"]
    metrics: list[tuple[str, float, float, str, str]] = [
        ("DTI", base["dti"], st["dti"], _fmt_pct(base["dti"], lang), _fmt_pct(st["dti"], lang)),
        ("PD 12m", base["pd"], st["pd"], _fmt_pct(base["pd"], lang), _fmt_pct(st["pd"], lang)),
        (
            "EL 12m",
            base["expected_loss"],
            st["expected_loss"],
            _fmt_money(base["expected_loss"], currency, lang),
            _fmt_money(st["expected_loss"], currency, lang),
        ),
    ]
    w, row_h = 840, 48
    h = len(metrics) * row_h + 36
    parts: list[str] = [
        f'<rect x="130" y="10" width="12" height="10" rx="2" fill="#0d9488"/>'
        f'<text x="148" y="19" fill="#334155" font-size="11" '
        f'font-family="Segoe UI,Arial">{escape(t["base_col"])}</text>'
        f'<rect x="290" y="10" width="12" height="10" rx="2" fill="#dc2626"/>'
        f'<text x="308" y="19" fill="#334155" font-size="11" '
        f'font-family="Segoe UI,Arial">{escape(t["stressed_col"])}</text>'
    ]
    max_bar = 470.0
    for idx, (lbl, b_val, s_val, b_txt, s_txt) in enumerate(metrics):
        y = 32 + idx * row_h
        scale = max(abs(b_val), abs(s_val), 1e-9)
        bw = max(4.0, (abs(b_val) / scale) * max_bar)
        sw = max(4.0, (abs(s_val) / scale) * max_bar)
        parts.append(
            f'<text x="10" y="{y + 21}" fill="#0f172a" font-size="12" font-weight="600" '
            f'font-family="Segoe UI,Arial">{escape(lbl)}</text>'
            f'<rect x="130" y="{y + 2}" width="{bw:.1f}" height="14" rx="3" fill="#0d9488"/>'
            f'<text x="{138 + bw:.1f}" y="{y + 13}" fill="#334155" font-size="11" '
            f'font-family="Consolas,monospace">{escape(b_txt)}</text>'
            f'<rect x="130" y="{y + 20}" width="{sw:.1f}" height="14" rx="3" fill="#dc2626"/>'
            f'<text x="{138 + sw:.1f}" y="{y + 31}" fill="#991b1b" font-size="11" '
            f'font-family="Consolas,monospace">{escape(s_txt)}</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px; border:1px solid #e2e8f0; border-radius:8px; background:#ffffff;">'
        f'{"".join(parts)}</svg>'
    )


def _svg_mc_survival_gauge(mc: ProbabilisticCapacityResult, lang: Literal["en", "fr"]) -> str:
    """Horizontal stacked survival vs breach probability gauge for Monte-Carlo capacity."""
    t = _LOAN_I18N[lang]
    surv = max(0.0, min(1.0, float(mc["survival_probability"])))
    breach = max(0.0, min(1.0, float(mc["breach_probability"])))
    w, h, bar_w = 840, 62, 800.0
    sw = surv * bar_w
    bw = max(0.0, bar_w - sw)
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" '
        f'style="max-width:{w}px; border:1px solid #e2e8f0; border-radius:8px; background:#ffffff;">'
        f'<text x="20" y="20" fill="#065f46" font-size="11.5" font-weight="600" '
        f'font-family="Segoe UI,Arial">{escape(t["survival_lbl"])}: {_fmt_pct(surv, lang)}</text>'
        f'<text x="820" y="20" text-anchor="end" fill="#991b1b" font-size="11.5" font-weight="600" '
        f'font-family="Segoe UI,Arial">{escape(t["breach_lbl"])}: {_fmt_pct(breach, lang)}</text>'
        f'<rect x="20" y="28" width="{sw:.1f}" height="20" rx="4" fill="#059669"/>'
        f'<rect x="{20.0 + sw:.1f}" y="28" width="{bw:.1f}" height="20" rx="4" fill="#dc2626"/>'
        f"</svg>"
    )


@dataclass
class KoryxaLoanReport:
    """Bilingual (EN/FR) executive banking credit dossier for an individual MERQALOR loan."""

    title: str
    summary: LoanSummaryDict
    schedule_rows: list[LoanSchedulePoint]
    schedule_sha256: str
    lang: Literal["en", "fr"] = "en"
    risk: RiskEvaluationResult | None = None
    stress_test: StressTestResult | None = None
    monte_carlo: ProbabilisticCapacityResult | None = None

    def __post_init__(self) -> None:
        if self.lang not in ("en", "fr"):
            raise ValidationError("lang must be 'en' or 'fr'.")

    def _preview_rows(self) -> list[LoanSchedulePoint]:
        if len(self.schedule_rows) <= 12:
            return list(self.schedule_rows)
        return [*self.schedule_rows[:6], *self.schedule_rows[-6:]]

    def to_dict(self) -> LoanReportDict:
        raw: dict[str, Any] = {
            "title": self.title,
            "lang": self.lang,
            "engine": "MERQALOR",
            "summary": self.summary,
            "schedule_preview": self._preview_rows(),
            "schedule_sha256": self.schedule_sha256,
        }
        if self.risk is not None:
            raw["risk"] = self.risk
        if self.stress_test is not None:
            raw["stress_test"] = self.stress_test
        if self.monte_carlo is not None:
            raw["monte_carlo"] = self.monte_carlo

        payload = cast(dict[str, Any], _sanitize_json(raw))
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        payload["report_sha256"] = hashlib.sha256(canonical).hexdigest()
        return cast(LoanReportDict, payload)

    def render_html(self) -> str:
        t = _LOAN_I18N[self.lang]
        data = self.to_dict()
        s = data["summary"]
        cur = s["currency"]

        grade_badge = ""
        if self.risk is not None:
            g = self.risk["risk_grade"]
            g_col = _GRADE_COLORS.get(g, "#0d9488")
            grade_badge = (
                f'<span class="grade-badge" style="background:{g_col};">'
                f"{escape(t['grade_prefix'])} {escape(g)}</span>"
            )

        if self.risk is not None:
            kpi4_label = t["el_12m_lbl"]
            kpi4_val = _fmt_money(self.risk["expected_loss"], cur, self.lang)
            kpi4_sub = (
                f"PD {_fmt_pct(self.risk['pd'], self.lang)} · "
                f"LGD {_fmt_pct(self.risk['lgd'], self.lang)}"
            )
        else:
            kpi4_label = t["total_repaid_lbl"]
            kpi4_val = _fmt_money(s["total_repaid"], cur, self.lang)
            kpi4_sub = f"{s['duration_months']} {t['months_unit']}"

        amort_svg = _svg_amortization_curve(self.schedule_rows, s, self.lang)

        # Optional Risk section
        risk_section = ""
        if self.risk is not None:
            r = self.risk
            ad_bps = r["rate_adequacy_bps"]
            ad_sign = "+" if ad_bps > 0 else ("−" if ad_bps < 0 else "")
            ad_color = "#059669" if ad_bps >= 0 else "#dc2626"
            ad_txt = f"{ad_sign}{_fmt_num(abs(ad_bps), self.lang, 1)} {t['bps_unit']}"
            risk_section = (
                f"<h2>{escape(t['sec_risk'])}</h2>"
                f"<table><thead><tr><th>{escape(t['metric'])}</th>"
                f"<th>{escape(t['value'])}</th></tr></thead><tbody>"
                f"<tr><td>{escape(t['dti_lbl'])}</td><td>{_fmt_pct(r['dti'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['ltv_lbl'])}</td><td>{_fmt_pct(r['ltv'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['pd_lbl'])}</td><td>{_fmt_pct(r['pd'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['lgd_lbl'])}</td><td>{_fmt_pct(r['lgd'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['ead_lbl'])}</td>"
                f"<td>{escape(_fmt_money(r['ead'], cur, self.lang))}</td></tr>"
                f"<tr><td>{escape(t['el_12m_lbl'])}</td>"
                f"<td><strong>{escape(_fmt_money(r['expected_loss'], cur, self.lang))}</strong></td></tr>"
                f"<tr><td>{escape(t['el_rate_lbl'])}</td>"
                f"<td>{_fmt_pct(r['expected_loss_rate'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['grade_lbl'])}</td>"
                f"<td><strong>{escape(r['risk_grade'])}</strong></td></tr>"
                f"<tr><td>{escape(t['rbp_lbl'])}</td>"
                f"<td>{_fmt_pct(r['risk_based_rate'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['adequacy_lbl'])}</td>"
                f'<td style="color:{ad_color}; font-weight:600;">{escape(ad_txt)}</td></tr>'
                f"</tbody></table>"
            )

        # Optional Stress-Test section
        stress_section = ""
        if self.stress_test is not None:
            st = self.stress_test
            sh = st["shocks"]
            b = st["baseline"]
            sr = st["stressed"]
            surv_bg = "#dcfce7" if st["survives_dti_limit"] else "#fee2e2"
            surv_fg = "#166534" if st["survives_dti_limit"] else "#991b1b"
            surv_txt = t["dti_ok"] if st["survives_dti_limit"] else t["dti_breach"]
            shocks_str = (
                f"{t['income_shock']} {_fmt_pct(sh['income_shock'], self.lang, 1, signed=True)} · "
                f"{t['rate_shock']} {_fmt_pct(sh['rate_shock'], self.lang, 1, signed=True)} · "
                f"{t['collateral_shock']} {_fmt_pct(sh['collateral_shock'], self.lang, 1, signed=True)}"
            )
            stress_svg = _svg_stress_comparison(st, cur, self.lang)
            pmt_delta = _fmt_money(
                sr["monthly_payment"] - b["monthly_payment"], cur, self.lang, signed=True
            )
            stress_section = (
                f"<h2>{escape(t['sec_stress'])}</h2>"
                f'<div class="banner">'
                f"<div><strong>{escape(t['shocks_lbl'])} :</strong> {escape(shocks_str)}</div>"
                f'<span class="pill" style="background:{surv_bg}; color:{surv_fg};">'
                f"{escape(surv_txt)}</span></div>"
                f"{stress_svg}"
                f"<table><thead><tr><th>{escape(t['metric'])}</th><th>{escape(t['base_col'])}</th>"
                f"<th>{escape(t['stressed_col'])}</th><th>{escape(t['delta_col'])}</th></tr></thead>"
                f"<tbody>"
                f"<tr><td>{escape(t['monthly_pmt_lbl'])}</td>"
                f"<td>{escape(_fmt_money(b['monthly_payment'], cur, self.lang))}</td>"
                f"<td>{escape(_fmt_money(sr['monthly_payment'], cur, self.lang))}</td>"
                f"<td>{escape(pmt_delta)}</td></tr>"
                f"<tr><td>{escape(t['dti_lbl'])}</td><td>{_fmt_pct(b['dti'], self.lang)}</td>"
                f"<td>{_fmt_pct(sr['dti'], self.lang)}</td>"
                f"<td>{_fmt_pct(sr['dti'] - b['dti'], self.lang, signed=True)}</td></tr>"
                f"<tr><td>{escape(t['ltv_lbl'])}</td><td>{_fmt_pct(b['ltv'], self.lang)}</td>"
                f"<td>{_fmt_pct(sr['ltv'], self.lang)}</td>"
                f"<td>{_fmt_pct(sr['ltv'] - b['ltv'], self.lang, signed=True)}</td></tr>"
                f"<tr><td>{escape(t['pd_lbl'])}</td><td>{_fmt_pct(b['pd'], self.lang)}</td>"
                f"<td>{_fmt_pct(sr['pd'], self.lang)}</td>"
                f"<td>{_fmt_pct(st['delta_pd'], self.lang, signed=True)}</td></tr>"
                f"<tr><td>{escape(t['lgd_lbl'])}</td><td>{_fmt_pct(b['lgd'], self.lang)}</td>"
                f"<td>{_fmt_pct(sr['lgd'], self.lang)}</td>"
                f"<td>{_fmt_pct(sr['lgd'] - b['lgd'], self.lang, signed=True)}</td></tr>"
                f"<tr><td>{escape(t['el_12m_lbl'])}</td>"
                f"<td>{escape(_fmt_money(b['expected_loss'], cur, self.lang))}</td>"
                f"<td><strong>{escape(_fmt_money(sr['expected_loss'], cur, self.lang))}</strong></td>"
                f"<td>{escape(_fmt_money(st['delta_expected_loss'], cur, self.lang, signed=True))}</td></tr>"
                f"<tr><td>{escape(t['grade_lbl'])}</td><td>{escape(b['risk_grade'])}</td>"
                f"<td><strong>{escape(sr['risk_grade'])}</strong></td>"
                f"<td>{escape(b['risk_grade'])} → {escape(sr['risk_grade'])}</td></tr>"
                f"</tbody></table>"
            )

        # Optional Monte-Carlo section
        mc_section = ""
        if self.monte_carlo is not None:
            mc = self.monte_carlo
            mc_svg = _svg_mc_survival_gauge(mc, self.lang)
            mc_section = (
                f"<h2>{escape(t['sec_mc'])}</h2>"
                f"{mc_svg}"
                f"<table><thead><tr><th>{escape(t['metric'])}</th>"
                f"<th>{escape(t['value'])}</th></tr></thead><tbody>"
                f"<tr><td>{escape(t['sims_lbl'])}</td>"
                f"<td>{_fmt_num(mc['n_simulations'], self.lang, 0)} / "
                f"{_fmt_pct(mc['dti_limit'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['survival_lbl'])}</td>"
                f"<td><strong>{_fmt_pct(mc['survival_probability'], self.lang)}</strong></td></tr>"
                f"<tr><td>{escape(t['mean_dti_lbl'])}</td>"
                f"<td>{_fmt_pct(mc['mean_dti'], self.lang)} / {_fmt_pct(mc['p95_dti'], self.lang)}</td></tr>"
                f"<tr><td>{escape(t['mean_el_lbl'])}</td>"
                f"<td>{escape(_fmt_money(mc['mean_expected_loss'], cur, self.lang))}</td></tr>"
                f"<tr><td>{escape(t['p95_el_lbl'])}</td>"
                f"<td>{escape(_fmt_money(mc['scenario_el_p95'], cur, self.lang))} / "
                f"{escape(_fmt_money(mc['scenario_el_p99'], cur, self.lang))}</td></tr>"
                f"</tbody></table>"
            )

        # Schedule preview table
        preview = self._preview_rows()
        n_total = len(self.schedule_rows)
        sched_rows_html: list[str] = []
        for idx, row in enumerate(preview):
            if n_total > 12 and idx == 6:
                omitted = n_total - 12
                sched_rows_html.append(
                    f'<tr class="ellipsis"><td colspan="5" style="text-align:center; color:#64748b;">'
                    f"… {omitted} {escape(t['omitted_rows'])} …</td></tr>"
                )
            sched_rows_html.append(
                f"<tr><td>{row['month']}</td>"
                f"<td>{_fmt_num(row['payment'], self.lang)}</td>"
                f"<td>{_fmt_num(row['principal'], self.lang)}</td>"
                f"<td>{_fmt_num(row['interest'], self.lang)}</td>"
                f"<td>{_fmt_num(row['remaining_balance'], self.lang)}</td></tr>"
            )
        sched_rows_html.append(
            f'<tr style="font-weight:700; background:#f8fafc;">'
            f"<td>{escape(t['total_row'])} ({escape(cur)})</td>"
            f"<td>{_fmt_num(s['total_repaid'], self.lang)}</td>"
            f"<td>{_fmt_num(s['capital'], self.lang)}</td>"
            f"<td>{_fmt_num(s['total_interest'], self.lang)}</td>"
            f"<td>{_fmt_num(0.0, self.lang)}</td></tr>"
        )

        return f"""<!doctype html>
<html lang="{self.lang}">
<head>
<meta charset="utf-8" />
<title>{escape(self.title)}</title>
<style>
@page {{ size: A4; margin: 15mm; }}
body {{
  font-family: 'Segoe UI', system-ui, Arial, sans-serif;
  color: #0f172a; background: #f8fafc; margin: 0; padding: 24px;
}}
.sheet {{
  max-width: 920px; margin: auto; background: #ffffff;
  border: 1px solid #e2e8f0; border-radius: 12px; padding: 28px 32px;
}}
.hdr {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }}
h1 {{ margin: 0 0 6px; font-size: 22px; color: #0f172a; }}
h2 {{
  margin: 24px 0 10px; font-size: 13.5px; color: #0d9488;
  text-transform: uppercase; letter-spacing: 0.5px;
}}
.grade-badge {{
  color: #ffffff; padding: 6px 14px; border-radius: 999px;
  font-size: 13px; font-weight: 700; white-space: nowrap;
}}
.kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0; }}
.kpi {{ background: #f1f5f9; border-radius: 8px; padding: 12px 14px; }}
.kpi-label {{ font-size: 11px; color: #475569; text-transform: uppercase; }}
.kpi-val {{ font-size: 17px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
.kpi-sub {{ font-size: 11.5px; color: #64748b; margin-top: 3px; }}
.banner {{
  display: flex; justify-content: space-between; align-items: center; gap: 12px;
  background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
  padding: 10px 14px; margin-bottom: 10px; font-size: 12.5px;
}}
.pill {{ padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; white-space: nowrap; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 10px; }}
th, td {{ padding: 7px 10px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ background: #0f172a; color: #ffffff; }}
.proof {{
  margin-top: 22px; padding-top: 12px; border-top: 1px solid #cbd5e1;
  font-family: Consolas, monospace; font-size: 11px; color: #475569; word-break: break-all;
}}
@media print {{ body {{ background: #fff; padding: 0; }} .sheet {{ border: none; padding: 0; }} }}
</style>
</head>
<body>
<div class="sheet">
  <div class="hdr">
    <div>
      <h1>{escape(self.title)}</h1>
      <div style="color:#475569; font-size:13px;">{escape(t['subtitle'])}</div>
    </div>
    {grade_badge}
  </div>
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-label">{escape(t['capital_lbl'])}</div>
      <div class="kpi-val">{escape(_fmt_money(s['capital'], cur, self.lang))}</div>
      <div class="kpi-sub">{s['duration_months']} {escape(t['months_unit'])}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">{escape(t['monthly_pmt_lbl'])}</div>
      <div class="kpi-val">{escape(_fmt_money(s['monthly_payment'], cur, self.lang))}</div>
      <div class="kpi-sub">{_fmt_pct(s['annual_rate'], self.lang)} ({escape(t['annual_rate_short'])})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">{escape(t['total_int_lbl'])}</div>
      <div class="kpi-val">{escape(_fmt_money(s['total_interest'], cur, self.lang))}</div>
      <div class="kpi-sub">
        {escape(t['total_repaid_lbl'])}: {escape(_fmt_money(s['total_repaid'], cur, self.lang))}
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">{escape(kpi4_label)}</div>
      <div class="kpi-val">{escape(kpi4_val)}</div>
      <div class="kpi-sub">{escape(kpi4_sub)}</div>
    </div>
  </div>
  <h2>{escape(t['sec_structuring'])}</h2>
  {amort_svg}
  {risk_section}
  {stress_section}
  {mc_section}
  <h2>{escape(t['sec_schedule'])}</h2>
  <table>
    <thead>
      <tr>
        <th>{escape(t['month_hdr'])}</th><th>{escape(t['pmt_hdr'])}</th>
        <th>{escape(t['princ_hdr'])}</th><th>{escape(t['int_hdr'])}</th>
        <th>{escape(t['bal_hdr'])}</th>
      </tr>
    </thead>
    <tbody>{"".join(sched_rows_html)}</tbody>
  </table>
  <div class="proof">
    {escape(t['sched_sha'])}: {escape(data['schedule_sha256'])}<br/>
    {escape(t['report_sha'])}: {escape(data['report_sha256'])}
  </div>
</div>
</body>
</html>"""

    def _repr_html_(self) -> str:
        """Jupyter Notebook native HTML rendering."""
        return self.render_html()

    def to_html(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.render_html(), encoding="utf-8")
        return out

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        return out

    def to_pdf(self, path: str | Path) -> Path:
        """Optional A4 PDF export using local headless Chromium/Edge/Chrome."""
        return _export_html_to_pdf(self.render_html(), path)
