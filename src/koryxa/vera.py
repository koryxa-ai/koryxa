"""VERA — Verified Quantitative Data Analytics Engine (Stats, EVT, ANOVA, Kruskal, FDR, Transfer Entropy)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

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
from koryxa.merqalor import Merqalor
from koryxa.reporting import KoryxaReport, build_distribution_summary
from koryxa.sana import Sana
from koryxa.types import (
    AnovaResult,
    BootstrapCiResult,
    CorrelationMatrix,
    DistributionSummary,
    DriftReportResult,
    EvtDiagnosticsResult,
    EvtResult,
    EvtThresholdDiagnostic,
    KruskalResult,
    MultipleTestingResult,
    PdValidationResult,
    PortfolioRiskResult,
    SanaDiagnosisResult,
    TransferEntropyResult,
    TransferEntropyTestResult,
    VeraAnalysisResult,
    VeraColumnStats,
    VeraCorrelation,
)


def _dataframe_sha256(df: pd.DataFrame) -> str:
    """Typed canonical SHA-256 fingerprint covering schema, index, missingness, and values."""
    return dataframe_sha256(df)


class Vera:
    """Verified statistical & quantitative analytics engine with dynamic SHA-256 auditability."""

    def __init__(self, data: pd.DataFrame | Merqalor) -> None:
        if isinstance(data, Merqalor):
            self.df = data.amortization_schedule()
        elif isinstance(data, pd.DataFrame):
            self.df = data.copy()
        else:
            raise DataTypeError("Vera expects a pandas DataFrame or a Merqalor instance.")

    @property
    def data_sha256(self) -> str:
        """Dynamically recomputed canonical SHA-256 of the current DataFrame state."""
        return _dataframe_sha256(self.df)

    def diagnose(self) -> SanaDiagnosisResult:
        """Run SANA data quality diagnostic on the dataset."""
        return Sana(self.df).diagnose()

    def analyze(self) -> VeraAnalysisResult:
        """Compute robust descriptive statistics, MAD/IQR outliers, and Pearson/Spearman correlations."""
        numeric_cols = list(self.df.select_dtypes(include=[np.number]).columns)
        metrics: dict[str, VeraColumnStats] = {}

        for col in numeric_cols:
            vals = pd.to_numeric(self.df[col], errors="coerce").dropna().to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            n = int(vals.size)
            if n == 0:
                metrics[str(col)] = {"count": 0}
                continue
            q1, median, q3 = np.percentile(vals, [25, 50, 75])
            iqr = float(q3 - q1)
            mad = float(np.median(np.abs(vals - median)))
            mad_outliers = int(np.sum(np.abs(0.6745 * (vals - median) / mad) > 3.5)) if mad > 0.0 else 0
            iqr_outliers = int(np.sum((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr))) if iqr > 0.0 else 0
            std_val = float(np.std(vals, ddof=1)) if n > 1 else None
            has_spread = std_val is not None and std_val > 0.0
            skew = round(float(stats.skew(vals)), 6) if n >= 3 and has_spread else None
            kurt = round(float(stats.kurtosis(vals)), 6) if n >= 4 and has_spread else None
            metrics[str(col)] = {
                "count": n,
                "mean": round(float(np.mean(vals)), 6),
                "std": round(std_val, 6) if std_val is not None else None,
                "min": round(float(np.min(vals)), 6),
                "q1": round(float(q1), 6),
                "median": round(float(median), 6),
                "q3": round(float(q3), 6),
                "max": round(float(np.max(vals)), 6),
                "iqr": round(iqr, 6),
                "mad": round(mad, 6),
                "skewness": skew,
                "kurtosis": kurt,
                "outliers_mad": mad_outliers,
                "outliers_iqr": iqr_outliers,
            }

        correlations: list[VeraCorrelation] = []
        pair_pearson: dict[tuple[str, str], float] = {}
        if len(numeric_cols) >= 2 and len(self.df) >= 3:
            for i in range(len(numeric_cols)):
                for j in range(i + 1, len(numeric_cols)):
                    c1, c2 = numeric_cols[i], numeric_cols[j]
                    pair = self.df[[c1, c2]].apply(pd.to_numeric, errors="coerce").dropna()
                    n_valid = int(len(pair))
                    if n_valid < 3:
                        continue
                    x = pair.iloc[:, 0].to_numpy(dtype=float)
                    y = pair.iloc[:, 1].to_numpy(dtype=float)
                    if np.std(x) == 0.0 or np.std(y) == 0.0:
                        continue
                    r_p, _ = stats.pearsonr(x, y)
                    r_s, _ = stats.spearmanr(x, y)
                    if math.isfinite(float(r_p)):
                        r_val = round(float(r_p), 6)
                        pair_pearson[(str(c1), str(c2))] = r_val
                        pair_pearson[(str(c2), str(c1))] = r_val
                        correlations.append(
                            {
                                "col_a": str(c1),
                                "col_b": str(c2),
                                "n_valid": n_valid,
                                "pearson_r": r_val,
                                "spearman_rho": round(float(r_s), 6) if math.isfinite(float(r_s)) else None,
                            }
                        )
            correlations.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

        # Complete symmetric correlation matrix for up to 6 key variables (no fake zeros for missing pairs)
        hm_vars: list[str] = []
        for item in correlations:
            for nm in (item["col_a"], item["col_b"]):
                if nm not in hm_vars and len(hm_vars) < 6:
                    hm_vars.append(nm)
        corr_mat_rows: list[list[float | None]] = []
        for va in hm_vars:
            row_vals: list[float | None] = []
            for vb in hm_vars:
                row_vals.append(1.0 if va == vb else pair_pearson.get((va, vb)))
            corr_mat_rows.append(row_vals)
        corr_matrix: CorrelationMatrix = {"variables": hm_vars, "matrix": corr_mat_rows}

        return {
            "engine": "VERA",
            "rows": int(len(self.df)),
            "columns": int(len(self.df.columns)),
            "missing_cells": int(self.df.isna().sum().sum()),
            "data_sha256": self.data_sha256,
            "numeric_stats": metrics,
            "top_correlations": correlations[:10],
            "correlation_matrix": corr_matrix,
        }

    def statistiques(self) -> VeraAnalysisResult:
        """French alias for `analyze()`."""
        return self.analyze()

    def anova(self, value_col: str, group_col: str) -> AnovaResult:
        """One-Way ANOVA with eta-squared effect size and degenerate-case protection."""
        sub = self.df[[value_col, group_col]].dropna()
        all_groups = [g[value_col].to_numpy(dtype=float) for _, g in sub.groupby(group_col)]
        groups = [g for g in all_groups if len(g) >= 2]
        excluded = len(all_groups) - len(groups)
        if len(groups) < 2:
            raise InsufficientDataError("At least 2 groups with >= 2 observations are required for ANOVA.")

        all_vals = np.concatenate(groups)
        grand_mean = float(np.mean(all_vals))
        ss_total = float(np.sum((all_vals - grand_mean) ** 2))
        if ss_total == 0.0:
            raise DegenerateStatisticError("Degenerate ANOVA: all observations are constant (zero variance).")

        f_stat, p_val = stats.f_oneway(*groups)
        if not (math.isfinite(float(f_stat)) and math.isfinite(float(p_val))):
            raise DegenerateStatisticError(
                "Degenerate ANOVA: undefined F-statistic or p-value (zero within-group variance)."
            )

        ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups)
        eta_sq = ss_between / ss_total
        return {
            "test": "one_way_anova",
            "groups_count": len(groups),
            "excluded_groups_count": excluded,
            "f_statistic": round(float(f_stat), 6),
            "p_value": float(p_val),
            "eta_squared": round(float(eta_sq), 6),
            "significant_0_05": bool(p_val <= 0.05),
        }

    def kruskal(self, value_col: str, group_col: str) -> KruskalResult:
        """Non-parametric Kruskal-Wallis H-test with degenerate-case protection."""
        sub = self.df[[value_col, group_col]].dropna()
        all_groups = [g[value_col].to_numpy(dtype=float) for _, g in sub.groupby(group_col)]
        groups = [g for g in all_groups if len(g) >= 2]
        excluded = len(all_groups) - len(groups)
        if len(groups) < 2:
            raise InsufficientDataError(
                "At least 2 groups with >= 2 observations are required for Kruskal-Wallis."
            )
        all_vals = np.concatenate(groups)
        if np.all(all_vals == all_vals[0]):
            raise DegenerateStatisticError("Degenerate Kruskal-Wallis: all observations are identical.")
        h_stat, p_val = stats.kruskal(*groups)
        if not (math.isfinite(float(h_stat)) and math.isfinite(float(p_val))):
            raise DegenerateStatisticError("Degenerate Kruskal-Wallis: undefined statistic.")
        return {
            "test": "kruskal_wallis",
            "groups_count": len(groups),
            "excluded_groups_count": excluded,
            "h_statistic": round(float(h_stat), 6),
            "p_value": float(p_val),
            "significant_0_05": bool(p_val <= 0.05),
        }

    @staticmethod
    def multiple_testing(
        p_values: list[float],
        *,
        method: str = "fdr_bh",
        alpha: float = 0.05,
    ) -> MultipleTestingResult:
        """Multiple hypothesis testing correction (Benjamini-Hochberg FDR or Bonferroni)."""
        if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
            raise ValidationError("alpha must be strictly between 0 and 1.")
        p = np.asarray(p_values, dtype=float)
        m = int(p.size)
        if m == 0:
            raise ValidationError("p_values cannot be empty.")
        if np.any(~np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
            raise ValidationError("All p_values must be finite numbers in [0, 1].")

        if method == "bonferroni":
            adjusted = np.minimum(1.0, p * m)
        elif method == "fdr_bh":
            order = np.argsort(p)
            ranked = p[order]
            raw_adj = ranked * m / np.arange(1, m + 1)
            monotone = np.minimum.accumulate(raw_adj[::-1])[::-1]
            adjusted = np.empty_like(p)
            adjusted[order] = np.minimum(1.0, monotone)
        else:
            raise ValidationError("method must be 'fdr_bh' or 'bonferroni'.")
        return {
            "method": method,
            "alpha": alpha,
            "adjusted_p_values": [round(float(x), 8) for x in adjusted],
            "rejected": [bool(x <= alpha) for x in adjusted],
        }

    def extreme_value(
        self,
        col: str,
        *,
        threshold_quantile: float = 0.90,
        var_quantile: float = 0.99,
    ) -> EvtResult:
        """Peaks-Over-Threshold Extreme Value Theory (Generalized Pareto Distribution — GPD).

        Enforces strict domain validity: threshold_quantile < var_quantile and empirical
        exceedance rate > (1 - var_quantile) so VaR never extrapolates below the threshold.
        """
        if not (0.50 <= threshold_quantile < var_quantile < 1.0):
            raise ValidationError(
                "Invalid EVT quantiles: require 0.50 <= threshold_quantile < var_quantile < 1.0."
            )
        vals = pd.to_numeric(self.df[col], errors="coerce").dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size < 30:
            raise InsufficientDataError(
                "At least 30 finite observations are required for EVT/GPD analysis."
            )

        u = float(np.quantile(vals, threshold_quantile))
        exceedances = vals[vals > u] - u
        if exceedances.size < 5:
            raise InsufficientDataError(
                "Not enough exceedances strictly above threshold_quantile (need >= 5)."
            )

        p_exceed = float(exceedances.size / vals.size)
        tail_prob = 1.0 - var_quantile
        if p_exceed <= tail_prob:
            raise ValidationError(
                f"Empirical exceedance rate ({p_exceed:.4f}) must exceed "
                f"target tail probability ({tail_prob:.4f})."
            )

        xi, _loc, beta = stats.genpareto.fit(exceedances, floc=0.0)
        if not (math.isfinite(float(xi)) and math.isfinite(float(beta)) and beta > 0.0):
            raise DegenerateStatisticError("GPD fit failed to produce finite positive scale parameter.")

        ratio = p_exceed / tail_prob
        if abs(xi) < 1e-6:
            var_q = u + beta * math.log(ratio)
        else:
            var_q = u + (beta / xi) * (ratio**xi - 1.0)
        es_q = (var_q + beta - xi * u) / (1.0 - xi) if xi < 1.0 else None

        var_rounded = round(float(var_q), 6)
        es_rounded = round(float(es_q), 6) if es_q is not None and math.isfinite(es_q) else None
        result: EvtResult = {
            "method": "evt_gpd_pot",
            "column": col,
            "threshold_quantile": threshold_quantile,
            "var_quantile": var_quantile,
            "threshold": round(u, 6),
            "exceedances_count": int(exceedances.size),
            "exceedance_rate": round(p_exceed, 6),
            "shape_xi": round(float(xi), 6),
            "scale_beta": round(float(beta), 6),
            "var": var_rounded,
            "expected_shortfall": es_rounded,
        }
        if math.isclose(var_quantile, 0.99, rel_tol=0.0, abs_tol=1e-9):
            result["var_99"] = var_rounded
            result["expected_shortfall_99"] = es_rounded
        return result

    @staticmethod
    def _tie_preserving_bins(values: NDArray[np.float64], bins: int) -> NDArray[np.intp]:
        """Discretization that preserves ties and encodes low-cardinality/binary series directly."""
        unique_vals = np.unique(values)
        if unique_vals.size <= 1:
            return np.zeros(len(values), dtype=np.intp)
        if unique_vals.size <= bins:
            return np.asarray(np.searchsorted(unique_vals, values), dtype=np.intp)
        quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
        edges = np.unique(np.quantile(values, quantiles))
        if edges.size == 0:
            return np.zeros(len(values), dtype=np.intp)
        return np.asarray(np.digitize(values, edges, right=True), dtype=np.intp)

    def transfer_entropy(
        self,
        source_col: str,
        target_col: str,
        *,
        bins: int = 5,
        lag: int = 1,
    ) -> TransferEntropyResult:
        """Discrete plug-in Transfer Entropy T(X -> Y) in bits (tie-preserving, zero on constant series)."""
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
            raise ValidationError("bins must be an integer >= 2.")
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
            raise ValidationError("lag must be an integer >= 1.")

        sub = self.df[[source_col, target_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(sub) <= lag + 10:
            raise InsufficientDataError("Not enough valid observations for Transfer Entropy.")

        x_raw = sub.iloc[:, 0].to_numpy(dtype=float)
        y_raw = sub.iloc[:, 1].to_numpy(dtype=float)

        # Constant source or target carries strictly 0 bits of transfer entropy
        if np.all(x_raw == x_raw[0]) or np.all(y_raw == y_raw[0]):
            return {
                "method": "transfer_entropy_plug_in",
                "source": source_col,
                "target": target_col,
                "lag": lag,
                "bins": bins,
                "n_transitions": int(len(sub) - lag),
                "transfer_entropy_bits": 0.0,
            }

        x = self._tie_preserving_bins(x_raw, bins)
        y = self._tie_preserving_bins(y_raw, bins)

        y_t = y[lag:]
        y_prev = y[:-lag]
        x_prev = x[:-lag]
        n = len(y_t)
        te = self._discrete_te_bits(x_prev, y_prev, y_t, bins)

        return {
            "method": "transfer_entropy_plug_in",
            "source": source_col,
            "target": target_col,
            "lag": lag,
            "bins": bins,
            "n_transitions": int(n),
            "transfer_entropy_bits": round(max(0.0, float(te)), 6),
        }

    @staticmethod
    def _discrete_te_bits(
        x_prev: NDArray[np.intp],
        y_prev: NDArray[np.intp],
        y_t: NDArray[np.intp],
        bins: int,
    ) -> float:
        """Fast vectorized discrete Transfer Entropy T(X -> Y) in bits via integer state encoding."""
        n = int(y_t.size)
        b = max(bins, int(np.max(x_prev)) + 1, int(np.max(y_prev)) + 1, int(np.max(y_t)) + 1)
        c_yp = np.bincount(y_prev, minlength=b)
        c_y_yp = np.bincount(y_t * b + y_prev, minlength=b * b)
        c_yp_xp = np.bincount(y_prev * b + x_prev, minlength=b * b)
        joint_code = (y_t * b + y_prev) * b + x_prev
        c_joint = np.bincount(joint_code, minlength=b * b * b)

        nz = np.flatnonzero(c_joint)
        p_joint = c_joint[nz] / n
        yt_idx = nz // (b * b)
        rem = nz % (b * b)
        yp_idx = rem // b
        xp_idx = rem % b

        num = c_joint[nz] * c_yp[yp_idx]
        den = c_yp_xp[yp_idx * b + xp_idx] * c_y_yp[yt_idx * b + yp_idx]
        te = float(np.sum(p_joint * np.log2(num / den)))
        return max(0.0, te)

    def transfer_entropy_test(
        self,
        source_col: str,
        target_col: str,
        *,
        bins: int = 5,
        lag: int = 1,
        n_permutations: int = 500,
        seed: int = 42,
    ) -> TransferEntropyTestResult:
        """Permutation significance test & Marschinski-Kantz effective Transfer Entropy."""
        if isinstance(n_permutations, bool) or not isinstance(n_permutations, int) or n_permutations < 50:
            raise ValidationError("n_permutations must be an integer >= 50.")

        obs_res = self.transfer_entropy(source_col, target_col, bins=bins, lag=lag)
        obs_te = obs_res["transfer_entropy_bits"]
        n_trans = obs_res["n_transitions"]

        sub = self.df[[source_col, target_col]].apply(pd.to_numeric, errors="coerce").dropna()
        x_raw = sub.iloc[:, 0].to_numpy(dtype=float)
        y_raw = sub.iloc[:, 1].to_numpy(dtype=float)

        if np.all(x_raw == x_raw[0]) or np.all(y_raw == y_raw[0]):
            return {
                "method": "transfer_entropy_permutation",
                "source": source_col,
                "target": target_col,
                "lag": lag,
                "bins": bins,
                "n_transitions": n_trans,
                "n_permutations": n_permutations,
                "seed": seed,
                "observed_te_bits": 0.0,
                "null_mean_bits": 0.0,
                "null_p95_bits": 0.0,
                "effective_te_raw_bits": 0.0,
                "effective_te_bits": 0.0,
                "p_value": 1.0,
                "significant_0_05": False,
            }

        x = self._tie_preserving_bins(x_raw, bins)
        y = self._tie_preserving_bins(y_raw, bins)
        y_t = y[lag:]
        y_prev = y[:-lag]
        x_prev = x[:-lag]
        obs_exact = self._discrete_te_bits(x_prev, y_prev, y_t, bins)

        rng = np.random.default_rng(seed)
        null_tes = np.empty(n_permutations, dtype=float)
        for i in range(n_permutations):
            x_perm = rng.permutation(x_prev)
            null_tes[i] = self._discrete_te_bits(x_perm, y_prev, y_t, bins)

        null_mean = float(np.mean(null_tes))
        null_p95 = float(np.quantile(null_tes, 0.95))
        eff_te_raw = obs_exact - null_mean
        eff_te = max(0.0, eff_te_raw)
        p_val = float((1 + np.sum(null_tes >= obs_exact - 1e-12)) / (1 + n_permutations))

        return {
            "method": "transfer_entropy_permutation",
            "source": source_col,
            "target": target_col,
            "lag": lag,
            "bins": bins,
            "n_transitions": n_trans,
            "n_permutations": n_permutations,
            "seed": seed,
            "observed_te_bits": round(obs_te, 6),
            "null_mean_bits": round(null_mean, 6),
            "null_p95_bits": round(null_p95, 6),
            "effective_te_raw_bits": round(eff_te_raw, 6),
            "effective_te_bits": round(eff_te, 6),
            "p_value": round(p_val, 6),
            "significant_0_05": bool(p_val <= 0.05),
        }

    @staticmethod
    def _compute_stat_1d(
        vals: NDArray[np.float64],
        statistic: Literal["mean", "median", "std", "mad", "iqr"],
    ) -> float:
        if statistic == "mean":
            return float(np.mean(vals))
        if statistic == "median":
            return float(np.median(vals))
        if statistic == "std":
            return float(np.std(vals, ddof=1))
        if statistic == "mad":
            med = float(np.median(vals))
            return float(np.median(np.abs(vals - med)))
        q1, q3 = np.percentile(vals, [25.0, 75.0])
        return float(q3 - q1)

    @staticmethod
    def _compute_stat_2d(
        samples: NDArray[np.float64],
        statistic: Literal["mean", "median", "std", "mad", "iqr"],
    ) -> NDArray[np.float64]:
        if statistic == "mean":
            return np.asarray(np.mean(samples, axis=1), dtype=float)
        if statistic == "median":
            return np.asarray(np.median(samples, axis=1), dtype=float)
        if statistic == "std":
            return np.asarray(np.std(samples, axis=1, ddof=1), dtype=float)
        if statistic == "mad":
            med = np.median(samples, axis=1, keepdims=True)
            return np.asarray(np.median(np.abs(samples - med), axis=1), dtype=float)
        q1 = np.percentile(samples, 25.0, axis=1)
        q3 = np.percentile(samples, 75.0, axis=1)
        return np.asarray(q3 - q1, dtype=float)

    def bootstrap_ci(
        self,
        col: str,
        *,
        statistic: Literal["mean", "median", "std", "mad", "iqr"] = "mean",
        confidence: float = 0.95,
        n_resamples: int = 2_000,
        seed: int = 42,
    ) -> BootstrapCiResult:
        """Deterministic percentile and jackknife-accelerated BCa bootstrap confidence intervals."""
        if statistic not in ("mean", "median", "std", "mad", "iqr"):
            raise ValidationError("statistic must be one of 'mean', 'median', 'std', 'mad', 'iqr'.")
        if not math.isfinite(confidence) or not (0.50 < confidence < 1.0):
            raise ValidationError("confidence must be strictly between 0.50 and 1.0.")
        if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 200:
            raise ValidationError("n_resamples must be an integer >= 200.")

        vals = pd.to_numeric(self.df[col], errors="coerce").dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        n = int(vals.size)
        if n < 5:
            raise InsufficientDataError("At least 5 finite observations are required for bootstrap CI.")

        theta_hat = self._compute_stat_1d(vals, statistic)
        alpha = 1.0 - confidence
        jk_method: Literal["exact", "grouped_stratified"] = "exact" if n <= 500 else "grouped_stratified"

        if np.all(vals == vals[0]):
            est_r = round(theta_hat, 6)
            return {
                "column": col,
                "statistic": statistic,
                "n_observations": n,
                "n_resamples": n_resamples,
                "confidence": confidence,
                "seed": seed,
                "jackknife_method": jk_method,
                "estimate": est_r,
                "bootstrap_se": 0.0,
                "percentile_ci": (est_r, est_r),
                "bca_ci": (est_r, est_r),
            }

        rng = np.random.default_rng(seed)
        boot_vals = np.empty(n_resamples, dtype=float)
        batch = 500
        pos = 0
        while pos < n_resamples:
            b = min(batch, n_resamples - pos)
            idx = rng.integers(0, n, size=(b, n))
            boot_vals[pos : pos + b] = self._compute_stat_2d(vals[idx], statistic)
            pos += b

        boot_se = float(np.std(boot_vals, ddof=1))
        pct_lo, pct_hi = (
            float(np.quantile(boot_vals, alpha / 2.0)),
            float(np.quantile(boot_vals, 1.0 - alpha / 2.0)),
        )

        # BCa bias-correction z0 with mid-rank tie convention (matches SciPy):
        # z0 = Phi^{-1}((#(theta* < theta_hat) + 0.5 * #(theta* == theta_hat)) / B)
        n_less = float(np.sum(boot_vals < theta_hat))
        n_equal = float(np.sum(boot_vals == theta_hat))
        prop_less = (n_less + 0.5 * n_equal) / n_resamples
        prop_less = min(1.0 - 1.0 / (2.0 * n_resamples), max(1.0 / (2.0 * n_resamples), prop_less))
        z0 = float(stats.norm.ppf(prop_less))

        if jk_method == "exact":
            jack = np.empty(n, dtype=float)
            for i in range(n):
                loo = np.delete(vals, i)
                jack[i] = self._compute_stat_1d(loo, statistic)
        else:
            # Order-invariant stratified grouped jackknife (100 interleaved quantile blocks)
            sorted_vals = np.sort(vals)
            n_blocks = 100
            jack = np.empty(n_blocks, dtype=float)
            for i in range(n_blocks):
                mask = np.ones(n, dtype=bool)
                mask[i::n_blocks] = False
                jack[i] = self._compute_stat_1d(sorted_vals[mask], statistic)

        jack_diff = float(np.mean(jack)) - jack
        denom = float(6.0 * (np.sum(jack_diff**2) ** 1.5))
        accel = float(np.sum(jack_diff**3) / denom) if denom > 0.0 else 0.0

        z_lo = float(stats.norm.ppf(alpha / 2.0))
        z_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))
        adj_lo = float(stats.norm.cdf(z0 + (z0 + z_lo) / max(1e-6, 1.0 - accel * (z0 + z_lo))))
        adj_hi = float(stats.norm.cdf(z0 + (z0 + z_hi) / max(1e-6, 1.0 - accel * (z0 + z_hi))))
        adj_lo = min(1.0, max(0.0, adj_lo))
        adj_hi = min(1.0, max(adj_lo, adj_hi))
        bca_lo = float(np.quantile(boot_vals, adj_lo))
        bca_hi = float(np.quantile(boot_vals, adj_hi))

        return {
            "column": col,
            "statistic": statistic,
            "n_observations": n,
            "n_resamples": n_resamples,
            "confidence": confidence,
            "seed": seed,
            "jackknife_method": jk_method,
            "estimate": round(theta_hat, 6),
            "bootstrap_se": round(boot_se, 6),
            "percentile_ci": (round(pct_lo, 6), round(pct_hi, 6)),
            "bca_ci": (round(bca_lo, 6), round(bca_hi, 6)),
        }

    def evt_diagnostics(
        self,
        col: str,
        *,
        threshold_quantiles: Sequence[float] = (0.80, 0.85, 0.90, 0.95),
        var_quantile: float = 0.99,
        n_gof_bootstrap: int = 199,
        seed: int = 42,
    ) -> EvtDiagnosticsResult:
        """GPD goodness-of-fit (parametric bootstrap KS), MRL, and threshold stability diagnostics."""
        q_list = [float(q) for q in threshold_quantiles]
        if not q_list:
            raise ValidationError("threshold_quantiles cannot be empty.")
        if not math.isfinite(var_quantile) or not (0.50 < var_quantile < 1.0):
            raise ValidationError("var_quantile must be strictly between 0.50 and 1.0.")
        if isinstance(n_gof_bootstrap, bool) or not isinstance(n_gof_bootstrap, int) or n_gof_bootstrap < 50:
            raise ValidationError("n_gof_bootstrap must be an integer >= 50.")

        vals = pd.to_numeric(self.df[col], errors="coerce").dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size < 30:
            raise InsufficientDataError(
                "At least 30 finite observations are required for EVT diagnostics."
            )

        rng = np.random.default_rng(seed)
        diagnostics: list[EvtThresholdDiagnostic] = []
        for q in sorted(set(q_list)):
            if not (0.50 <= q < var_quantile):
                raise ValidationError(
                    f"Threshold quantile {q} must satisfy 0.50 <= q < var_quantile ({var_quantile})."
                )
            try:
                fit = self.extreme_value(col, threshold_quantile=q, var_quantile=var_quantile)
            except (InsufficientDataError, ValidationError, DegenerateStatisticError):
                continue

            u = float(np.quantile(vals, q))
            exc = vals[vals > u] - u
            xi = fit["shape_xi"]
            beta = fit["scale_beta"]
            ks_res = stats.kstest(exc, "genpareto", args=(xi, 0.0, beta))
            ks_obs = float(ks_res.statistic)
            ks_asymp_p = float(ks_res.pvalue)

            # Parametric bootstrap KS calibration with per-replicate GPD re-estimation
            n_exc = int(exc.size)
            boot_exceed = 0
            valid_boot = 0
            for _ in range(n_gof_bootstrap):
                sim_exc = stats.genpareto.rvs(xi, loc=0.0, scale=beta, size=n_exc, random_state=rng)
                b_xi, _b_loc, b_beta = stats.genpareto.fit(sim_exc, floc=0.0)
                if math.isfinite(float(b_xi)) and math.isfinite(float(b_beta)) and float(b_beta) > 0.0:
                    valid_boot += 1
                    b_ks = float(
                        stats.kstest(sim_exc, "genpareto", args=(float(b_xi), 0.0, float(b_beta))).statistic
                    )
                    if b_ks >= ks_obs - 1e-12:
                        boot_exceed += 1
            ks_boot_p = (1 + boot_exceed) / (1 + valid_boot) if valid_boot > 0 else ks_asymp_p

            diagnostics.append(
                {
                    "threshold_quantile": q,
                    "threshold": fit["threshold"],
                    "exceedances_count": fit["exceedances_count"],
                    "mean_excess": round(float(np.mean(exc)), 6),
                    "shape_xi": xi,
                    "scale_beta": beta,
                    "modified_scale": round(beta - xi * u, 6),
                    "ks_statistic": round(ks_obs, 6),
                    "ks_p_value": round(ks_boot_p, 6),
                    "ks_asymptotic_p_value": round(ks_asymp_p, 6),
                    "var": fit["var"],
                    "expected_shortfall": fit["expected_shortfall"],
                }
            )

        if diagnostics:
            xi_vals = np.array([d["shape_xi"] for d in diagnostics], dtype=float)
            xi_std: float | None = round(float(np.std(xi_vals, ddof=1)), 6) if xi_vals.size >= 2 else None

            # Principled threshold selection: prefer adequate GOF (p >= 0.05) + >= 20 exceedances,
            # balancing parameter stability (xi & modified scale) with sample size (statistical power)
            med_xi = float(np.median(xi_vals))
            ms_vals = np.array([d["modified_scale"] for d in diagnostics], dtype=float)
            med_ms = float(np.median(ms_vals))
            ms_scale = max(1e-6, abs(med_ms))
            candidates = [
                d for d in diagnostics if d["ks_p_value"] >= 0.05 and d["exceedances_count"] >= 20
            ] or diagnostics

            def _threshold_score(d: EvtThresholdDiagnostic) -> float:
                xi_pen = abs(d["shape_xi"] - med_xi)
                ms_pen = abs(d["modified_scale"] - med_ms) / ms_scale
                power_bonus = 0.15 * math.log1p(d["exceedances_count"])
                return d["ks_p_value"] + power_bonus - 1.5 * xi_pen - 0.5 * ms_pen

            best = max(candidates, key=_threshold_score)
            rec_q: float | None = best["threshold_quantile"]
        else:
            rec_q = None
            xi_std = None

        return {
            "column": col,
            "var_quantile": var_quantile,
            "n_gof_bootstrap": n_gof_bootstrap,
            "seed": seed,
            "valid_thresholds_count": len(diagnostics),
            "recommended_threshold_quantile": rec_q,
            "xi_stability_std": xi_std,
            "thresholds": diagnostics,
        }

    def report(
        self,
        output_html: str | Path | None = None,
        *,
        title: str | None = None,
        lang: Literal["en", "fr"] = "en",
        anova: AnovaResult | None = None,
        kruskal: KruskalResult | None = None,
        evt: EvtResult | None = None,
        evt_diagnostics: EvtDiagnosticsResult | None = None,
        bootstrap: BootstrapCiResult | None = None,
        portfolio_risk: PortfolioRiskResult | None = None,
        pd_validation: PdValidationResult | None = None,
        drift: DriftReportResult | None = None,
    ) -> KoryxaReport:
        """Build a standalone, bilingual (EN/FR) HTML/JSON/PDF report combining SANA + VERA + analytics."""
        if lang not in ("en", "fr"):
            raise ValidationError("lang must be 'en' or 'fr'.")
        resolved_title = title or (
            "KORYXA — Rapport d'analyse vérifié"
            if lang == "fr"
            else "KORYXA — Verified Analytics Report"
        )
        grade_dist: dict[str, int] | None = None
        if "risk_grade" in self.df.columns:
            vc = self.df["risk_grade"].dropna().astype(str).value_counts()
            ordered = {g: int(vc[g]) for g in ("A", "B", "C", "D", "E") if g in vc}
            if ordered:
                grade_dist = ordered

        # Compute privacy-preserving aggregated chart summaries (covered by report_sha256)
        chart_summaries: list[DistributionSummary] = []
        num_cols = list(self.df.select_dtypes(include=[np.number]).columns)
        for col in num_cols[:2]:
            vals = pd.to_numeric(self.df[col], errors="coerce").dropna().to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            n_total = int(vals.size)
            if n_total >= 5:
                sample = vals[:: max(1, n_total // 5_000)] if n_total > 5_000 else vals
                summary = build_distribution_summary(sample, str(col), n_observations=n_total)
                if summary is not None:
                    chart_summaries.append(summary)

        rep = KoryxaReport(
            title=resolved_title,
            sana_diagnosis=self.diagnose(),
            vera_analysis=self.analyze(),
            lang=lang,
            anova=anova,
            kruskal=kruskal,
            evt=evt,
            evt_diagnostics=evt_diagnostics,
            bootstrap=bootstrap,
            portfolio_risk=portfolio_risk,
            pd_validation=pd_validation,
            drift=drift,
            grade_distribution=grade_dist,
            chart_summaries=chart_summaries or None,
        )
        if output_html is not None:
            rep.to_html(output_html)
        return rep

    def visualiser(
        self,
        output_html: str | Path | None = None,
        *,
        title: str | None = None,
        lang: Literal["en", "fr"] = "fr",
        anova: AnovaResult | None = None,
        kruskal: KruskalResult | None = None,
        evt: EvtResult | None = None,
        evt_diagnostics: EvtDiagnosticsResult | None = None,
        bootstrap: BootstrapCiResult | None = None,
        portfolio_risk: PortfolioRiskResult | None = None,
        pd_validation: PdValidationResult | None = None,
        drift: DriftReportResult | None = None,
    ) -> KoryxaReport:
        """French alias for `report()` (defaults to French localization `lang='fr'`)."""
        return self.report(
            output_html=output_html,
            title=title,
            lang=lang,
            anova=anova,
            kruskal=kruskal,
            evt=evt,
            evt_diagnostics=evt_diagnostics,
            bootstrap=bootstrap,
            portfolio_risk=portfolio_risk,
            pd_validation=pd_validation,
            drift=drift,
        )
