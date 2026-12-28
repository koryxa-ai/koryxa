"""SANA — Deterministic Data Quality Diagnostic, Schema, Constraints, Drift & Auditable Cleaning."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from koryxa._hashing import dataframe_sha256
from koryxa.exceptions import DataTypeError, InsufficientDataError, ValidationError
from koryxa.types import (
    CleaningAction,
    CleaningAuditResult,
    ColumnDriftResult,
    ConstraintCheckResult,
    ConstraintViolation,
    DriftReportResult,
    NearDuplicateMatch,
    NearDuplicatesResult,
    SanaColumnSchema,
    SanaDiagnosisResult,
    SanaProposal,
    SchemaValidationResult,
    SchemaViolation,
    ScorePenaltyItem,
)

_ALLOWED_SCHEMA_RULES = frozenset(
    {"required", "dtype", "nullable", "min_value", "max_value", "allowed_values", "unique"}
)
_CONSTRAINT_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=|<=|>=|<|>)\s*"
    r"([A-Za-z_][A-Za-z0-9_]*|[+-]?\d+(?:\.\d+)?)\s*$"
)


@dataclass(frozen=True)
class _RoleEntry:
    key: Any
    name: str
    role: Literal["date", "identifier", "measure", "dimension"]
    dtype: str
    missing_count: int
    unique_count: int

    def to_schema(self) -> SanaColumnSchema:
        return {
            "name": self.name,
            "role": self.role,
            "dtype": self.dtype,
            "missing_count": self.missing_count,
            "unique_count": self.unique_count,
        }


class Sana:
    """Inspects tabular datasets, validates schemas/constraints, detects drift, and cleans safely."""

    def __init__(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise DataTypeError("Sana expects a pandas DataFrame.")
        self.df = data

    @staticmethod
    def _effective_missing_count(series: pd.Series[Any]) -> int:
        na_count = int(series.isna().sum())
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_na = series.dropna().astype(str).str.strip()
            blank_count = int((non_na == "").sum())
            return na_count + blank_count
        return na_count

    def _infer_roles(self) -> list[_RoleEntry]:
        roles: list[_RoleEntry] = []
        for col in self.df.columns:
            s = self.df[col]
            name = str(col)
            lower = name.lower()
            role: Literal["date", "identifier", "measure", "dimension"]
            if pd.api.types.is_datetime64_any_dtype(s) or "date" in lower:
                role = "date"
            elif lower.startswith("id") or lower.endswith("_id"):
                role = "identifier"
            elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                role = "measure"
            else:
                role = "dimension"
            roles.append(
                _RoleEntry(
                    key=col,
                    name=name,
                    role=role,
                    dtype=str(s.dtype),
                    missing_count=self._effective_missing_count(s),
                    unique_count=int(s.nunique(dropna=True)),
                )
            )
        return roles

    def diagnose(self) -> SanaDiagnosisResult:
        """Run deterministic quality checks with transparent score breakdown and action plan."""
        df = self.df
        n_rows, n_cols = int(len(df)), int(len(df.columns))
        roles = self._infer_roles()
        proposals: list[SanaProposal] = []
        breakdown: list[ScorePenaltyItem] = []
        total_missing = sum(c.missing_count for c in roles)

        if n_rows == 0 or n_cols == 0:
            return {
                "agent": "SANA",
                "status": "empty",
                "rows": n_rows,
                "columns": n_cols,
                "missing_cells": total_missing,
                "exact_duplicate_rows": 0,
                "quality_score": 0.0,
                "score_breakdown": [
                    {
                        "category": "empty_dataset",
                        "column": "__table__",
                        "penalty": 100.0,
                        "reason": "Dataset has zero rows or zero columns.",
                        "reason_code": "empty_dataset",
                        "reason_params": {},
                    }
                ],
                "schema": [r.to_schema() for r in roles],
                "proposals": [
                    {
                        "category": "empty_dataset",
                        "column": "__table__",
                        "severity": "high",
                        "affected_rows": 0,
                        "recommendation": "provide_non_empty_dataset",
                    }
                ],
            }

        penalty = 0.0

        # 1. Exact duplicate rows
        exact_dups = int(df.duplicated().sum())
        if exact_dups > 0:
            p_val = min(20.0, 20.0 * exact_dups / n_rows)
            penalty += p_val
            breakdown.append(
                {
                    "category": "duplicates",
                    "column": "__row__",
                    "penalty": round(p_val, 4),
                    "reason": f"{exact_dups} exact duplicate row(s) detected.",
                    "reason_code": "duplicates",
                    "reason_params": {"count": exact_dups},
                }
            )
            proposals.append(
                {
                    "category": "duplicates",
                    "column": "__row__",
                    "severity": "high",
                    "affected_rows": exact_dups,
                    "recommendation": "flag_or_drop_exact_duplicates",
                }
            )

        for col_info in roles:
            col_key = col_info.key
            col_name = col_info.name
            s = df[col_key]

            # 2. Identifier duplicate keys (excluding missing/blank keys)
            if col_info.role == "identifier":
                non_blank = s.dropna().astype(str).str.strip()
                non_blank = non_blank[non_blank != ""]
                dup_keys = int(non_blank.duplicated().sum())
                if dup_keys > 0:
                    p_val = min(15.0, 5.0 + dup_keys)
                    penalty += p_val
                    breakdown.append(
                        {
                            "category": "duplicate_key",
                            "column": col_name,
                            "penalty": round(p_val, 4),
                            "reason": f"{dup_keys} duplicate identifier key(s) in '{col_name}'.",
                            "reason_code": "duplicate_key",
                            "reason_params": {"count": dup_keys, "column": col_name},
                        }
                    )
                    proposals.append(
                        {
                            "category": "duplicate_key",
                            "column": col_name,
                            "severity": "high",
                            "affected_rows": dup_keys,
                            "recommendation": "flag_duplicate_key",
                        }
                    )

            # 3. Missing values (including blank strings)
            miss = col_info.missing_count
            if miss > 0:
                miss_ratio = miss / n_rows
                p_val = min(15.0, miss_ratio * 30.0)
                penalty += p_val
                breakdown.append(
                    {
                        "category": "missing_values",
                        "column": col_name,
                        "penalty": round(p_val, 4),
                        "reason": f"{miss} missing/blank cell(s) ({miss_ratio:.1%}) in '{col_name}'.",
                        "reason_code": "missing_values",
                        "reason_params": {
                            "count": miss,
                            "pct": round(miss_ratio * 100.0, 1),
                            "column": col_name,
                        },
                    }
                )
                proposals.append(
                    {
                        "category": "missing_values",
                        "column": col_name,
                        "severity": "high" if miss_ratio > 0.15 else "medium",
                        "affected_rows": miss,
                        "missing_ratio": round(miss_ratio, 4),
                        "recommendation": (
                            "median_imputation" if col_info.role == "measure" else "flag_missing"
                        ),
                    }
                )

            # 4. Constant columns
            if col_info.unique_count <= 1 and n_rows > 1:
                p_val = 3.0
                penalty += p_val
                breakdown.append(
                    {
                        "category": "constant_column",
                        "column": col_name,
                        "penalty": round(p_val, 4),
                        "reason": f"Column '{col_name}' has <= 1 distinct value.",
                        "reason_code": "constant_column",
                        "reason_params": {"column": col_name},
                    }
                )
                proposals.append(
                    {
                        "category": "constant_column",
                        "column": col_name,
                        "severity": "low",
                        "affected_rows": n_rows,
                        "recommendation": "review_or_drop_constant",
                    }
                )

            # 5. Robust MAD outlier check with IQR fallback and zero-spread protection
            if col_info.role == "measure":
                vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
                if vals.size >= 8:
                    med = float(np.median(vals))
                    mad = float(np.median(np.abs(vals - med)))
                    if mad > 0.0:
                        mod_z = 0.6745 * (vals - med) / mad
                        outliers = int(np.sum(np.abs(mod_z) > 3.5))
                        method = "mad"
                    else:
                        q1, q3 = np.percentile(vals, [25, 75])
                        iqr = float(q3 - q1)
                        if iqr > 0.0:
                            outliers = int(np.sum((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)))
                            method = "iqr_fallback"
                        else:
                            outliers = int(np.sum(vals != med))
                            method = "degenerate_zero_spread"
                    if outliers > 0:
                        p_val = min(10.0, (outliers / vals.size) * 25.0)
                        penalty += p_val
                        breakdown.append(
                            {
                                "category": "outliers_mad",
                                "column": col_name,
                                "penalty": round(p_val, 4),
                                "reason": f"{outliers} outlier(s) in '{col_name}' via {method}.",
                                "reason_code": "outliers_mad",
                                "reason_params": {
                                    "count": outliers,
                                    "column": col_name,
                                    "method": method,
                                },
                            }
                        )
                        proposals.append(
                            {
                                "category": "outliers_mad",
                                "column": col_name,
                                "severity": "low" if method == "degenerate_zero_spread" else "medium",
                                "affected_rows": outliers,
                                "method": method,
                                "recommendation": (
                                    "review_zero_spread_extremes"
                                    if method == "degenerate_zero_spread"
                                    else "winsorize_or_review_extremes"
                                ),
                            }
                        )

        quality_score = round(max(0.0, min(100.0, 100.0 - penalty)), 1)
        return {
            "agent": "SANA",
            "status": "ok",
            "rows": n_rows,
            "columns": n_cols,
            "missing_cells": total_missing,
            "exact_duplicate_rows": exact_dups,
            "quality_score": quality_score,
            "score_breakdown": breakdown,
            "schema": [r.to_schema() for r in roles],
            "proposals": proposals,
        }

    def validate_schema(self, rules: Mapping[str, Mapping[str, Any]]) -> SchemaValidationResult:
        """Validate dataset against declarative column schema rules."""
        if not rules:
            raise ValidationError("Schema rules mapping cannot be empty.")

        violations: list[SchemaViolation] = []
        n_rules_checked = 0

        for col, spec in rules.items():
            unknown = set(spec.keys()) - _ALLOWED_SCHEMA_RULES
            if unknown:
                raise ValidationError(f"Unknown schema rule(s) for '{col}': {', '.join(sorted(unknown))}")

            required = bool(spec.get("required", True))
            n_rules_checked += 1
            if col not in self.df.columns:
                if required:
                    violations.append(
                        {
                            "column": col,
                            "rule": "required",
                            "affected_rows": len(self.df),
                            "message": f"Required column '{col}' is missing.",
                        }
                    )
                continue

            s = self.df[col]
            if "dtype" in spec:
                n_rules_checked += 1
                expected = spec["dtype"]
                ok_dtype = (
                    (
                        expected == "numeric"
                        and pd.api.types.is_numeric_dtype(s)
                        and not pd.api.types.is_bool_dtype(s)
                    )
                    or (
                        expected == "string"
                        and (pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s))
                    )
                    or (expected == "bool" and pd.api.types.is_bool_dtype(s))
                    or (expected == "date" and pd.api.types.is_datetime64_any_dtype(s))
                )
                if not ok_dtype:
                    violations.append(
                        {
                            "column": col,
                            "rule": "dtype",
                            "affected_rows": len(self.df),
                            "message": f"Expected dtype '{expected}' for '{col}', got '{s.dtype}'.",
                        }
                    )

            if spec.get("nullable") is False:
                n_rules_checked += 1
                n_miss = self._effective_missing_count(s)
                if n_miss > 0:
                    violations.append(
                        {
                            "column": col,
                            "rule": "nullable",
                            "affected_rows": n_miss,
                            "message": f"Column '{col}' contains {n_miss} null/blank value(s).",
                        }
                    )

            if "min_value" in spec:
                n_rules_checked += 1
                lo = float(spec["min_value"])
                nums = pd.to_numeric(s, errors="coerce").dropna()
                bad = int((nums < lo).sum())
                if bad > 0:
                    violations.append(
                        {
                            "column": col,
                            "rule": "min_value",
                            "affected_rows": bad,
                            "message": f"{bad} value(s) in '{col}' fall below minimum {lo}.",
                        }
                    )

            if "max_value" in spec:
                n_rules_checked += 1
                hi = float(spec["max_value"])
                nums = pd.to_numeric(s, errors="coerce").dropna()
                bad = int((nums > hi).sum())
                if bad > 0:
                    violations.append(
                        {
                            "column": col,
                            "rule": "max_value",
                            "affected_rows": bad,
                            "message": f"{bad} value(s) in '{col}' exceed maximum {hi}.",
                        }
                    )

            if "allowed_values" in spec:
                n_rules_checked += 1
                allowed = set(spec["allowed_values"])
                non_null = s.dropna()
                bad = int((~non_null.isin(allowed)).sum())
                if bad > 0:
                    violations.append(
                        {
                            "column": col,
                            "rule": "allowed_values",
                            "affected_rows": bad,
                            "message": f"{bad} value(s) in '{col}' outside allowed set.",
                        }
                    )

            if spec.get("unique") is True:
                n_rules_checked += 1
                dups = int(s.dropna().duplicated().sum())
                if dups > 0:
                    violations.append(
                        {
                            "column": col,
                            "rule": "unique",
                            "affected_rows": dups,
                            "message": f"Column '{col}' has {dups} duplicate non-null value(s).",
                        }
                    )

        return {
            "passed": len(violations) == 0,
            "n_rules_checked": n_rules_checked,
            "n_violations": len(violations),
            "violations": violations,
        }

    def check_constraints(
        self,
        constraints: Mapping[str, Callable[[pd.DataFrame], pd.Series[Any]] | str],
    ) -> ConstraintCheckResult:
        """Evaluate multi-column business constraints (callables or safe comparison expressions)."""
        if not constraints:
            raise ValidationError("constraints mapping cannot be empty.")

        n_rows = len(self.df)
        results: list[ConstraintViolation] = []
        failed_rules = 0

        for name, rule in constraints.items():
            if callable(rule):
                mask = rule(self.df)
                if not isinstance(mask, pd.Series) or len(mask) != n_rows:
                    raise ValidationError(
                        f"Constraint '{name}' callable must return a boolean Series of length {n_rows}."
                    )
                if not mask.index.equals(self.df.index):
                    raise ValidationError(
                        f"Constraint '{name}' callable returned a Series with misaligned index."
                    )
                if not pd.api.types.is_bool_dtype(mask.dtype):
                    # Allow nullable object Series containing strictly Python bools / NA, reject strings etc.
                    non_na_vals = mask.dropna().tolist()
                    if any(not isinstance(v, (bool, np.bool_)) for v in non_na_vals):
                        raise ValidationError(
                            f"Constraint '{name}' callable must return strictly boolean values "
                            f"(got dtype '{mask.dtype}')."
                        )
                valid_mask = mask.map(lambda v: bool(v) if pd.notna(v) else False).astype(bool)
            elif isinstance(rule, str):
                m = _CONSTRAINT_RE.match(rule)
                if m is None:
                    raise ValidationError(
                        f"Unsupported constraint expression '{rule}'. "
                        "Use '<col> <op> <col_or_number>' with ==, !=, <, <=, >, >=."
                    )
                lhs_name, op, rhs_token = m.group(1), m.group(2), m.group(3)
                if lhs_name not in self.df.columns:
                    raise ValidationError(f"Column '{lhs_name}' not found in DataFrame.")
                lhs = pd.to_numeric(self.df[lhs_name], errors="coerce")
                rhs_missing = pd.Series(False, index=self.df.index)
                rhs: Any
                if rhs_token in self.df.columns:
                    rhs = pd.to_numeric(self.df[rhs_token], errors="coerce")
                    rhs_missing = rhs.isna()
                else:
                    try:
                        rhs = float(rhs_token)
                    except ValueError as exc:
                        raise ValidationError(
                            f"Unknown column or numeric literal '{rhs_token}' in constraint '{name}'."
                        ) from exc
                # Missing/non-numeric values strictly fail all comparisons (including !=)
                any_missing = lhs.isna() | rhs_missing
                if op == "==":
                    raw_cmp = lhs == rhs
                elif op == "!=":
                    raw_cmp = lhs != rhs
                elif op == "<":
                    raw_cmp = lhs < rhs
                elif op == "<=":
                    raw_cmp = lhs <= rhs
                elif op == ">":
                    raw_cmp = lhs > rhs
                else:
                    raw_cmp = lhs >= rhs
                valid_mask = (~any_missing) & raw_cmp.fillna(False).astype(bool)
            else:
                raise DataTypeError(f"Constraint '{name}' must be a callable or expression string.")

            failed = int((~valid_mask).sum())
            passed = failed == 0
            if not passed:
                failed_rules += 1
            results.append(
                {
                    "name": name,
                    "passed": passed,
                    "failed_rows": failed,
                    "failure_rate": round(failed / n_rows, 6) if n_rows > 0 else 0.0,
                }
            )

        return {
            "passed": failed_rules == 0,
            "n_rules": len(results),
            "n_failed_rules": failed_rules,
            "results": results,
        }

    def find_near_duplicates(
        self,
        column: str,
        *,
        threshold: float = 0.85,
        max_rows: int = 2_000,
    ) -> NearDuplicatesResult:
        """Detect fuzzy / near-duplicate string records using normalized SequenceMatcher."""
        if column not in self.df.columns:
            raise ValidationError(f"Column '{column}' not found in DataFrame.")
        if not math.isfinite(threshold) or not (0.50 <= threshold <= 1.0):
            raise ValidationError("threshold must be between 0.50 and 1.0.")
        if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 2:
            raise ValidationError("max_rows must be an integer >= 2.")

        series = self.df[column].iloc[:max_rows]
        entries: list[tuple[int, str, str]] = []
        for idx, raw_val in enumerate(series.tolist()):
            if pd.isna(raw_val):
                continue
            raw_s = str(raw_val)
            norm_s = re.sub(r"\s+", " ", raw_s.strip().lower())
            if norm_s:
                entries.append((idx, raw_s, norm_s))

        matches: list[NearDuplicateMatch] = []
        n = len(entries)
        for i in range(n):
            idx_a, raw_a, norm_a = entries[i]
            len_a = len(norm_a)
            for j in range(i + 1, n):
                idx_b, raw_b, norm_b = entries[j]
                if raw_a == raw_b:
                    continue  # exact raw duplicates are already tracked by diagnose()
                len_b = len(norm_b)
                # Exact SequenceMatcher upper bound: 2 * min(|a|, |b|) / (|a| + |b|)
                if (2.0 * min(len_a, len_b)) / (len_a + len_b) < threshold:
                    continue
                if norm_a == norm_b:
                    sim = 1.0
                else:
                    matcher = SequenceMatcher(None, norm_a, norm_b)
                    if matcher.quick_ratio() < threshold:
                        continue
                    sim = matcher.ratio()
                if sim >= threshold:
                    matches.append(
                        {
                            "row_a": idx_a,
                            "row_b": idx_b,
                            "value_a": raw_a,
                            "value_b": raw_b,
                            "similarity": round(sim, 4),
                        }
                    )

        matches.sort(key=lambda item: item["similarity"], reverse=True)
        return {
            "column": column,
            "threshold": threshold,
            "rows_scanned": min(len(self.df), max_rows),
            "matches_count": len(matches),
            "matches": matches,
        }

    def detect_drift(
        self,
        reference_df: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        psi_bins: int = 10,
    ) -> DriftReportResult:
        """Detect statistical data drift vs a reference DataFrame (PSI + KS / TVD)."""
        if not isinstance(reference_df, pd.DataFrame):
            raise DataTypeError("reference_df must be a pandas DataFrame.")
        if len(reference_df) == 0 or len(self.df) == 0:
            raise InsufficientDataError("Both reference and current DataFrames must be non-empty.")
        if isinstance(psi_bins, bool) or not isinstance(psi_bins, int) or psi_bins < 2:
            raise ValidationError("psi_bins must be an integer >= 2.")

        common = [c for c in self.df.columns if c in reference_df.columns]
        if columns is not None:
            missing = [c for c in columns if c not in common]
            if missing:
                raise ValidationError(f"Column(s) not present in both DataFrames: {', '.join(missing)}")
            target_cols: list[Any] = list(columns)
        else:
            target_cols = common

        if not target_cols:
            raise ValidationError("No common columns found between current and reference DataFrames.")

        eps = 1e-6
        col_results: list[ColumnDriftResult] = []
        drifted: list[str] = []

        for col in target_cols:
            ref_s = reference_df[col]
            cur_s = self.df[col]
            col_name = str(col)
            if (
                pd.api.types.is_numeric_dtype(ref_s)
                and pd.api.types.is_numeric_dtype(cur_s)
                and not pd.api.types.is_bool_dtype(ref_s)
                and not pd.api.types.is_bool_dtype(cur_s)
            ):
                ref_v = pd.to_numeric(ref_s, errors="coerce").dropna().to_numpy(dtype=float)
                cur_v = pd.to_numeric(cur_s, errors="coerce").dropna().to_numpy(dtype=float)
                ref_v = ref_v[np.isfinite(ref_v)]
                cur_v = cur_v[np.isfinite(cur_v)]
                if ref_v.size < 2 or cur_v.size < 2:
                    continue
                if np.all(ref_v == ref_v[0]):
                    # Degenerate constant reference: 3-way split (< c, == c, > c)
                    c_ref = float(ref_v[0])
                    ref_hist = np.array([0, int(ref_v.size), 0], dtype=float)
                    cur_hist = np.array(
                        [
                            int(np.sum(cur_v < c_ref)),
                            int(np.sum(cur_v == c_ref)),
                            int(np.sum(cur_v > c_ref)),
                        ],
                        dtype=float,
                    )
                else:
                    quantiles = np.linspace(0.0, 1.0, psi_bins + 1)[1:-1]
                    inner_edges = np.unique(np.quantile(ref_v, quantiles))
                    edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
                    ref_hist, _ = np.histogram(ref_v, bins=edges)
                    cur_hist, _ = np.histogram(cur_v, bins=edges)
                q_prob = np.maximum(ref_hist / ref_v.size, eps)
                p_prob = np.maximum(cur_hist / cur_v.size, eps)
                q_prob /= float(np.sum(q_prob))
                p_prob /= float(np.sum(p_prob))
                psi = float(np.sum((p_prob - q_prob) * np.log(p_prob / q_prob)))
                ks_res = stats.ks_2samp(ref_v, cur_v)
                ks_stat = float(ks_res.statistic)
                ks_p = float(ks_res.pvalue)
                sev: Literal["none", "moderate", "significant"]
                if psi >= 0.25 or (ks_stat >= 0.25 and ks_p < 0.01):
                    sev = "significant"
                elif psi >= 0.10 or (ks_stat >= 0.15 and ks_p < 0.05):
                    sev = "moderate"
                else:
                    sev = "none"
                if sev != "none":
                    drifted.append(col_name)
                col_results.append(
                    {
                        "column": col_name,
                        "kind": "numeric",
                        "psi": round(max(0.0, psi), 6),
                        "severity": sev,
                        "ks_statistic": round(ks_stat, 6),
                        "ks_p_value": round(ks_p, 6),
                    }
                )
            else:
                ref_c = ref_s.dropna().astype(str).value_counts(normalize=True)
                cur_c = cur_s.dropna().astype(str).value_counts(normalize=True)
                cats = sorted(set(ref_c.index).union(set(cur_c.index)))
                if not cats:
                    continue
                q_arr = np.array([float(ref_c.get(c, 0.0)) for c in cats], dtype=float)
                p_arr = np.array([float(cur_c.get(c, 0.0)) for c in cats], dtype=float)
                tvd = 0.5 * float(np.sum(np.abs(p_arr - q_arr)))
                q_s = np.maximum(q_arr, eps)
                p_s = np.maximum(p_arr, eps)
                q_s /= float(np.sum(q_s))
                p_s /= float(np.sum(p_s))
                psi = float(np.sum((p_s - q_s) * np.log(p_s / q_s)))
                sev = "significant" if psi >= 0.25 else ("moderate" if psi >= 0.10 else "none")
                if sev != "none":
                    drifted.append(col_name)
                col_results.append(
                    {
                        "column": col_name,
                        "kind": "categorical",
                        "psi": round(max(0.0, psi), 6),
                        "severity": sev,
                        "tvd": round(tvd, 6),
                    }
                )

        max_psi = max((c["psi"] for c in col_results), default=0.0)
        return {
            "n_columns_checked": len(col_results),
            "drifted_columns": drifted,
            "max_psi": round(max_psi, 6),
            "columns": col_results,
        }

    def clean(self, *, drop_exact_duplicates: bool = True) -> tuple[pd.DataFrame, list[str]]:
        """Return a non-destructive cleaned copy of the DataFrame and applied actions."""
        out = self.df.copy(deep=True)
        actions: list[str] = []
        if drop_exact_duplicates:
            before = len(out)
            out = out.drop_duplicates()
            removed = before - len(out)
            if removed > 0:
                actions.append(f"Removed {removed} exact duplicate row(s).")
        return out, actions

    def clean_with_audit(
        self,
        *,
        drop_exact_duplicates: bool = True,
        trim_strings: bool = False,
        impute_numeric_median: bool = False,
    ) -> tuple[pd.DataFrame, CleaningAuditResult]:
        """Non-destructive cleaning with cryptographic before/after SHA-256 transformation audit trail."""
        before_sha = dataframe_sha256(self.df)
        rows_before = len(self.df)
        out = self.df.copy(deep=True)
        actions: list[CleaningAction] = []

        if trim_strings:
            for col in out.columns:
                s = out[col]
                if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
                    non_na = s.notna()
                    stripped = s.where(~non_na, s.astype(str).str.strip())
                    changed = int((non_na & (s.astype(str) != stripped.astype(str))).sum())
                    if changed > 0:
                        out[col] = stripped
                        actions.append(
                            {
                                "action": "trim_strings",
                                "column": str(col),
                                "affected_rows": changed,
                                "detail": f"Trimmed leading/trailing whitespace in {changed} cell(s).",
                            }
                        )

        if drop_exact_duplicates:
            before = len(out)
            out = out.drop_duplicates()
            removed = before - len(out)
            if removed > 0:
                actions.append(
                    {
                        "action": "drop_exact_duplicates",
                        "column": "__row__",
                        "affected_rows": removed,
                        "detail": f"Removed {removed} exact duplicate row(s).",
                    }
                )

        if impute_numeric_median:
            for col in out.columns:
                s = out[col]
                if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                    n_na = int(s.isna().sum())
                    if n_na > 0 and n_na < len(out):
                        med = float(s.median())
                        out[col] = s.fillna(med)
                        actions.append(
                            {
                                "action": "impute_numeric_median",
                                "column": str(col),
                                "affected_rows": n_na,
                                "detail": f"Imputed {n_na} missing value(s) with median {med:.4f}.",
                            }
                        )

        audit: CleaningAuditResult = {
            "rows_before": rows_before,
            "rows_after": len(out),
            "before_sha256": before_sha,
            "after_sha256": dataframe_sha256(out),
            "actions": actions,
        }
        return out, audit
