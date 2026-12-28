# SANA — Deterministic Data Quality & Drift Governance Agent

`Sana` audits tabular pandas DataFrames before modeling or reporting, with zero side effects on caller data and full cryptographic traceability.

---

## 1. Quality Diagnosis & Transparent Score Breakdown

```python
from koryxa import Sana

diag = Sana(df).diagnose()
print(diag["quality_score"])      # Bounded [0.0, 100.0]
print(diag["score_breakdown"])    # Exact itemized penalties + structured reason_code/reason_params
print(diag["proposals"])          # Actionable remediation plan
```

Checks include exact duplicates, non-blank duplicate identifier keys, missing and whitespace-only cells, constant columns, and robust outliers (`mad` → `iqr_fallback` → `degenerate_zero_spread`).

---

## 2. Declarative Schema Validation

```python
schema_res = Sana(df).validate_schema({
    "loan_id": {"required": True, "dtype": "string", "nullable": False, "unique": True},
    "capital": {"dtype": "numeric", "min_value": 1.0, "max_value": 1e9},
    "risk_grade": {"allowed_values": ["A", "B", "C", "D", "E"]},
})
```

Supported rules: `required`, `dtype` (`numeric`, `string`, `bool`, `date`), `nullable`, `min_value`, `max_value`, `allowed_values`, `unique`.

---

## 3. Safe Multi-Column Business Constraints (Zero `eval`)

```python
res = Sana(df).check_constraints({
    "el_le_ead": "expected_loss <= ead",
    "positive_capital": "capital > 0",
    "dti_bound": lambda d: d["dti"] <= 0.80,
})
```

- Expressions are strictly parsed via regex (`==`, `!=`, `<`, `<=`, `>`, `>=`) — **never `eval()`**.
- Missing values fail all comparisons (including `!=`).
- Callables must return a strictly boolean `pd.Series` whose index matches `df.index`.

---

## 4. Fuzzy Near-Duplicates

```python
near = Sana(df).find_near_duplicates("client_name", threshold=0.85, max_rows=2_000)
```

Normalizes case and whitespace, excludes exact raw duplicates, uses the exact `SequenceMatcher` length upper bound $2\min(|a|, |b|)/(|a|+|b|)$ so the pre-filter introduces no false negatives relative to `SequenceMatcher.ratio()` within scanned rows, and returns matches sorted by similarity.

---

## 5. Statistical Data Drift (PSI + KS / TVD)

```python
drift = Sana(current_df).detect_drift(reference_df, columns=["capital", "sector"], psi_bins=10)
```

- **Numeric columns**: PSI (with constant-reference 3-way split protection) + two-sample KS test (`ks_statistic`, `ks_p_value`). Severity combines PSI and KS effect size to flag major distributional shifts (including shifts on constant references) under the configured thresholds.
- **Categorical columns**: category frequency PSI + Total Variation Distance (`tvd`).

---

## 6. Auditable Non-Destructive Cleaning

```python
cleaned_df, audit = Sana(df).clean_with_audit(
    drop_exact_duplicates=True,
    trim_strings=True,
    impute_numeric_median=True,
)
print(audit["before_sha256"], "->", audit["after_sha256"])
```

The original DataFrame is never mutated; `before_sha256` and `after_sha256` use KORYXA's canonical SHA-256 V2 format.
