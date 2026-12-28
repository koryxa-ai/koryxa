# VERA — Verified Quantitative Analytics & Bilingual Reporting

`Vera` combines deterministic statistical analysis, research-grade inference, dynamic SHA-256 V2 dataset fingerprinting, and self-contained bilingual (EN/FR) HTML/JSON/PDF reporting.

---

## 1. Robust Descriptive Statistics & Complete Correlation Matrix

```python
from koryxa import Vera

vera = Vera(df)              # Accepts pd.DataFrame or Merqalor instance
stats = vera.analyze()       # French alias: vera.statistiques()
print(vera.data_sha256)      # Dynamically recomputed canonical SHA-256 V2
print(stats["correlation_matrix"])  # Full symmetric Pearson matrix (no fake zeros)
```

---

## 2. Group Comparisons & Multiple Testing

```python
anova = vera.anova("expected_loss", "sector")       # F, p-value, eta_squared, excluded_groups_count
kruskal = vera.kruskal("expected_loss", "sector")   # Non-parametric H-test
fdr = Vera.multiple_testing([0.001, 0.02, 0.05], method="fdr_bh", alpha=0.05)
```

Degenerate zero-variance inputs raise `DegenerateStatisticError`; insufficient groups raise `InsufficientDataError`.

---

## 3. Extreme Value Theory (EVT / GPD) & Parametric Bootstrap Diagnostics

```python
evt = vera.extreme_value("expected_loss", threshold_quantile=0.90, var_quantile=0.99)
diag = vera.evt_diagnostics(
    "expected_loss",
    threshold_quantiles=(0.80, 0.85, 0.90, 0.95),
    var_quantile=0.99,
    n_gof_bootstrap=199,
    seed=42,
)
```

- Strict domain checks prevent extrapolating VaR below the fitted threshold.
- `extreme_value()` returns generic `"var"` and `"expected_shortfall"` (with `"var_99"` / `"expected_shortfall_99"` aliases only when `var_quantile == 0.99`).
- `evt_diagnostics()` calibrates KS goodness-of-fit p-values via parametric bootstrap with per-replicate GPD re-fitting, and recommends a threshold balancing GOF, sample power, and stability of $(\hat{\xi}, \hat{\beta}^*)$.

---

## 4. Bootstrap Confidence Intervals (Percentile & BCa)

```python
ci = vera.bootstrap_ci("expected_loss", statistic="median", confidence=0.95, n_resamples=2_000, seed=42)
```

Supports `"mean"`, `"median"`, `"std"`, `"mad"`, `"iqr"` with mid-rank BCa tie handling (matching `scipy.stats.bootstrap`) and explicit `jackknife_method` (`"exact"` for $n \le 500$, `"grouped_stratified"` for $n > 500$).

---

## 5. Discrete Transfer Entropy & Permutation Test

```python
te = vera.transfer_entropy("source", "target", bins=5, lag=1)
te_test = vera.transfer_entropy_test("source", "target", bins=5, lag=1, n_permutations=500, seed=42)
```

- Preserves ties and encodes low-cardinality/binary series directly.
- Constant series strictly return `0.0` bits.
- `transfer_entropy_test()` exposes both signed `effective_te_raw_bits` and clamped `effective_te_bits` (Marschinski-Kantz) alongside Monte Carlo permutation p-values with finite-sample (+1) rank correction.

---

## 6. Bilingual Standalone Reporting (HTML / Jupyter / JSON / PDF)

```python
rep_en = vera.report("report_en.html", lang="en", anova=anova, evt=evt, bootstrap=ci)
rep_fr = vera.visualiser("rapport_fr.html", anova=anova, evt=evt, bootstrap=ci)
rep_fr.to_json("rapport_fr.json")
rep_fr.to_pdf("rapport_fr.pdf")  # Optional local headless Edge/Chrome/Chromium
```

Every report embeds pure vector SVG charts (means overview, histograms + Tukey boxplots, full correlation heatmap, A–E risk grades, portfolio/EVT risk ladders, PD calibration curve), strict RFC 8259 JSON with aggregated `chart_summaries`, and cryptographic `report_sha256`.
