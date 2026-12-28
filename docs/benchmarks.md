# Reproducible Performance & Scaling Benchmarks

All KORYXA benchmarks run 100% locally on synthetic portfolios generated deterministically with `seed=2026`.

---

## 1. Reference Hardware & Software Environment

| Component | Value |
|---|---|
| **OS** | Windows 11 (x86_64) |
| **CPU** | Intel Core i7-10850H (Intel64 Family 6 Model 165) |
| **Python** | 3.12.10 |
| **NumPy / pandas / SciPy** | 2.5.5 / 3.1.2 / 1.18.1 |
| **Seed** | `2026` |

---

## 2. Multi-Scale Pipeline Benchmark (`10k` / `100k` / `1M` Credits)

Operations measured end-to-end per volume:
1. `Merqalor.generate_synthetic_cohort(n=N, seed=2026)`
2. `Sana(cohort).diagnose()`
3. `Vera(cohort).analyze()` (including robust MAD/IQR stats, top Pearson/Spearman pairs, a complete symmetric Pearson matrix for up to 6 key variables, and canonical SHA-256 V2)

Reproduce locally from the repository or `sdist`:

```bash
python benchmarks/run_scale_benchmark.py --volumes 10000 100000 1000000 --repeats 3
```

| Portfolio Size | Target | Median Total (`repeats=3`) | Min / Max Total | `tracemalloc` Peak | Process Peak RSS |
|---:|---:|---:|---:|---:|---:|
| **10,000 credits** | `< 1 s` | **`0.7501 s`** | `0.7358 s` / `0.7575 s` | `4.66 MiB` | `129.10 MiB` |
| **100,000 credits** | `< 10 s` | **`3.8844 s`** | `3.8595 s` / `3.9308 s` | `45.56 MiB` | `190.61 MiB` |
| **1,000,000 credits** | `< 120 s` | **`40.3828 s`** | `40.1310 s` / `40.6402 s` | `454.05 MiB` | `792.22 MiB` |

*(Exact values, per-stage timings of the final repetition, and canonical SHA-256 V2 digests are recorded in [`benchmarks/output/scale_benchmark.json`](../benchmarks/output/scale_benchmark.json).)*

---

## 3. Specialized Quantitative Benchmarks

Measured separately in `benchmarks/run_scale_benchmark.py`:

| Workload | Parameters | Typical Runtime | Verified Key Metrics |
|---|---|---:|---|
| **Correlated Portfolio Copula** (`simulate_portfolio_risk`) | 1,000 loans × 10,000 simulations, $\rho = 0.15$, $q = 0.99$ | **`~0.15 s`** | EL = `212.06M`, VaR 99% = `667.75M`, ES 99% = `764.37M` XOF |
| **EVT GOF Diagnostics** (`evt_diagnostics`) | 1,000 observations, 2 thresholds (`0.85`, `0.90`) × 99 parametric bootstrap GPD re-fits | **`~7.3 s`** | Recommended threshold = `0.90`, $\sigma(\hat{\xi}) = 0.0473$ |
| **Full 10k Report Benchmark** (`run_10k_benchmark.py`) | 10,000 loans + SANA + VERA + ANOVA + EVT + HTML/JSON report | **`~0.65 s`** | Balanced grades `A: 1091, B: 3544, C: 3578, D: 1487, E: 300` |
