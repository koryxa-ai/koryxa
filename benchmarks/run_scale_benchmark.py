"""Reproducible multi-scale benchmark: 10k, 100k, and 1M synthetic credits + RSS, tracemalloc & repeats."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy

from koryxa import Merqalor, Sana, Vera


def _get_peak_rss_mb() -> float | None:
    """Return process Peak Working Set (Windows) or Peak RSS (Linux/macOS) in MiB."""
    if sys.platform == "win32":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(usage.ru_maxrss / divisor, 2)
    except Exception:
        return None


def _run_volume_once(n: int, *, seed: int = 2026) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()
    cohort = Merqalor.generate_synthetic_cohort(n=n, seed=seed)
    t_gen = time.perf_counter() - t0

    t1 = time.perf_counter()
    sana_diag = Sana(cohort).diagnose()
    t_sana = time.perf_counter() - t1

    t2 = time.perf_counter()
    vera_res = Vera(cohort).analyze()
    t_vera = time.perf_counter() - t2

    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "n_credits": n,
        "generation_s": round(t_gen, 4),
        "sana_diagnose_s": round(t_sana, 4),
        "vera_analyze_s": round(t_vera, 4),
        "total_s": round(t_gen + t_sana + t_vera, 4),
        "peak_tracemalloc_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        "process_peak_rss_mb": _get_peak_rss_mb(),
        "sana_score": sana_diag["quality_score"],
        "data_sha256": vera_res["data_sha256"],
    }


def _run_volume(n: int, *, seed: int = 2026, repeats: int = 1) -> dict[str, Any]:
    runs = [_run_volume_once(n, seed=seed) for _ in range(repeats)]
    totals = [r["total_s"] for r in runs]
    last = dict(runs[-1])
    last["repeats"] = repeats
    last["median_total_s"] = round(statistics.median(totals), 4)
    last["min_total_s"] = round(min(totals), 4)
    last["max_total_s"] = round(max(totals), 4)
    return last


def main() -> None:
    parser = argparse.ArgumentParser(description="KORYXA multi-scale benchmark (10k / 100k / 1M).")
    parser.add_argument(
        "--volumes",
        type=int,
        nargs="+",
        default=[10_000, 100_000, 1_000_000],
        help="Credit portfolio sizes to benchmark.",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Repetitions per volume.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    env_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }

    print("=== KORYXA Multi-Scale Performance Benchmark ===")
    volume_results: list[dict[str, Any]] = []
    for n in args.volumes:
        r = _run_volume(n, seed=args.seed, repeats=args.repeats)
        volume_results.append(r)
        print(
            f"N={n:>9,d} | gen={r['generation_s']:.3f}s | sana={r['sana_diagnose_s']:.3f}s | "
            f"vera={r['vera_analyze_s']:.3f}s | TOTAL={r['median_total_s']:.3f}s | "
            f"tracemalloc={r['peak_tracemalloc_mb']:.1f} MiB | RSS_peak={r['process_peak_rss_mb']} MiB"
        )

    # Separate benchmarks for correlated portfolio Monte-Carlo & parametric bootstrap EVT diagnostics
    sample_port = Merqalor.generate_synthetic_cohort(n=1_000, seed=args.seed)
    t_mc0 = time.perf_counter()
    mc_res = Merqalor.simulate_portfolio_risk(
        sample_port, asset_correlation=0.15, n_simulations=10_000, seed=args.seed
    )
    t_mc = time.perf_counter() - t_mc0

    t_evt0 = time.perf_counter()
    evt_diag = Vera(sample_port).evt_diagnostics(
        "expected_loss", threshold_quantiles=(0.85, 0.90), n_gof_bootstrap=99, seed=args.seed
    )
    t_evt = time.perf_counter() - t_evt0

    print(
        f"Portfolio Copula (1,000 loans x 10,000 sims): {t_mc:.3f}s | "
        f"VaR 99%={mc_res['portfolio_var']:,.2f} | ES 99%={mc_res['portfolio_expected_shortfall']:,.2f}"
    )
    print(
        f"EVT GOF Diagnostics (1,000 obs, 2 thresholds x 99 boot): {t_evt:.3f}s | "
        f"rec_q={evt_diag['recommended_threshold_quantile']}"
    )

    payload = {
        "environment": env_info,
        "seed": args.seed,
        "repeats": args.repeats,
        "operations_measured": [
            "Merqalor.generate_synthetic_cohort",
            "Sana.diagnose",
            "Vera.analyze",
        ],
        "volumes": volume_results,
        "specialized": {
            "portfolio_copula": {
                "n_loans": 1_000,
                "n_simulations": 10_000,
                "asset_correlation": 0.15,
                "var_quantile": 0.99,
                "duration_s": round(t_mc, 4),
                "analytical_expected_loss": mc_res["analytical_expected_loss"],
                "portfolio_var": mc_res["portfolio_var"],
                "portfolio_expected_shortfall": mc_res["portfolio_expected_shortfall"],
            },
            "evt_diagnostics": {
                "n_observations": 1_000,
                "threshold_quantiles": [0.85, 0.90],
                "n_gof_bootstrap": 99,
                "duration_s": round(t_evt, 4),
                "recommended_threshold_quantile": evt_diag["recommended_threshold_quantile"],
                "xi_stability_std": evt_diag["xi_stability_std"],
            },
        },
        "final_process_peak_rss_mb": _get_peak_rss_mb(),
    }
    out_file = out_dir / "scale_benchmark.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Benchmark JSON saved to: {out_file}")


if __name__ == "__main__":
    main()
