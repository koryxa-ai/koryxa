"""Reproducible public benchmark: 10,000 synthetic credits (MERQALOR -> SANA -> VERA -> HTML/JSON)."""

from __future__ import annotations

import time
from pathlib import Path

from koryxa import Merqalor, Sana, Vera


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    cohort = Merqalor.generate_synthetic_cohort(n=10_000, seed=2026)
    t_gen = time.perf_counter() - t0

    t1 = time.perf_counter()
    sana_diag = Sana(cohort).diagnose()
    t_sana = time.perf_counter() - t1

    t2 = time.perf_counter()
    vera = Vera(cohort)
    stats_res = vera.analyze()
    anova_res = vera.anova("expected_loss", "sector")
    evt_res = vera.extreme_value("expected_loss", threshold_quantile=0.90)
    rep = vera.report(
        out_dir / "benchmark_10k_report.html",
        title="KORYXA — 10,000 Synthetic Credits Benchmark",
    )
    rep.to_json(out_dir / "benchmark_10k_report.json")
    t_vera = time.perf_counter() - t2

    grade_dist = cohort["risk_grade"].value_counts().sort_index().to_dict()
    print("=== KORYXA 10,000-Credit Reproducible Benchmark ===")
    print(f"Cohort generation (10,000 loans) : {t_gen:.3f} s | Grades: {grade_dist}")
    print(f"SANA quality diagnosis           : {t_sana:.3f} s (score={sana_diag['quality_score']}/100)")
    print(f"VERA analytics + ANOVA + EVT     : {t_vera:.3f} s")
    print(
        f"ANOVA Expected Loss ~ Sector     : F={anova_res['f_statistic']:.2f}, "
        f"p={anova_res['p_value']:.4f}, eta2={anova_res['eta_squared']:.6f}"
    )
    print(
        f"EVT/GPD Tail Risk (99% VaR EL)   : {evt_res['var_99']:,.2f} XOF "
        f"(ES 99%: {evt_res['expected_shortfall_99']:,.2f} XOF)"
    )
    print(f"Dataset SHA-256                  : {stats_res['data_sha256']}")
    print(f"Report written to                : {out_dir / 'benchmark_10k_report.html'}")


if __name__ == "__main__":
    main()
