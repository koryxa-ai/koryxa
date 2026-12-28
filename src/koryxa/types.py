"""Strict TypedDict contracts for KORYXA public API outputs (PEP 561).

Note: ``from __future__ import annotations`` is intentionally omitted here so
Python 3.11+ evaluates ``NotRequired`` and ``TypedDict.__optional_keys__``
natively at runtime for full introspection fidelity.
"""

from typing import Literal, NotRequired, TypedDict


class ExpectedLossResult(TypedDict):
    pd: float
    lgd: float
    ead: float
    expected_loss: float
    expected_loss_rate: float


class RiskEvaluationResult(TypedDict):
    horizon: str
    monthly_payment: float
    dti: float
    ltv: float
    pd: float
    lgd: float
    ead: float
    expected_loss: float
    expected_loss_rate: float
    risk_grade: Literal["A", "B", "C", "D", "E"]
    risk_based_rate: float
    rate_adequacy_bps: float


class StressShocks(TypedDict):
    income_shock: float
    rate_shock: float
    collateral_shock: float


class StressTestResult(TypedDict):
    shocks: StressShocks
    baseline: RiskEvaluationResult
    stressed: RiskEvaluationResult
    delta_expected_loss: float
    delta_pd: float
    survives_dti_limit: bool


class ProbabilisticCapacityResult(TypedDict):
    metric_basis: str
    n_simulations: int
    seed: int
    dti_limit: float
    survival_probability: float
    breach_probability: float
    mean_dti: float
    p95_dti: float
    mean_expected_loss: float
    scenario_el_p95: float
    scenario_el_p99: float
    var_95_expected_loss: float
    var_99_expected_loss: float


class CalibrationBin(TypedDict):
    bin_index: int
    count: int
    mean_predicted_pd: float
    observed_default_rate: float
    abs_error: float


class PdValidationResult(TypedDict):
    n_observations: int
    n_defaults: int
    observed_default_rate: float
    mean_predicted_pd: float
    brier_score: float
    log_loss: float
    roc_auc: float
    gini: float
    ks_statistic: float
    ece: float
    hosmer_lemeshow_stat: float | None
    hosmer_lemeshow_p_value: float | None
    calibration_bins: list[CalibrationBin]


class PortfolioRiskResult(TypedDict):
    model: Literal["gaussian_copula_one_factor"]
    n_loans: int
    n_simulations: int
    seed: int
    asset_correlation: float
    var_quantile: float
    total_ead: float
    analytical_expected_loss: float
    simulated_expected_loss: float
    unexpected_loss: float
    portfolio_var: float
    portfolio_expected_shortfall: float
    economic_capital: float
    mean_default_rate: float
    max_simulated_loss: float


class SanaColumnSchema(TypedDict):
    name: str
    role: Literal["date", "identifier", "measure", "dimension"]
    dtype: str
    missing_count: int
    unique_count: int


class SanaProposal(TypedDict):
    category: str
    column: str
    severity: Literal["low", "medium", "high"]
    affected_rows: int
    recommendation: str
    missing_ratio: NotRequired[float]
    method: NotRequired[str]


class ScorePenaltyItem(TypedDict):
    category: str
    column: str
    penalty: float
    reason: str
    reason_code: NotRequired[str]
    reason_params: NotRequired[dict[str, str | int | float]]


class SanaDiagnosisResult(TypedDict):
    agent: Literal["SANA"]
    status: Literal["ok", "empty"]
    rows: int
    columns: int
    missing_cells: int
    exact_duplicate_rows: int
    quality_score: float
    score_breakdown: list[ScorePenaltyItem]
    schema: list[SanaColumnSchema]
    proposals: list[SanaProposal]


class SchemaViolation(TypedDict):
    column: str
    rule: str
    affected_rows: int
    message: str


class SchemaValidationResult(TypedDict):
    passed: bool
    n_rules_checked: int
    n_violations: int
    violations: list[SchemaViolation]


class ConstraintViolation(TypedDict):
    name: str
    passed: bool
    failed_rows: int
    failure_rate: float


class ConstraintCheckResult(TypedDict):
    passed: bool
    n_rules: int
    n_failed_rules: int
    results: list[ConstraintViolation]


class NearDuplicateMatch(TypedDict):
    row_a: int
    row_b: int
    value_a: str
    value_b: str
    similarity: float


class NearDuplicatesResult(TypedDict):
    column: str
    threshold: float
    rows_scanned: int
    matches_count: int
    matches: list[NearDuplicateMatch]


class ColumnDriftResult(TypedDict):
    column: str
    kind: Literal["numeric", "categorical"]
    psi: float
    severity: Literal["none", "moderate", "significant"]
    ks_statistic: NotRequired[float]
    ks_p_value: NotRequired[float]
    tvd: NotRequired[float]


class DriftReportResult(TypedDict):
    n_columns_checked: int
    drifted_columns: list[str]
    max_psi: float
    columns: list[ColumnDriftResult]


class CleaningAction(TypedDict):
    action: str
    column: str
    affected_rows: int
    detail: str


class CleaningAuditResult(TypedDict):
    rows_before: int
    rows_after: int
    before_sha256: str
    after_sha256: str
    actions: list[CleaningAction]


class VeraColumnStats(TypedDict):
    count: int
    mean: NotRequired[float]
    std: NotRequired[float | None]
    min: NotRequired[float]
    q1: NotRequired[float]
    median: NotRequired[float]
    q3: NotRequired[float]
    max: NotRequired[float]
    iqr: NotRequired[float]
    mad: NotRequired[float]
    skewness: NotRequired[float | None]
    kurtosis: NotRequired[float | None]
    outliers_mad: NotRequired[int]
    outliers_iqr: NotRequired[int]


class VeraCorrelation(TypedDict):
    col_a: str
    col_b: str
    n_valid: int
    pearson_r: float
    spearman_rho: float | None


class CorrelationMatrix(TypedDict):
    variables: list[str]
    matrix: list[list[float | None]]


class DistributionSummary(TypedDict):
    column: str
    n_observations: int
    sample_size: int
    min: float
    q1: float
    median: float
    q3: float
    max: float
    whisker_low: float
    whisker_high: float
    histogram_edges: list[float]
    histogram_counts: list[int]


class VeraAnalysisResult(TypedDict):
    engine: Literal["VERA"]
    rows: int
    columns: int
    missing_cells: int
    data_sha256: str
    numeric_stats: dict[str, VeraColumnStats]
    top_correlations: list[VeraCorrelation]
    correlation_matrix: CorrelationMatrix


class AnovaResult(TypedDict):
    test: Literal["one_way_anova"]
    groups_count: int
    excluded_groups_count: int
    f_statistic: float
    p_value: float
    eta_squared: float
    significant_0_05: bool


class KruskalResult(TypedDict):
    test: Literal["kruskal_wallis"]
    groups_count: int
    excluded_groups_count: int
    h_statistic: float
    p_value: float
    significant_0_05: bool


class MultipleTestingResult(TypedDict):
    method: str
    alpha: float
    adjusted_p_values: list[float]
    rejected: list[bool]


class EvtResult(TypedDict):
    method: Literal["evt_gpd_pot"]
    column: str
    threshold_quantile: float
    var_quantile: float
    threshold: float
    exceedances_count: int
    exceedance_rate: float
    shape_xi: float
    scale_beta: float
    var: float
    expected_shortfall: float | None
    var_99: NotRequired[float]
    expected_shortfall_99: NotRequired[float | None]


class EvtThresholdDiagnostic(TypedDict):
    threshold_quantile: float
    threshold: float
    exceedances_count: int
    mean_excess: float
    shape_xi: float
    scale_beta: float
    modified_scale: float
    ks_statistic: float
    ks_p_value: float
    ks_asymptotic_p_value: float
    var: float
    expected_shortfall: float | None


class EvtDiagnosticsResult(TypedDict):
    column: str
    var_quantile: float
    n_gof_bootstrap: int
    seed: int
    valid_thresholds_count: int
    recommended_threshold_quantile: float | None
    xi_stability_std: float | None
    thresholds: list[EvtThresholdDiagnostic]


class BootstrapCiResult(TypedDict):
    column: str
    statistic: Literal["mean", "median", "std", "mad", "iqr"]
    n_observations: int
    n_resamples: int
    confidence: float
    seed: int
    jackknife_method: Literal["exact", "grouped_stratified"]
    estimate: float
    bootstrap_se: float
    percentile_ci: tuple[float, float]
    bca_ci: tuple[float, float]


class TransferEntropyResult(TypedDict):
    method: Literal["transfer_entropy_plug_in"]
    source: str
    target: str
    lag: int
    bins: int
    n_transitions: int
    transfer_entropy_bits: float


class TransferEntropyTestResult(TypedDict):
    method: Literal["transfer_entropy_permutation"]
    source: str
    target: str
    lag: int
    bins: int
    n_transitions: int
    n_permutations: int
    seed: int
    observed_te_bits: float
    null_mean_bits: float
    null_p95_bits: float
    effective_te_raw_bits: float
    effective_te_bits: float
    p_value: float
    significant_0_05: bool


class ReportDict(TypedDict):
    title: str
    lang: Literal["en", "fr"]
    sana: SanaDiagnosisResult
    vera: VeraAnalysisResult
    report_sha256: str
    anova: NotRequired[AnovaResult]
    kruskal: NotRequired[KruskalResult]
    evt: NotRequired[EvtResult]
    evt_diagnostics: NotRequired[EvtDiagnosticsResult]
    bootstrap: NotRequired[BootstrapCiResult]
    portfolio_risk: NotRequired[PortfolioRiskResult]
    pd_validation: NotRequired[PdValidationResult]
    drift: NotRequired[DriftReportResult]
    grade_distribution: NotRequired[dict[str, int]]
    chart_summaries: NotRequired[list[DistributionSummary]]


class LoanSummaryDict(TypedDict):
    capital: float
    annual_rate: float
    duration_months: int
    monthly_payment: float
    total_interest: float
    total_repaid: float
    currency: str


class LoanSchedulePoint(TypedDict):
    month: int
    payment: float
    principal: float
    interest: float
    remaining_balance: float


class LoanReportDict(TypedDict):
    title: str
    lang: Literal["en", "fr"]
    engine: Literal["MERQALOR"]
    summary: LoanSummaryDict
    schedule_preview: list[LoanSchedulePoint]
    schedule_sha256: str
    report_sha256: str
    risk: NotRequired[RiskEvaluationResult]
    stress_test: NotRequired[StressTestResult]
    monte_carlo: NotRequired[ProbabilisticCapacityResult]


__all__ = [
    "AnovaResult",
    "BootstrapCiResult",
    "CalibrationBin",
    "CleaningAction",
    "CleaningAuditResult",
    "ColumnDriftResult",
    "ConstraintCheckResult",
    "ConstraintViolation",
    "CorrelationMatrix",
    "DistributionSummary",
    "DriftReportResult",
    "EvtDiagnosticsResult",
    "EvtResult",
    "EvtThresholdDiagnostic",
    "ExpectedLossResult",
    "KruskalResult",
    "LoanReportDict",
    "LoanSchedulePoint",
    "LoanSummaryDict",
    "MultipleTestingResult",
    "NearDuplicateMatch",
    "NearDuplicatesResult",
    "PdValidationResult",
    "PortfolioRiskResult",
    "ProbabilisticCapacityResult",
    "ReportDict",
    "RiskEvaluationResult",
    "SanaColumnSchema",
    "SanaDiagnosisResult",
    "SanaProposal",
    "SchemaValidationResult",
    "SchemaViolation",
    "ScorePenaltyItem",
    "StressShocks",
    "StressTestResult",
    "TransferEntropyResult",
    "TransferEntropyTestResult",
    "VeraAnalysisResult",
    "VeraColumnStats",
    "VeraCorrelation",
]
