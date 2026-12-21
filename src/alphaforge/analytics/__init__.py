"""Analytics utilities for AlphaForge."""

from alphaforge.analytics.attribution import compute_oos_attribution, summarize_oos_attribution
from alphaforge.analytics.cost_sensitivity import CostShocks, compute_oos_cost_sensitivity
from alphaforge.analytics.factor_diagnostics import (
    FactorDiagnosticsError,
    compute_grouped_ic_series,
    compute_ic_decay_series,
    compute_ic_decay_summary,
    compute_ic_series,
    compute_quantile_bucket_returns,
    compute_quantile_cumulative_returns,
    compute_quantile_spread_series,
    compute_rolling_ic_series,
    compute_signal_coverage_by_date,
    compute_signal_coverage_by_date_and_group,
    summarize_ic,
    summarize_grouped_ic,
    summarize_quantile_spread_stability,
    summarize_rolling_ic,
    summarize_signal_coverage,
    summarize_signal_coverage_by_group,
)
from alphaforge.analytics.parameter_stability import ParameterStability, compute_parameter_stability
from alphaforge.analytics.parameter_sweep import (
    ParameterSweepError,
    format_parameter_sweep_results,
    validate_parameter_sweep_results,
)
from alphaforge.analytics.performance import (
    AnalyticsError,
    compute_drawdown_series,
    format_performance_summary,
    format_relative_performance_summary,
    summarize_backtest,
    summarize_relative_performance,
)
from alphaforge.analytics.walk_forward import (
    WalkForwardError,
    format_walk_forward_report,
    validate_walk_forward_results,
)

__all__ = [
    "AnalyticsError",
    "CostShocks",
    "FactorDiagnosticsError",
    "ParameterStability",
    "ParameterSweepError",
    "VisualizationError",
    "WalkForwardError",
    "compute_grouped_ic_series",
    "compute_ic_decay_series",
    "compute_ic_decay_summary",
    "compute_ic_series",
    "compute_oos_attribution",
    "compute_oos_cost_sensitivity",
    "compute_parameter_stability",
    "compute_quantile_bucket_returns",
    "compute_quantile_cumulative_returns",
    "compute_quantile_spread_series",
    "compute_rolling_ic_series",
    "compute_signal_coverage_by_date",
    "compute_signal_coverage_by_date_and_group",
    "compute_drawdown_series",
    "format_parameter_sweep_results",
    "format_performance_summary",
    "format_relative_performance_summary",
    "format_walk_forward_report",
    "save_compare_summary_chart",
    "save_walk_forward_comparison_chart",
    "summarize_ic",
    "summarize_grouped_ic",
    "summarize_quantile_spread_stability",
    "summarize_rolling_ic",
    "summarize_backtest",
    "summarize_oos_attribution",
    "summarize_relative_performance",
    "summarize_signal_coverage",
    "summarize_signal_coverage_by_group",
    "save_coverage_summary_chart",
    "save_coverage_timeseries_chart",
    "save_drawdown_chart",
    "save_exposure_turnover_chart",
    "save_grouped_coverage_summary_chart",
    "save_grouped_coverage_timeseries_chart",
    "save_grouped_ic_summary_chart",
    "save_grouped_ic_timeseries_chart",
    "save_ic_cumulative_chart",
    "save_ic_decay_chart",
    "save_ic_series_chart",
    "save_nav_overview_chart",
    "save_quantile_cumulative_chart",
    "save_quantile_bucket_chart",
    "save_quantile_spread_chart",
    "save_rolling_benchmark_risk_chart",
    "save_walk_forward_oos_chart",
    "validate_parameter_sweep_results",
    "validate_walk_forward_results",
]


def __getattr__(name: str):
    """Defer chart imports so numerical workflows leave the plotting backend alone."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from alphaforge.analytics import visualization

    return getattr(visualization, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
