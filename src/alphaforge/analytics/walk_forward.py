"""Formatting utilities for conservative walk-forward evaluation results."""

from __future__ import annotations

from functools import partial

import pandas as pd

from alphaforge.analytics.performance import (
    TRADING_DAYS_PER_YEAR,
    compute_active_risk,
    compute_drawdown_series,
    format_active_risk,
    format_performance_summary,
)
from alphaforge.common.errors import AlphaForgeError
from alphaforge.common.validation import (
    normalize_non_empty_string_series as _common_string_series,
    parse_numeric_series as _common_numeric_series,
    require_columns as _common_require_columns,
)


class WalkForwardError(AlphaForgeError):
    """Raised when walk-forward result tables or settings are invalid."""


_REQUIRED_WALK_FORWARD_COLUMNS = (
    "fold_index",
    "parameter_name",
    "selected_parameter_value",
    "signal_column",
    "selection_metric",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
    "train_selection_score",
    "train_cumulative_return",
    "train_mean_ic",
    "test_cumulative_return",
    "test_max_drawdown",
    "test_sharpe_ratio",
    "test_mean_ic",
    "test_joint_coverage_ratio",
)

_NUMERIC_WALK_FORWARD_COLUMNS = (
    "fold_index",
    "selected_parameter_value",
    "train_selection_score",
    "train_cumulative_return",
    "train_mean_ic",
    "test_cumulative_return",
    "test_max_drawdown",
    "test_sharpe_ratio",
    "test_mean_ic",
    "test_joint_coverage_ratio",
)

# Older saved reports predate the continuous out-of-sample portfolio.
_ACCOUNTING_COLUMNS = ("test_total_turnover", "test_transaction_cost")
BENCHMARK_METRICS = (
    "benchmark_cumulative_return",
    "excess_cumulative_return",
    "max_relative_drawdown",
)
ACTIVE_RISK_METRICS = ("active_observations", "tracking_error", "information_ratio")
_BENCHMARK_COLUMNS = tuple(f"test_{key}" for key in BENCHMARK_METRICS)
_ACTIVE_RISK_COLUMNS = tuple(f"test_{key}" for key in ACTIVE_RISK_METRICS)

_STRING_WALK_FORWARD_COLUMNS = (
    "parameter_name",
    "signal_column",
    "selection_metric",
    "train_start",
    "train_end",
    "test_start",
    "test_end",
)


def summarize_walk_forward_benchmark(daily: pd.DataFrame) -> dict[str, float]:
    """Measure one test slice from its own starting wealth and pre-return peak."""
    # A fold can start underwater on the continuous path. Recompute its local peak.
    relative = compute_drawdown_series(daily, return_column="relative_return")
    # Use paired arithmetic spreads for risk, including cash days and all costs.
    tracking_error, information_ratio = compute_active_risk(
        daily["net_return"], daily["benchmark_return"]
    )
    return {
        "benchmark_cumulative_return": float((1.0 + daily["benchmark_return"]).prod() - 1.0),
        "excess_cumulative_return": float(relative["nav"].iloc[-1] - 1.0),
        "max_relative_drawdown": float(relative["drawdown"].min()),
        "active_observations": len(daily),
        "tracking_error": tracking_error,
        "information_ratio": information_ratio,
    }


def validate_walk_forward_results(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a walk-forward fold summary table."""
    if not isinstance(frame, pd.DataFrame):
        raise WalkForwardError("walk-forward results must be a pandas DataFrame.")

    _common_require_columns(
        frame.columns,
        _REQUIRED_WALK_FORWARD_COLUMNS,
        source="walk-forward results",
        error_factory=WalkForwardError,
        verb="are",
    )

    accounting = [column for column in _ACCOUNTING_COLUMNS if column in frame]
    benchmark_columns = _BENCHMARK_COLUMNS
    if any(column in frame for column in _ACTIVE_RISK_COLUMNS):
        benchmark_columns += _ACTIVE_RISK_COLUMNS
    if any(column in frame for column in benchmark_columns):
        _common_require_columns(
            frame.columns, benchmark_columns, source="walk-forward benchmark results",
            error_factory=WalkForwardError, verb="are",
        )
        accounting.extend(benchmark_columns)
    dataset = frame.loc[:, [*_REQUIRED_WALK_FORWARD_COLUMNS, *accounting]].copy()
    if dataset.empty:
        raise WalkForwardError("walk-forward results must contain at least one row.")

    for column in (*_NUMERIC_WALK_FORWARD_COLUMNS, *accounting):
        dataset[column] = _common_numeric_series(
            dataset[column],
            column_name=column,
            source="walk-forward results",
            error_factory=WalkForwardError,
            # Short folds may lack completed labels or enough returns for sample estimates.
            allow_missing=column in {
                "train_mean_ic", "test_mean_ic", "test_sharpe_ratio",
                "test_tracking_error", "test_information_ratio",
            },
            require_finite=column in benchmark_columns,
            missing_values_are_invalid=True,
            verb="contain",
        )

    if "test_active_observations" in dataset:
        count = dataset["test_active_observations"]
        tracking_error = dataset["test_tracking_error"]
        ratio = dataset["test_information_ratio"]
        if (count < 1).any() or (count % 1 != 0).any():
            raise WalkForwardError("test_active_observations must contain positive integers.")
        if (tracking_error < 0).any() or not tracking_error.notna().eq(count >= 2).all():
            raise WalkForwardError(
                "test_tracking_error must be blank for one day and non-negative otherwise."
            )
        if not ratio.notna().eq(tracking_error > 0).all():
            raise WalkForwardError(
                "test_information_ratio must be present exactly when test_tracking_error is positive."
            )

    for column in _STRING_WALK_FORWARD_COLUMNS:
        dataset[column] = _common_string_series(
            dataset[column],
            column_name=column,
            source="walk-forward results",
            error_factory=WalkForwardError,
            verb="contain",
        )

    return dataset.reset_index(drop=True)


def format_benchmark_folds(dataset: pd.DataFrame) -> dict[str, pd.Series]:
    """Format optional fold metrics for both single-run and comparison tables."""
    columns = {
        column: dataset[column].map(_format_percent)
        for column in _BENCHMARK_COLUMNS if column in dataset
    }
    for key in ACTIVE_RISK_METRICS:
        column = f"test_{key}"
        if column in dataset:
            columns[column] = dataset[column].map(partial(format_active_risk, key))
    return columns


def format_walk_forward_report(
    fold_results: pd.DataFrame,
    overall_summary: pd.Series,
    *,
    include_folds: bool = True,
) -> str:
    """Format walk-forward fold results and combined OOS performance as plain text."""
    dataset = validate_walk_forward_results(fold_results)
    formatted = dataset.copy()

    formatted["fold_index"] = formatted["fold_index"].map(lambda value: str(int(value)))
    formatted["selected_parameter_value"] = formatted["selected_parameter_value"].map(
        lambda value: str(int(value))
    )
    for column in (
        "train_cumulative_return",
        "test_cumulative_return",
        "test_max_drawdown",
        "test_joint_coverage_ratio",
    ):
        formatted[column] = formatted[column].map(_format_percent)
    for column in ("train_mean_ic", "test_sharpe_ratio", "test_mean_ic"):
        formatted[column] = formatted[column].map(_format_number)
    if "test_total_turnover" in formatted:
        formatted["test_total_turnover"] = formatted["test_total_turnover"].map(
            _format_number
        )
    if "test_transaction_cost" in formatted:
        formatted["test_transaction_cost"] = formatted["test_transaction_cost"].map(
            _format_percent
        )
    formatted = formatted.assign(**format_benchmark_folds(dataset))

    selection_metric = dataset.loc[0, "selection_metric"]
    if selection_metric == "cumulative_return":
        formatted["train_selection_score"] = formatted["train_selection_score"].map(
            _format_percent
        )
    else:
        formatted["train_selection_score"] = formatted["train_selection_score"].map(
            _format_number
        )

    summary_lines = [
        "Walk-Forward Summary",
        f"Folds: {len(dataset)}",
        f"Parameter: {dataset.loc[0, 'parameter_name']}",
        f"Selection Metric: {selection_metric}",
    ]
    if "total_transaction_cost" in overall_summary:
        total_cost = _format_percent(overall_summary["total_transaction_cost"])
        summary_lines.append(f"Sum of OOS Daily Costs: {total_cost}")
    for key, label in (
        ("benchmark_cumulative_return", "OOS Benchmark Return"),
        ("excess_cumulative_return", "OOS Cumulative Excess Return"),
        ("max_relative_drawdown", "OOS Max Relative Drawdown"),
    ):
        if key in overall_summary:
            summary_lines.append(f"{label}: {_format_percent(overall_summary[key])}")

    if "active_observations" in overall_summary:
        for key, label in (
            ("active_observations", "OOS Active Observations"),
            ("tracking_error", "OOS Tracking Error"),
            ("information_ratio", "OOS Information Ratio"),
        ):
            summary_lines.append(f"{label}: {format_active_risk(key, overall_summary[key])}")
        summary_lines.append(f"Annualization: {TRADING_DAYS_PER_YEAR} trading days")

    sections = ["\n".join(summary_lines), format_performance_summary(overall_summary)]
    if include_folds:
        sections.append("Walk-Forward Folds\n" + formatted.to_string(index=False))
    return "\n\n".join(sections)


def _format_percent(value: float) -> str:
    """Format a decimal value as a percentage."""
    if pd.isna(value):
        return "NaN"
    return f"{value:.2%}"


def _format_number(value: float) -> str:
    """Format a numeric scalar with two decimals."""
    if pd.isna(value):
        return "NaN"
    return f"{value:.2f}"
