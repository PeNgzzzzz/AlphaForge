"""Compare training scores and fixed-parameter returns across completed test windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.analytics.walk_forward import WalkForwardError
from alphaforge.common.validation import (
    normalize_non_empty_string_series,
    normalize_positive_int,
    parse_numeric_series,
    require_columns,
)


@dataclass(frozen=True)
class ParameterStability:
    """Per-fold evidence and one summary row per candidate in original input order."""

    candidate_folds: pd.DataFrame
    by_parameter: pd.DataFrame


_TRAIN = ["train_cumulative_return", "train_sharpe_ratio", "train_mean_ic"]
_FIXED = ["fixed_test_cumulative_return", "fixed_test_total_turnover", "fixed_test_transaction_cost"]
_DATES = ["train_start", "train_end", "test_start", "test_end"]


def compute_parameter_stability(
    folds: pd.DataFrame,
    candidate_folds: pd.DataFrame,
    *,
    values: list[int],
    train_periods: int,
    test_periods: int,
) -> ParameterStability:
    """Reconstruct decisions from raw scores, then compare net returns per trading day.

    Each candidate supplies its three training metrics and its own fixed test
    return, turnover and fees. The fold results supply dates and realized returns.
    Ranks, decisions and gaps are always recomputed in the original candidate order.
    """
    if not isinstance(folds, pd.DataFrame) or not isinstance(candidate_folds, pd.DataFrame):
        raise WalkForwardError("Parameter stability requires fold and candidate DataFrames.")
    for name, periods in [("train_periods", train_periods), ("test_periods", test_periods)]:
        normalize_positive_int(periods, parameter_name=name, error_factory=WalkForwardError)
    if not isinstance(values, list) or not values:
        raise WalkForwardError("Parameter stability requires the ordered candidate values.")
    for value in values:
        normalize_positive_int(value, parameter_name="candidate value", error_factory=WalkForwardError)
    if len(set(values)) != len(values):
        raise WalkForwardError("Parameter stability requires unique candidate values.")
    folds = _validated_folds(folds)
    metric = folds.iloc[0]["selection_metric"]
    rows = _candidate_grid(candidate_folds, len(folds), values)
    rows["parameter_name"] = folds.iloc[0]["parameter_name"]
    rows["selection_metric"] = metric
    timeline = folds.set_index("fold_index")
    for column in _DATES:
        rows[column] = rows["fold_index"].map(timeline[column])

    # Equal scores share a rank. Only the first tied candidate in --values wins.
    # Missing scores stay blank instead of becoming zero or negative infinity.
    rows["train_selection_score"] = rows[f"train_{metric}"]
    rows["train_rank"] = rows.groupby("fold_index")["train_selection_score"].rank(
        method="min", ascending=False
    )
    winners = rows.loc[rows["train_rank"].eq(1)].drop_duplicates("fold_index")
    rows["selected"] = rows.index.isin(winners.index)
    _check_selected(winners.reset_index(drop=True), folds.reset_index(drop=True))

    rows["train_daily_return"] = _daily_rate(rows["train_cumulative_return"], train_periods)
    rows["fixed_test_daily_return"] = _daily_rate(rows["fixed_test_cumulative_return"], test_periods)
    rows["daily_return_gap"] = rows["fixed_test_daily_return"] - rows["train_daily_return"]
    # The selected path can inherit a different position than the fixed path.
    # Record its realized result only once per fold, on the actual winner.
    realized = timeline["test_cumulative_return"]
    rows["realized_test_cumulative_return"] = rows["fold_index"].map(realized).where(rows["selected"])
    rows["realized_test_daily_return"] = rows["fold_index"].map(_daily_rate(realized, test_periods))
    rows["realized_test_daily_return"] = rows["realized_test_daily_return"].where(rows["selected"])
    rows["realized_daily_return_gap"] = rows["realized_test_daily_return"] - rows["train_daily_return"]
    columns = [
        "fold_index", "parameter_name", "parameter_value", "selection_metric", *_DATES,
        "train_selection_score", "train_rank", "selected", *_TRAIN, *_FIXED, "train_daily_return",
        "fixed_test_daily_return", "daily_return_gap", "realized_test_cumulative_return",
        "realized_test_daily_return", "realized_daily_return_gap",
    ]
    return ParameterStability(rows[columns], _summarize(rows))


def _normalize_numbers(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    """Normalize a private copy, allowing only undefined Sharpe and IC values."""
    for column in columns:
        if pd.api.types.is_bool_dtype(frame[column]):
            raise WalkForwardError(f"{source} requires numbers for {column}.")
        values = parse_numeric_series(
            frame[column], column_name=column, source=source, error_factory=WalkForwardError,
            allow_missing=column in ("train_sharpe_ratio", "train_mean_ic"), require_finite=True,
        )
        frame[column] = values if column in ("fold_index", "parameter_value") else values.astype(float)


def _validated_folds(source: pd.DataFrame) -> pd.DataFrame:
    numbers = [
        "fold_index", "selected_parameter_value", "train_selection_score",
        "train_cumulative_return", "train_mean_ic", "test_cumulative_return",
    ]
    labels = ["parameter_name", "selection_metric", *_DATES]
    require_columns(
        source.columns, [*numbers, *labels],
        source="results.csv", error_factory=WalkForwardError,
    )
    numbers.extend(c for c in ("test_total_turnover", "test_transaction_cost") if c in source)
    folds = source[[*numbers, *labels]].copy()
    _normalize_numbers(folds, numbers, "results.csv")
    for column in labels:
        folds[column] = normalize_non_empty_string_series(
            folds[column], column_name=column, source="results.csv", error_factory=WalkForwardError,
        )
    if folds.empty or folds["fold_index"].tolist() != list(range(1, len(folds) + 1)):
        raise WalkForwardError("Parameter stability requires consecutive folds starting at 1.")
    if (
        folds["parameter_name"].nunique(dropna=False) != 1
        or folds["selection_metric"].nunique(dropna=False) != 1
        or f"train_{folds.iloc[0]['selection_metric']}" not in _TRAIN
    ):
        raise WalkForwardError("Parameter stability requires one parameter and selection metric.")
    dates = folds[_DATES].apply(pd.to_datetime, format="%Y-%m-%d", errors="coerce")
    if (
        dates.isna().any().any()
        or not dates["train_start"].is_monotonic_increasing
        or not dates["train_start"].is_unique
        or (dates["train_start"] > dates["train_end"]).any()
        or (dates["train_end"] >= dates["test_start"]).any()
        or (dates["test_start"] > dates["test_end"]).any()
        or (dates["train_end"] != dates["test_end"].shift()).iloc[1:].any()
    ):
        raise WalkForwardError("Candidate folds require ordered training and disjoint test dates.")
    return folds


def _candidate_grid(source: pd.DataFrame, fold_count: int, values: list[int]) -> pd.DataFrame:
    """Require every candidate in every fold, even candidates that never won."""
    keys = ["fold_index", "parameter_value"]
    columns = [*keys, *_TRAIN, *_FIXED]
    require_columns(source.columns, columns, source="candidate_folds", error_factory=WalkForwardError)
    rows = source[columns].copy()
    _normalize_numbers(rows, columns, "candidate_folds")
    grid = pd.MultiIndex.from_product([range(1, fold_count + 1), values], names=keys)
    rows = rows.set_index(keys)
    if not rows.index.is_unique or len(rows) != len(grid) or not grid.isin(rows.index).all():
        raise WalkForwardError("Expected one candidate_folds row per fold_index and parameter_value.")
    if (rows[["fixed_test_total_turnover", "fixed_test_transaction_cost"]] < 0).any().any():
        raise WalkForwardError("Fixed-parameter turnover and transaction costs must be non-negative.")
    return rows.reindex(grid).reset_index()


def _check_selected(selected: pd.DataFrame, folds: pd.DataFrame) -> None:
    if len(selected) != len(folds) or not selected["parameter_value"].eq(
        folds["selected_parameter_value"]
    ).all():
        raise WalkForwardError("Candidate training scores disagree with the selected parameter.")
    for column in ("train_selection_score", "train_cumulative_return", "train_mean_ic"):
        if not np.allclose(selected[column], folds[column], rtol=1e-9, atol=1e-12, equal_nan=True):
            raise WalkForwardError(f"Selected candidate disagrees with results.csv on {column}.")

    # Both portfolios start from cash and are identical until the first switch.
    same_history = selected["parameter_value"].eq(selected.iloc[0]["parameter_value"]).cummin()
    for fixed in _FIXED:
        column = fixed.removeprefix("fixed_")
        if column in folds and not np.allclose(
            selected.loc[same_history, fixed], folds.loc[same_history, column], rtol=1e-9, atol=1e-12
        ):
            raise WalkForwardError(f"Initial fixed-parameter path disagrees on {column}.")


def _daily_rate(returns: pd.Series, periods: int) -> pd.Series:
    """Compare folds of unequal length without annualizing short samples."""
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise WalkForwardError("Parameter stability requires finite, positive fold growth.")
    return np.expm1(np.log1p(returns) / periods)


def _summarize(rows: pd.DataFrame) -> pd.DataFrame:
    # Training windows overlap. Average their equivalent daily rates and compound
    # only the non-overlapping fixed-parameter test windows.
    grouped = rows.groupby("parameter_value", sort=False)
    summary = grouped.agg(
        parameter_name=("parameter_name", "first"),
        selection_metric=("selection_metric", "first"),
        fold_count=("fold_index", "size"),
        valid_score_count=("train_selection_score", "count"),
        mean_train_rank=("train_rank", "mean"),
        selection_count=("selected", "sum"),
        selection_frequency=("selected", "mean"),
        mean_train_daily_return=("train_daily_return", "mean"),
        mean_fixed_test_daily_return=("fixed_test_daily_return", "mean"),
        mean_daily_return_gap=("daily_return_gap", "mean"),
        mean_realized_daily_return_gap=("realized_daily_return_gap", "mean"),
        fixed_oos_total_turnover=("fixed_test_total_turnover", "sum"),
        fixed_oos_transaction_cost=("fixed_test_transaction_cost", "sum"),
    )
    growth = (1 + rows["fixed_test_cumulative_return"]).groupby(rows["parameter_value"]).prod()
    totals = summary[["fixed_oos_total_turnover", "fixed_oos_transaction_cost"]]
    if not np.isfinite(growth).all() or (growth <= 0).any() or not np.isfinite(totals).all().all():
        raise WalkForwardError("Invalid compounded growth, turnover or fees on a fixed OOS path.")
    summary["fixed_oos_cumulative_return"] = growth - 1
    return summary.reset_index()
