"""Decision dates, fill lags, rebalance phase and turnover periods."""

from __future__ import annotations

from typing import Mapping

import pandas as pd

from alphaforge.backtest.validation import BacktestError


def fill_delay_periods(fill_timing: str) -> int:
    """Map close-to-close fill timing labels to extra target delay periods."""
    if fill_timing == "close":
        return 0
    if fill_timing == "next_close":
        return 1
    raise BacktestError(f"Unsupported fill_timing: {fill_timing}.")


def session_targets(
    panel: pd.DataFrame, sessions: pd.DatetimeIndex, delay: int,
) -> tuple[pd.Series, pd.Series]:
    """Look up each decision on the portfolio calendar without filling across gaps."""
    decision = panel["date"].map(sessions.to_series().shift(delay))
    keys = pd.MultiIndex.from_frame(panel[["date", "symbol"]])
    requested = pd.MultiIndex.from_arrays([decision, panel["symbol"]])
    weights = panel["target_weight"].set_axis(keys).reindex(requested).set_axis(panel.index)
    return decision.where(weights.notna()), weights.fillna(0.0)


def build_rebalance_date_lookup(
    dates: pd.Series,
    *,
    rebalance_frequency: str,
) -> dict[pd.Timestamp, bool]:
    """Map each unique date to whether it is a rebalance date."""
    unique_dates = pd.Series(pd.Index(dates).unique()).sort_values().reset_index(drop=True)
    if rebalance_frequency == "daily":
        return {pd.Timestamp(date): True for date in unique_dates}

    if rebalance_frequency == "weekly":
        grouped = unique_dates.groupby(unique_dates.dt.to_period("W-SUN"), sort=False)
    else:
        grouped = unique_dates.groupby(unique_dates.dt.to_period("M"), sort=False)

    rebalance_dates = {pd.Timestamp(group.iloc[0]) for _, group in grouped}
    return {pd.Timestamp(date): pd.Timestamp(date) in rebalance_dates for date in unique_dates}


def build_active_rebalance_stagger_lookup(
    rebalance_dates: Mapping[pd.Timestamp, bool],
    *,
    rebalance_stagger_count: int,
) -> dict[pd.Timestamp, int]:
    """Map each date to the active stagger bucket, or -1 on non-rebalance dates."""
    active_buckets: dict[pd.Timestamp, int] = {}
    rebalance_ordinal = 0
    for date in sorted(rebalance_dates):
        if rebalance_dates[date]:
            active_buckets[pd.Timestamp(date)] = (
                rebalance_ordinal % rebalance_stagger_count
            )
            rebalance_ordinal += 1
        else:
            active_buckets[pd.Timestamp(date)] = -1
    return active_buckets


def turnover_budget_period_key(date: pd.Timestamp, *, frequency: str) -> str:
    """Return the state key for a configured turnover budget period."""
    if frequency == "all":
        return "all"
    if frequency == "annual":
        return str(date.to_period("Y"))
    return str(date.to_period("M"))
