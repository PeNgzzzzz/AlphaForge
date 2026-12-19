"""Prepare a complete daily research panel from provider-adjusted closes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError, parse_numeric_column
from alphaforge.data.benchmark_data import validate_benchmark_returns
from alphaforge.data.market_data import CANONICAL_OHLCV_COLUMNS, validate_ohlcv


def prepare_total_return_panel(
    frame: pd.DataFrame,
    *,
    symbols: set[str],
    benchmark: str,
    start: str,
    end: str,
    previous_benchmark_date: str,
    sessions: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Index adjusted OHLC to 100 at start, retaining native volume for reference.

    Supply one extra benchmark close and a complete rectangle of quotes. An
    inactive name still needs prices to mark residual inventory after removal.
    """
    if not symbols or benchmark in symbols:
        raise DataValidationError("Expected stocks and a separate benchmark.")
    if "adj_close" not in frame:
        raise DataValidationError("Total-return inputs require adj_close.")
    bars = validate_ohlcv(frame)
    bars["adj_close"] = parse_numeric_column(
        bars["adj_close"], column_name="adj_close", source="total-return panel",
    )
    numeric = ["open", "high", "low", "close", "volume", "adj_close"]
    if (
        not np.isfinite(bars[numeric]).all().all()
        or (bars[["adj_close", "volume"]] <= 0).any().any()
    ):
        raise DataValidationError("Expected finite bars with positive adjusted prices and volume.")

    reference = bars.loc[bars["symbol"].eq(benchmark)].set_index("date")["adj_close"]
    dates = reference.index[1:]
    if (
        len(reference) != sessions + 1 or sessions < 1
        or reference.index[0] != pd.Timestamp(previous_benchmark_date)
        or dates[0] != pd.Timestamp(start) or dates[-1] != pd.Timestamp(end)
    ):
        raise DataValidationError("Unexpected benchmark calendar or missing preceding close.")
    stocks = bars.loc[bars["symbol"].ne(benchmark)].copy()
    # Unique symbol/date keys were checked above. All three checks are needed
    # to reject both a missing name and an extra date for a different name.
    if (
        set(stocks["symbol"]) != symbols or len(stocks) != len(symbols) * sessions
        or not stocks["date"].isin(dates).all()
    ):
        raise DataValidationError("Incomplete stock panel on the benchmark calendar.")

    # Rebase before rounding to remove arbitrary vendor price scale. Ratios of
    # adjusted closes already include distributions. Do not add dividends again.
    base = stocks.groupby("symbol")["adj_close"].transform("first")
    with np.errstate(over="ignore"):
        level = stocks["adj_close"] / base * 100
        for column in ("open", "high", "low"):
            stocks[column] = (stocks[column] / stocks["close"] * level).round(6)
        stocks["close"] = level.round(6)
        benchmark_level = (reference / reference.iloc[1] * 100).round(6)
    if (
        not np.isfinite(stocks[numeric]).all().all()
        or not np.isfinite(benchmark_level).all() or (benchmark_level <= 0).any()
    ):
        raise DataValidationError("Invalid indexed total-return prices after rebasing.")
    market = validate_ohlcv(stocks[list(CANONICAL_OHLCV_COLUMNS)])
    returns = benchmark_level.pct_change(fill_method=None).iloc[1:]
    series = validate_benchmark_returns(returns.rename("benchmark_return").reset_index())
    return market, series
