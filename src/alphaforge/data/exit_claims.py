"""Separate real stock quotes from post-acquisition diagnostic marks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError, parse_daily_dates, parse_numeric_column
from alphaforge.data.market_data import CANONICAL_OHLCV_COLUMNS, validate_ohlcv


def validate_exit_terms(
    exits: pd.DataFrame, symbols: set[str], dates: pd.DatetimeIndex, *, allow_empty: bool = False,
) -> pd.DataFrame:
    """Check contractual terms common to exit labels and physical settlement."""
    numeric = ["cash", "shares", "max_contingent"]
    if (exits.empty and not allow_empty) or not {"symbol", "first_unquoted", "successor", *numeric} <= set(exits):
        raise DataValidationError("Expected a complete acquisition schedule.")
    terms = exits.copy()
    if terms.empty:
        return terms
    terms["first_unquoted"] = parse_daily_dates(
        terms.first_unquoted, source="exit schedule", dataset_label="acquisition",
    )
    for field in numeric:
        if any(isinstance(value, (bool, np.bool_)) for value in terms[field]):
            raise DataValidationError("Acquisition amounts must be numeric.")
        terms[field] = parse_numeric_column(terms[field], column_name=field, source="exit schedule")
    stock = terms.shares.gt(0)
    if (
        terms.symbol.duplicated().any() or not terms.symbol.isin(symbols).all()
        or not terms.first_unquoted.isin(dates[1:]).all()
        or not np.isfinite(terms[numeric]).all().all() or (terms[numeric] < 0).any().any()
        or (terms.cash.eq(0) & ~stock).any() or not stock.equals(terms.successor.notna())
        or not terms.loc[stock, "successor"].isin(symbols - set(terms.symbol)).all()
    ):
        raise DataValidationError("Invalid or ambiguous cash, stock or contingent acquisition terms.")
    return terms.sort_values("symbol")


def _check_grid(
    bars: pd.DataFrame, dates: pd.DatetimeIndex, symbols: set[str],
    starts: dict[str, pd.Timestamp], terms: pd.DataFrame,
) -> None:
    # Only declared IPO/spin-off prefixes and permanent acquisition tails
    # may be absent. Check against SPY sessions, never against the next row.
    observed = bars.pivot(index="date", columns="symbol", values="close").notna()
    if not observed.index.equals(dates) or set(observed.columns) != symbols:
        raise DataValidationError("Quote dates and symbols must match the historical panel.")
    expected = pd.DataFrame(True, index=dates, columns=observed.columns)
    for name, first in starts.items():
        expected.loc[dates < first, name] = False
    for event in terms.itertuples():
        expected.loc[dates >= event.first_unquoted, event.symbol] = False
    if not np.array_equal(observed, expected):
        raise DataValidationError("Unexpected missing quote or quote after acquisition.")


def _claims(bars: pd.DataFrame, terms: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    indexed = bars.set_index(["symbol", "date"])
    pieces = []
    for event in terms.itertuples():
        target = indexed.loc[event.symbol]
        # Bridge dollar consideration to the target's unrounded return index.
        scale = target.level.iloc[-1] / target.close.iloc[-1]
        dates = calendar[calendar >= event.first_unquoted]
        dollars = np.full(len(dates), float(event.cash))
        if event.shares:
            successor = indexed.loc[event.successor].reindex(dates)
            if not successor.stock_splits.isin([0, 1]).all():
                raise DataValidationError("A missing successor or split requires a separate basis check.")
            growth = successor.adj_close.to_numpy() / successor.adj_close.iloc[0]
            dollars += event.shares * successor.close.iloc[0] * growth
        pieces.append(pd.DataFrame({
            "date": dates.to_numpy(), "symbol": event.symbol,
            "base": (scale * dollars).round(6),
            "upper": (scale * (dollars + event.max_contingent)).round(6),
        }))
    claims = pd.concat(pieces, ignore_index=True)
    if not np.isfinite(claims[["base", "upper"]]).all().all() or (claims.base <= 0).any():
        raise DataValidationError("Nonpositive or nonfinite acquisition mark.")
    return claims


def validated_levels(
    frame: pd.DataFrame, *, dates: pd.DatetimeIndex, symbols: set[str],
    first_quotes: dict[str, str], exits: pd.DataFrame,
    allowed_sources: tuple[str, ...] = ("yahoo", "tiingo"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check real quote lifetimes and retain both nominal prices and index levels."""
    starts = {name: pd.Timestamp(day) for name, day in first_quotes.items()}
    if (
        dates.empty or not dates.is_unique or not dates.is_monotonic_increasing
        or not starts.keys() <= symbols or not all(day in dates for day in starts.values())
        or not {"source", "stock_splits", "adj_close"} <= set(frame)
    ):
        raise DataValidationError("Invalid benchmark grid, first quotes or price fields.")
    terms = validate_exit_terms(exits, symbols, dates)
    bars = validate_ohlcv(frame)
    for name, first in starts.items():
        bars = bars.loc[~(bars.symbol.eq(name) & bars.date.lt(first))]
    _check_grid(bars, dates, symbols, starts, terms)
    bars["adj_close"] = parse_numeric_column(
        bars.adj_close, column_name="adj_close", source="historical prices",
    )
    if (
        not bars.source.isin(allowed_sources).all()
        or not np.isfinite(bars[["adj_close", "open", "high", "low", "close", "volume"]]).all().all()
        or (bars[["adj_close", "volume"]] <= 0).any().any()
    ):
        raise DataValidationError("Expected positive, finite, unpatched vendor quotes.")
    # Use the same six-decimal convention as the complete DJIA panel.
    bars["level"] = bars.adj_close / bars.groupby("symbol").adj_close.transform("first") * 100
    return bars, terms


def indexed_quotes(levels: pd.DataFrame) -> pd.DataFrame:
    """Project validated total-return levels to the frozen OHLCV representation."""
    bars = levels.copy()
    for field in ("open", "high", "low"):
        bars[field] = (bars[field] / bars.close * bars.level).round(6)
    bars["close"] = bars.level.round(6)
    if not np.isfinite(bars[["open", "high", "low", "close"]]).all().all():
        raise DataValidationError("Invalid total-return prices after rebasing.")
    return validate_ohlcv(bars[list(CANONICAL_OHLCV_COLUMNS)])


def prepare_quotes_and_claims(
    frame: pd.DataFrame, *, dates: pd.DatetimeIndex, symbols: set[str],
    first_quotes: dict[str, str], exits: pd.DataFrame,
    allowed_sources: tuple[str, ...] = ("yahoo", "tiingo"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Index real bars to 100. Return a separate label-only table for acquired names."""
    bars, terms = validated_levels(
        frame, dates=dates, symbols=symbols, first_quotes=first_quotes,
        exits=exits, allowed_sources=allowed_sources,
    )
    return indexed_quotes(bars), _claims(bars, terms, dates)
