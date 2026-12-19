"""Build historical-dollar return indices and isolate non-tradable exit marks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError, parse_daily_dates, parse_symbols
from alphaforge.data.exit_claims import prepare_quotes_and_claims
from alphaforge.data.market_data import validate_ohlcv

KEY = ["symbol", "date"]
PRICES = ["open", "high", "low", "close"]


def canonical_tickers(frame: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    """Map provider symbols to the study identifiers, including two ticker reuses."""
    data = frame.rename(columns={"ex_date": "date"}).copy()
    data["date"] = parse_daily_dates(data.date, source="stock archive", dataset_label="session")
    data["symbol"] = data.act_symbol.str.replace(".", "-", regex=False).replace(aliases)
    # The new B is Barrick, not Barnes. WOLF's replacement shares are
    # separate securities, available only for valuing the old shares.
    data = data.loc[~(data.symbol.eq("B") & data.date.ge("2025-05-09"))].copy()
    data.loc[data.symbol.eq("WOLF") & data.date.ge("2025-09-29"), "symbol"] = "WOLF_NEW"
    if data.duplicated(KEY).any() or data.symbol.isna().any():
        raise DataValidationError("Ambiguous ticker transition or duplicate action.")
    return data


def combine_quotes(
    archive: pd.DataFrame, alternate: pd.DataFrame, expected: pd.DataFrame,
) -> pd.DataFrame:
    """Use only enumerated real alternate quotes, never overwrite a valid primary bar."""
    fallback = validate_ohlcv(alternate)
    # Use the supplement's daily precision for both key comparisons and the
    # merge. Keeping dates in the index also handles an empty quote source.
    archive = archive.assign(
        date=parse_daily_dates(archive.date, source="stock archive", dataset_label="session")
    ).set_index(KEY)
    dates = parse_daily_dates(expected.date, source="quote exceptions", dataset_label="session")
    symbols = parse_symbols(expected.symbol, source="quote exceptions")
    required = expected.assign(symbol=symbols, date=dates).set_index(KEY).sort_index()
    observed = fallback.set_index(KEY).sort_index()
    if (
        not required.index.is_unique or not required.index.equals(observed.index)
        or not observed.act_symbol.equals(required.act_symbol)
        or not np.isfinite(required.scale).all() or (required.scale <= 0).any()
        or (observed.volume <= 0).any()
    ):
        raise DataValidationError("Secondary quotes must exactly match the declared sessions and units.")
    valid = archive.loc[archive.volume.gt(0)]
    removed = archive.loc[~archive.volume.gt(0)]
    if (
        not removed.volume.eq(0).all()
        or not removed.index.isin(required.index).all()
        or valid.index.isin(required.index).any()
    ):
        raise DataValidationError("Unexpected zero-volume row or overlapping alternate price.")
    # Undo vendor split units for the supplement before mixing dollar series.
    observed[PRICES] = observed[PRICES].mul(required.scale, axis=0)
    observed["volume"] = observed.volume / required.scale
    combined = pd.concat([valid.assign(source="dolt"), observed.assign(source="yahoo")])
    return validate_ohlcv(combined.reset_index())


def _dividend_amounts(dividends: pd.DataFrame, corrections: pd.DataFrame) -> pd.Series:
    cash = dividends.set_index(KEY).amount
    fixes = corrections.set_index(KEY)
    if (
        not cash.index.is_unique or not fixes.index.is_unique
        or not np.isfinite(cash).all() or (cash < 0).any()
        or not np.isfinite(fixes.total).all() or (fixes.total < 0).any()
        or not np.array_equal(cash.reindex(fixes.index), fixes.original, equal_nan=True)
    ):
        raise DataValidationError("Missing, revised or duplicate cash distribution.")
    # A correction replaces the day's complete amount, including special cash.
    return pd.concat([cash.drop(fixes.index, errors="ignore"), fixes.total])


def total_return_quotes(
    quotes: pd.DataFrame, dividends: pd.DataFrame, splits: pd.DataFrame,
    corrections: pd.DataFrame, *, exchange: pd.DataFrame,
) -> pd.DataFrame:
    """Use same-session distributions and actual share conversion ratios."""
    bars = validate_ohlcv(quotes).set_index(KEY)
    cash = _dividend_amounts(dividends, corrections)
    conversions = splits.set_index(KEY)
    if (
        not conversions.index.is_unique or not conversions.index.isin(bars.index).all()
        or not cash.index.isin(bars.index).all()
        or not np.isfinite(conversions[["to_factor", "for_factor"]]).all().all()
        or (conversions[["to_factor", "for_factor"]] <= 0).any().any()
    ):
        raise DataValidationError("Invalid split or corporate action off the quote grid.")
    ratio = conversions.to_factor / conversions.for_factor
    bars["cash"] = cash.reindex(bars.index, fill_value=0.0)
    bars["stock_splits"] = ratio.reindex(bars.index, fill_value=1.0)
    bars["distribution"] = 0.0
    if exchange.duplicated(KEY).any():
        raise DataValidationError("Duplicate same-session stock distribution.")
    for item in exchange.itertuples():
        key = item.symbol, item.date
        if (
            key not in bars.index or not np.isfinite(item.shares) or item.shares <= 0
            or (item.successor, item.date) not in bars.index
        ):
            raise DataValidationError("Missing same-day quote for a stock distribution.")
        bars.at[key, "distribution"] = item.shares * bars.at[(item.successor, item.date), "close"]
    # Reinvest at the ex-date close. Cash is per pre-event share. No future
    # prices enter, even when a later corporate action changes the ticker.
    previous = bars.close.groupby(level="symbol").shift()
    gross = (bars.close * bars.stock_splits + bars.cash + bars.distribution) / previous
    bars["adj_close"] = gross.where(previous.notna(), 1.0).groupby(level="symbol").cumprod()
    if not np.isfinite(bars.adj_close).all() or (bars.adj_close <= 0).any():
        raise DataValidationError("Invalid adjusted return index.")
    return bars.reset_index()


def build_cap_inputs(
    bars: pd.DataFrame, pools: dict[str, set[str]], dates: pd.DatetimeIndex,
    *, starts: dict[str, str], exits: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Validate the entire grid before projecting it onto the two index histories."""
    stocks = set.union(*pools.values())
    symbols = stocks | set(exits.successor.dropna())
    if not set(exits.symbol) <= stocks:
        raise DataValidationError("Unknown exit in capitalization study.")
    quotes, claims = prepare_quotes_and_claims(
        bars, dates=dates, symbols=symbols, first_quotes=starts,
        exits=exits.assign(max_contingent=0.0), allowed_sources=("dolt", "yahoo"),
    )
    # Auxiliary acquirers and successors can only appear in the marks.
    parts = {name: quotes.loc[quotes.symbol.isin(names)] for name, names in pools.items()}
    audited = (
        bars.source.ne("dolt") | bars.cash.ne(0) | bars.distribution.ne(0) | bars.stock_splits.ne(1)
    )
    audit = bars.loc[audited, [*KEY, "act_symbol", "source", "cash", "stock_splits", "distribution"]]
    return {**parts, "claims": claims, "input_audit": audit}
