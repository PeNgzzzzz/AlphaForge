"""Point-in-time membership and traded-close evidence for the two historical panels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError
from alphaforge.data.exit_claims import validate_exit_terms
from alphaforge.data.market_data import validate_traded_closes


def effective_memberships(
    opening: pd.DataFrame, changes: pd.DataFrame, calendar: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Apply same-day transfers together. Collapse base-day changes before applying the lag."""
    fields = ["symbol", "index_name"]
    if (
        calendar.empty or not calendar.is_unique or not calendar.is_monotonic_increasing
        or opening[fields].isna().any().any() or not opening.symbol.is_unique
        or not changes.effective_date.isin(calendar).all()
        or not changes.index_name.isin(opening.index_name).all()
        or changes.duplicated([*fields, "effective_date"]).any()
        or changes[[*fields, "is_member"]].isna().any().any()
        or not pd.api.types.is_bool_dtype(changes.is_member)
    ):
        raise DataValidationError("Invalid opening or effective membership events.")
    active = dict(zip(opening.symbol, opening.index_name))
    initial = active.copy()
    for date, rows in changes.groupby("effective_date", sort=True):
        for item in rows.sort_values("is_member").itertuples():
            if item.is_member:
                if item.symbol in active:
                    raise DataValidationError("Duplicate admission or overlapping historical pools.")
                active[item.symbol] = item.index_name
            elif active.pop(item.symbol, None) != item.index_name:
                raise DataValidationError("Removal from the wrong historical pool.")
        if date == calendar[0]:
            initial = active.copy()
    base = pd.DataFrame(initial.items(), columns=fields).assign(
        effective_date=calendar[0], is_member=True,
    )
    later = changes.loc[changes.effective_date.gt(calendar[0]), base.columns]
    return pd.concat([base, later], ignore_index=True).sort_values(
        ["index_name", "symbol", "effective_date"], ignore_index=True,
    )


def _overlay(
    prices: pd.DataFrame, returns: pd.DataFrame, evidence: pd.DataFrame, settings: dict,
) -> None:
    """Overlay only verified off-exchange trades. Never turn a zero-volume mark into a trade."""
    dates = prices.index
    if set(settings) != set(evidence.symbol) or evidence.duplicated(["date", "symbol"]).any():
        raise DataValidationError("Unexpected or duplicate supplemental series.")
    for name, window in settings.items():
        first, last = pd.Timestamp(window["first"]), pd.Timestamp(window["last"])
        start, end = dates.get_loc(first), dates.get_loc(last)
        actual = evidence.loc[evidence.symbol.eq(name)].set_index("date").sort_index()
        if (
            start < 1 or start > end or not actual.index.equals(dates[start - 1:end + 1])
            or not np.isfinite(actual[["close", "volume"]]).all().all()
            or actual.volume.lt(0).any() or actual.close.le(0).any()
            or actual.volume.iloc[0] <= 0 or actual.close.iloc[0] != round(prices.at[dates[start - 1], name], 4)
            or prices.loc[first:last, name].notna().any()
        ):
            raise DataValidationError(f"Invalid supplemental span or share basis for {name}.")
        observed = actual.loc[actual.volume.gt(0)].close
        prices.loc[observed.index[1:], name] = observed.iloc[1:]
        returns.loc[observed.index[1:], name] = observed.pct_change(fill_method=None).iloc[1:]
        # The relisting return in the main source does not have an adjacent
        # exchange quote. Bridge only the verified, unchanged share basis.
        if end + 1 < len(dates):
            resumed = dates[end + 1]
            if observed.index[-1] != last or pd.notna(returns.at[resumed, name]):
                raise DataValidationError(f"Ambiguous return on resumption for {name}.")
            returns.at[resumed, name] = prices.at[resumed, name] / observed.at[last] - 1


def _check_lifetimes(
    prices: pd.DataFrame, first_quotes: dict, terms: pd.DataFrame, gaps: pd.DataFrame,
) -> None:
    dates = prices.index
    if (
        not set(first_quotes) <= set(prices)
        or not pd.to_datetime(list(first_quotes.values())).isin(dates[1:]).all()
        or not gaps.symbol.isin(prices.columns).all() or not gaps.first_missing.isin(dates[1:]).all()
        or not gaps.through.isin(dates).all() or gaps.through.lt(gaps.first_missing).any()
    ):
        raise DataValidationError("Invalid first quote or unresolved gap.")
    expected = pd.DataFrame(True, index=dates, columns=prices.columns)
    for symbol, day in first_quotes.items():
        expected.loc[dates < pd.Timestamp(day), symbol] = False
    for item in terms.itertuples():
        expected.loc[item.first_unquoted:, item.symbol] = False
    for item in gaps.itertuples():
        if not expected.loc[item.first_missing:item.through, item.symbol].all():
            raise DataValidationError("Overlapping quote exceptions.")
        expected.loc[item.first_missing:item.through, item.symbol] = False
    if not prices.notna().equals(expected) or not expected.any().all():
        raise DataValidationError("Quote lifetimes differ from the declared starts, exits or gaps.")


def traded_levels(
    market: pd.DataFrame, identifiers: pd.Series, dates: pd.DatetimeIndex,
    terms: pd.DataFrame, gaps: pd.DataFrame, evidence: pd.DataFrame, *,
    first_quotes: dict, supplements: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build unrounded total-return levels and separate nominal dollar quotes."""
    if (
        not identifiers.index.is_unique or not identifiers.is_unique or identifiers.hasnans
        or identifiers.index.hasnans or dates.empty or not dates.is_monotonic_increasing
        or not dates.is_unique or not market.date.isin(dates).all()
        or not market.permno.isin(identifiers.index).all()
        or market.duplicated(["date", "permno"]).any()
    ):
        raise DataValidationError("Invalid security map or market calendar.")
    terms = validate_exit_terms(terms.assign(max_contingent=0.), set(identifiers), dates)
    quotes = market.assign(symbol=market.permno.map(identifiers))
    # A negative PRC is a bid/ask midpoint. It provides no closing trade.
    prices = quotes.pivot(index="date", columns="symbol", values="price").reindex(
        index=dates.rename("date"), columns=sorted(identifiers),
    )
    if np.isinf(prices).any().any() or prices.eq(0).any().any():
        raise DataValidationError("Invalid nominal trade.")
    prices = prices.where(prices.gt(0))
    changes = quotes.pivot(index="date", columns="symbol", values="daily_return").reindex_like(prices)
    changes = changes.where(prices.notna())
    _overlay(prices, changes, evidence, supplements)
    _check_lifetimes(prices, first_quotes, terms, gaps)
    # Discard returns from before the first real observation in THIS year.
    # A halt is a hole, never another initial observation or a zero return.
    first = prices.notna() & prices.notna().cumsum().eq(1)
    changes = changes.mask(first, 0.)
    if (
        not changes.notna().equals(prices.notna()) or changes.le(-1).any().any()
        or np.isinf(changes).any().any()
    ):
        raise DataValidationError("Missing or invalid daily total return.")
    levels = (1 + changes).cumprod() * 100
    history = pd.concat(
        [prices.stack().rename("raw_close"), levels.stack().rename("level")], axis=1,
    ).dropna(how="all").reset_index()
    history["close"] = history.level.round(6)
    return validate_traded_closes(history, source="historical archive"), terms.reset_index(drop=True)


def outcome_levels(
    history: pd.DataFrame, terms: pd.DataFrame, dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Value only contracted claims, in target-index units. Do not route these levels to training."""
    observed = history.pivot(index="date", columns="symbol", values="close").reindex(dates)
    indexed = history.set_index(["symbol", "date"]).sort_index()
    for event in terms.itertuples():
        day = event.first_unquoted
        tail = dates[dates >= day]
        previous = dates[dates.get_loc(day) - 1]
        if pd.isna(observed.at[previous, event.symbol]) or observed.loc[day:, event.symbol].notna().any():
            raise DataValidationError("An exit must begin immediately after the last trade.")
        target = indexed.loc[(event.symbol, previous), :]
        dollars = np.full(len(tail), float(event.cash))
        if event.shares:
            buyer = indexed.loc[event.successor].reindex(tail)
            dollars += event.shares * buyer.raw_close.iloc[0] * (buyer.level.to_numpy() / buyer.level.iloc[0])
        values = (target.level / target.raw_close * dollars).round(6)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise DataValidationError("Unpriced or invalid post-acquisition claim.")
        observed.loc[day:, event.symbol] = values
    return observed
