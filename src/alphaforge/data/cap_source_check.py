"""Dated fund holdings, nominal price checks and retrospective OTC marks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError


def _calendar(dates: pd.DatetimeIndex) -> None:
    if dates.empty or dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
        raise DataValidationError("Expected a nonempty ordered trading calendar.")


def price_variant(
    history: pd.DataFrame, quotes: pd.DataFrame, dates: pd.DatetimeIndex, *,
    relative_tolerance: float, absolute_usd: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Change comparable traded dollars only. A missing session breaks the overlap."""
    _calendar(dates)
    keys = ["symbol", "date"]
    price_columns = ["level", "raw_close", "close"]
    quote_columns = ["dollars", "volume"]
    if (
        history.empty or quotes.empty or not np.isfinite([relative_tolerance, absolute_usd]).all()
        or min(relative_tolerance, absolute_usd) < 0
        or not history.date.isin(dates).all() or not quotes.date.isin(dates).all()
        or any(x.duplicated(keys).any() or x.symbol.isna().any() for x in (history, quotes))
        or quotes[quote_columns].isna().any().any() or not np.isfinite(quotes[quote_columns]).all().all()
        or quotes.volume.lt(0).any() or quotes.volume.mod(1).ne(0).any()
        or history[price_columns].isna().any().any() or not np.isfinite(history[price_columns]).all().all()
        or history[price_columns].le(0).any().any()
        or not history.close.eq(history.level.round(6)).all()
    ):
        raise DataValidationError("Invalid or ambiguous historical price comparison.")
    # Integer input prices can become fractional. Normalize before assigning
    # updates, and use ordinary NaNs for missing keys on the left join.
    out = history.astype({name: float for name in price_columns})
    joined = out[keys + ["raw_close"]].merge(
        quotes[keys + quote_columns].astype({"dollars": float, "volume": float}),
        on=keys, how="left", validate="one_to_one",
    )
    difference = (joined.dollars - joined.raw_close).abs()
    tolerance = np.maximum(absolute_usd, relative_tolerance * joined.raw_close)
    # The inclusive cent boundary must survive binary subtraction.
    far = difference.gt(tolerance) & ~np.isclose(difference, tolerance, atol=1e-12, rtol=0)
    valid = joined.dollars.gt(0) & joined.volume.gt(0) & ~far
    previous = joined.date.map(dates.to_series().shift())
    anchors = pd.MultiIndex.from_arrays([joined.symbol, previous])
    aligned = pd.Series(valid.to_numpy(), index=pd.MultiIndex.from_frame(joined[keys]))
    prior_ok = aligned.reindex(anchors, fill_value=False).to_numpy()
    prior_dollars = pd.Series(joined.raw_close.to_numpy(), index=aligned.index)
    joined["previous_raw_close"] = prior_dollars.reindex(anchors).to_numpy()
    # A diagnostic only. Retain the prespecified overlap rule even when
    # the other archive appears to repeat yesterday's quote.
    joined["prior_copy"] = (
        joined.dollars.gt(0) & joined.volume.gt(0) & difference.gt(.005 + 1e-12)
        & joined.dollars.round(4).eq(joined.previous_raw_close.round(4))
    )
    joined["absolute_difference"] = difference
    change = valid & prior_ok & difference.gt(0)
    joined["status"] = np.select(
        [joined.dollars.isna(), joined.dollars.le(0), joined.volume.eq(0), far,
         ~anchors.isin(aligned.index), ~prior_ok, change],
        ["absent", "nonpositive", "zero_volume", "outside_band", "no_prior_session",
         "prior_failed", "replaced"],
        default="identical",
    )
    use = change.to_numpy()
    ratio = (joined.loc[change, "dollars"] / joined.loc[change, "raw_close"]).to_numpy()
    out.loc[use, "raw_close"] = joined.loc[change, "dollars"].to_numpy()
    out.loc[use, "level"] = out.loc[use, "level"] * ratio
    out.loc[use, "close"] = out.loc[use, "level"].round(6)
    if not np.isfinite(out.level).all() or out.close.le(0).any():
        raise DataValidationError("Invalid revaluation of the total-return index.")
    return out, joined


def mark_transition(
    scored: pd.DataFrame, history: pd.DataFrame, dates: pd.DatetimeIndex,
    observations: pd.DataFrame, *, symbol: str, successor: str, cusip: str, half_cent: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stress missing end prices on a documented, same-share OTC transition only."""
    _calendar(dates)
    rows = observations.sort_values("date").reset_index(drop=True)
    positions = dates.get_indexer(rows.date)
    if (
        len(rows) < 2 or not scored.index.is_unique or not np.isfinite(half_cent) or half_cent <= 0
        or (positions < 0).any() or positions[-1] + 1 >= len(dates) or not (np.diff(positions) == 1).all()
        or not pd.DatetimeIndex(rows.settlement).equals(dates[positions + 1])
        or not rows.cusip.eq(cusip).all() or not rows.ftd_symbol.isin([symbol, successor]).all()
        or rows.ftd_symbol.iloc[0] != symbol or rows.ftd_symbol.iloc[-1] != successor
        or rows.trade_symbol.tolist() != [symbol] + [successor] * (len(rows) - 1)
        or not rows.feed.iloc[1:].eq("FORF").all() or not rows.same_basis.eq(True).all()
        or rows[["previous_close", "reported_volume", "same_basis", "cusip"]].isna().any().any()
        or not np.isfinite(rows[["previous_close", "reported_volume"]]).all().all()
        or rows.previous_close.le(half_cent).any() or rows.reported_volume.le(0).any()
        or rows.reported_volume.mod(1).ne(0).any()
    ):
        raise DataValidationError("Unsupported OTC identity, settlement date, share basis or volume.")
    prices = history.loc[history.symbol.eq(symbol)].set_index("date").sort_index()
    if (
        prices.empty or not prices.index.is_unique or prices.index[-1] != rows.date.iloc[0]
        or abs(prices.raw_close.iloc[-1] - rows.previous_close.iloc[0]) > half_cent + 1e-12
    ):
        raise DataValidationError("Missing last-trade overlap for the OTC transition.")
    labels = scored.loc[scored.index.get_level_values("symbol") == symbol]
    labels = labels.loc[labels.outcome.isna()].sort_values("end_date")
    dates_used = pd.DatetimeIndex(labels.index.get_level_values("decision_date"))
    start = dates.get_indexer(dates_used)
    if (
        not pd.DatetimeIndex(labels.end_date).equals(pd.DatetimeIndex(rows.date.iloc[1:]))
        or (start < 0).any() or not np.array_equal(start + 6, positions[1:])
        or not pd.DatetimeIndex(labels.entry_date).equals(dates[start + 1])
        or labels.missing_entry.any() or not labels.missing_end.all()
    ):
        raise DataValidationError("OTC marks must cover exactly the missing d+6 endpoints.")
    entries = prices.close.reindex(labels.entry_date).to_numpy()
    factor = prices.level.iloc[-1] / prices.raw_close.iloc[-1]
    if not np.isfinite(entries).all() or (entries <= 0).any() or not np.isfinite(factor) or factor <= 0:
        raise DataValidationError("Missing traded entry or invalid conversion to index units.")
    audit = labels[["entry_date", "end_date"]].reset_index()
    audit["dollars"] = rows.previous_close.iloc[1:].to_numpy()
    for field, offset in (("low", -half_cent), ("return", 0.), ("high", half_cent)):
        audit[field] = ((audit.dollars + offset) * factor).round(6) / entries - 1
    # Never add the marks to history, candidate books or the decision universe.
    result = scored.copy()
    result.loc[labels.index, "outcome"] = audit["return"].to_numpy()
    result.loc[labels.index, "missing_end"] = False
    return result, audit
