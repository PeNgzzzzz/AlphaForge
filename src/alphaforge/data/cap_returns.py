"""Independent adjusted-return checks on an existing, dated universe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError
from alphaforge.data.cap_source_check import price_variant

KEYS = ["symbol", "date"]


def reprice_copies(history: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Isolate covered, previously admitted repeats. Retain the original gate on all other rows."""
    if (
        checks.empty or checks.duplicated(KEYS).any() or not checks.status.eq("replaced").all()
        or not checks.prior_copy.eq(True).all() or not checks.exchange.isin(["NYSE", "NYSE_MKT", "BATS"]).all()
        or not checks.listing_venue.eq(checks.exchange).all() or not checks.listing_volume.gt(0).all()
        or not np.isfinite(checks[["listing_price", "listing_volume", "dollars"]]).all().all()
        or not checks.listing_price.gt(0).all() or history.duplicated(KEYS).any()
    ):
        raise DataValidationError("Expected unique admitted prior copies and traded listing-market prices.")
    result = history.astype({"level": float, "raw_close": float, "close": float})
    keys = pd.MultiIndex.from_frame(checks[KEYS])
    offsets = pd.MultiIndex.from_frame(result[KEYS]).get_indexer(keys)
    if (offsets < 0).any() or not np.array_equal(result.raw_close.to_numpy()[offsets], checks.dollars):
        raise DataValidationError("The close being replaced is absent or from a different replay.")
    prices = checks.listing_price.to_numpy()
    levels = result.level.to_numpy()[offsets] * (prices / checks.dollars.to_numpy())
    if not result.index.is_unique or not np.isfinite(levels).all() or (levels.round(6) <= 0).any():
        raise DataValidationError("Invalid replacement level.")
    idx = result.index[offsets]
    result.loc[idx, "raw_close"] = prices
    result.loc[idx, "level"] = levels
    result.loc[idx, "close"] = levels.round(6)
    return result


def swap_observations(
    base: pd.DataFrame, donor: pd.DataFrame, day: pd.Timestamp, symbols: list[str],
) -> pd.DataFrame:
    """Copy selected same-basis observations, without changing any neighbouring row."""
    if (
        not symbols or len(set(symbols)) != len(symbols) or not base[KEYS].equals(donor[KEYS])
        or base.duplicated(KEYS).any() or not base.index.is_unique
    ):
        raise DataValidationError("Price swaps require aligned, unique trading keys.")
    mask = base.date.eq(day) & base.symbol.isin(symbols)
    columns = ["raw_close", "level", "close"]
    replacement = donor.loc[mask, columns]
    if (
        len(replacement) != len(symbols) or not np.isfinite(replacement).all().all()
        or replacement.le(0).any().any() or not replacement.level.round(6).eq(replacement.close).all()
        or not np.allclose(
            replacement.level / replacement.raw_close,
            base.loc[mask, "level"] / base.loc[mask, "raw_close"], rtol=1e-12, atol=0,
        )
    ):
        raise DataValidationError("Missing quote or incompatible return adjustment for price swap.")
    result = base.astype(dict.fromkeys(columns, float))
    result.loc[mask, columns] = replacement.to_numpy()
    return result


def vendor_histories(
    history: pd.DataFrame, quotes: pd.DataFrame, dates: pd.DatetimeIndex, *,
    excluded: dict[str, str], relative_tolerance: float, absolute_usd: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Isolate the change of vendor close, then the change of total-return factor."""
    values = ["dollars", "volume", "adjusted"]
    blank = quotes[values].isna().all(axis=1)
    if (
        quotes[KEYS].isna().any().any() or quotes.duplicated(KEYS).any()
        or not quotes.date.isin(dates).all() or not np.isfinite(quotes.loc[~blank, values]).all().all()
        or quotes.loc[~blank, "adjusted"].le(0).any()
    ):
        raise DataValidationError("Ambiguous symbol, session or adjusted-price row.")
    keep = ~blank & ~quotes.symbol.isin(excluded)
    ordered = history.sort_values(KEYS, ignore_index=True)
    nominal, audit = price_variant(
        ordered, quotes.loc[keep], dates, relative_tolerance=relative_tolerance, absolute_usd=absolute_usd,
    )
    # The original panel is the left side, including missing and reused tickers.
    audit = audit.merge(quotes[KEYS + ["adjusted"]].assign(blank=blank),
                        how="left", on=KEYS, validate="one_to_one")
    audit.loc[audit.blank.eq(True), "status"] = "vendor_blank"
    blocked = audit.symbol.isin(excluded)
    if blocked.any():
        audit.loc[blocked, "status"] = audit.loc[blocked, "symbol"].map(excluded)
    admitted = audit.status.isin(["identical", "replaced"])
    previous = audit.groupby("symbol", sort=False).date.shift()
    adjacent = previous.eq(audit.date.map(dates.to_series().shift()))
    # The first admitted nominal close need not have an admitted predecessor.
    # Never take a multi-day return across a halt or an unsupported quote.
    use = admitted & adjacent & admitted.shift(fill_value=False)
    gross = nominal.level / nominal.level.shift()
    ratio = audit.loc[use, "adjusted"] / audit.adjusted.shift().loc[use]
    correction = pd.Series(1., index=audit.index)
    correction.loc[use] = ratio / gross.loc[use]
    total = nominal.copy()
    total["level"] = nominal.level * correction.groupby(audit.symbol, sort=False).cumprod()
    total["close"] = total.level.round(6)
    if (
        not np.isfinite(total.level).all() or total.close.le(0).any()
        or not np.allclose((total.level / total.level.shift()).loc[use], ratio, rtol=1e-12, atol=0)
    ):
        raise DataValidationError("Invalid vendor index or inconsistent adjusted gross return.")
    audit["return_status"] = np.select(
        [previous.isna(), ~adjacent, ~admitted, ~use],
        ["base", "session_gap", "current_excluded", "previous_excluded"], default="adjusted",
    )
    audit["parent_return"] = (ordered.level / ordered.level.shift() - 1).where(adjacent)
    audit["nominal_return"] = (gross - 1).where(adjacent)
    audit["vendor_return"] = ratio - 1
    return nominal, total, audit.drop(columns="blank")


def review_actions(
    total: pd.DataFrame, audit: pd.DataFrame, actions: pd.DataFrame, tape: pd.DataFrame,
    dates: pd.DatetimeIndex, *, threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild specific ex-date gross returns without changing any later daily factor."""
    if (
        not total.index.equals(audit.index) or not total.date.equals(audit.date)
        or not np.array_equal(total.symbol, audit.symbol) or not np.isfinite(threshold) or threshold <= 0
        or not total.sort_values(KEYS).index.equals(total.index) or not total.index.is_unique
        or any(frame.duplicated(KEYS).any() for frame in (total, actions, tape))
        or not np.isfinite(actions[["cash", "stock", "quantity"]]).all().all()
        or actions[["cash", "stock", "quantity"]].lt(0).any().any()
        or not actions.other.notna().equals(actions.quantity.gt(0))
        or not actions.source.str.startswith("https://", na=False).all()
        or not actions.previous.eq(actions.date.map(dates.to_series().shift())).all()
    ):
        raise DataValidationError("Invalid distribution evidence, ordering or ex-date.")
    selected = audit.loc[(audit.vendor_return - audit.nominal_return).abs().gt(threshold)]
    fields = ["symbol", "date", "vendor_return", "nominal_return", "parent_return"]
    checks = selected[fields].merge(actions, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not checks._merge.eq("both").all():
        raise DataValidationError("Distribution evidence must cover exactly the flagged return pairs.")
    listing = tape.set_index(KEYS)
    nominal = audit.set_index(KEYS).dollars
    checks = checks.drop(columns="_merge")
    venues = []
    for day in ("previous", "date"):
        keys = pd.MultiIndex.from_arrays([checks.symbol, checks[day]])
        quotes = listing.reindex(keys)
        venues.append(quotes.exchange.to_numpy())
        # Only the explicitly uncovered Nasdaq pairs retain vendor nominal dollars.
        prices = quotes.listing_price.where(quotes.exchange.ne("NASDAQ"), nominal.reindex(keys))
        checks[day + "_price"] = prices.to_numpy()
    if not np.array_equal(*venues):
        raise DataValidationError("The two dates use different listing venues.")
    checks["exchange"] = venues[0]
    other = pd.MultiIndex.from_arrays([checks.other, checks.date])
    extra = listing.listing_price.reindex(other).to_numpy()
    checks["other_value"] = np.where(checks.quantity.gt(0), extra * checks.quantity, 0.)
    amounts = checks[["previous_price", "date_price", "other_value"]]
    if (
        not np.isfinite(amounts).all().all() or amounts[["previous_price", "date_price"]].le(0).any().any()
        or not checks.other_value.gt(0).equals(checks.other.notna())
    ):
        raise DataValidationError("Missing same-session price for a reviewed return or delivery.")
    value = checks.date_price * (1 + checks.stock) + checks.cash + checks.other_value
    gross = value / checks.previous_price
    checks["reviewed_return"] = gross - 1
    checks["difference"] = checks.reviewed_return - checks.parent_return
    offsets = pd.MultiIndex.from_frame(total[KEYS]).get_indexer(pd.MultiIndex.from_frame(checks[KEYS]))
    correction = pd.Series(1., index=total.index)
    correction.iloc[offsets] = gross.to_numpy() / (1 + checks.vendor_return.to_numpy())
    revised = total.copy()
    revised["level"] = total.level * correction.groupby(total.symbol, sort=False).cumprod()
    revised["close"] = revised.level.round(6)
    if (
        not np.isfinite(revised.level).all() or revised.close.le(0).any()
        or not np.allclose((revised.level / revised.level.shift()).iloc[offsets], gross, atol=1e-12, rtol=0)
    ):
        raise DataValidationError("The reviewed index does not reproduce the reconstructed returns.")
    return revised, checks
