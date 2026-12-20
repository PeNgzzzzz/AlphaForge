"""Separate contractual amounts, market evidence and retrospective gap labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError


def event_prices(
    events: pd.DataFrame, terms: pd.DataFrame, contracts: pd.DataFrame, evidence: pd.DataFrame,
    audit: pd.DataFrame, *, half_cent: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reprice only complete identifiable claims. A reused ticker fails the identity check."""
    keys = ["target", "kind", "symbol", "date"]
    if (
        not events.symbol.is_unique or not terms.symbol.is_unique or not contracts.symbol.is_unique
        or set(events.symbol) != set(terms.symbol) or set(contracts.symbol) != set(terms.symbol)
        or evidence.duplicated(keys + ["identity"]).any()
        or not evidence.identity.isin(["same", "renamed", "stale_name", "reused", "absent"]).all()
        or not evidence.date.lt(evidence.settlement).all() or not np.isfinite(half_cent) or half_cent <= 0
    ):
        raise DataValidationError("Invalid event identities or source coverage.")
    matched = events.merge(terms, on=["symbol", "first_unquoted"], validate="one_to_one")
    matched = matched.merge(contracts, on="symbol", validate="one_to_one")
    if (
        len(matched) != len(terms) or matched.corroboration.isna().any()
        or matched.source.eq(matched.corroboration).any()
        or not matched.checked_cash.eq(matched.cash).all()
        or not matched.checked_shares.eq(matched.shares).all()
        or not matched.checked_successor.fillna("").eq(matched.successor.fillna("")).all()
    ):
        raise DataValidationError("Inconsistent conversion dates, sources or contractual amounts.")
    legs = []
    for row in matched.itertuples():
        legs.append((row.symbol, "last", row.symbol, row.last_trade, row.last_price))
        if row.shares:
            legs.append((row.symbol, "delivery", row.successor, row.first_unquoted, row.successor_price))
    required = pd.DataFrame(legs, columns=[*keys, "primary"])
    priced = required.merge(evidence, on=keys, how="outer", validate="one_to_many", indicator=True)
    accepted = priced.identity.isin(["same", "renamed"])
    eligible = priced.loc[accepted]
    absent = priced.identity.eq("absent")
    observed = priced.loc[~absent]
    if (
        not priced._merge.eq("both").all() or eligible.duplicated(keys).any()
        or (absent & priced.duplicated(keys, keep=False)).any()
        or not observed.cusip.astype("string").str.fullmatch(r"[A-Z0-9]{9}", na=False).all()
        or observed.ftd_symbol.isna().any()
        or not observed.identity.ne("renamed").equals(observed.symbol.eq(observed.ftd_symbol))
        or not np.isfinite(observed.previous_close).all() or observed.previous_close.le(0).any()
        or not priced.loc[absent, ["ftd_symbol", "cusip", "previous_close"]].isna().all().all()
    ):
        raise DataValidationError("Incomplete or ambiguous NSCC event prices.")
    priced["difference"] = priced.previous_close - priced.primary
    priced["within_half_cent"] = accepted & priced.difference.abs().le(half_cent + 1e-12)
    verified = eligible.pivot(index="target", columns="kind", values="previous_close")
    verified = verified.reindex(index=matched.symbol, columns=["last", "delivery"])
    matched["nscc_last"] = verified["last"].to_numpy()
    matched["nscc_delivery"] = verified.delivery.to_numpy()
    stock = (matched.checked_shares * matched.nscc_delivery).where(matched.checked_shares.ne(0), 0.)
    matched["nscc_return"] = (matched.checked_cash + stock) / matched.nscc_last - 1
    matched["nscc_change"] = matched.nscc_return - matched.terminal_return
    prices = audit[["date", "symbol", "raw_close", "dollars", "volume", "status"]]
    priced = priced.drop(columns="_merge").merge(
        prices, on=["symbol", "date"], how="left", validate="many_to_one",
    )
    if not priced.raw_close.eq(priced.primary).all():
        raise DataValidationError("Missing historical event leg in traded quotes.")
    return matched, priced


def gap_evidence(
    gaps: pd.DataFrame, observations: pd.DataFrame, halts: pd.DataFrame,
    alternate: pd.DataFrame, missing: pd.DataFrame, books: pd.DataFrame, dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Join FINRA volume, halt notices and next-settlement fields without promoting trades."""
    keys = ["gap_symbol", "date", "trade_symbol"]
    positions = dates.get_indexer(observations.date)
    if (
        set(gaps.symbol) != set(observations.gap_symbol) or not gaps.symbol.is_unique
        or observations.duplicated(keys).any() or (positions < 0).any()
        or (positions + 1 >= len(dates)).any()
        or not pd.DatetimeIndex(observations.settlement).equals(dates[positions + 1])
        or not np.isfinite(observations.reported_volume.dropna()).all()
        or not observations.reported_volume.dropna().gt(0).all()
        or observations.reported_volume.dropna().mod(1).ne(0).any()
        or not halts.symbol.is_unique or not set(halts.symbol) <= set(gaps.symbol)
        or set(gaps.symbol) != set(books.symbol) or not books[["residual", "remaining", "pending"]].eq(0).all().all()
    ):
        raise DataValidationError("Incomplete gap evidence or unresolved book exposure.")
    details = observations.merge(
        gaps.rename(columns={"symbol": "gap_symbol"}), on="gap_symbol", validate="many_to_one",
    )
    if set(details.loc[details.date.eq(details.first_missing), "gap_symbol"]) != set(gaps.symbol):
        raise DataValidationError("Missing evidence for a gap date.")
    details = details.merge(
        halts.rename(columns={"symbol": "gap_symbol", "feed": "halt_feed"}),
        on="gap_symbol", how="left", validate="many_to_one",
    )
    details = details.merge(
        alternate.rename(columns={"symbol": "trade_symbol"}),
        on=["date", "trade_symbol"], how="left", validate="many_to_one",
    )
    details["missing_returns"] = details.gap_symbol.map(missing.symbol.value_counts()).fillna(0).astype(int)
    details["gap_checks"] = details.gap_symbol.map(books.symbol.value_counts())
    return details
