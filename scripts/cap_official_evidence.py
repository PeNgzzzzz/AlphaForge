"""Provenance joins kept outside the trading and scoring functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.data import cap_payments

if __package__:
    from . import cap_source_evidence, prepare_cap_official as prepare
else:
    import cap_source_evidence
    import prepare_cap_official as prepare

KEYS = ["symbol", "date"]
RAW = prepare.RAW


def checked_copies(copies: pd.DataFrame, tape: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    """Cross the inherited repeat flags with the tape and a third vendor separately."""
    rows = copies.merge(tape, how="left", on=KEYS, validate="one_to_one")
    vendor = audit[KEYS + ["dollars", "volume", "status"]].rename(columns={
        "dollars": "vendor_price", "volume": "vendor_volume", "status": "vendor_status",
    })
    rows = rows.merge(vendor, how="left", on=KEYS, validate="one_to_one")
    covered = rows.exchange.ne("NASDAQ")
    if (
        not rows.ticker.eq(rows.symbol).all() or rows.exchange.isna().any()
        or rows.vendor_status.isna().any() or not rows.listing_price.notna().equals(covered)
        or not rows.consolidated_price.notna().equals(covered)
        or not rows.loc[covered, "listing_venue"].eq(rows.loc[covered, "exchange"]).all()
    ):
        raise WorkflowError("Missing or inconsistent listing evidence for a prior-copy check.")
    for name in ("listing", "consolidated", "vendor"):
        dollars = rows[name + "_price"]
        valid = dollars.notna() & rows[name + "_volume"].gt(0)
        if name == "vendor":
            valid &= rows.vendor_status.isin(["identical", "replaced"])
        original = (dollars - rows.raw_close).abs().le(.005 + 1e-12)
        alternate = (dollars - rows.dollars).abs().le(.005 + 1e-12)
        rows[name + "_support"] = np.select(
            [~valid, original & alternate, original, alternate],
            ["unavailable", "ambiguous", "parent", "alternate"], default="neither",
        )
    return rows


def coverage(audit: pd.DataFrame) -> pd.DataFrame:
    """Partition every input row, including base observations and calendar holes."""
    data = audit.assign(
        difference=(audit.vendor_return - audit.parent_return).abs(),
        adjustment=(audit.vendor_return - audit.nominal_return).abs(),
    )
    return data.groupby(["status", "return_status"], as_index=False, sort=True).agg(
        rows=("symbol", "size"), symbols=("symbol", "nunique"), pairs=("vendor_return", "count"),
        mean_abs_difference=("difference", "mean"), max_abs_difference=("difference", "max"),
        max_adjustment=("adjustment", "max"),
    )


def exits(events: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """Check gross deal economics on the two relevant dates without pricing unobserved legs."""
    cols = ["year", "symbol", "last_trade", "first_unquoted", "cash", "shares", "successor",
            "last_price", "successor_price", "terminal_return", "scope", "note", "source", "corroboration"]
    docs = read_csv_round_trip(RAW / "dispositions.csv", dtype={"cik": str})
    for key in ("date", "filed"):
        docs[key] = pd.to_datetime(docs[key], format="%Y-%m-%d").astype("datetime64[ns]")
    paid = read_csv_round_trip(RAW / "payments.csv")
    rows = cap_payments.payment_evidence(events[cols], docs, paid)
    quote = tape.set_index(KEYS)
    for leg, ticker, day in [("last", "symbol", "last_trade"), ("delivery", "successor", "first_unquoted")]:
        keys = pd.MultiIndex.from_arrays([rows[ticker], rows[day]])
        prices = quote.reindex(keys)
        if not np.array_equal(prices.exchange.notna(), rows[ticker].notna()):
            raise WorkflowError(f"Missing dated {leg} listing identity.")
        for field in ["ticker", "exchange", "listing_price", "consolidated_price"]:
            rows[leg + "_" + field] = prices[field].to_numpy()
    shares = rows.shares * rows.delivery_listing_price.where(rows.shares.gt(0), 0.)
    rows["tape_return"] = (rows.cash + shares) / rows.last_listing_price - 1
    rows["tape_delta"] = rows.tape_return - rows.terminal_return
    return rows


def gap_marks(
    missing: pd.DataFrame, history: pd.DataFrame, vendor: pd.DataFrame, tape: pd.DataFrame,
) -> pd.DataFrame:
    """A price-only reconstruction on GNCMA's two delivered securities, never an outcome input."""
    traded = history.set_index(KEYS).raw_close
    feed = vendor.set_index(KEYS)
    halts = cap_source_evidence.source("halts", "halt_date").set_index("symbol").halt_date
    first = pd.Timestamp("2018-03-12")
    if (
        missing.duplicated(["decision_date", "symbol"]).any()
        or not (missing.missing_entry | missing.missing_end).all()
        or not missing.decision_date.lt(missing.entry_date).all()
        or not missing.entry_date.lt(missing.end_date).all()
    ):
        raise WorkflowError("Invalid or repeated missing-return interval.")
    records = []
    for row in missing.itertuples():
        record = {
            "decision_date": row.decision_date, "symbol": row.symbol, "entry_date": row.entry_date,
            "end_date": row.end_date, "missing_entry": row.missing_entry, "missing_end": row.missing_end,
            "entry": traded.get((row.symbol, row.entry_date), np.nan),
        }
        if row.missing_entry != pd.isna(record["entry"]):
            raise WorkflowError("Missing-entry flag differs from the frozen traded observations.")
        if row.symbol == "GNCMA":
            record["reason"] = "two_security_conversion"
            if not row.missing_end or row.entry_date > pd.Timestamp("2018-03-09"):
                raise WorkflowError("Unexpected conversion interval.")
            if row.end_date < first and feed.at[("GLIBP", row.end_date), "volume"] != 0:
                raise WorkflowError("Unexpected preferred-share volume before regular trading.")
            if not row.missing_entry and row.entry_date < first <= row.end_date:
                legs = feed.reindex([("GLIBA", row.end_date), ("GLIBP", row.end_date)])
                if legs.volume.gt(0).all() and legs.dollars.gt(0).all():
                    common, preferred = legs.dollars.to_list()
                    claim = .63 * common + .20 * preferred
                    record.update(common=common, preferred=preferred, claim=claim,
                                  price_only=claim / record["entry"] - 1)
        elif row.symbol == "AMAG":
            halt = halts.at["AMAG"]
            if (
                row.missing_entry != (row.entry_date == halt) or row.missing_end != (row.end_date == halt)
                or feed.at[("AMAG", halt), "volume"] != 0
            ):
                raise WorkflowError("AMAG halt is inconsistent with the vendor evidence.")
            record.update(reason="halt_zero_volume", reference=feed.at[("AMAG", halt), "dollars"])
        elif row.symbol == "DF":
            quote = tape.set_index(KEYS).loc[("DF", row.end_date)]
            if (
                not row.missing_end or row.end_date != halts.at["DF"] or quote.exchange != "NYSE"
                or pd.notna(quote.listing_price) or pd.notna(quote.consolidated_price)
            ):
                raise WorkflowError("Unexpected DF tape trade during suspension.")
            record["reason"] = "halt_before_otc"
        else:
            raise WorkflowError("Unreviewed missing endpoint.")
        records.append(record)
    return pd.DataFrame(records)
