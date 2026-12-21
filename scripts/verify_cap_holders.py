"""Compare transcribed holder proceeds and stock deliveries after the frozen replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import prepare_cap_official as prepare
else:
    import prepare_cap_official as prepare


def lots(records: dict, directory: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hashes identify the reviewed editions. Interpreting each PDF still requires review."""
    path = prepare.RAW.with_name("cap_official_holders.csv")
    stock_path = prepare.RAW.with_name("cap_official_deliveries.csv")
    prepare.parent.prepare.require_file(path, records["holders_sha256"])
    prepare.parent.prepare.require_file(stock_path, records["deliveries_sha256"])
    reports = records["holder_reports"]
    if directory is not None:
        for name, report in reports.items():
            prepare.parent.prepare.require_file(directory / name, report["sha256"])
    rows = read_csv_round_trip(path, dtype={"cusip": str}, parse_dates=["acquired", "date"])
    stock = read_csv_round_trip(
        stock_path, dtype={"cusip": str, "received_cusip": str}, parse_dates=["disposed", "acquired"],
    )
    if not rows.source.isin(reports).all() or not stock.source.isin(reports).all():
        raise WorkflowError("Unidentified holder report.")
    return rows, stock


def reconcile(rows: pd.DataFrame, exits: pd.DataFrame) -> pd.DataFrame:
    """Keep lot precision, off-date disposals and noncash or pooled reports distinct."""
    cash = exits.loc[exits.shares.eq(0), ["symbol", "first_unquoted", "cash", "extra_cash"]]
    primary = rows.source.str.startswith("tiaa") & rows.part.eq("D4")
    broker = rows.part.eq("1099-B")
    action = rows.kind.eq("Corporate Action") | broker
    identifiers = rows[["symbol", "cusip"]].drop_duplicates()
    acquired = rows.part.ne("D4")
    if (
        rows.empty or not cash.symbol.is_unique or set(rows.loc[primary, "symbol"]) != set(cash.symbol)
        or not rows.symbol.isin(cash.symbol).all() or not rows.page.gt(0).all()
        or not rows.cusip.str.fullmatch("[A-Z0-9]{8}[0-9]", na=False).all()
        or not identifiers.symbol.is_unique or not identifiers.cusip.is_unique
    ):
        raise WorkflowError("Unexpected cash coverage or security identifier.")
    if (
        rows.duplicated(["source", "page", "cusip", "acquired", "date", "kind", "units"]).any()
        or not rows.part.isin(["D4", "D5", "1099-B"]).all() or not broker.equals(rows.kind.eq("Merger"))
        or not rows.kind.isin(["Corporate Action", "Merger", "Various", "Spin Off",
                              "Taxable Exchange", "Tax Free Exchange"]).all()
        or not rows.acquired.notna().equals(acquired) or rows.acquired.gt(rows.date).any()
        or not np.isfinite(rows[["units", "consideration"]]).all().all()
        or rows.units.lt(0).any() or not rows.units.eq(0).equals(rows.kind.eq("Spin Off"))
        or not rows.consideration.gt(0).all()
    ):
        raise WorkflowError("Unexpected disposition lot.")

    result = rows.join(cash.set_index("symbol"), on="symbol", validate="many_to_one")
    if (
        not result.date.dt.year.eq(result.first_unquoted.dt.year).all()
        or not result.loc[primary, "source"].eq(result.loc[primary, "date"].dt.strftime("tiaa%Y.pdf")).all()
    ):
        raise WorkflowError("Disposition year differs from the cash event.")
    # Compare columns 7, 16 and 19 only for separately identified Part 4 actions.
    # Preserve disagreements in the report without inferring fees or a corrected payment.
    comparable = primary & action
    amounts = result[["disposal_book", "total_gain"]]
    dollars = result.loc[comparable, ["consideration", "disposal_book", "total_gain"]].to_numpy(dtype=float)
    if (
        amounts.loc[~comparable].notna().any().any() or not np.isfinite(dollars).all()
        or (dollars != np.rint(dollars)).any() or result.disposal_book.lt(0).any()
    ):
        raise WorkflowError("Invalid Part 4 book value or gain.")
    result["statement_gap"] = result.consideration - result.disposal_book - result.total_gain
    # A separate stub dividend does not belong in the merger consideration column.
    result["base"] = result.cash - result.extra_cash.fillna(0.)
    if not np.isfinite(result.base).all() or not result.base.gt(0).all():
        raise WorkflowError("Invalid base consideration.")
    expected = result.units * result.base
    difference = result.consideration - expected
    tolerance = np.where(broker, .005, .50)
    result["calendar_offset"] = (result.date - result.first_unquoted).dt.days
    result["per_share"] = result.consideration / result.units.where(action)
    result["ratio"] = result.per_share / result.base
    result["status"] = np.select(
        [~action, difference.abs().le(tolerance + 1e-9)], ["excluded", "within_rounding"], default="different",
    )
    return result


def signed_changes(claims: pd.DataFrame, audited: pd.DataFrame) -> pd.Series:
    """Scale only cash conversions inside a return interval. Do not change the ranks or payouts."""
    annual = audited.loc[
        audited.source.eq("tiaa2019.pdf") & audited.part.eq("D4") & audited.kind.eq("Corporate Action")
    ]
    if annual.empty or not annual.symbol.is_unique:
        raise WorkflowError("Expected one separate 2019 corporate action per compared issuer.")
    live = claims.loc[claims.joint_coefficient.ne(0)]
    paired = live.merge(annual, on="symbol", validate="many_to_one")
    crossing = paired.loc[paired.entry_date.lt(paired.first_unquoted) & paired.end_date.ge(paired.first_unquoted)]
    relative = (crossing.per_share - crossing.base) / crossing.cash
    return (1 + crossing.outcome) * relative * crossing.joint_coefficient * 1e4


def deliveries(rows: pd.DataFrame, contracts: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """Match both security identifiers. Only compare one-to-one, same-date exchange lots."""
    if (
        rows.empty or not rows.symbol.is_unique or set(rows.symbol) != set(contracts.symbol)
        or not contracts.symbol.is_unique or not contracts.shares.gt(0).all()
        or not rows.source.eq(rows.disposed.dt.strftime("tiaa%Y.pdf")).all()
        or not rows.disposed.dt.year.eq(rows.acquired.dt.year).all()
    ):
        raise WorkflowError("Unexpected signed exchange lots.")
    valid = quotes.loc[quotes.identity.isin(["same", "renamed"]) & quotes.target.isin(rows.symbol)]
    cusips = valid.pivot(index="target", columns="kind", values="cusip").reindex(rows.symbol)
    values = rows[["units", "received", "consideration", "acquisition_cost"]]
    if (
        not {"last", "delivery"} <= set(cusips)
        or not np.array_equal(cusips["last"], rows.cusip)
        or not np.array_equal(cusips["delivery"], rows.received_cusip)
        or not np.isfinite(values).all().all() or not values.gt(0).all().all()
    ):
        raise WorkflowError("Invalid disposition or delivery identity or amount.")
    terms = contracts.set_index("symbol")[["first_unquoted", "shares", "cash", "successor"]]
    paired = rows.join(terms, on="symbol", validate="one_to_one")
    pooled = paired.other_holding.notna()
    if not paired.loc[pooled, "other_holding"].eq(paired.loc[pooled, "successor"]).all():
        raise WorkflowError("Unknown pre-existing holding in a pooled exchange.")
    aligned = paired.disposed.eq(paired.first_unquoted) & paired.acquired.eq(paired.first_unquoted)
    paired["status"] = np.select([pooled, ~aligned], ["pooled", "off_date"], default="comparable")
    paired["share_difference"] = (paired.received - paired.units * paired.shares).where(aligned & ~pooled)
    return paired


def check(claims: pd.DataFrame, exits: pd.DataFrame, records: dict) -> None:
    cash, stock = lots(records)
    audited = reconcile(cash, exits)
    changes = signed_changes(claims, audited)
    print("Holder consideration versus base cash per lot. Dates represent dispositions.")
    print(audited.groupby(["source", "part", "status"]).size().to_string())
    reported = audited.dropna(subset=["statement_gap"])
    # Each of the three dollar fields can contribute at most half a dollar of rounding.
    print("Part 4 actions with |consideration - book - gain| above $1.50.")
    print(reported.statement_gap.abs().gt(1.5).groupby(reported.source).agg(["sum", "size"]).to_string())
    print(f"2019 TIAA amounts at fixed ranks: {len(changes)} crossings, {changes.sum():+.9f} joint bp.")
    signed = claims.loc[claims.joint_coefficient.ne(0), "symbol"]
    terms = exits.loc[exits.shares.gt(0) & exits.symbol.isin(signed)]
    quotes = read_csv_round_trip(prepare.source.RAW / "event_quotes.csv", dtype={"cusip": str})
    paired = deliveries(stock, terms, quotes)
    print(paired[["symbol", "status", "share_difference"]].to_string(index=False))
