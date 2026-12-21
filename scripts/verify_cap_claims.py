"""Reconcile closing filings and traded claim endpoints only after the replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import prepare_cap_official as prepare, verify_cap_closes as closes
else:
    import prepare_cap_official as prepare
    import verify_cap_closes as closes


def closing_terms(claims: pd.DataFrame, exits: pd.DataFrame, filings: pd.DataFrame) -> None:
    """Check the manual Item 2.01 review against both books and observed exposure."""
    signed = claims.loc[claims.joint_coefficient.ne(0), "symbol"]
    needed = set(signed) | set(exits.loc[exits.max_held.gt(0), "symbol"])
    if not needed or set(filings.symbol) != needed or not filings.symbol.is_unique or not exits.symbol.is_unique:
        raise WorkflowError("Unexpected coverage of held or signed events.")
    terms = exits.set_index("symbol").reindex(filings.symbol)
    review = filings.set_index("symbol")
    issuer = review.source.str.extract(
        r"^https://www\.sec\.gov/Archives/edgar/data/(\d+)/\d{18}/[\w.-]+\.htm$", expand=False,
    )
    if (
        not issuer.astype(float).eq(terms.cik.astype(float)).all()
        or not review.closed.eq(terms.date).all()
        or not review.closed.between(terms.last_trade, terms.first_unquoted).all()
        or not review.reported.ge(review.closed).all()
        or not review.cash.eq(terms.cash).all() or not review.shares.eq(terms.shares).all()
        or not review.ticker.fillna("").eq(terms.delivery_ticker.fillna("")).all()
    ):
        raise WorkflowError("Closing disclosure differs from the issuer, disposition date or contract.")


def disclosures(claims: pd.DataFrame, exits: pd.DataFrame, records: dict) -> pd.DataFrame:
    path = prepare.RAW.with_name("cap_official_claims.csv")
    prepare.parent.prepare.require_file(prepare.REFERENCE, records["reference_sha256"])
    prepare.parent.prepare.require_file(path, records["filings_sha256"])
    filings = read_csv_round_trip(path, parse_dates=["closed", "reported"])
    closing_terms(claims, exits, filings)
    print(f"Verified terms and dates against {len(filings)} closing transcriptions.")
    selected = filings[["symbol", "closed", "reported", "disclosure", "source"]]
    return claims.merge(selected, on="symbol", how="left", validate="many_to_one")


def legs(claims: pd.DataFrame, exits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Before conversion use the old class. After conversion price the stock component only."""
    fields = [
        "symbol", "first_unquoted", "last_ticker", "last_exchange", "cash", "shares",
        "delivery_ticker", "delivery_exchange", "delivery_listing_price", "successor_price",
    ]
    active = claims.loc[claims.joint_coefficient.ne(0)]
    rows = active.merge(exits[fields], on="symbol", how="left", validate="many_to_one")
    if (
        rows.empty or rows.duplicated(["symbol", "decision_date"]).any()
        or rows.first_unquoted.isna().any() or not rows.end_date.ge(rows.first_unquoted).all()
        or not rows.entry_date.lt(rows.end_date).all() or not rows.shares.ge(0).all()
        or not rows.cash.ge(0).all() or not (rows.shares.gt(0) | rows.cash.gt(0)).all()
    ):
        raise WorkflowError("Unknown or inconsistent contract exposure.")
    before = rows.entry_date.lt(rows.first_unquoted)
    stock = rows.shares.gt(0)
    requests = []
    for role, mask, field, leg in [
        ("old", before, "entry_date", "last"),
        ("initial", stock, "first_unquoted", "delivery"),
        ("received", stock & ~before, "entry_date", "delivery"),
        ("final", stock, "end_date", "delivery"),
    ]:
        part = rows.loc[mask]
        requests.append(pd.DataFrame({
            "row": part.index, "role": role, "date": part[field].dt.strftime("%Y-%m-%d"),
            "ticker": part[leg + "_ticker"], "exchange": part[leg + "_exchange"],
        }))
    lookup = pd.concat(requests, ignore_index=True)
    if lookup.isna().any().any() or not lookup.exchange.isin(["NYSE", "NASDAQ"]).all():
        raise WorkflowError("Missing or unexpected dated trading identity.")
    return rows, lookup


def secondary_quotes(
    lookup: pd.DataFrame, exits: pd.DataFrame, targets: pd.DataFrame, vendor: pd.DataFrame,
) -> pd.DataFrame:
    """Use dated target transcriptions and separate archived closes for the delivered shares."""
    keys = ["date", "ticker"]
    nasdaq = lookup.loc[lookup.exchange.eq("NASDAQ")]
    held = exits.loc[exits.last_exchange.eq("NASDAQ") & exits.max_held.gt(0)]
    last = held.rename(columns={"last_ticker": "ticker"}).assign(date=held.last_trade.dt.strftime("%Y-%m-%d"))
    before = nasdaq.loc[nasdaq.role.eq("old"), keys]
    expected = pd.concat([before, last[keys]]).drop_duplicates().set_index(keys).index
    old = targets.set_index(keys).close
    if not old.index.is_unique or not old.index.sort_values().equals(expected.sort_values()):
        raise WorkflowError("Unexpected secondary target coverage.")
    if not np.array_equal(old.reindex(last.set_index(keys).index), last.last_price):
        raise WorkflowError("Secondary close disagrees with a held exit.")

    after = nasdaq.loc[nasdaq.role.ne("old"), keys].drop_duplicates()
    prices = vendor.loc[vendor.symbol.isin(after.ticker)].rename(columns={"symbol": "ticker"})
    prices["date"] = prices.date.dt.strftime("%Y-%m-%d")
    delivered = after.join(prices.set_index(keys), on=keys, validate="one_to_one")
    if not delivered.volume.gt(0).all():
        raise WorkflowError("Missing traded secondary delivery price.")
    # The supplemental pages quote cents. Keep the original levels and trade dates intact.
    quotes = pd.concat([old, delivered.set_index(keys).dollars.round(2)]).rename("secondary_close")
    if not quotes.index.is_unique or not np.isfinite(quotes).all() or not quotes.gt(0).all():
        raise WorkflowError("Invalid secondary close.")
    return quotes.reset_index().assign(exchange="NASDAQ")


def _endpoint_values(rows: pd.DataFrame, matched: pd.DataFrame, field: str) -> pd.DataFrame:
    grid = matched.pivot(index="row", columns="role", values=field)
    grid = grid.reindex(index=rows.index, columns=["old", "initial", "received", "final"])
    initial = rows.delivery_listing_price.astype(float)
    if field == "combined":
        initial = initial.fillna(rows.successor_price.round(2))
    if not np.array_equal(grid.initial, initial, equal_nan=True):
        raise WorkflowError("Claim delivery price differs from the recorded first mark.")
    stock = rows.shares.gt(0)
    before = rows.entry_date.lt(rows.first_unquoted)
    entry = rows.cash + rows.shares * grid.received.where(stock, 0.)
    entry = entry.where(~before, grid.old)
    end = rows.cash + rows.shares * grid.final.where(stock, 0.)
    change = end / entry - 1
    return pd.DataFrame({
        "entry_usd": entry, "end_usd": end, "price_only": change, "gap_bp": (change - rows.outcome) * 1e4,
    })


def price_only(
    rows: pd.DataFrame, lookup: pd.DataFrame, prices: pd.DataFrame, secondary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Retain the CTA-only comparison even when other sources can price a missing leg."""
    keys = ["date", "ticker", "exchange"]
    matched = lookup.merge(prices[keys + ["listing_price"]], on=keys, how="left", validate="many_to_one")
    priced = matched.exchange.eq("NYSE")
    values = matched.listing_price
    if (
        not values.notna().equals(priced) or not np.isfinite(values[priced]).all()
        or not values[priced].gt(0).all()
    ):
        raise WorkflowError("Expected traded listing prices only for NYSE claim legs.")
    direct = _endpoint_values(rows, matched, "listing_price")
    cash_only = rows.entry_date.ge(rows.first_unquoted) & rows.shares.eq(0)
    missing = direct.price_only.isna()
    result = rows[["decision_date", "symbol"]].assign(
        basis=np.select([cash_only, missing], ["cash_only", "unpriced"], default="listing"),
    ).join(direct)
    if secondary is not None:
        matched = matched.merge(secondary, on=keys, how="left", validate="many_to_one")
        if (
            not matched.secondary_close.notna().equals(~priced)
            or not np.isfinite(matched.loc[~priced, "secondary_close"]).all()
            or not matched.loc[~priced, "secondary_close"].gt(0).all()
        ):
            raise WorkflowError("Secondary quotes must cover only the Nasdaq legs.")
        matched["combined"] = matched.listing_price.fillna(matched.secondary_close)
        combined = _endpoint_values(rows, matched, "combined")
        if not np.isfinite(combined).all().all():
            raise WorkflowError("Unresolved secondary contract price.")
        result = result.join(combined.loc[missing].add_prefix("secondary_"))
    return result


def compare(
    claims: pd.DataFrame, exits: pd.DataFrame, directory: Path, records: dict, vendor: pd.DataFrame,
) -> pd.DataFrame:
    """Verify the supplemental raw files separately from the frozen replay."""
    archives = parse_artifact_json(prepare.EVIDENCE.read_bytes())["archives"]["cta"]["files"]
    extra = records["extra_cta"]
    path = prepare.RAW.with_name("cap_official_secondary.csv")
    prepare.parent.prepare.require_file(path, records["secondary_sha256"])
    rows, lookup = legs(claims, exits)
    secondary = secondary_quotes(lookup, exits, read_csv_round_trip(path), vendor)
    requests = lookup[["date", "ticker", "exchange"]].drop_duplicates()
    if requests.duplicated(["date", "ticker"]).any():
        raise WorkflowError("Ambiguous trading venue on a claim date.")
    days = requests.loc[requests.exchange.eq("NYSE"), "date"]
    names = {"CTA.Summary.EODSUM." + day.replace("-", "") + ".csv" for day in days}
    if names.difference(archives) != set(extra):
        raise WorkflowError("Unexpected supplemental CTA dates.")
    hashes = archives | extra
    for name in sorted(names):
        prepare.parent.prepare.require_file(directory / name, hashes[name])
    checked = price_only(rows, lookup, closes.project(directory, requests), secondary)
    print(checked.groupby("basis").size().to_string())
    largest = checked.loc[checked.basis.eq("listing"), "gap_bp"].abs().max()
    print(f"Max absolute difference on listed endpoints: {largest:.6f} bp")
    gaps = checked.gap_bp.fillna(checked.secondary_gap_bp)
    impact = gaps @ rows.joint_coefficient
    print(f"Max absolute difference with secondary prices: {checked.secondary_gap_bp.abs().max():.6f} bp")
    print(f"Fixed-rank effect across all signed contracts: {impact:+.9f} bp")
    return claims.merge(checked, on=["decision_date", "symbol"], how="left", validate="one_to_one")
