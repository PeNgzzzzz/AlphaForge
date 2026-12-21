"""Check the Nasdaq daily history and re-extract both CTA file layouts."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import TextIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import prepare_cap_official as prepare
else:
    import prepare_cap_official as prepare

# Explicit security/date keys. Never match a company by prefix.
CHECKS = {
    "20180403": ["CSRA"], "20180726": ["QCP"], "20180817": ["PAY"], "20181019": ["SVU"],
    "20190806": ["BKS"], "20191111": ["DF"], "20191112": ["DF"], "20191113": ["DF"],
    "20190116": ["HBI", "COTY", "MAT"], "20190213": ["HBI", "COTY", "MAT"],
    "20190214": ["HBI", "COTY", "MAT"], "20180501": ["BH/A"],
}


def mat_history(
    history: pd.DataFrame, vendor: pd.DataFrame, trace: pd.DataFrame, copies: pd.DataFrame,
) -> pd.DataFrame:
    """Reconcile the three Close/Last observations without promoting any to an NOCP."""
    quote = trace.loc[trace.symbol.eq("MAT") & trace.case.eq("marks")]
    if len(quote) != 1:
        raise WorkflowError("Expected one original MAT trace.")
    start, end = pd.Timestamp(quote.start.item()), quote.date.item()
    pair = copies.loc[copies.symbol.eq("MAT") & copies.date.eq(end)]
    prices = vendor.loc[vendor.symbol.eq("MAT")].sort_values("date").set_index("date")
    prior = prices.index[prices.index < end].max()
    if (
        len(pair) != 1 or pair.exchange.item() != "NASDAQ" or pair.ticker.item() != "MAT"
        or not history.symbol.eq("MAT").all() or not history.field.eq("Close/Last").all()
        or not prices.index.is_unique or len(prices.loc[start:end]) != 21
        or history.date.tolist() != [start, prior, end] or not history.volume.gt(0).all()
    ):
        raise WorkflowError("Unexpected MAT quote field, trading identity or dates.")
    checked = history.join(
        prices[["dollars", "volume"]].add_prefix("vendor_"), on="date", validate="one_to_one",
    )
    expected = [quote.start_price.item(), pair.previous_raw_close.item(), quote.raw_close.item()]
    if (
        not np.array_equal(checked.close_last, expected) or pair.raw_close.item() != expected[-1]
        or pair.dollars.item() != expected[1] or not checked.vendor_volume.gt(0).all()
        or not checked.vendor_dollars.round(2).eq(checked.close_last).all()
    ):
        raise WorkflowError("Disagreement between MAT history, vendor and original or repeated quotes.")
    return checked


def read_tape(stream: TextIO, day: str, symbols: dict[str, str]) -> pd.DataFrame:
    """Read every iteration. PartId on a consolidated message can be another venue."""
    stamp = stream.readline().split()
    if len(stamp) < 6 or datetime.strptime(" ".join(stamp[1:3] + [stamp[5]]), "%b %d %Y").strftime("%Y%m%d") != day:
        raise WorkflowError(f"Wrong CTA trade date for {day}.")
    reader = csv.reader(stream)
    header = next(reader, [])
    legacy = header[:3] == ["MsgCat", "MsgType", "Network"]
    if legacy:
        columns = ["MsgType", "OutputTime", "Symbol", "PartId", "PrClsDate", "LastPrice", "TotVolume"]
        kinds = {"Con_EOD": "consolidated", "Part_EOD": "listing"}
        required = ["MsgCat", "Network", "Suffix"]
    else:
        columns = ["Msg Cat/Type", "TransTime", "Symbol", "partiId", "prevClosePriceDate",
                   "lastClosePrice", "totalVolume"]
        kinds = {"ConsEOD": "consolidated", "PartEOD": "listing"}
        required = ["instrumentType", "primaryListingMarketPartiId"]
    if not set(columns + required) <= set(header) or len(header) != len(set(header)):
        raise WorkflowError(f"Unexpected CTA header for {day}.")
    offsets = [header.index(key) for key in columns]
    category, venue_field = (header.index(key) for key in (required[0], required[1]))
    suffix = header.index("Suffix") if legacy else None
    last_field = max(*offsets, category, venue_field, suffix or 0)
    records = []
    for count, fields in enumerate(reader):
        if len(fields) == 1:
            # The old feed includes the column header in its count.
            trailer = str(count + 1) if legacy else f"total {count}"
            if fields[0].strip() != trailer or next(reader, None) is not None:
                raise WorkflowError(f"Inconsistent CTA record count for {day}.")
            break
        if len(fields) <= last_field:
            raise WorkflowError(f"Truncated CTA record for {day}.")
        if fields[offsets[2]].strip() not in symbols:
            continue
        market = symbols[fields[offsets[2]].strip()]
        if fields[category] != "Equity":
            continue
        if legacy:
            tape = "A" if market == "NYSE" else "B"
            if fields[venue_field] != tape or fields[suffix].strip():
                continue
        code, time, name, venue, prior, last, volume = [fields[i].strip().lstrip("_") for i in offsets]
        if code not in kinds or (kinds[code] == "listing" and venue != market):
            continue
        if not legacy and kinds[code] == "consolidated" and fields[venue_field].strip() != market:
            continue
        # A carried close is a reference price, never a new trade.
        if prior or int(volume) <= 0:
            continue
        records.append((name, kinds[code], time, venue, float(last), int(volume)))
    else:
        raise WorkflowError(f"Missing CTA trailer for {day}.")
    rows = pd.DataFrame(records, columns=["symbol", "scope", "time", "venue", "price", "volume"])
    if not rows.empty and (
        rows.duplicated(["symbol", "scope", "time"]).any() or not np.isfinite(rows.price).all()
        or rows.price.le(0).any() or not rows.time.str.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\.\d+").all()
    ):
        raise WorkflowError(f"Invalid CTA price or ambiguous iteration for {day}.")
    return rows.astype({"price": float, "volume": int})


def summarize(rows: pd.DataFrame, day: str, symbols: set[str]) -> pd.DataFrame:
    """Use the final publication, retaining evidence of intraday revisions and missing records."""
    result = pd.DataFrame({"date": pd.Timestamp(day).date().isoformat(), "symbol": sorted(symbols)})
    for scope in ("consolidated", "listing"):
        selected = rows.loc[rows.scope.eq(scope)].sort_values("time")
        groups = selected.groupby("symbol", sort=False)
        info = groups[["time", "venue", "price", "volume"]].last()
        info["reports"] = groups.size()
        info["prices"] = groups.price.nunique()
        result = result.join(info.add_prefix(scope + "_"), on="symbol", validate="one_to_one")
    if (result.listing_price.notna() & result.consolidated_price.isna()).any():
        raise WorkflowError("Missing primary-listing support for a CTA participant row.")
    return result


def requests() -> pd.DataFrame:
    """Use the dated trading symbol for each exit and delivery, keeping the research key."""
    copies = read_csv_round_trip(prepare.source.RAW / "prior_copies.csv")[["date", "symbol"]]
    legs = read_csv_round_trip(prepare.source.RAW / "event_quotes.csv")
    legs = legs.loc[legs.identity.ne("stale_name")].copy()
    legs["ticker"] = legs.symbol.mask(legs.identity.eq("renamed"), legs.ftd_symbol)
    # Nasdaq DTN 2019-5. The old classes traded under temporary symbols for one day.
    temporary = {"FOX": "TFCF", "FOXA": "TFCFA"}
    old = legs.kind.eq("last") & legs.date.eq("2019-03-19") & legs.symbol.isin(temporary)
    legs.loc[old, "ticker"] = legs.loc[old, "symbol"].map(temporary)
    extras = pd.DataFrame([
        (pd.Timestamp(day).date().isoformat(), symbol) for day, names in CHECKS.items() for symbol in names
    ], columns=["date", "symbol"])
    actions = read_csv_round_trip(prepare.RAW / "actions.csv")
    endpoints = actions[["date", "symbol"]]
    starts = actions[["previous", "symbol"]].rename(columns={"previous": "date"})
    rows = pd.concat([copies, legs[["date", "symbol", "ticker"]], extras, endpoints, starts], ignore_index=True)
    rows["ticker"] = rows.ticker.fillna(rows.symbol)
    rows = rows.drop_duplicates().sort_values(["date", "symbol"], ignore_index=True)
    if rows.duplicated(["date", "ticker"]).any() or rows.duplicated(["date", "symbol"]).any():
        raise WorkflowError("Ambiguous dated listing identity.")
    return rows


def listings(daily: Path, plan: prepare.parent.Plan) -> pd.DataFrame:
    """Recover the historical exchange code, never a modern listing directory."""
    prepare.parent.prepare.require_file(daily, plan.sources["archive"]["daily_sha256"])
    ids = read_csv_round_trip(prepare.parent.RAW / "securities.csv")
    ids = ids.loc[ids.role.isin(["index", "delivery"])].set_index(["year", "symbol"]).permno
    rows = requests()
    # BH/A is an additional delivered class. DF is absent after suspension.
    known = {("2018-05-01", "BH/A"): "NYSE", ("2019-11-13", "DF"): "NYSE"}
    wanted = {}
    for row in rows.itertuples():
        if (row.date, row.symbol) not in known:
            permno = ids.at[(int(row.date[:4]), row.symbol)]
            wanted[f"{permno},{row.date}".encode()] = (row.date, row.symbol)
    exchanges = {b"1": "NYSE", b"2": "NYSE_MKT", b"3": "NASDAQ", b"5": "BATS"}
    with ZipFile(daily) as archive, archive.open("crsp_data_dump_daily.csv") as f:
        if f.readline().split(b",")[:4] != [b"PERMNO", b"date", b"SHRCD", b"EXCHCD"]:
            raise WorkflowError("Unexpected exchange code layout.")
        for line in f:
            key = wanted.get(line[:16])
            if key is not None:
                venue = line.split(b",", 4)[3]
                if venue not in exchanges or key in known:
                    raise WorkflowError("Duplicate or unsupported exchange code.")
                known[key] = exchanges[venue]
    if len(known) != len(rows):
        raise WorkflowError("Missing dated listing code.")
    rows["exchange"] = [known[r.date, r.symbol] for r in rows.itertuples()]
    return rows


def project(directory: Path, listings: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for date, group in listings.loc[listings.exchange.ne("NASDAQ")].groupby("date"):
        day = date.replace("-", "")
        symbols = group.set_index("ticker").exchange.to_dict()
        path = directory / f"CTA.Summary.EODSUM.{day}.csv"
        with path.open(encoding="ascii", newline="") as stream:
            rows = read_tape(stream, day, symbols)
        frames.append(summarize(rows, day, set(symbols)))
    tape = pd.concat(frames, ignore_index=True).rename(columns={"symbol": "ticker"})
    return listings.merge(tape, on=["date", "ticker"], how="left", validate="one_to_one")
