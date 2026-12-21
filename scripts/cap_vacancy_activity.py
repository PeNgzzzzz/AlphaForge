"""Check additional FINRA total-volume rows around the missing names, outside the price grid."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from alphaforge.common.errors import WorkflowError


def requests(grid: pd.DataFrame, blocked: pd.DataFrame) -> pd.DataFrame:
    """Include positive controls on the last trade, regular-way start and AMAG resumption."""
    dates = pd.DatetimeIndex(sorted(grid.date.unique()))
    common = blocked.loc[blocked.common]
    missing = common.loc[common.reason.eq("unquoted")]
    last = missing[["last_quote", "symbol"]].drop_duplicates().rename(columns={"last_quote": "date"})
    recent = common.loc[common.reason.eq("new_history")]
    early = recent[["first_quote", "symbol"]].drop_duplicates().rename(columns={"first_quote": "date"})
    restarted = common.loc[common.reason.eq("interrupted")]
    positions = dates.get_indexer(restarted.date) - restarted.streak.to_numpy()
    if (positions < 1).any() or (dates.get_indexer(early.date) < 1).any():
        raise WorkflowError("Missing regular-way or halt comparison date.")
    halt = pd.DataFrame({"date": dates[positions], "symbol": restarted.symbol}).drop_duplicates()
    before = dates[dates.get_indexer(early.date) - 1]
    day = dates.get_indexer(halt.date)
    return pd.concat([
        missing[["date", "symbol"]].assign(kind="absent"), last.assign(kind="last"), early.assign(kind="first"),
        early.assign(date=before, kind="prior"), halt.assign(kind="halt"),
        halt.assign(date=dates[day - 1], kind="before_halt"), halt.assign(date=dates[day + 1], kind="resumed"),
    ]).sort_values(["date", "symbol"], ignore_index=True)


def _reports(path: Path, stamp: str, symbols: set[str]) -> dict[str, int]:
    """Validate dates and the trailer before interpreting absence from a daily file."""
    totals = {}
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, delimiter="|")
        if next(reader, []) != ["Date", "Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume", "Market"]:
            raise WorkflowError("Unexpected daily volume columns.")
        for count, fields in enumerate(reader):
            if len(fields) == 1:
                if not count or fields != [str(count)] or next(reader, None) is not None:
                    raise WorkflowError("Incorrect FINRA record count.")
                break
            if len(fields) != 6 or fields[0] != stamp or not fields[4].isdigit():
                raise WorkflowError("Unexpected FINRA row or report date.")
            ticker = fields[1]
            if ticker in symbols:
                if ticker in totals:
                    raise WorkflowError("Duplicate FINRA symbol.")
                totals[ticker] = int(fields[4])
        else:
            raise WorkflowError("Missing FINRA record count.")
    return totals


def project(selection: pd.DataFrame, folder: Path) -> pd.DataFrame:
    if selection.duplicated(["date", "symbol"]).any() or not selection.date.str.fullmatch(r"201[89]-\d\d-\d\d").all():
        raise WorkflowError("Expected unique FINRA symbols and ISO dates.")
    observations = []
    for day, rows in selection.groupby("date", sort=True):
        stamp = day.replace("-", "")
        # The consolidated file started Aug 1, 2018. Never add it to the individual TRFs.
        feeds = ["FNSQ", "FNYX"] if stamp < "20180801" else ["CNMS"]
        records = [_reports(folder / f"{feed}shvol{stamp}.txt", stamp, set(rows.symbol)) for feed in feeds]
        for symbol in rows.symbol:
            totals = [data[symbol] for data in records if symbol in data]
            observations.append((day, symbol, "+".join(feeds), len(totals), sum(totals) if totals else None))
    result = pd.DataFrame(observations, columns=["date", "symbol", "feed", "reports", "reported_volume"])
    result["reported_volume"] = result.reported_volume.astype("Int64")
    return selection[["date", "symbol", "kind"]].merge(result, on=["date", "symbol"], validate="one_to_one")
