"""Reconcile U.S. exchange activity around the three still-missing return events."""

from __future__ import annotations

import csv
from datetime import date
from io import StringIO, TextIOWrapper
from math import isfinite
from pathlib import Path
from typing import TextIO
from zipfile import ZipFile

from alphaforge.common.errors import WorkflowError

# The archive is partitioned by month. Retain both new classes on the merger date.
REQUESTS = {
    "individual_security_exchange_2018_q1.zip": {
        "mar18.csv": {
            "20180308": ["GNCMA"], "20180309": ["GNCMA", "GLIBA", "GLIBP"], "20180312": ["GLIBA", "GLIBP"],
        },
    },
    "individual_security_exchange_2019_q4.zip": {
        "oct19.csv": {"20191028": ["AMAG"], "20191029": ["AMAG"], "20191030": ["AMAG"]},
        "nov19.csv": {"20191111": ["DF"], "20191112": ["DF"], "20191113": ["DF"]},
    },
}


def _count(text: str, scale: int = 1) -> int:
    value = float(text) * scale
    if not isfinite(value) or value < 0 or abs(value - round(value)) > 1e-6:
        raise WorkflowError("Invalid MIDAS count or share quantity.")
    return round(value)


def monthly(stream: TextIO, requests: dict[str, list[str]]) -> list[tuple]:
    """Preserve an absent security separately from a reported zero trade count."""
    reader = csv.reader(stream)
    header = next(reader, [])
    fields = ["Exchange", "Trades", "TradeVol('000)", "Cancels", "OrderVol('000)"]
    if (
        header[:3] != ["Date", "Security", "Ticker"] or len(set(header)) != len(header)
        or not set(fields).issubset(header)
    ):
        raise WorkflowError("Unexpected MIDAS activity fields.")
    offsets = [header.index(key) for key in fields]
    wanted = {(day, symbol) for day, symbols in requests.items() for symbol in symbols}
    rows = {}
    for row in reader:
        if len(row) != len(header):
            raise WorkflowError("Incomplete MIDAS activity row.")
        day, security, symbol = row[:3]
        if (day, symbol) not in wanted:
            continue
        venue, trades, volume, cancels, orders = (row[i] for i in offsets)
        key = (day, symbol, venue)
        if security != "Stock" or not venue or key in rows:
            raise WorkflowError("Ambiguous MIDAS security or venue.")
        # IEX does not supply order volume here. Never convert it to a zero.
        rows[key] = (_count(trades), _count(volume, 1000), _count(cancels), _count(orders, 1000) if orders else None)
    missing = wanted - {(day, symbol) for day, symbol, _ in rows}
    for day, symbol in missing:
        rows[day, symbol, ""] = (None,) * 4
    return [(*key, *rows[key]) for key in sorted(rows)]


def project(directory: Path) -> bytes:
    records = []
    for name, months in REQUESTS.items():
        with ZipFile(directory / name) as archive:
            for month, requests in months.items():
                with archive.open(month) as file, TextIOWrapper(file, encoding="ascii", newline="") as stream:
                    records.extend(monthly(stream, requests))
    data = StringIO()
    writer = csv.writer(data, lineterminator="\n")
    writer.writerow(["date", "symbol", "venue", "trades", "traded_shares", "cancels", "order_shares"])
    for day, *details in sorted(records):
        writer.writerow([date(int(day[:4]), int(day[4:6]), int(day[6:])), *details])
    return data.getvalue().encode()
