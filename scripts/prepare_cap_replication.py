"""Project the two frozen, local quote archives without distributing market data."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from .study_multiyear import _sha256, tomllib
else:
    from study_multiyear import _sha256, tomllib

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "studies"
RAW = ROOT / "data" / "raw" / "cap_replication"
CACHE = ROOT / "artifacts" / "cap_replication_inputs"
LOCK = CONFIG / "cap_replication.lock.json"


def require_file(path: Path, expected: str) -> None:
    if not path.is_file() or _sha256(path) != expected:
        raise WorkflowError(f"Missing or revised replication input: {path.name}.")


def frozen_inputs() -> dict:
    lock = json.loads(LOCK.read_bytes())
    for name, expected in lock["files"].items():
        require_file(ROOT / name, expected)
    return lock


def archive_slice(path: Path, securities: pd.DataFrame, periods: dict) -> bytes:
    """Identifiers are five digits in this particular hash-checked archive."""
    spans = {
        key.encode(): (
            period["base"].encode(), period["last"].encode(),
            {str(permno).encode() for permno in securities.loc[
                securities.year.eq(int(key)) & securities.role.ne("opening_only"), "permno"
            ]},
        )
        for key, period in periods.items()
    }
    out = io.BytesIO()
    out.write(b"permno,date,price,daily_return\n")
    with ZipFile(path) as archive, archive.open("crsp_data_dump_daily.csv") as stream:
        if stream.readline().strip().split(b",")[:6] != [
            b"PERMNO", b"date", b"SHRCD", b"EXCHCD", b"PRC", b"RET",
        ]:
            raise WorkflowError("Unexpected daily archive header.")
        for row in stream:
            span = spans.get(row[6:10])
            if span is None or not span[0] <= row[6:16] <= span[1] or row[:5] not in span[2]:
                continue
            identifier, day, _, _, price, change, _ = row.split(b",", 6)
            out.write(b",".join([identifier, day, price, change]) + b"\n")
    return out.getvalue()


def _chart(path: Path) -> pd.DataFrame:
    chart = json.loads(path.read_bytes())["chart"]["result"][0]
    meta = chart["meta"]
    if meta["symbol"] != path.stem or meta["currency"] != "USD" or chart.get("events"):
        raise WorkflowError(f"Unverified share basis for {path.name}.")
    days = pd.to_datetime(chart["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    return pd.DataFrame(chart["indicators"]["quote"][0], index=days.strftime("%Y-%m-%d"))


def supplemental_slice(archives: Path, settings: dict) -> bytes:
    """Retain an overlapping quote for the unit check, including zero-volume evidence."""
    parts = []
    with ZipFile(archives / "alternate.zip") as alternate:
        for symbol, spec in settings.items():
            if "url" in spec:
                history = _chart(archives / spec["file"])
            else:
                history = read_csv_round_trip(io.BytesIO(alternate.read(spec["file"])), index_col="Date")
                history.columns = history.columns.str.lower()
            days = history.index
            if not days.is_monotonic_increasing or not days.is_unique:
                raise WorkflowError(f"Unordered supplemental quotes for {symbol}.")
            start = days.get_loc(spec["first"])
            if start < 1:
                raise WorkflowError("Missing overlap with the nominal price archive.")
            part = history.loc[days[start - 1]:spec["last"], ["close", "volume"]].copy()
            part["close"] = part.close.round(4)
            parts.append(part.rename_axis("date").reset_index().assign(symbol=symbol))
    return pd.concat(parts, ignore_index=True).to_csv(index=False, lineterminator="\n").encode()


def prepare(archives: Path) -> None:
    lock = frozen_inputs()
    inputs = tomllib.loads((CONFIG / "cap_replication_inputs.toml").read_text(encoding="utf-8"))
    periods = tomllib.loads((CONFIG / "cap_replication.toml").read_text(encoding="utf-8"))["periods"]
    for archive in ("daily", "alternate"):
        require_file(archives / f"{archive}.zip", inputs["archive"][f"{archive}_sha256"])
    security_ids = read_csv_round_trip(RAW / "securities.csv")
    files = {
        "supplements.csv": supplemental_slice(archives, inputs["supplements"]),
        "market.csv": archive_slice(archives / "daily.zip", security_ids, periods),
    }
    for name, data in files.items():
        expected = lock["cache"][name]
        if hashlib.sha256(data).hexdigest() != expected:
            raise WorkflowError(f"Different {name} projection. Check the data vintage and units.")
        if (CACHE / name).exists():
            require_file(CACHE / name, expected)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        if not (CACHE / name).exists():
            with (CACHE / name).open("xb") as stream:
                stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="daily.zip, alternate.zip, MDXG.json, TTSH.json")
    try:
        prepare(parser.parse_args().archives)
    except (OSError, ValueError, KeyError, WorkflowError) as exc:
        parser.error(str(exc))
