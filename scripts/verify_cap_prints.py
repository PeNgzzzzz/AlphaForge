"""Audit comparable event, gap and prior-close dates against FINRA/NYSE TRF short sales."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

import numpy as np
import pandas as pd

from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import prepare_cap_source_check as prepare
else:
    import prepare_cap_source_check as prepare

REFERENCE = prepare.parent.CONFIG / "cap_source_check_prints.json"
EARLY = {b"20180703", b"20181123", b"20181224", b"20190703", b"20191129", b"20191224"}
HEADER = b"MarketCenter|Symbol|Date|Time|ShortType|Size|Price|LinkIndicator|"
TIME = re.compile(rb"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d+)?")


def requests_for_audit(events: pd.DataFrame, gaps: pd.DataFrame, copies: pd.DataFrame) -> pd.DataFrame:
    """Keep every event leg once and preserve the distinction between old and new tickers."""
    rows = []
    legs = events.loc[~events.identity.eq("stale_name")]
    if legs.duplicated(["target", "kind"]).any() or len(legs) != len(events.drop_duplicates(["target", "kind"])):
        raise WorkflowError("Ambiguous trade identity for an event leg.")
    for item in legs.itertuples():
        symbol = item.ftd_symbol if item.identity == "renamed" else item.symbol
        # Nasdaq DTN 2019-5. The spun-off issues took FOX/FOXA immediately.
        # The two target shares traded for one more day under temporary names.
        if item.kind == "last" and item.date == "2019-03-19":
            symbol = {"FOX": "TFCF", "FOXA": "TFCFA"}.get(symbol, symbol)
        checked = item.within_half_cent or item.status in ("identical", "replaced")
        alternate = item.dollars if symbol == item.symbol else np.nan
        rows.append((item.kind, item.target, symbol, item.date, item.primary, alternate,
                     "checked" if checked else "no_comparable_close"))
    # The monthly file is limited to exchange-listed names. An ORF record
    # belongs to the separate OTC market and never supplies an NMS observation.
    for item in gaps.loc[~gaps.feed.eq("FORF")].itertuples():
        rows.append(("gap", item.gap_symbol, item.trade_symbol, item.date, np.nan, item.dollars,
                     "first_missing" if item.date == item.first_missing else "neighbor"))
    for item in copies.itertuples():
        rows.append(("prior_copy", item.symbol, item.symbol, item.date, item.raw_close, item.dollars, item.status))
    return pd.DataFrame(rows, columns=["kind", "target", "symbol", "date", "primary", "alternate", "status"])


def monthly(path: Path, keys: set[tuple[bytes, bytes]]) -> list[dict]:
    """Stream one month. Session and final five minutes are half-open intervals in New York."""
    daily = {key: [] for key in keys}
    near = {key: [] for key in keys}
    days = set()
    with ZipFile(path) as files:
        if len(files.namelist()) != 1:
            raise WorkflowError(f"Unexpected archive members in {path.name}.")
        with files.open(files.namelist()[0]) as stream:
            if stream.readline().strip() != HEADER:
                raise WorkflowError(f"Unexpected trade fields in {path.name}.")
            for count, line in enumerate(stream):
                if b"|" not in line:
                    if line.strip() != str(count).encode() or stream.read(1):
                        raise WorkflowError(f"Incorrect transaction count in {path.name}.")
                    break
                center, ticker, date, rest = line.split(b"|", 3)
                days.add(date)
                key = date, ticker
                if key not in keys:
                    continue
                time, side, size, price, _ = rest.split(b"|", 4)
                start, end = (b"12:55:00", b"13:00:00") if date in EARLY else (b"15:55:00", b"16:00:00")
                amount = float(price)
                if (
                    center != b"N" or not TIME.fullmatch(time) or side not in (b"S", b"E") or int(size) <= 0
                    or not np.isfinite(amount) or amount <= 0
                ):
                    raise WorkflowError(f"Invalid FINRA/NYSE print in {path.name}.")
                if b"09:30:00" <= time < end:
                    daily[key].append(amount)
                    if time >= start:
                        near[key].append(amount)
            else:
                raise WorkflowError(f"Missing transaction count in {path.name}.")
    results = []
    for date, ticker in sorted(keys):
        if date not in days:
            raise WorkflowError(f"Missing session in {path.name}.")
        all_prices, closing = daily[date, ticker], near[date, ticker]
        results.append({
            "day": date.decode(), "symbol": ticker.decode(), "prints": len(all_prices),
            "session_low": min(all_prices, default=np.nan), "session_high": max(all_prices, default=np.nan),
            "late_prints": len(closing), "late_low": min(closing, default=np.nan),
            "late_median": median(closing) if closing else np.nan, "late_high": max(closing, default=np.nan),
        })
    return results


def audit(requests: pd.DataFrame, archives: Path, digests: dict) -> pd.DataFrame:
    requests = requests.assign(day=requests.date.str.replace("-", "", regex=False))
    observed = []
    for month, group in requests.groupby(requests.day.str[:6]):
        path = archives / f"FNYXsh{month}.zip"
        prepare.parent.prepare.require_file(path, digests[path.name])
        keys = {(item.day.encode(), item.symbol.encode()) for item in group.itertuples()}
        observed.extend(monthly(path, keys))
    joined = requests.merge(pd.DataFrame(observed), on=["day", "symbol"], how="left", validate="many_to_one")
    if joined.prints.isna().any():
        raise WorkflowError("Missing trade audit keys.")
    return joined.drop(columns="day")


def published_closes(requests: pd.DataFrame, records: list[dict]) -> pd.DataFrame:
    """Compare later document lookups only for last trades without a comparable archive close."""
    keys = ["target", "symbol", "date"]
    missing = requests.loc[requests.status.eq("no_comparable_close"), [*keys, "kind", "primary"]]
    disclosures = pd.DataFrame(records).rename(columns={"ticker": "symbol"})
    if (
        not missing.kind.eq("last").all() or not disclosures.target.is_unique
        or disclosures.isna().any().any() or not disclosures.url.str.startswith("https://").all()
        or not np.isfinite(disclosures.price).all() or disclosures.price.le(0).any()
    ):
        raise WorkflowError("Invalid supplemental close or issuer.")
    joined = missing.merge(disclosures, how="outer", on=keys, validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all():
        raise WorkflowError("Supplemental dates and historical tickers must match outstanding legs.")
    return joined.drop(columns="_merge").assign(difference=joined.price - joined.primary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.artifact_dir.exists() and (not args.artifact_dir.is_dir() or any(args.artifact_dir.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    reference = parse_artifact_json(REFERENCE.read_bytes())
    prepare.parent.prepare.require_file(prepare.LOCK, reference["study_lock_sha256"])
    prepare.parent.prepare.require_file(prepare.REFERENCE, reference["source_reference_sha256"])
    source = parse_artifact_json(prepare.REFERENCE.read_bytes())
    if source["study_id"] != reference["source_id"] or source["lock_sha256"] != reference["study_lock_sha256"]:
        raise WorkflowError("Trade evidence does not match the source study.")
    tables = []
    for name in ("event_legs", "gap_evidence", "prior_copies"):
        path = args.study_dir / f"{name}.csv"
        prepare.parent.prepare.require_file(path, source["tables_sha256"][name])
        tables.append(read_csv_round_trip(path))
    requests = requests_for_audit(*tables)
    later = published_closes(requests, reference["additional_closes"])
    result = audit(requests, args.archives, reference["archives"])
    if prepare.parent.result_hashes({"results": result, "additional_closes": later}) != reference["tables_sha256"]:
        raise WorkflowError("Changed FINRA short-sale evidence.")
    groups = result.groupby(["kind", "status"])
    coverage = groups[["prints", "late_prints"]].agg(lambda col: col.gt(0).sum())
    report = (
        "One reporting facility, exchange-listed short sales only. New York regular session.\n"
        "Late window covers the final five minutes up to, but excluding, the closing time.\n"
        "A print does not establish an official closing price. No prices enter the study.\n"
        f"Separate retrospective lookups for {len(later)} last closes. "
        f"{later.difference.eq(0).sum()} agree. Upstream price vendors can overlap.\n\n"
        + coverage.assign(requests=groups.size()).to_string() + "\n"
    )
    write_artifact_bundle(
        args.artifact_dir, results=result, report_text=report, additional_tables={"additional_closes": later},
        metadata={"command": "verify_cap_prints", "reference": reference,
                  "script_sha256": prepare.parent.prepare._sha256(Path(__file__))},
    )
    print(report, end="")


if __name__ == "__main__":
    main()
