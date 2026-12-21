"""Check original S&P, Nasdaq, CTA and FINRA records for the vacancy study."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime
from functools import partial
import html
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen

import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import cap_vacancy_activity as activity
    from . import cap_vacancy_inputs as inputs
    from . import fetch_cap_official as fetch
else:
    import cap_vacancy_activity as activity
    import cap_vacancy_inputs as inputs
    import fetch_cap_official as fetch

RAW = inputs.prepare.ROOT / "data" / "raw"
CACHE = inputs.prepare.ROOT / "artifacts" / "cap_vacancies_inputs"
ACTION = ["effective_date", "index_name", "is_member"]
KEY = [*ACTION, "symbol"]
LOCATOR = [*ACTION, "table_row", "issuer"]
NOTICE = re.compile(r"https://press\.spglobal\.com/(\d{4}-\d{2}-\d{2})-[a-zA-Z0-9-]+")


def crosswalk() -> pd.DataFrame:
    """Two issuer continuations are outside the individual S&P addition/deletion rows."""
    changes = read_csv_round_trip(RAW / "cap_replication/changes.csv")
    mapping = read_csv_round_trip(RAW / "cap_vacancy_notices.csv")
    rows = changes.merge(mapping, how="outer", on=KEY, validate="one_to_one")
    extra = rows.loc[rows.issuer.isna(), KEY]
    if set(extra.itertuples(index=False, name=None)) != {
        ("2018-10-31", "SP500", False, "PX"), ("2018-10-31", "SP500", True, "LIN"),
        ("2019-06-11", "SP500", False, "BMS"), ("2019-06-11", "SP500", True, "AMCR"),
    }:
        raise WorkflowError("Unmapped change other than the two company continuations.")
    rows = rows.loc[rows.issuer.notna()].copy()
    rows["table_row"] = rows.table_row.astype(int)
    rows["published"] = rows.announcement.str.extract(NOTICE, expand=False)
    shared = rows.duplicated(["announcement", "table_row"], keep=False)
    if (
        rows.isna().any().any() or not rows.announcement.str.fullmatch(NOTICE).all()
        or not rows.published.lt(rows.effective_date).all() or rows.announcement.nunique() != 94
        or len(rows) != 501 or shared.sum() != 4
        or set(rows.loc[shared, "symbol"]) != {"FOX", "FOXA", "FOX-NEW", "FOXA-NEW"}
        or len(rows.loc[shared, LOCATOR].drop_duplicates()) != 2
    ):
        raise WorkflowError("Unpaired share classes, late release or inconsistent announcement locator.")
    return rows


def table_actions(document: str) -> list[tuple]:
    """Read the dated summary rows. Ordinals include headers, blank rows and footnotes."""
    records = []
    index_name = date = action = None
    for number, row in enumerate(re.findall(r"<tr\b[^>]*>(.*?)</tr>", document, re.I | re.S), 1):
        cells = [
            " ".join(html.unescape(re.sub("<[^>]*>", " ", value)).split())
            for value in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.I | re.S)
        ]
        if len(cells) == 1:
            if not cells[0] or cells[0].startswith("*"):
                continue
            heading = re.fullmatch(
                r"S&P (?:MIDCAP |SMALLCAP )?(100|400|500|600) INDEX [–-] ([A-Z]+ \d{1,2}) *, (201[89])",
                cells[0].upper(),
            )
            if not heading:
                raise WorkflowError(f"Unknown index or effective date at table row {number}.")
            # The November 26, 2018 SmallCap header transposes two letters.
            stamp = heading[2].replace("DECMEBER", "DECEMBER") + " " + heading[3]
            date = datetime.strptime(stamp, "%B %d %Y").date().isoformat()
            index_name, action = "SP" + heading[1], None
        elif len(cells) == 4:
            if cells[1].upper() == "COMPANY":
                continue
            action = cells[0].upper() or action
            if not date or action not in ("ADDED", "DELETED") or not cells[1]:
                raise WorkflowError(f"Unidentified change at table row {number}.")
            if index_name != "SP100":
                records.append((date, index_name, action == "ADDED", number, cells[1]))
        else:
            raise WorkflowError(f"Unexpected release format at table row {number}.")
    return records


def check_notice(document: str, rows: pd.DataFrame) -> None:
    """The Jan 3 Bard deletion is absent from the opening roster after the Dec 29 acquisition."""
    observed = set(table_actions(document))
    expected = set(rows[LOCATOR].itertuples(index=False, name=None))
    if rows.effective_date.eq("2018-01-03").any():
        expected.add(("2018-01-03", "SP500", False, 4, "C.R. Bard"))
    if not expected or observed != expected:
        raise WorkflowError("S&P actions, dates, row numbers or issuers differ from the crosswalk.")


def _verify_page(target: Path, url: str, check: Callable[[str], None], *, download: bool) -> None:
    if target.is_file():
        check(target.read_text(encoding="utf-8"))
        return
    if not download:
        raise WorkflowError(f"Missing {target}. Supply the notice or use --download.")
    target.parent.mkdir(parents=True, exist_ok=True)
    time.sleep(1)
    request = Request(url, headers={"User-Agent": "AlphaForge/1.0 (equity research)"})
    with urlopen(request, timeout=60) as response:
        body = response.read()
    check(body.decode("utf-8"))
    with TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        staged.write_bytes(body)
        target.hardlink_to(staged)


def originals(directory: Path, *, download: bool) -> None:
    for url, rows in crosswalk().groupby("announcement", sort=True):
        name = url.rsplit("/", 1)[1] + ".html"
        _verify_page(directory / name, url, partial(check_notice, rows=rows), download=download)


def check_alert(document: str, *, symbol: str, reported_last: str, suspension: str, status: str) -> None:
    """Read dates for this security only. Several securities can share one Nasdaq alert."""
    fields = {
        "Suspension Date:": "published", "Marketplace Effective Date for Suspension:": "published",
        "Anticipated Marketplace Effective Date for Suspension:": "anticipated", "Last Trading Date:": "last",
    }
    current = None
    observations = []
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", document, re.I | re.S):
        cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.I | re.S)
        if len(cells) != 2:
            continue
        key, value = (" ".join(html.unescape(re.sub("<[^>]*>", " ", cell)).split()) for cell in cells)
        if key == "Symbol:":
            current = value
        if current == symbol and key in fields:
            # Some releases prefix the date with the weekday.
            stamp = ", ".join(value.split(", ")[-2:])
            day = datetime.strptime(stamp, "%B %d, %Y").date().isoformat()
            observations.append((fields[key], day))
    expected = ([("last", reported_last)] if reported_last else []) + [(status, suspension)]
    if observations != expected:
        raise WorkflowError(f"Unexpected Nasdaq trading or suspension dates for {symbol}.")


def alerts(directory: Path, *, download: bool) -> None:
    table = read_csv_round_trip(RAW / "cap_vacancy_suspensions.csv", na_filter=False)
    for row in table.loc[table.alert.ne("")].itertuples():
        match = re.fullmatch(r"https://www\.nasdaqtrader\.com/TraderNews\.aspx\?id=(ECA201[89]-\d+)", row.alert)
        if not match:
            raise WorkflowError("Unexpected Nasdaq alert address.")
        check = partial(check_alert, symbol=row.symbol, reported_last=row.reported_last,
                        suspension=row.suspension, status=row.status)
        _verify_page(directory / (match[1] + ".html"), row.alert, check, download=download)


def project_cta(requests: pd.DataFrame, paths: dict[str, Path]) -> pd.DataFrame:
    """Count positive-volume NYSE and consolidated reports. A carried value is not a trade."""
    closes = inputs.returns.verify_cap_closes
    parts = []
    for day, names in requests.groupby("date", sort=True):
        stamp = day.replace("-", "")
        with paths[f"CTA.Summary.EODSUM.{stamp}.csv"].open(encoding="ascii", newline="") as stream:
            records = closes.read_tape(stream, stamp, dict.fromkeys(names.symbol, "NYSE"))
        summary = closes.summarize(records, stamp, set(names.symbol))
        parts.append(summary[["date", "symbol", "listing_reports", "consolidated_reports"]])
    result = requests[["date", "symbol", "kind"]].merge(
        pd.concat(parts), on=["date", "symbol"], how="left", validate="one_to_one",
    )
    fields = ["listing_reports", "consolidated_reports"]
    result[fields] = result[fields].fillna(0).astype(int)
    return result


def check_cta(directory: Path, previous: Path, files: dict[str, str], *, download: bool) -> None:
    prefix = "https://ftp.nyse.com/cts_summary_files/"
    paths, missing = {}, {}
    for name, digest in files.items():
        if not re.fullmatch(r"CTA\.Summary\.EODSUM\.201[89]\d{4}\.csv", name) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise WorkflowError("Unexpected CTA filename or checksum.")
        if (previous / name).is_file():
            inputs.parent.prepare.require_file(previous / name, digest)
            paths[name] = previous / name
        else:
            missing[name] = prefix + name, digest
            paths[name] = directory / name
    fetch.check(directory, missing, download=download)
    expected = read_csv_round_trip(RAW / "cap_vacancy_cta.csv")
    if not project_cta(expected, paths).equals(expected):
        raise WorkflowError("CTA transaction support changed.")


def check_finra(directory: Path, files: dict[str, str], *, download: bool) -> None:
    prefix = "https://cdn.finra.org/equity/regsho/daily/"
    if any(
        not re.fullmatch(r"(?:FNSQ|FNYX|CNMS)shvol201[89]\d{4}\.txt", name)
        or not re.fullmatch("[0-9a-f]{64}", digest)
        for name, digest in files.items()
    ):
        raise WorkflowError("Unexpected FINRA filename or checksum.")
    fetch.check(directory, {key: (prefix + key, digest) for key, digest in files.items()}, download=download)
    expected = read_csv_round_trip(RAW / "cap_vacancy_activity.csv", dtype={"reported_volume": "Int64"})
    if not activity.project(expected, directory).equals(expected):
        raise WorkflowError("FINRA activity around a vacancy changed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--directory", type=Path, default=CACHE)
    parser.add_argument("--previous", type=Path, default=inputs.prepare.CACHE / "evidence")
    parser.add_argument("--download", action="store_true", help="Fetch missing public originals before checking.")
    args = parser.parse_args()
    manifest = inputs.evidence_manifest()
    originals(args.directory / "notices", download=args.download)
    print("Verified 94 releases, 500 in-scope action rows and 501 mapped security changes.", flush=True)
    alerts(args.directory / "nasdaq", download=args.download)
    print("Verified 18 Nasdaq alerts, including the anticipated date for MBFI.", flush=True)
    check_cta(args.directory / "evidence", args.previous, manifest["cta"], download=args.download)
    print(f"Verified {len(manifest['cta'])} CTA files and both daily report counts.")
    check_finra(args.directory / "finra", manifest["finra"], download=args.download)
    print(f"Verified {len(manifest['finra'])} FINRA daily files and the total-volume observations.")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
