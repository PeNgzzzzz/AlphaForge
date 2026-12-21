"""Optional offline checks of local SEC, FINRA, halt and N-PORT source files."""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import html
import io
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from alphaforge.common.errors import WorkflowError

if __package__:
    from . import cap_source_evidence as evidence
else:
    import cap_source_evidence as evidence


def _holdings(directory: Path, reports: pd.DataFrame) -> pd.DataFrame:
    """Check filing totals and retain position values in the original reporting units."""
    locators = evidence.source("holdings").set_index("symbol")
    positions = []
    for name, group in reports.groupby("file"):
        raw = (directory / "sec" / name).read_text(encoding="utf-8")
        xml = group.form.eq("NPORT-P").all()
        shares_first = group.manager.iloc[0] == "Great-West"
        pattern = r"<invstOrSec>(.*?)</invstOrSec>" if xml else r"<tr\b[^>]*>(.*?)</tr\s*>"
        values = {}
        wanted = set(locators[group.report].to_numpy().ravel())
        for pos, match in enumerate(re.finditer(pattern, raw, re.S | re.I), 1):
            if pos not in wanted:
                continue
            if xml:
                if not all(f"<{k}>{v}</{k}>" in match[1] for k, v in (
                    ("assetCat", "EC"), ("units", "NS"), ("curCd", "USD"),
                )):
                    raise WorkflowError(f"Unexpected security type at {name} row {pos}.")
                value = re.search(r"<valUSD>(.*?)</valUSD>", match[1])[1]
                shares = Decimal(re.search(r"<balance>(.*?)</balance>", match[1])[1])
                cusip = re.search(r"<cusip>(.*?)</cusip>", match[1])[1]
            else:
                cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]\s*>", match[1], re.I | re.S)
                text = " ".join(html.unescape(re.sub(r"<[^>]+>", "", cell)) for cell in cells)
                tokens = text.replace("$", " ").replace(",", "").split()
                value = tokens[-1]
                shares = Decimal(tokens[0] if shares_first else tokens[-2])
                cusip = ""
            if shares <= 0:
                raise WorkflowError(f"Nonpositive position at {name} row {pos}.")
            values[pos] = (shares, Decimal(0) if value == "—" else Decimal(value), cusip)
        for report in group.itertuples():
            rows = locators[report.report].dropna()
            if len(rows) != report.rows or not rows.is_unique or not set(rows) <= values.keys():
                raise WorkflowError(f"Filing locators changed for {report.report}.")
            total = Decimal(0)
            digest = hashlib.sha256()
            for symbol, row in rows.sort_index().items():
                shares, amount, cusip = values[row]
                total += amount
                # Preserve fractional N-PORT balances and leading zeros on CUSIPs.
                record = f"{symbol},{int(row)},{shares:.8f},{amount:.2f},{cusip}\n"
                digest.update(record.encode("utf-8"))
                positions.append((report.report, symbol, int(row), float(shares), float(amount), cusip))
            if total != Decimal(str(report.amount)) or digest.hexdigest() != report.positions_sha256:
                raise WorkflowError(f"Filing position or total changed for {report.report}.")
    return pd.DataFrame(positions, columns=["report", "symbol", "filing_row", "shares", "amount", "cusip"])


def _settlement_prices(directory: Path, tables: list[pd.DataFrame]) -> None:
    """Verify each transcribed NSCC field, including explicit unavailable observations."""
    fields = ["date", "settlement", "symbol", "ftd_symbol", "cusip", "previous_close"]
    requested = pd.concat([frame.rename(columns={"trade_symbol": "symbol"})[fields]
                           for frame in tables], ignore_index=True)
    # An absent observation has no FTD identifier. Look up the expected
    # ticker anyway so an omitted raw price cannot pass as a missing one.
    requested["ticker"] = requested.ftd_symbol.fillna(requested.symbol)
    requested = requested.drop(columns="symbol").drop_duplicates()
    keys = ["settlement", "ticker"]
    days = set()
    observations = []
    for path in sorted((directory / "sec").glob("??????[ab].zip")):
        with ZipFile(path) as archive:
            content = archive.read(archive.namelist()[0]).decode("latin1")
        names = ["settlement", "cusip", "ticker", "quantity", "issuer", "previous_close"]
        rows = pd.read_csv(io.StringIO(content), sep="|", header=0, names=names, dtype=str, keep_default_na=False)
        days.update(day for day in rows.settlement.unique() if re.fullmatch(r"\d{8}", day))
        rows = rows.loc[rows.ticker.isin(requested.ticker), [*keys, "cusip", "previous_close"]]
        rows["settlement"] = pd.to_datetime(rows.settlement, format="%Y%m%d").dt.strftime("%Y-%m-%d")
        rows["previous_close"] = pd.to_numeric(rows.previous_close.mask(rows.previous_close.eq(".")))
        observations.append(rows.merge(requested[keys], on=keys, how="inner"))
    available = requested.ftd_symbol.notna()
    calendar = pd.DatetimeIndex(pd.to_datetime(sorted(days), format="%Y%m%d"))
    positions = calendar.searchsorted(pd.to_datetime(requested.loc[available, "date"]), side="right")
    dates = pd.DatetimeIndex(pd.to_datetime(requested.loc[available, "settlement"]))
    if not observations or (positions >= len(calendar)).any() or not dates.equals(calendar[positions]):
        raise WorkflowError("Unexpected NSCC settlement date.")
    matched = requested.merge(pd.concat(observations), on=keys, how="left", validate="one_to_one", indicator=True)
    if (
        not matched._merge.eq("both").equals(matched.ftd_symbol.notna())
        or not matched.cusip_x.equals(matched.cusip_y)
        or not matched.previous_close_x.equals(matched.previous_close_y)
    ):
        raise WorkflowError("NSCC transcription mismatch.")


def _volumes(directory: Path, gaps: pd.DataFrame) -> None:
    for date, rows in gaps.groupby("date"):
        day = date.replace("-", "")
        for item in rows.itertuples():
            counts = []
            for feed in item.feed.split("+"):
                file = directory / "finra" / f"{feed}{day}.txt"
                data = pd.read_csv(file, sep="|", dtype=str, keep_default_na=False)
                selected = data.loc[data.Date.eq(day) & data.Symbol.eq(item.trade_symbol)]
                counts.extend(selected.TotalVolume.astype(int))
            if (not counts and pd.notna(item.reported_volume)) or (counts and sum(counts) != item.reported_volume):
                raise WorkflowError(f"Inconsistent reported volume for {item.trade_symbol} on {date}.")


def _fund_marks(directory: Path) -> None:
    rows = []
    for quarter in ["20194", "20201"]:
        path = directory / "nport"
        info = pd.read_parquet(path / f"INFO_{quarter}.parquet", columns=["ACCESSION_NUMBER", "SERIES_ID"])
        filings = pd.read_parquet(path / f"SUBMISSION_{quarter}.parquet", columns=[
            "ACCESSION_NUMBER", "FILING_DATE", "REPORT_DATE", "SUB_TYPE",
        ])
        holdings = pd.read_parquet(
            path / f"HOLDING_{quarter}.parquet",
            filters=[("ISSUER_CUSIP", "==", "868157108")],
            columns=["ACCESSION_NUMBER", "HOLDING_ID", "BALANCE", "CURRENCY_VALUE", "FAIR_VALUE_LEVEL",
                     "ISSUER_CUSIP", "UNIT", "CURRENCY_CODE"],
        )
        frame = holdings.merge(info, on="ACCESSION_NUMBER").merge(filings, on="ACCESSION_NUMBER")
        frame = frame.loc[frame.REPORT_DATE.astype(str).eq("2019-09-30")]
        if not (frame.UNIT.eq("NS") & frame.CURRENCY_CODE.eq("USD")).all():
            raise WorkflowError("Unexpected valuation unit.")
        rows.append(frame.assign(quarter=quarter))
    actual = pd.concat(rows, ignore_index=True)
    actual.columns = actual.columns.str.lower()
    actual = actual.rename(columns={"issuer_cusip": "cusip"})
    expected = evidence.source("fund_marks")
    # Parquet date32 can arrive as a Python date in an object column.
    for field in ("filing_date", "report_date"):
        actual[field] = actual[field].astype(str)
    actual = actual[expected.columns].astype(expected.dtypes).sort_values(["series_id", "filing_date"])
    if not actual.reset_index(drop=True).equals(expected):
        raise WorkflowError("N-PORT valuation evidence changed.")
    late = evidence.source("later_holdings")
    for accession, checks in late.groupby("accession_number"):
        filing = filings.loc[filings.ACCESSION_NUMBER.eq(accession)]
        if (
            len(filing) != 1 or not checks.as_of.eq(str(filing.REPORT_DATE.item())).all()
            or not checks.filed.eq(str(filing.FILING_DATE.item())).all()
        ):
            raise WorkflowError(f"Unexpected dates in later filing {accession}.")
        holdings = pd.read_parquet(
            path / "HOLDING_20201.parquet", columns=["ISSUER_CUSIP", "HOLDING_ID"],
            filters=[("ACCESSION_NUMBER", "==", accession), ("ASSET_CAT", "==", "EC")],
        )
        for item in checks.itertuples():
            row = holdings.loc[holdings.ISSUER_CUSIP.eq(item.cusip), "HOLDING_ID"]
            identified = [] if pd.isna(item.holding_id) else [int(item.holding_id)]
            if item.common_rows != len(holdings) or row.astype(int).tolist() != identified:
                raise WorkflowError(f"Late holding check differs for {item.symbol}.")


def verify(directory: Path) -> pd.DataFrame:
    """Return the dated positions for retrospective checks only after verifying all archives."""
    reports = evidence.source("reports")
    for table in [reports, evidence.source("evidence")]:
        for row in table.itertuples():
            base = directory / "sec" if table is reports else directory
            evidence.parent.prepare.require_file(base / row.file, row.sha256)
    positions = _holdings(directory, reports)
    gaps = evidence.source("gap_observations")
    _volumes(directory, gaps)
    _settlement_prices(directory, [gaps, evidence.source("event_quotes"), evidence.source("prior_copies")])
    _fund_marks(directory)
    halts = evidence.source("halts")
    ledger = pd.read_csv(directory / "halts2019.csv").rename(columns={"fuentes": "feed"})
    observed = ledger.loc[ledger.symbol.isin(halts.symbol), halts.columns]
    if not observed.reset_index(drop=True).equals(halts):
        raise WorkflowError("Halt evidence changed.")
    fields = ["report", "year", "pool", "as_of", "filed", "form", "unit"]
    return positions.merge(reports[fields], on="report", validate="many_to_one")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    options = parser.parse_args()
    evidence.prepare.inputs()
    verify(options.evidence_dir)
    print("Verified source digests, holdings totals, prices, volumes, fund valuations and halt records.")
