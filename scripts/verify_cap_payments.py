"""Verify the selected completed dispositions against SEC Form 4 quarterly archives."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip


def _read(archive: ZipFile, name: str, fields: list[str], accessions: set[str]) -> pd.DataFrame:
    with archive.open(name + ".tsv") as f:
        table = read_csv_round_trip(
            f, sep="\t", dtype=str, na_filter=False, quoting=csv.QUOTE_NONE,
            usecols=["ACCESSION_NUMBER", *fields],
        )
    return table.loc[table.ACCESSION_NUMBER.isin(accessions)]


def _number_in_note(value: str, text: str) -> bool:
    """Match a whole numeric token, including the .37525 style used by COL."""
    if not value:
        return True
    number = float(value)
    if number == 1 and re.search(r"\bone (?:ordinary )?share\b", text, re.I):
        return True
    return any(float(token) == number for token in re.findall(r"(?<![.\d])(?:\d*\.\d+|\d+)(?!\d)", text))


def verify_note(record: object, row: pd.Series, notes: pd.Series) -> None:
    """Anchor manual readings to linked notes. Do not choose a price by keyword search."""
    refs = record.notes.split("|") if record.notes else []
    if not refs:
        if record.scope not in ("direct", "record_only") or record.notes_sha256:
            raise WorkflowError("A disposition reading lacks its supporting note.")
        return
    linked = set(re.findall(r"F\d+", " ".join(row.filter(regex="_FN$"))))
    # EFII's common-share note explicitly refers to the defined merger
    # consideration in another footnote of the SAME filing.
    if refs[0] not in linked or not set(refs) <= set(notes.index):
        raise WorkflowError(f"Missing or unrelated disposition note for {record.symbol}.")
    text = "\n".join(notes.loc[refs])
    if hashlib.sha256(text.encode()).hexdigest() != record.notes_sha256:
        raise WorkflowError(f"Revised consideration footnote for {record.symbol}.")
    if record.scope == "defined" and not all("Merger Consideration" in notes.at[key] for key in refs):
        raise WorkflowError("Unrelated per-share definition.")
    if record.scope == "aggregate":
        # CVG gives a complete round lot rather than per-share figures.
        values = [str(float(record.units) * float(x)) for x in (record.cash, record.shares)]
        text = text.replace(",", "")
    else:
        values = [record.cash, record.shares]
    if not all(_number_in_note(x, text) for x in values):
        raise WorkflowError(f"Transcribed terms missing in disposition for {record.symbol}.")


def verify_archive(path: Path, records: pd.DataFrame) -> None:
    accessions = set(records.accession)
    with ZipFile(path) as archive:
        filings = _read(archive, "SUBMISSION", [
            "ISSUERCIK", "ISSUERTRADINGSYMBOL", "FILING_DATE", "DOCUMENT_TYPE",
        ], accessions).set_index("ACCESSION_NUMBER")
        transactions = _read(archive, "NONDERIV_TRANS", [
            "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_CODE", "TRANS_SHARES", "TRANS_DATE",
            "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD", "TRANS_PRICEPERSHARE_FN",
            "TRANS_ACQUIRED_DISP_CD_FN", "SECURITY_TITLE_FN", "TRANS_DATE_FN", "TRANS_SHARES_FN",
        ], accessions).set_index(["ACCESSION_NUMBER", "NONDERIV_TRANS_SK"])
        footnotes = _read(archive, "FOOTNOTES", ["FOOTNOTE_ID", "FOOTNOTE_TXT"], accessions)
        notes = footnotes.set_index(["ACCESSION_NUMBER", "FOOTNOTE_ID"]).FOOTNOTE_TXT
    if any(not table.index.is_unique for table in (filings, transactions, notes)):
        raise WorkflowError("Ambiguous SEC transaction, filing or footnote key.")
    tickers = {"FOXA": "FOX", "ISCA": "ISCA, ISCB", "GCI": "NONE"}
    for rec in records.itertuples():
        key = rec.accession, rec.transaction
        if key not in transactions.index or rec.accession not in filings.index:
            raise WorkflowError(f"Missing disposition for {rec.symbol}.")
        trade, doc = transactions.loc[key], filings.loc[rec.accession]
        if (
            doc.ISSUERCIK != rec.cik or doc.DOCUMENT_TYPE not in ("4", "4/A")
            or doc.ISSUERTRADINGSYMBOL.upper() != tickers.get(rec.symbol, rec.symbol)
            or doc.FILING_DATE != pd.Timestamp(rec.filed).strftime("%d-%b-%Y").upper()
            or trade.TRANS_DATE != pd.Timestamp(rec.date).strftime("%d-%b-%Y").upper()
            or trade.TRANS_ACQUIRED_DISP_CD != "D" or trade.TRANS_CODE != rec.code
            or trade.SECURITY_TITLE != rec.title or trade.TRANS_SHARES != rec.units
            or trade.TRANS_PRICEPERSHARE != rec.price
        ):
            raise WorkflowError(f"Changed filing, share class or transaction for {rec.symbol}.")
        linked = notes.loc[rec.accession] if rec.accession in notes.index else pd.Series(dtype=str)
        verify_note(rec, trade, linked)
