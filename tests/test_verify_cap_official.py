"""Small offline examples of both tape layouts, SEC footnotes and the archived vendor slice."""

import hashlib
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError


@pytest.fixture(scope="module")
def verify():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import verify_cap_official
        yield verify_cap_official


def test_exchange_activity_distinguishes_cancels_zero_trades_and_absent_securities(verify):
    header = "Date,Security,Ticker,Exchange,Trades,TradeVol('000),Cancels,OrderVol('000)\n"
    sample = """20191028,Stock,A,Nasdaq,2,0.101,3,1.004
20191029,Stock,A,Nasdaq,0,0,42,9.923
20191029,Stock,AA,Nasdaq,5,1.5,0,5.4
20191028,Stock,A,IEX,1,0.009,0,
"""
    requests = {"20191028": ["A"], "20191029": ["A", "B"]}
    parse = verify.activity.monthly
    assert parse(StringIO(header + sample), requests) == [
        ("20191028", "A", "IEX", 1, 9, 0, None),
        ("20191028", "A", "Nasdaq", 2, 101, 3, 1004),
        ("20191029", "A", "Nasdaq", 0, 0, 42, 9923),
        ("20191029", "B", "", None, None, None, None),
    ]
    for invalid in [sample + sample, sample.replace("Stock", "ETF"), sample.replace("0.101", "0.1012"),
                    sample.replace("0.101", "-1"), sample.replace("9.923", "inf")]:
        with pytest.raises(WorkflowError, match="MIDAS"):
            parse(StringIO(header + invalid), requests)
    with pytest.raises(WorkflowError, match="fields"):
        parse(StringIO(header.replace("Trades", "Cancels")), requests)


def test_archived_activity_only_supports_zero_trades_when_venue_rows_exist(verify):
    prep = verify.prepare
    records = verify.parse_artifact_json((prep.parent.CONFIG / "cap_official_claims.json").read_bytes())
    path = prep.RAW.with_name("cap_official_activity.csv")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == records["activity_sha256"]
    assert set(records["activity"]) == set(verify.activity.REQUESTS)
    rows = pd.read_csv(path)
    assert not rows.duplicated(["date", "symbol", "venue"]).any()
    assert rows.venue.notna().sum() == 63
    assert rows.loc[rows.venue.isna(), ["trades", "traded_shares", "cancels", "order_shares"]].isna().all().all()
    dates = rows.groupby(["symbol", "date"]).sum(min_count=1, numeric_only=True)
    assert dates.loc[("AMAG", "2019-10-29"), ["trades", "traded_shares", "cancels"]].tolist() == [0, 0, 42]
    assert dates.loc[("DF", "2019-11-12"), ["trades", "traded_shares", "cancels"]].tolist() == [0, 0, 2721]
    assert dates.at[("AMAG", "2019-10-28"), "trades"] > 0 and dates.at[("AMAG", "2019-10-30"), "trades"] > 0
    for symbol in ("GNCMA", "GLIBA", "GLIBP"):
        assert pd.isna(dates.at[(symbol, "2018-03-09"), "trades"])


def _legacy():
    return """Thu Feb 14 20:48:14 EST 2019 prod
MsgCat,MsgType,Network,OutputTime,Symbol,Suffix,PartId,PrClsDate,LastPrice,TotVolume
Equity,Con_EOD,A,_16:15:00.000,A,,NYSE,,_18.72,105
Equity,Con_EOD,A,_20:04:00.123,A,,BATS,,_18.71,110
Equity,Part_EOD,A,_20:04:00.123,A,,NYSE,,_18.70,60
Equity,Part_EOD,A,_20:04:00.123,A,,BATS,,_18.71,50
Equity,Part_EOD,A,_20:04:00.123,A,P,NYSE,,_22.50,12
Equity,Part_EOD,A,_20:04:00.125,B,,NYSE,20190213,_10.00,1
Equity,Part_EOD,A,_20:04:00.125,C,,NYSE,,_20.00,0
8
"""


def test_only_final_new_trades_on_the_listing_exchange_count(verify):
    venues = dict.fromkeys("ABC", "NYSE")
    tape = verify.closes
    rows = tape.read_tape(StringIO(_legacy()), "20190214", venues)
    quotes = tape.summarize(rows, "20190214", set(venues)).set_index("symbol")
    assert quotes.at["A", "listing_price"] == 18.70
    assert quotes.at["A", "listing_venue"] == "NYSE"
    assert quotes.at["A", "consolidated_price"] == 18.71
    assert quotes.at["A", "consolidated_venue"] == "BATS"
    assert quotes.at["A", "consolidated_reports"] == quotes.at["A", "consolidated_prices"] == 2
    assert quotes.loc[["B", "C"], ["consolidated_price", "listing_price"]].isna().all().all()


def test_modern_consolidated_last_sale_may_be_on_another_venue(verify):
    tape = """Mon Aug 12 21:58:27 EDT 2019 prod
Msg Cat/Type,TransTime,Symbol,instrumentType,partiId,prevClosePriceDate,lastClosePrice,totalVolume,primaryListingMarketPartiId
ConsEOD,_20:04:01.100,ABC  ,Equity,BATS,_,59.99,102,NYSE
ConsEOD,_20:04:01.110,ABC  ,Equity,NYSE,_,61.00,102,BATS
PartEOD,_20:04:01.100,ABC  ,Equity,NYSE,_,60,23,
PartEOD,_20:04:01.100,ABCA ,Equity,NYSE,_,200,35,
total 4
"""
    rows = verify.closes.read_tape(StringIO(tape), "20190812", {"ABC": "NYSE"})
    assert rows.price.tolist() == [59.99, 60.]
    assert rows.scope.tolist() == ["consolidated", "listing"]


@pytest.mark.parametrize("old,new", [
    ("Feb 14", "Feb 15"), ("\n8\n", "\n7\n"), ("\n8\n", "\n"), ("_18.71", "_0"),
    ("_20:04:00.123", "_16:15:00.000"), ("LastPrice", "Price"), ("16:15:", "26:15:"),
])
def test_wrong_day_count_time_price_or_duplicated_publication_fails(verify, old, new):
    with pytest.raises(WorkflowError):
        verify.closes.read_tape(StringIO(_legacy().replace(old, new)), "20190214", {"A": "NYSE"})


def _sec_record(verify, path, *, trade="D", price="", ticker="X", code="4"):
    note = "The issued shares converted into the right to receive $37.00."
    record = pd.DataFrame([{
        "accession": "a", "transaction": "10", "cik": "001", "symbol": "X", "filed": "2019-07-24",
        "date": "2019-07-23", "title": "Common Stock", "code": "D", "units": "100.00", "price": "",
        "scope": "attached", "notes": "F1", "notes_sha256": hashlib.sha256(note.encode()).hexdigest(),
        "cash": "37", "shares": "",
    }])
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "SUBMISSION.tsv", "ACCESSION_NUMBER\tISSUERCIK\tISSUERTRADINGSYMBOL\tFILING_DATE\tDOCUMENT_TYPE\n"
            f"a\t001\t{ticker}\t24-JUL-2019\t{code}\n",
        )
        archive.writestr(
            "NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\tNONDERIV_TRANS_SK\tSECURITY_TITLE\tTRANS_CODE\t"
            "TRANS_SHARES\tTRANS_DATE\tTRANS_PRICEPERSHARE\tTRANS_ACQUIRED_DISP_CD\tTRANS_PRICEPERSHARE_FN\t"
            "TRANS_ACQUIRED_DISP_CD_FN\tSECURITY_TITLE_FN\tTRANS_DATE_FN\tTRANS_SHARES_FN\n"
            f"a\t10\tCommon Stock\tD\t100.00\t23-JUL-2019\t{price}\t{trade}\tF1\t\t\t\t\n",
        )
        archive.writestr("FOOTNOTES.tsv", f"ACCESSION_NUMBER\tFOOTNOTE_ID\tFOOTNOTE_TXT\na\tF1\t{note}\n")
    verify.payments.verify_archive(path, record)
    return record


def test_form4_locator_requires_a_linked_note_and_whole_numeric_token(verify, tmp_path):
    path = tmp_path / "q.zip"
    record = _sec_record(verify, path)
    for change in [
        {"notes": "F2"}, {"notes_sha256": "a" * 64}, {"cash": "7"}, {"cik": "002"}, {"title": "Options"},
    ]:
        with pytest.raises(WorkflowError):
            verify.payments.verify_archive(path, record.assign(**change))


@pytest.mark.parametrize("changes", [{"trade": "A"}, {"price": "0"}, {"ticker": "Y"}, {"code": "3"}])
def test_issuer_transaction_direction_and_raw_zero_are_verified(verify, tmp_path, changes):
    with pytest.raises(WorkflowError):
        _sec_record(verify, tmp_path / "q.zip", **changes)


def test_definition_from_a_second_note_must_belong_to_the_same_filing(verify):
    notes = pd.Series({"F1": "The Merger Consideration was $37.", "F2": "Converted to Merger Consideration."})
    record = SimpleNamespace(
        symbol="EFII", scope="defined", notes="F2|F1", cash="37", shares="",
        notes_sha256=hashlib.sha256((notes.F2 + "\n" + notes.F1).encode()).hexdigest(),
    )
    verify.payments.verify_note(record, pd.Series({"PRICE_FN": "F2"}), notes)
    with pytest.raises(WorkflowError):
        verify.payments.verify_note(record, pd.Series({"PRICE_FN": "F2"}), notes.drop("F1"))


def test_vendor_archive_slice_retains_exact_decimal_fields_and_rejects_reversed_dates(verify, tmp_path):
    period = {"2019": {"first": "2019-02-13", "last": "2019-02-14"}}
    path = tmp_path / "prices.zip"
    header = "Date,Open,High,Low,Close,Adj Close,Volume\n"
    rows = [f"2019-02-{d},1,1,1,16.9099998,15.0,200\n" for d in (12, 13, 14)]
    with ZipFile(path, "w") as archive:
        archive.writestr("stocks/MAT.csv", header + "".join(rows))
        archive.writestr("stocks/MATT.csv", header + "".join(reversed(rows)))
    data = verify.prepare.project(path, {"MAT", "MISSING"}, period)
    assert data == (
        b"symbol,date,dollars,adjusted,volume\nMAT,2019-02-13,16.9099998,15.0,200\n"
        b"MAT,2019-02-14,16.9099998,15.0,200\n"
    )
    with pytest.raises(WorkflowError, match="out-of-order"):
        verify.prepare.project(path, {"MATT"}, period)
