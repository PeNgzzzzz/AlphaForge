"""The supplementary short-sale tape cannot supply missing closing prices."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError


@pytest.fixture(scope="module")
def prints():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import verify_cap_prints
        yield verify_cap_prints


def _tape(prints, path, rows, footer):
    with ZipFile(path, "w") as archive:
        archive.writestr("trades.txt", prints.HEADER.decode() + "\n" + "\n".join(rows) + "\n" + footer)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}


def test_supplement_is_bound_to_the_frozen_study_and_complete_months(prints):
    reference = json.loads(prints.REFERENCE.read_bytes())
    source = json.loads(prints.prepare.REFERENCE.read_bytes())
    assert reference["source_id"] == source["study_id"]
    assert reference["study_lock_sha256"] == source["lock_sha256"]
    assert reference["source_reference_sha256"] == hashlib.sha256(prints.prepare.REFERENCE.read_bytes()).hexdigest()
    assert set(reference["archives"]) == {
        f"FNYXsh{year}{month:02}.zip" for year in [2018, 2019] for month in range(1, 13)
    }
    assert set(reference["tables_sha256"]) == {"results", "additional_closes"}
    closes = pd.DataFrame(reference["additional_closes"]).set_index("target")
    assert len(closes) == 17 and closes.index.is_unique
    assert closes.loc[["FOX", "FOXA"], "ticker"].tolist() == ["TFCF", "TFCFA"]


def test_unverified_inputs_do_not_publish_or_overwrite_a_trade_audit(prints, tmp_path, monkeypatch):
    destination = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", [
        "audit", "--study-dir", str(tmp_path), "--archives", str(tmp_path), "--artifact-dir", str(destination),
    ])
    (tmp_path / "event_legs.csv").write_text("target\nXXX\n")
    with pytest.raises(WorkflowError, match="event_legs"):
        prints.main()
    assert not destination.exists()
    destination.mkdir()
    note = destination / "notes.txt"
    note.write_text("preserve")
    with pytest.raises(SystemExit):
        prints.main()
    assert note.read_text() == "preserve"


def test_supplement_requires_matching_study_and_results_before_writing(prints, tmp_path, monkeypatch):
    destination = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", [
        "audit", "--study-dir", str(tmp_path), "--archives", str(tmp_path), "--artifact-dir", str(destination),
    ])
    legs = pd.DataFrame([{
        "target": "A", "symbol": "A", "date": "2019-11-29", "kind": "last", "identity": "absent",
        "primary": 5.0, "dollars": None, "within_half_cent": False, "status": "absent",
    }])
    tables = {"event_legs": legs, "gap_evidence": pd.DataFrame(columns=["feed"]),
              "prior_copies": pd.DataFrame(columns=["symbol"])}
    for name, frame in tables.items():
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    monkeypatch.setattr(prints.prepare, "LOCK", tmp_path / "lock.json")
    monkeypatch.setattr(prints.prepare, "REFERENCE", tmp_path / "study.json")
    monkeypatch.setattr(prints, "REFERENCE", tmp_path / "audit.json")
    prints.prepare.LOCK.write_text("{}")
    locked = hashlib.sha256(prints.prepare.LOCK.read_bytes()).hexdigest()
    source = {
        "study_id": "original", "lock_sha256": locked, "tables_sha256": prints.prepare.parent.result_hashes(tables),
    }
    prints.prepare.REFERENCE.write_text(json.dumps(source))
    digests = _tape(prints, tmp_path / "FNYXsh201911.zip", ["N|A|20191129|12:56:01|S|3|4.8||"], "1")
    records = [{"target": "A", "ticker": "A", "date": "2019-11-29", "issuer": "Alpha",
                "price": 5., "url": "https://example.test/A"}]
    reference = {
        "source_id": "wrong", "study_lock_sha256": locked, "archives": digests, "additional_closes": records,
        "source_reference_sha256": hashlib.sha256(prints.prepare.REFERENCE.read_bytes()).hexdigest(),
        "tables_sha256": {},
    }
    prints.REFERENCE.write_text(json.dumps(reference))
    with pytest.raises(WorkflowError, match="source study"):
        prints.main()
    reference["source_id"] = "original"
    prints.REFERENCE.write_text(json.dumps(reference))
    with pytest.raises(WorkflowError, match="Changed FINRA"):
        prints.main()
    assert not destination.exists()
    requests = prints.requests_for_audit(*tables.values())
    reference["tables_sha256"] = prints.prepare.parent.result_hashes({
        "results": prints.audit(requests, tmp_path, digests),
        "additional_closes": prints.published_closes(requests, records),
    })
    prints.REFERENCE.write_text(json.dumps(reference))
    prints.main()
    result = pd.read_csv(destination / "results.csv")
    assert result.late_median.item() == 4.8 and result.primary.item() == 5.
    assert pd.read_csv(destination / "additional_closes.csv").difference.item() == 0
    assert json.loads((destination / "metadata.json").read_bytes())["reference"] == reference


def test_exact_ticker_and_half_open_shortened_session_preserve_absent_prices(prints, tmp_path):
    path = tmp_path / "FNYXsh201911.zip"
    rows = [
        "N|A|20191129|09:29:59|S|12|1.0||",
        "N|A|20191129|09:30:00|S|10|2.0||",
        "N|A|20191129|12:55:00|E|10|3.0||",
        "N|A|20191129|12:59:59|S|10|4.0||",
        "N|A|20191129|13:00:00|S|10|5.0||",
        "N|B.A|20191129|12:56:00|S|10|9.0||",
    ]
    digests = _tape(prints, path, rows, "6\n")
    queries = pd.DataFrame({"symbol": ["A", "B", "A"], "date": "2019-11-29"})
    checked = prints.audit(queries, tmp_path, digests)
    assert checked.prints.tolist() == [3, 0, 3]
    assert checked.late_prints.tolist() == [2, 0, 2]
    assert checked.loc[0, ["session_low", "session_high", "late_median"]].tolist() == [2., 4., 3.5]
    assert pd.isna(checked.loc[1, "late_median"])
    with pytest.raises(WorkflowError, match="Missing session"):
        prints.audit(queries.assign(date="2019-11-27"), tmp_path, digests)
    with pytest.raises(WorkflowError, match="revised"):
        prints.audit(queries, tmp_path, {path.name: "wrong"})


@pytest.mark.parametrize("time,price,footer", [
    ("09:30:00", 0., "1"), ("30:00:00", 2., "1"), ("09:30:00", 3., "2"), ("09:30:00", 4., ""),
])
def test_print_input_rejects_nonpositive_prices_bad_times_and_incomplete_months(prints, tmp_path, time, price, footer):
    path = tmp_path / "raw.zip"
    _tape(prints, path, [f"N|A|20190102|{time}|S|5|{price}||"], footer)
    with pytest.raises(WorkflowError):
        prints.monthly(path, {(b"20190102", b"A")})


def test_renames_reused_symbols_and_otc_tickers_do_not_duplicate_leg_checks(prints):
    legs = pd.DataFrame({
        "symbol": ["TCF", "CHFC", "CHFC"], "identity": ["reused", "renamed", "stale_name"],
        "kind": ["last", "delivery", "delivery"], "target": "TCF", "status": "absent",
        "ftd_symbol": ["TCF", "TCF", "CHFC"], "within_half_cent": [False, True, False],
        "primary": [21.38, 41.18, 41.18], "dollars": None,
        "date": ["2019-07-31", "2019-08-01", "2019-08-01"],
    })
    gaps = pd.DataFrame({"feed": ["FORF"], "trade_symbol": ["SPNV"]})
    requests = prints.requests_for_audit(legs, gaps, pd.DataFrame())
    assert requests.symbol.tolist() == ["TCF", "TCF"]
    assert requests.status.tolist() == ["no_comparable_close", "checked"]
    assert requests.primary.tolist() == [21.38, 41.18]
    with pytest.raises(WorkflowError, match="identity"):
        prints.requests_for_audit(legs.iloc[[0, 2]], gaps, pd.DataFrame())


def test_fox_ticker_reuse_is_confined_to_the_last_pre_merger_session(prints):
    events = pd.DataFrame({
        "symbol": ["FOX", "FOXA"], "target": ["FOX", "FOXA"], "kind": "last", "identity": "absent",
        "date": "2019-03-19", "primary": [49.61, 49.69], "dollars": [39.55, 40.34],
        "within_half_cent": False, "status": "outside_band",
    })
    gaps = pd.DataFrame(columns=["feed"])
    copies = pd.DataFrame([{
        "symbol": "FOX", "date": "2019-02-14", "status": "replaced", "raw_close": 40., "dollars": 40.3,
    }])
    rows = prints.requests_for_audit(events, gaps, copies)
    assert rows.symbol.tolist() == ["TFCF", "TFCFA", "FOX"]
    assert rows.alternate.iloc[:2].isna().all()
    assert rows.alternate.iloc[2] == 40.3
    prices = [
        {"target": "FOX", "ticker": "TFCF", "date": "2019-03-19", "price": 49.61,
         "issuer": "21CF Class B", "url": "https://example.test/B"},
        {"target": "FOXA", "ticker": "TFCFA", "date": "2019-03-19", "price": 49.68,
         "issuer": "21CF Class A", "url": "https://example.test/A"},
    ]
    observed = prints.published_closes(rows, prices)
    assert observed.difference.tolist() == pytest.approx([0, -.01])
    with pytest.raises(WorkflowError, match="historical tickers"):
        prints.published_closes(rows, [prices[0], {**prices[1], "ticker": "FOXA"}])
