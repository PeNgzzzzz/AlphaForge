"""Offline provenance, archive projection and publication checks."""

import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pandas as pd
import pytest

from alphaforge.analytics import cap_source_check as checks
from alphaforge.cli.errors import WorkflowError


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import study_cap_source_check
        yield study_cap_source_check


def test_input_lock_binds_both_parent_digests_and_all_transcriptions(runner):
    prep = runner.prepare
    lock, study, plan = prep.inputs()
    assert study["study"]["cases"] == runner.CASES == ["original", "closes", "marks", "both"]
    assert study["study"]["parent"] == plan.protocol["study"]["id"]
    assert study["study"]["parent_lock_sha256"] == "627613b333d58335608d3fd2631e70504064fb8a8682f1ad1422d4c984207406"
    assert study["study"]["parent_reference_sha256"] == (
        "27862670537ab13e8c151803c50a970ded4574735da8b4ae7cc36f771b5f2ba4"
    )
    assert set(path.name for path in prep.RAW.glob("*.csv")) == {
        Path(name).name for name in lock["files"] if name.endswith(".csv")
    }
    assert set(lock["cache"]) == {"quotes.csv"} and "tables_sha256" not in lock
    reference = json.loads(prep.REFERENCE.read_bytes())
    assert reference["lock_sha256"] == hashlib.sha256(prep.LOCK.read_bytes()).hexdigest()
    assert {"membership_differences", "prior_copies", "gap_evidence", "event_legs",
            "decisions", "digests", "fixed_ranks", "results"} <= reference["tables_sha256"].keys()


def test_raw_reports_and_historical_changes_have_explicit_coverage(runner):
    source = runner.evidence.source
    reports = source("reports", "as_of", "period_end", "filed")
    holdings = source("holdings").set_index("symbol")
    assert len(reports) == 40 and reports.rows.sum() == 20097
    assert reports.report.is_unique and set(reports.report) == set(holdings.columns)
    assert reports.as_of.le(reports.period_end).all() and reports.period_end.lt(reports.filed).all()
    assert reports.groupby(["pool", "year"]).size().tolist() == [8, 8, 4, 4, 8, 8]
    for item in reports.itertuples():
        rows = holdings[item.report].dropna()
        assert len(rows) == item.rows and rows.is_unique and rows.gt(0).all()
    changes = runner.parent._roster_file("changes", "effective_date")
    results = pd.concat([
        checks.bracket_changes(
            reports.loc[reports.year.eq(year)], holdings, changes.loc[changes.effective_date.dt.year.eq(year)],
        ) for year in (2018, 2019)
    ], ignore_index=True)
    assert len(results) == len(changes) == 505
    assert results.loc[results.status.eq("multiple_changes"), "symbol"].tolist() == ["BMS", "BMS"]
    assert results.status.eq("both_sides").sum() == 443
    later = runner.evidence.follow_up(results)
    assert len(later) == 37 and later.consistent.all()
    assert later.later_session.gt(later.effective_date).all()


def test_opening_snapshot_precedes_the_base_day_exchange_even_without_a_base_day_return(runner):
    opening = runner.parent._roster_file("opening").query("year == 2019")
    events = runner.parent._roster_file("changes", "effective_date")
    reports = runner.evidence.source("reports", "as_of", "period_end", "filed")
    reports = reports.loc[reports.report.isin(["sp600_201812", "sp600_201902"])]
    rows = runner.evidence.source("holdings").set_index("symbol")[reports.report]
    # Only effective dates and snapshot boundaries matter for these two comparisons.
    base = pd.Timestamp("2019-01-03")
    changes = events.loc[events.effective_date.between(base, "2019-03-01")]
    dates = pd.DatetimeIndex(changes.effective_date).union(
        pd.DatetimeIndex(["2019-01-04", "2019-02-28", "2019-03-01"])
    ).unique().sort_values()
    changes = runner.parent.archives.effective_memberships(opening, changes, dates)
    decisions = pd.DataFrame(columns=["decision_date", "symbol", "tier"]).set_index(["decision_date", "symbol"])
    summary, diff = checks.compare_holdings(
        reports, rows, opening, changes, dates[1:], decisions,
        tiers=["sp500", "sp400", "sp600"], opening_date=pd.Timestamp("2018-12-31"),
    )
    assert summary.shared.tolist() == [601, 601]
    assert not diff.symbol.isin(["FRAN", "CLD", "CRCM", "ARLO"]).any()
    assert diff.loc[diff.report.eq("sp600_201812"), "symbol"].tolist() == ["GNBC"]


def test_evidence_keeps_halts_issuer_changes_and_amendments_distinct(runner):
    source = runner.evidence.source
    events = source("event_quotes", "date", "settlement")
    assert events.loc[events.identity.eq("reused"), "target"].tolist() == ["TCF"]
    assert events.identity.eq("renamed").sum() == events.identity.eq("stale_name").sum() == 6
    assert events.date.lt(events.settlement).all()
    contracts = source("contracts").set_index("symbol")
    assert contracts.index.is_unique and len(contracts) == 103
    assert set(contracts.loc[contracts.scope.eq("cvr")].index) == {"CELG", "SHLM"}
    gaps = source("gap_observations", "date", "settlement")
    assert gaps.gap_symbol.nunique() == 7
    transition = gaps.loc[gaps.same_basis]
    assert transition.trade_symbol.tolist() == ["SPN", "SPNV", "SPNV", "SPNV"]
    assert transition.cusip.eq("868157108").all()
    assert transition.previous_close.tolist() == [.15, .09, .13, .21]
    assert gaps.loc[gaps.gap_symbol.eq("AMAG"), "cusip"].dropna().eq("00163U106").all()
    funds = checks.fund_marks(source("fund_marks", "filing_date", "report_date"))
    assert funds.groupby("unit_value").size().to_dict() == {.13: 34, .1501: 3}


def test_event_comparison_can_mix_sources_but_requires_every_claim_leg(runner):
    legs = pd.DataFrame({
        "target": ["A", "A", "A", "B", "B", "C"],
        "kind": ["last", "delivery", "delivery", "last", "delivery", "last"],
        "identity": ["absent", "stale_name", "renamed", "same", "absent", "reused"],
        "status": ["identical", "absent", "absent", "replaced", "outside_band", "absent"],
    })
    coverage = runner.reporting.event_coverage(legs)
    assert coverage.either.to_dict() == {"A": True, "B": False, "C": False}
    assert not coverage.nscc.any() and not coverage.closes.any()


def test_filing_audit_detects_permuted_rows_even_if_totals_and_symbols_match(runner, tmp_path, monkeypatch):
    import verify_cap_sources as verifier

    (tmp_path / "sec").mkdir()
    (tmp_path / "sec" / "fund.xml").write_text("".join(
        "<invstOrSec><assetCat>EC</assetCat><units>NS</units><curCd>USD</curCd>"
        f"<valUSD>{value}</valUSD><balance>{shares}</balance><cusip>{cusip}</cusip></invstOrSec>"
        for value, shares, cusip in [(100, 3.12, "000000010"), (200, 5, "000000011")]
    ))
    positions = b"A,1,3.12000000,100.00,000000010\nB,2,5.00000000,200.00,000000011\n"
    report = pd.DataFrame([{
        "report": "r", "file": "fund.xml", "form": "NPORT-P", "manager": "fund", "rows": 2,
        "amount": 300, "positions_sha256": hashlib.sha256(positions).hexdigest(),
    }])
    locators = pd.DataFrame({"symbol": ["B", "A"], "r": [2, 1]})
    monkeypatch.setattr(verifier.evidence, "source", lambda _: locators)
    checked = verifier._holdings(tmp_path, report)
    assert checked.symbol.tolist() == ["A", "B"]
    assert checked.filing_row.tolist() == [1, 2]
    assert checked.shares.tolist() == [3.12, 5.]
    assert checked.amount.tolist() == [100., 200.]
    assert checked.cusip.tolist() == ["000000010", "000000011"]
    locators["r"] = [1, 2]
    with pytest.raises(WorkflowError, match="position"):
        verifier._holdings(tmp_path, report)


@pytest.mark.parametrize("manager,cells", [
    ("Great-West", ["1,200", "Small holding", "—"]),
    ("Vanguard", ["Small holding", "1,200", "—"]),
])
def test_filing_audit_preserves_positive_shares_with_rounded_zero_value(
    runner, tmp_path, monkeypatch, manager, cells,
):
    import verify_cap_sources as verifier

    (tmp_path / "sec").mkdir()
    row = "<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>"
    (tmp_path / "sec" / "fund.htm").write_text(row, encoding="utf-8")
    report = pd.DataFrame([{
        "report": "r", "file": "fund.htm", "form": "N-CSR", "manager": manager, "rows": 1,
        "amount": 0, "positions_sha256": hashlib.sha256(b"A,1,1200.00000000,0.00,\n").hexdigest(),
    }])
    locators = pd.DataFrame({"symbol": ["A"], "r": [1]})
    monkeypatch.setattr(verifier.evidence, "source", lambda _: locators)
    checked = verifier._holdings(tmp_path, report)
    assert checked.shares.item() == 1200 and checked.amount.item() == 0


def test_settlement_audit_distinguishes_an_absent_ticker_from_a_missing_price(runner, tmp_path):
    import verify_cap_sources as verifier

    (tmp_path / "sec").mkdir()
    with ZipFile(tmp_path / "sec" / "201901a.zip", "w") as archive:
        archive.writestr(
            "rows.txt", "day|id|ticker|quantity|name|price\n"
            "20190103|001234567|A|17|Alpha|19.80\n20190103|002345678|B|1|Beta|.\n"
            "20190104|001234567|A|21|Alpha|19.80\n",
        )
    rows = pd.DataFrame({
        "date": "2019-01-02", "settlement": "2019-01-03", "symbol": ["A", "B", "C"],
        "ftd_symbol": ["A", "B", None], "cusip": ["001234567", "002345678", None],
        "previous_close": [19.8, None, None],
    })
    verifier._settlement_prices(tmp_path, [rows])
    rows.loc[0, "settlement"] = "2019-01-04"
    with pytest.raises(WorkflowError, match="settlement date"):
        verifier._settlement_prices(tmp_path, [rows])
    rows.loc[0, "settlement"] = "2019-01-03"
    rows.loc[1, ["ftd_symbol", "cusip"]] = None
    with pytest.raises(WorkflowError, match="transcription"):
        verifier._settlement_prices(tmp_path, [rows])


def test_pinned_projection_respects_api_limit_and_rejects_out_of_batch_responses(runner, tmp_path):
    prep = runner.prepare
    dates = pd.bdate_range("2018-01-02", periods=22).strftime("%Y-%m-%d").tolist()
    tickers = [f"T{i:02d}" for i in range(50)]
    batches = list(prep.batches(2018, dates, tickers, "abcdef"))
    assert len(batches) == 4
    assert sum(len(days) * len(names) for _, _, days, names in batches) == len(dates) * len(tickers)
    for file, sql, days, names in batches:
        assert "as of 'abcdef'" in sql and len(days) * len(names) <= 980
        record = {"date": days[0], "act_symbol": names[0], "close": "10.0000", "volume": "9"}
        packet = {"query_execution_status": "Success", "sql_query": sql, "rows": [record]}
        (tmp_path / file).write_text(json.dumps(packet))
    table = prep.projection(batches, tmp_path)
    assert len(table) == 4 and table.dollars.eq("10.0000").all()
    for wrong in ([record, record], [{**record, "act_symbol": "OTHER"}], [{**record, "date": "2025-04-01"}]):
        (tmp_path / file).write_text(json.dumps({**packet, "rows": wrong}))
        with pytest.raises(WorkflowError, match="archive key"):
            prep.projection(batches, tmp_path)
    (tmp_path / file).write_text(json.dumps({**packet, "sql_query": "another query"}))
    with pytest.raises(WorkflowError, match="query response"):
        prep.projection(batches, tmp_path)
    (tmp_path / file).write_text('{"rows": [], ' + json.dumps(packet)[1:])
    with pytest.raises(WorkflowError, match="Duplicate fields"):
        prep.projection(batches, tmp_path)


def test_partial_download_resumes_and_offline_mode_never_fetches(runner, monkeypatch, tmp_path):
    prep = runner.prepare
    monkeypatch.setattr(prep, "CACHE", tmp_path)
    queries = list(prep.batches(2018, ["2018-01-02"], [f"A{i:02d}" for i in range(50)], "abc"))
    calls = []

    def fetch(sql):
        calls.append(sql)
        if len(calls) == 2:
            raise WorkflowError("interrupted")
        return [{"date": "2018-01-02", "act_symbol": "A00", "close": "4", "volume": "2"}] if len(calls) == 1 else []

    monkeypatch.setattr(prep.dolt, "_dolt_query", fetch)
    monkeypatch.setattr(prep.time, "sleep", lambda _: None)
    with pytest.raises(WorkflowError, match="interrupted"):
        prep.projection(queries, None)
    offline = tmp_path / "evidence" / "responses"
    with pytest.raises(FileNotFoundError):
        prep.projection(queries, offline)
    resumed = prep.projection(queries, None)
    pd.testing.assert_frame_equal(resumed, prep.projection(queries, offline))
    assert calls == [queries[0][1], queries[1][1], queries[1][1]]


def test_changed_price_cache_is_rejected_before_training(runner, monkeypatch, tmp_path):
    lock, study, plan = runner.prepare.inputs()
    monkeypatch.setattr(runner.prepare, "CACHE", tmp_path)
    (tmp_path / "quotes.csv").write_text("date,symbol,dollars,volume\n")
    with pytest.raises(WorkflowError, match="quotes.csv"):
        runner.run(plan, study, lock)


def test_unverified_outputs_or_existing_destination_are_not_published(runner, monkeypatch, tmp_path):
    output = tmp_path / "study"
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(output)])
    monkeypatch.setattr(runner, "run", lambda *args: {"missing": pd.DataFrame({"x": [0]})})
    with pytest.raises(WorkflowError, match="Changed cross-source tables.*missing"):
        runner.main()
    assert not output.exists()
    output.mkdir()
    (output / "user").write_text("preserve")
    with pytest.raises(SystemExit):
        runner.main()
    assert (output / "user").read_text() == "preserve"
