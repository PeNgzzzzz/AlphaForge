"""Evidence boundary and reproducible, offline checks for the vacancy study."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip


@pytest.fixture(scope="module")
def evidence():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import cap_vacancy_evidence
        yield cap_vacancy_evidence


def test_lock_precedes_the_new_sources_and_all_output_digests(evidence):
    inputs = evidence.verify.inputs
    lock, spec, plan, *_ = inputs.protocol()
    assert inputs.parent.prepare._sha256(inputs.LOCK) == "421a409dded8d86c940723c1fa703fbfef063f8443afa0200450e13754ecf8c1"
    assert spec["study"]["cases"] == list(inputs.CASES)
    assert plan.protocol["study"]["years"] == [2018, 2019]
    assert len(plan.indices) == 3 and plan.controls["draws"] == 2048
    assert spec["coverage"]["common_vacancies"] == spec["stress"]["removed"] == 157
    manifest = inputs.evidence_manifest()
    assert set(lock) == {"study_id", "files"} and "tables_sha256" not in manifest
    assert len(manifest["cta"]) == 52 and len(manifest["finra"]) == 137
    mapping = evidence.verify.crosswalk()
    assert len(mapping) == 501 and mapping.announcement.nunique() == 94
    assert (mapping.published < mapping.effective_date).all()


def test_table_parser_reads_dates_and_implicit_actions_but_rejects_inherited_action_across_headers(evidence):
    header = "<tr><td>S&amp;P SMALLCAP 600 INDEX – DECMEBER 3, 2018</td></tr>"
    template = "<tr><td>{}</td><td>{}</td><td>Sector</td><td>Industry</td></tr>"
    doc = header + template.format("ADDED", "A &amp; B") + template.format("", "C") + template.format("DELETED", "D")
    rows = pd.DataFrame([
        ("2018-12-03", "SP600", True, 2, "A & B"), ("2018-12-03", "SP600", True, 3, "C"),
        ("2018-12-03", "SP600", False, 4, "D"),
    ], columns=evidence.verify.LOCATOR)
    evidence.verify.check_notice(doc, rows)
    for changed in ("2017", "2019"):
        with pytest.raises(WorkflowError):
            evidence.verify.check_notice(doc.replace("2018", changed), rows)
    with pytest.raises(WorkflowError, match="Unidentified"):
        evidence.verify.check_notice(doc + header + template.format("", "Unidentified"), rows)
    with pytest.raises(WorkflowError, match="differ"):
        evidence.verify.check_notice(doc.replace("DELETED", "ADDED"), rows)


def test_same_day_removal_is_still_lagged_but_same_day_addition_cannot_fill_a_hole(evidence):
    changes = evidence.verify.crosswalk()
    date = pd.Timestamp("2018-06-04")
    blocked = pd.DataFrame({
        "symbol": ["WH", "GME"], "reason": ["new_history", "unquoted"], "date": date,
        "pool": "sp400", "year": 2018,
    })
    checked = evidence.announcements(blocked, changes)
    assert checked.effective_date.tolist() == [pd.Timestamp("2018-06-01"), date]
    with pytest.raises(WorkflowError, match="timing"):
        evidence.announcements(blocked.assign(date=pd.Timestamp("2018-06-01")), changes)
    with pytest.raises(WorkflowError, match="timing"):
        evidence.announcements(blocked.assign(date=pd.Timestamp("2018-06-05")), changes)


def test_finra_total_volume_uses_the_correct_sources_and_keeps_an_absent_print_blank(evidence, tmp_path):
    values = pd.DataFrame({
        "date": ["2018-07-31", "2018-08-01", "2018-08-01"],
        "kind": ["last", "absent", "first"], "symbol": ["A", "A", "B"],
    })
    for label, day, ticker, number in [
        ("FNSQ", "20180731", "A", 17), ("FNYX", "20180731", "A", 23), ("CNMS", "20180801", "B", 32),
    ]:
        path = tmp_path / f"{label}shvol{day}.txt"
        path.write_text("Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
                        f"{day}|{ticker}|2|0|{number}|Q\n1\n")
    rows = evidence.verify.activity.project(values, tmp_path)
    assert rows.reports.tolist() == [2, 0, 1]
    assert rows.reported_volume.dropna().tolist() == [40, 32] and pd.isna(rows.reported_volume.iloc[1])
    path.write_text(path.read_text().replace("20180801", "20180802"))
    with pytest.raises(WorkflowError, match="report date"):
        evidence.verify.activity.project(values, tmp_path)
    path.write_text(path.read_text().replace("20180802", "20180801").removesuffix("1\n"))
    with pytest.raises(WorkflowError, match="record count"):
        evidence.verify.activity.project(values, tmp_path)


def test_fresh_legacy_cta_records_only_without_carry_or_when_issued_suffix(evidence, tmp_path):
    path = tmp_path / "CTA.Summary.EODSUM.20180709.csv"
    path.write_text(
        "Mon Jul 9 20:25:09 EST 2018 prod\n"
        "MsgCat,MsgType,Network,OutputTime,Symbol,Suffix,PartId,PrClsDate,LastPrice,TotVolume\n"
        "Equity,Con_EOD,A,_16:15:00.987,A,,NYSE,,_12,41\n"
        "Equity,Part_EOD,A,_16:15:00.987,A,,NYSE,,_12,12\n"
        "Equity,Con_EOD,A,_16:15:00.987,B,WI,NYSE,,_14,21\n"
        "Equity,Con_EOD,A,_16:15:00.987,C,,NYSE,20180706,_17,33\n"
        "Equity,Con_EOD,A,_16:15:00.987,D,,NYSE,,_19,0\n6\n"
    )
    cases = pd.DataFrame({"date": "2018-07-09", "symbol": list("ABCD"), "kind": "example"})
    result = evidence.verify.project_cta(cases, {path.name: path})
    assert result.listing_reports.tolist() == result.consolidated_reports.tolist() == [1, 0, 0, 0]


def test_issuer_request_is_not_an_authorization_to_restore_a_quote(evidence):
    example = pd.Timestamp("2018-03-26")
    rows = pd.DataFrame({
        "date": [example], "event_date": [example], "last_quote": pd.Timestamp("2018-03-23"),
        "symbol": "LNCE", "common": True, "listing_reports": np.nan, "tcf_reuse": False,
    })
    notices = pd.DataFrame({"symbol": ["LNCE"], "anchor_date": example, "timing": "request_after_missing_session"})
    report = pd.DataFrame({
        "date": [example], "symbol": "LNCE", "kind": "absent", "feed": "FNSQ+FNYX",
        "reported_volume": pd.array([None], dtype="Int64"),
    })
    actual = evidence.trading_evidence(rows, notices, report)
    assert actual.timing.item() == "request_after_missing_session" and actual.reported_volume.isna().all()
    with pytest.raises(WorkflowError, match="evidence"):
        evidence.trading_evidence(rows, notices.assign(anchor_date=rows.last_quote), report)
    with pytest.raises(WorkflowError, match="evidence"):
        evidence.trading_evidence(rows, notices, report.assign(reported_volume=pd.array([20], dtype="Int64")))


def test_nasdaq_alert_keeps_other_symbols_and_anticipated_dates_separate(evidence):
    content = """
    <table>
        <tr><th>Symbol:</th><td>EARLY</td></tr>
        <tr><th>Suspension Date:</th><td>March 9, 2018</td></tr>
        <tr><th>Symbol:</th><td><span>WAIT</span></td></tr>
        <tr><th>Last Trading Date:</th><td>Friday, March 9, 2018</td></tr>
        <tr><th>Anticipated Marketplace Effective Date for Suspension:</th><td>March 12, 2018</td></tr>
    </table>
    """
    check = evidence.verify.check_alert
    check(content, symbol="EARLY", reported_last="", suspension="2018-03-09", status="published")
    details = dict(symbol="WAIT", reported_last="2018-03-09", suspension="2018-03-12", status="anticipated")
    check(content, **details)
    for changes in ({"symbol": "EARLY"}, {"reported_last": ""}, {"status": "published"}):
        with pytest.raises(WorkflowError, match="Nasdaq"):
            check(content, **{**details, **changes})


def test_announcement_dates_keep_the_actual_gap_and_last_sale_distinct(evidence):
    raw = evidence.RAW
    blocked = read_csv_round_trip(raw.parents[1] / "artifacts/showcase_cap_vacancy_ledger.csv",
                                  parse_dates=["event_date", "last_quote"])
    first = read_csv_round_trip(raw / "cap_vacancy_nasdaq.csv")
    rows = blocked.loc[blocked.common & blocked.reason.eq("unquoted")].merge(first, on="symbol", how="left")
    timeline = read_csv_round_trip(raw / "cap_vacancy_suspensions.csv",
                                   parse_dates=["first_unquoted", "reported_last", "suspension"])
    assert rows.timing.notna().sum() == 37 and timeline.alert.nunique() == 18
    evidence.check_suspensions(rows, timeline)
    for name, field in (("LNCE", "first_unquoted"), ("LTXB", "reported_last"), ("GNCMA", "suspension")):
        changed = timeline.copy()
        mask = changed.symbol.eq(name)
        changed.loc[mask, field] = timeline.loc[mask, field] + pd.Timedelta(1, unit="D")
        with pytest.raises(WorkflowError, match="reconcile"):
            evidence.check_suspensions(rows, changed)


def test_published_ledger_offsets_surplus_once_and_keeps_the_original_calendar(evidence):
    inputs = evidence.verify.inputs
    root = inputs.prepare.ROOT / "artifacts"
    reference = inputs.verified_reference(inputs.evidence_manifest())["tables_sha256"]
    assert len(reference) == 22
    for name, table in (("vacancies", "results"), ("vacancy_days", "days"), ("vacancy_ledger", "blocked")):
        inputs.parent.prepare.require_file(root / f"showcase_cap_{name}.csv", reference[table])
    days = read_csv_round_trip(root / "showcase_cap_vacancy_days.csv", parse_dates=["date"]).set_index("date")
    ledger = read_csv_round_trip(root / "showcase_cap_vacancy_ledger.csv", parse_dates=["date"])
    rows = ledger.loc[ledger.common]
    assert ledger.allocated.sum() == 224 and rows.symbol.nunique() == 52
    assert rows.reason.value_counts().to_dict() == {"new_history": 102, "unquoted": 77, "interrupted": 2}
    assert rows.announcement.notna().sum() == 179
    assert len(rows.groupby(["date", "pool"])) == 110 and days.index.is_unique
    assert len(days) == 105 and (days.mid.gt(0) & days.small.gt(0)).sum() == 5
    assert days.mid.sum() == 127 and days.small.sum() == 30
    assert rows.allocated.eq(rows.priority_order.le(rows.vacancies)).all()
    assert (~rows.allocated).sum() == 24
    assigned = rows.loc[rows.allocated]
    assert assigned.rated.sum() == 63 and len(assigned) == 157
    assert assigned.groupby("date").size().equals(days.vacancies)
    assert assigned.groupby("date").symbol.agg(set).to_dict() == days.added.str.split(",").map(set).to_dict()
    assert days.priority_channel.value_counts().to_dict() == {
        "unrated": 49, "draws_unchanged": 9, "mid_only": 29, "same_lookback": 5, "exposed": 13,
    }
    assert days.changed_quotas.sum() == 11 and days.width.sub(days.base_width).eq(2 * days.changed_quotas).all()
    assert (days.any_free_high_bp - days.any_free_low_bp > 1e-10).sum() == 19
    assert 0 < days.tail_forced.sum() <= days.tail_possible.sum() < days.rank_possible.sum() < days.retained.sum()
    np.testing.assert_allclose(days.small_delta_bp - days.large_delta_bp,
                               days.membership_delta_bp + days.quota_delta_bp, rtol=0, atol=1e-10)


def test_published_estimates_recover_all_ten_prices_and_keep_support_gates_closed(evidence):
    root = evidence.verify.inputs.prepare.ROOT / "artifacts"
    keys = ["case", "period"]
    parent = read_csv_round_trip(root / "showcase_cap_official.csv").set_index(keys).sort_index()
    data = read_csv_round_trip(root / "showcase_cap_vacancies.csv").set_index(keys).sort_index()
    assert len(data) == 30 and parent.index.equals(data.index) and data.index.is_unique
    np.testing.assert_allclose(data.observed_bp, parent.difference * 1e4, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data.observed_bp, data.affected_bp + data.complete_bp, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data.interior_bp, data.observed_bp + data.membership_delta_bp + data.quota_delta_bp,
                               rtol=0, atol=1e-12)
    assert data.observed_bp.between(data.claim_low_bp, data.claim_high_bp).all()
    assert data.claim_low_bp.mul(data.claim_high_bp).gt(0).all()
    assert not data.formal_available.any() and not data.choices_changed.any()
    joint = data.xs("joint", level="period")
    assert joint.training_changed.eq(20).all() and joint.dates.eq(344).all()
    assert joint.bottom_to_top_negative_bp.lt(0).all() and joint.bottom_to_top_positive_bp.gt(0).all()
    assert joint.max_lower_bp.lt(0).all() and joint.min_upper_bp.gt(0).all() and joint.p_floor.min() > .05
    first, second = (data.xs(year, level="period") for year in ("2018", "2019"))
    assert first.claim_low_bp.gt(0).all() and second.claim_high_bp.lt(0).all()
    for col in ["observed_bp", "claim_low_bp", "free_high_bp", "interior_bp", "extra_refit_bp"]:
        np.testing.assert_allclose(joint[col], .5 * (first[col] + second[col]), rtol=0, atol=1e-12)


def test_affected_days_reconcile_joint_estimates_and_locate_single_day_sign_risk(evidence):
    root = evidence.verify.inputs.prepare.ROOT / "artifacts"
    dates = read_csv_round_trip(root / "showcase_cap_vacancy_days.csv", parse_dates=["date"]).set_index("date")
    summary = read_csv_round_trip(root / "showcase_cap_vacancies.csv")
    joint = summary.set_index(["case", "period"]).loc[("marks", "joint")]
    assert dates.case.eq("marks").all() and len(dates) == joint.affected < joint.dates
    # Complete dates keep their original values. Multiple holes still carry one date weight.
    compare = {
        "observed_bp": "observed_bp", "interior_bp": "priority_interior_bp", "extra_fixed_bp": "extra_bp",
        "claim_low_bp": "any_claim_low_bp", "claim_high_bp": "any_claim_high_bp",
        "free_low_bp": "any_free_low_bp", "free_high_bp": "any_free_high_bp",
    }
    for estimate, column in compare.items():
        total = joint.complete_bp + dates[column].sum() / joint.dates
        assert total == pytest.approx(joint[estimate], rel=0, abs=1e-12)

    free = dates.any_free_high_bp - dates.any_free_low_bp
    claims = dates.any_claim_high_bp - dates.any_claim_low_bp
    assert dates.loc[free.gt(1e-10), "vacancies"].sum() == 25
    # Mid caps can change the common quota but their own returns are outside this contrast.
    wider = dates.loc[(free - claims).gt(1e-10)]
    assert len(wider) == 11 and wider.small.gt(0).all()
    substitute = joint.observed_bp + (dates.any_free_low_bp - dates.observed_bp) / joint.dates
    assert substitute[substitute.lt(0)].index.strftime("%Y-%m-%d").tolist() == ["2019-10-11", "2019-11-01"]


def test_offline_subsets_cover_each_admission_once_and_recover_daily_bounds(evidence):
    root = evidence.verify.inputs.prepare.ROOT / "artifacts"
    ledger = read_csv_round_trip(root / "showcase_cap_vacancy_ledger.csv")
    days = read_csv_round_trip(root / "showcase_cap_vacancy_days.csv").set_index("date")
    path = root / "showcase_cap_vacancy_subsets.csv"
    # This is the marks-only join of options and effects, outside the 22 original output tables.
    evidence.verify.inputs.parent.prepare.require_file(
        path, "e79c9dd3ca25a1162b6e04f56ebbd637b86d8f7bf7467c4979a1dd4cce76b22d",
    )
    subsets = read_csv_round_trip(path, na_filter=False)
    assert len(subsets) == 404 and subsets.case.eq("marks").all()
    assert subsets["all"].sum() == 105 and subsets.fill.sum() == 136
    selected = subsets.loc[subsets.priority].set_index("date")
    assert selected.added.equals(days.added) and selected.displaced.eq("").all()
    assert selected.changed_quotas.equals(days.changed_quotas)
    blocked = ledger.loc[ledger.common].groupby("date").symbol.agg(set)
    groups = subsets.groupby("date")
    for day, group in groups:
        # 2**n unique subsets of the n blocked names exhaust every possible overlap.
        attempts = [frozenset(filter(None, value.split(","))) for value in group.attempted]
        assert len(group) == len(set(attempts)) == 2 ** len(blocked.at[day])
        assert all(names <= blocked.at[day] for names in attempts)
    observed = subsets.loc[subsets.attempted.eq("")].set_index("date")
    np.testing.assert_allclose(observed.interior * 1e4, days.observed_bp, rtol=0, atol=1e-10)
    for scenario in ("claim", "free"):
        for end, operation in (("low", "min"), ("high", "max")):
            field = f"{scenario}_{end}"
            extremes = groups[field].agg(operation)
            assert extremes.index.equals(days.index)
            np.testing.assert_allclose(extremes * 1e4, days[f"any_{field}_bp"], rtol=0, atol=1e-10)


def test_unexpected_ticker_reuse_or_a_positive_same_name_trade_needs_review(evidence):
    day = pd.Timestamp("2019-08-01")
    ledger = pd.DataFrame({
        "date": day, "symbol": ["TCF", "X"], "reason": "unquoted", "common": True,
        "last_quote": day - pd.Timedelta(1, unit="D"), "event_date": day,
    })
    tickers = ledger[["date", "symbol"]].assign(volume=[500, 0])
    cta = ledger[["date", "symbol"]].assign(kind="absent", listing_reports=0, consolidated_reports=0)
    result = evidence.quote_comparison(ledger, tickers, tickers, cta)
    assert result.tcf_reuse.tolist() == [True, False]
    with pytest.raises(WorkflowError, match="positive-volume"):
        evidence.quote_comparison(ledger, tickers.assign(volume=1), tickers, cta)
    with pytest.raises(WorkflowError, match="positive-volume"):
        evidence.quote_comparison(ledger, tickers, tickers, cta.assign(listing_reports=1))
