"""Offline study boundary, intervention attribution and research evidence checks."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import study_cap_official
        yield study_cap_official


def test_lock_chain_distinguishes_protocol_supplement_and_post_run_tables(runner):
    prep = runner.prepare
    lock, study, rules, plan = prep.inputs()
    assert hashlib.sha256(prep.LOCK.read_bytes()).hexdigest() == (
        "3ce307cb211d43b53c51540b83563a25a0406103e35a725effd3e7c008f9b7a3"
    )
    assert study["study"]["parent"] == rules["study"]["id"]
    assert study["study"]["replication_reference_sha256"] == (
        "27862670537ab13e8c151803c50a970ded4574735da8b4ae7cc36f771b5f2ba4"
    )
    manifest, extras = prep.evidence_manifest(lock)
    assert manifest["files"]["configs/studies/cap_official_checks.toml"] == (
        "a7f1ffc910e584107fe7b0a7278dc4377a5ff79f58e8b84f311f5669291454ac"
    )
    assert tuple(study["study"]["cases"]) == runner.replay.CASES
    assert tuple(extras["checks"]["cases"]) == runner.replay.CHECKS
    assert plan.protocol["study"]["years"] == [2018, 2019]
    assert "tables_sha256" not in manifest and "tables_sha256" not in lock
    stages = prep.verified_reference(lock)["tables_sha256"]
    assert {"prior_copies", "vendor_coverage", "carry", "actions", "trace", "decisions", "injections",
            "missing_endpoints", "fold_effects", "exits", "settlements", "digests"} <= stages.keys()
    assert prep.exclusions(plan, 2018)["SNCR"] == "shared_source"
    assert prep.exclusions(plan, 2019)["FOXA"] == "reused_symbol"


def test_listing_prices_exclude_nasdaq_halted_and_other_venue_records(runner):
    import verify_cap_closes

    prep = runner.prepare
    tape = read_csv_round_trip(prep.RAW / "tape.csv")
    requests = verify_cap_closes.requests()
    pd.testing.assert_frame_equal(tape[["date", "symbol", "ticker"]], requests)
    assert len(tape) == 3584
    nasdaq = tape.exchange.eq("NASDAQ")
    assert tape.loc[nasdaq, ["listing_price", "consolidated_price"]].isna().all().all()
    traded = tape.loc[tape.listing_price.notna()]
    assert traded.listing_venue.eq(traded.exchange).all() and traded.listing_volume.gt(0).all()
    manifest, _ = prep.evidence_manifest(prep.inputs()[0])
    assert len(manifest["archives"]["cta"]["files"]) == tape.loc[~nasdaq].date.nunique() == 117
    indexed = tape.set_index(["symbol", "date"])
    hbi = indexed.loc[("HBI", "2019-02-14")]
    assert hbi.listing_price == hbi.consolidated_price == 18.71
    assert hbi.listing_reports == 4 and hbi.listing_prices == 1
    assert pd.isna(indexed.at[("MAT", "2019-02-14"), "listing_price"])
    assert pd.isna(indexed.at[("DF", "2019-11-12"), "listing_price"])
    cbm = indexed.loc[("CBM", "2019-08-12")]
    assert (cbm.listing_price, cbm.consolidated_price) == (60., 59.99)


def test_last_session_aliases_leave_earlier_repeats_and_delivery_tickers_intact(runner):
    import verify_cap_closes

    keys = verify_cap_closes.requests().set_index(["symbol", "date"]).ticker
    for symbol, temporary in [("FOX", "TFCF"), ("FOXA", "TFCFA")]:
        assert keys.at[(symbol, "2019-02-14")] == symbol
        assert keys.at[(symbol, "2019-03-19")] == temporary
    assert keys.at[("NEWM", "2019-11-20")] == "GCI"
    assert keys.at[("NANO", "2019-10-28")] == "ONTO"


def test_follow_up_filings_bind_to_the_replay_and_the_original_form_4_issuer(runner):
    prep = runner.prepare
    manifest, _ = prep.evidence_manifest(prep.inputs()[0])
    followup = json.loads((prep.parent.CONFIG / "cap_official_claims.json").read_bytes())
    assert hashlib.sha256(prep.REFERENCE.read_bytes()).hexdigest() == followup["reference_sha256"]
    assert len(followup["extra_cta"]) == 20
    assert set(followup["extra_cta"]).isdisjoint(manifest["archives"]["cta"]["files"])
    path = prep.RAW.with_name("cap_official_claims.csv")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == followup["filings_sha256"]
    filings = read_csv_round_trip(path).set_index("symbol")
    dispositions = read_csv_round_trip(prep.RAW / "dispositions.csv").set_index("symbol")
    assert len(filings) == 28 and filings.index.is_unique
    assert filings.closed.eq(dispositions.loc[filings.index, "date"]).all()
    assert filings.reported.ge(filings.closed).all()
    cik = filings.source.str.extract(r"/data/(\d+)/", expand=False).astype(int)
    assert cik.eq(dispositions.loc[filings.index, "cik"]).all()
    assert filings.at["CJ", "ticker"] == "NEX"
    assert filings.at["FNSR", "cash"] == 15.60 and filings.at["FNSR", "shares"] == .2218
    assert filings.at["LPNT", "disclosure"] == "funding"
    assert filings.at["QCP", "disclosure"] == "receipt"

    prices = prep.RAW.with_name("cap_official_secondary.csv")
    assert hashlib.sha256(prices.read_bytes()).hexdigest() == followup["secondary_sha256"]
    rows = read_csv_round_trip(prices)
    assert len(rows) == 25 and not rows.duplicated(["date", "ticker"]).any()
    assert set(rows.ticker) <= set(filings.index)
    assert rows.loc[rows.ticker.eq("LION"), "issuer"].eq("Fidelity Southern").all()
    assert rows.loc[rows.ticker.eq("TYPE") & rows.date.eq("2019-10-04"), "close"].item() == 19.84


def test_published_joint_results_match_the_annual_replays_and_reference(runner):
    prep = runner.prepare
    expected = prep.verified_reference(prep.inputs()[0])["tables_sha256"]
    path = prep.ROOT / "artifacts" / "showcase_cap_official.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["results"]
    rows = read_csv_round_trip(path)
    effects = rows.pivot(index="case", columns="period", values="difference")
    np.testing.assert_allclose(effects.joint, effects[["2018", "2019"]].mean(axis=1), rtol=0, atol=1e-14)
    assert effects["2018"].gt(0).all() and effects["2019"].lt(0).all()
    assert len(rows) == 30 and rows.holm.eq(1).all() and rows.low.lt(0).all() and rows.high.gt(0).all()
    joint = rows.loc[rows.period.eq("joint")].set_index("case")
    assert joint.decisions.eq(192).all()
    assert joint.loc["hbi", "changed"] == joint.loc["both", "changed"] == 3
    assert joint.loc["mat", "changed"] == joint.loc["pair", "changed"] == 0
    assert joint.loc["stale_pair", "changed_pool_days"] == 18
    assert joint.loc["total", "changed"] == 1 and joint.loc["total", "changed_pool_days"] == 0
    assert joint.loc["mat", "increment"] * 1e4 == pytest.approx(3.16568848)
    assert joint.loc["hbi", "increment"] == 0
    assert joint.loc["actions", "changed"] == 0


def test_public_payment_locators_cover_held_candidates_and_keep_blank_prices(runner):
    prep = runner.prepare
    sources = read_csv_round_trip(prep.RAW / "dispositions.csv", dtype=str, na_filter=False)
    assert len(sources) == sources.symbol.nunique() == 101
    assert not sources.duplicated(["accession", "transaction"]).any()
    assert set(sources.archive) == set(prep.evidence_manifest(prep.inputs()[0])[0]["archives"]["sec"]["files"])
    docs = sources.set_index("symbol")
    checks = read_csv_round_trip(prep.RAW / "payments.csv").set_index("symbol")
    assert docs.at["EFII", "notes"] == "F2|F1" and docs.at["EFII", "price"] == ""
    assert float(docs.at["LPNT", "price"]) == 0 and checks.at["LPNT", "base_cash"] == 65.
    assert checks.at["LION", "base_cash"] == 0 and checks.at["LION", "delivered_shares"] == .8
    assert set(checks.index) - set(sources.symbol) == {"BEL", "DPS"}
    assert set(checks.loc[checks.basis.eq("contingent")].index) == {"CELG", "SHLM"}
    for symbol in ["CSRA", "BIVV", "QCP", "PAY", "SVU", "LPNT", "EFII", "BKS", "WAGE"]:
        assert float(docs.at[symbol, "cash"]) == checks.at[symbol, "base_cash"]
    actions = prep.quotes(prep.RAW / "actions.csv")
    assert len(actions) == 23 and not actions.duplicated(["date", "symbol"]).any()


def test_an_unadmitted_vendor_or_consolidated_close_is_never_a_listing_price(runner):
    keys = pd.DataFrame({"symbol": ["A", "B"], "date": pd.Timestamp("2019-02-14")})
    copies = keys.assign(raw_close=10., dollars=10.01)
    tape = keys.assign(
        ticker=["A", "B"], exchange=["NYSE", "NASDAQ"], listing_venue=["NYSE", None],
        listing_price=[10.01, np.nan], listing_volume=[5., np.nan],
        consolidated_price=[10., np.nan], consolidated_volume=[10., np.nan],
    )
    vendor = keys.assign(dollars=[10.005, 10.], volume=[2, 3], status=["replaced", "shared_source"])
    rows = runner.evidence.checked_copies(copies, tape, vendor)
    assert rows.listing_support.tolist() == ["alternate", "unavailable"]
    assert rows.consolidated_support.tolist() == ["parent", "unavailable"]
    assert rows.vendor_support.tolist() == ["ambiguous", "unavailable"]
    with pytest.raises(WorkflowError):
        runner.evidence.checked_copies(copies, tape.assign(listing_price=10.), vendor)


def _gaps():
    intervals = pd.DataFrame({
        "decision_date": pd.to_datetime(["2018-03-01", "2018-03-02", "2019-10-28", "2019-11-04"]),
        "entry_date": pd.to_datetime(["2018-03-02", "2018-03-05", "2019-10-29", "2019-11-05"]),
        "end_date": pd.to_datetime(["2018-03-09", "2018-03-12", "2019-11-05", "2019-11-12"]),
        "symbol": ["GNCMA", "GNCMA", "AMAG", "DF"], "missing_entry": [False, False, True, False],
        "missing_end": [True, True, False, True],
    })
    history = pd.DataFrame({
        "symbol": ["GNCMA", "GNCMA", "DF"], "raw_close": [37., 37.86, 1.07],
        "date": pd.to_datetime(["2018-03-02", "2018-03-05", "2019-11-05"]),
    })
    vendor = pd.DataFrame({
        "symbol": ["GLIBP", "GLIBA", "GLIBP", "AMAG"], "volume": [0, 10, 20, 0],
        "date": pd.to_datetime(["2018-03-09", "2018-03-12", "2018-03-12", "2019-10-29"]),
        "dollars": [54.02, 54.73, 22.75, 13.33],
    })
    tape = pd.DataFrame([{
        "symbol": "DF", "date": pd.Timestamp("2019-11-12"), "exchange": "NYSE",
        "consolidated_price": np.nan, "listing_price": np.nan,
    }])
    return intervals, history, vendor, tape


def test_two_security_basket_is_only_a_price_check_and_zero_volume_is_never_a_fill(runner):
    gaps, history, vendor, tape = _gaps()
    before = gaps.copy()
    marks = runner.evidence.gap_marks(gaps, history, vendor, tape)
    pd.testing.assert_frame_equal(before, gaps)
    assert marks.price_only.notna().tolist() == [False, True, False, False]
    assert marks.claim.iloc[1] == pytest.approx(39.0299)
    assert marks.reference.iloc[2] == 13.33 and "outcome" not in marks
    vendor.loc[3, "volume"] = 10
    with pytest.raises(WorkflowError, match="AMAG"):
        runner.evidence.gap_marks(gaps, history, vendor, tape)
    vendor.loc[3, "volume"] = 0
    with pytest.raises(WorkflowError, match="DF"):
        runner.evidence.gap_marks(gaps, history, vendor, tape.assign(listing_price=.80))


def test_carry_path_uses_sparse_equity_weights_in_a_fixed_order(runner):
    dates = pd.date_range("2019-02-20", periods=2)
    daily = pd.DataFrame({
        "date": dates, "turnover": 0., "turnover_budget_remaining_after": 1., "net_return": 0.,
        "pool": "sp500", "parameter_value": 20,
    })

    def book(symbols, weights):
        inventory = pd.DataFrame({
            "date": dates[0], "symbol": list(symbols), "pool": "sp500", "parameter_value": 20,
            "executed_weight": weights, "target_weight": 0.,
        })
        return {"inventory": inventory, "training_daily": daily}

    before, after = book("DB", [.1, .1]), book("ECA", [.3, .3, .1])
    result = runner.summary.carry_path(before, after)
    assert result.executed_weight_l1.tolist() == [.9, 0.]
    assert result.target_weight_l1.tolist() == [0., 0.]
    # Same sparse index in both books bypasses automatic outer-join sorting.
    flat = book("EDCBA", [0.] * 5)
    full = book("EDCBA", [.3, .1, .3, .1, .1])
    assert runner.summary.carry_path(flat, full).executed_weight_l1.tolist() == [.9, 0.]
    with pytest.raises(WorkflowError, match="Invalid equity"):
        runner.summary.carry_path(before, book("AA", [.1, .1]))
    with pytest.raises(WorkflowError, match="Unpaired"):
        runner.summary.carry_path(before, dict(after, training_daily=daily.iloc[1:]))


def test_fold_contributions_use_the_right_base_and_keep_zero_common_windows(runner):
    daily = pd.DataFrame({
        "case": np.repeat(["marks", "both", "mat"], 3), "year": [2018, 2019, 2019] * 3,
        "fold_index": [1, 1, 2] * 3, "decision_date": ["2018-01-02", "2019-01-02", "2019-01-03"] * 3,
        "interaction": [0., 0., 0., .01, 0., -.04, .01, 0., .02],
    })
    folds = daily[["year", "case", "fold_index"]].assign(common_dates=1)
    folds = pd.concat([folds, folds.iloc[[0]].assign(fold_index=2, common_dates=0)])
    results = pd.DataFrame({"case": ["marks", "both", "mat"], "period": "joint", "increment": [0., -.005, .015]})
    effects = runner.summary.fold_effects(daily, folds, results)
    assert effects.contribution.iloc[-1] == 0
    np.testing.assert_allclose(effects.loc[effects.case.eq("mat"), "contribution"], [0., 0., .015])
    with pytest.raises(WorkflowError):
        runner.summary.fold_effects(daily.iloc[1:], folds, results)


def test_publication_rejects_unplanned_tables_and_changed_selection_fields(runner, tmp_path):
    table = pd.DataFrame({"cik": ["00001234"], "train_mean_ic": [.00000000000001], "close": [10.01]})
    expected = runner.parent.result_hashes({"results": table})
    path = tmp_path / "results.csv"
    table.assign(train_mean_ic=0.).to_csv(path, index=False)
    runner.verify_output(tmp_path, expected)
    table.to_csv(tmp_path / "unexpected.csv", index=False)
    with pytest.raises(WorkflowError, match="unexpected"):
        runner.verify_output(tmp_path, expected)
    table.assign(close=10.02).to_csv(path, index=False)
    with pytest.raises(WorkflowError, match="results"):
        runner.verify_output(tmp_path, expected)


@pytest.mark.parametrize("data", [
    "extra,00001234,10.01,", "00001234,10.01", "00001234,10.01,\n", "00001234,10.01,\x00changed",
])
def test_verify_rejects_extra_or_missing_cells_even_if_pandas_infers_the_expected_values(
    runner, tmp_path, data,
):
    expected = runner.parent.result_hashes({
        "results": pd.DataFrame({"cik": ["00001234"], "close": [10.01], "note": [""]}),
    })
    path = tmp_path / "results.csv"
    path.write_text(f"cik,close,note\n{data}\n")
    with pytest.raises(WorkflowError, match="results"):
        runner.verify_output(tmp_path, expected)


def test_nonempty_directory_rejected_before_reading_prices(runner, tmp_path, monkeypatch):
    path = tmp_path / "report.txt"
    path.write_text("keep")
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        runner.main()
    assert path.read_text() == "keep"
