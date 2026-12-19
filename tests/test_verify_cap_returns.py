"""End-to-end return support, timed lookbacks and a separate delivery calculation."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError


@pytest.fixture(scope="module")
def check():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import verify_cap_returns
        yield verify_cap_returns


def _history(symbol, days):
    close = 100. + np.arange(len(days))
    return pd.DataFrame({"symbol": symbol, "date": days, "level": close, "close": close, "raw_close": close})


def _vendor(history):
    return history.rename(columns={"raw_close": "dollars", "level": "adjusted"}).assign(volume=100)


BAND = {"absolute_usd": .01, "relative_tolerance": .01}


def test_nasdaq_daily_field_matches_the_signal_endpoints_without_substituting_volume(check):
    prep = check.prepare
    records = check.parse_artifact_json((check.parent.CONFIG / "cap_official_claims.json").read_bytes())
    path = prep.RAW.with_name("cap_official_nasdaq.csv")
    check.parent.prepare.require_file(path, records["nasdaq_sha256"])
    history = prep.quotes(path)
    assert history.source.str.startswith("https://www.nasdaq.com/market-activity/stocks/mat/historical?").all()
    dates = pd.bdate_range("2019-01-16", "2019-02-14").drop(pd.Timestamp("2019-01-21"))
    vendor = _vendor(_history("MAT", dates)).assign(dollars=12.50)
    vendor.loc[vendor.index[-2:], "dollars"] = [17.06999969, 16.90999985]
    vendor.loc[vendor.index[-1], "volume"] = 6968400
    trace = pd.DataFrame([{
        "symbol": "MAT", "date": dates[-1], "case": "marks", "raw_close": 16.91,
        "start": dates[0], "start_price": 12.5,
    }])
    copies = trace.assign(exchange="NASDAQ", ticker="MAT", dollars=17.07, previous_raw_close=17.07)
    compare = check.verify_cap_closes.mat_history
    prices = compare(history, vendor, trace, copies)
    assert prices.close_last.tolist() == [12.5, 17.07, 16.91]
    assert (prices.vendor_volume - prices.volume).iloc[-1] == 868
    for invalid in [history.assign(field="NOCP"), history.iloc[::-1], history.assign(volume=0)]:
        with pytest.raises(WorkflowError, match="Unexpected MAT"):
            compare(invalid, vendor, trace, copies)
    with pytest.raises(WorkflowError, match="Unexpected MAT"):
        compare(history, vendor.iloc[1:], trace, copies)
    with pytest.raises(WorkflowError, match="Disagreement"):
        compare(history, vendor, trace, copies.assign(dollars=16.91))
    with pytest.raises(WorkflowError, match="Disagreement"):
        compare(history, vendor.assign(dollars=17.07), trace, copies)


def test_two_overlapping_admissions_need_three_traded_dates_and_the_right_issuer(check):
    days = pd.bdate_range("2019-01-02", periods=7)
    history = pd.concat([_history(symbol, days) for symbol in ("A", "B")], ignore_index=True)
    feed = _vendor(history)
    feed.loc[3, "volume"] = 0
    pairs, _ = check.vendor_pairs(history, feed, history, days, {"B"}, BAND)
    assert pairs.index[pairs.A].tolist() == [days[2], days[6]]
    assert not pairs.B.any()
    feed.loc[2, "adjusted"] *= 1.05
    with pytest.raises(WorkflowError, match="daily factor"):
        check.vendor_pairs(history, feed, history, days, {"B"}, BAND)


def _schedule(days):
    return pd.DataFrame({
        "pool": ["sp500", "sp400", "sp600"], "selected_parameter_value": [5, 20, 10],
        "train_end": days[20], "test_start": days[21], "test_end": days[26],
    })


def _row(days):
    return pd.DataFrame({
        "decision_date": [days[20]], "symbol": ["A"], "tier": [0], "entry_date": [days[21]],
        "end_date": [days[26]], "missing_entry": False, "missing_end": False, "outcome": 126 / 121 - 1,
    })


@pytest.mark.parametrize("bad_day,signals,labels", [(3, 1, 1), (12, 0, 1), (23, 1, 0)])
def test_interior_holes_distinguish_signal_and_holding_period_coverage(check, bad_day, signals, labels):
    days = pd.bdate_range("2019-01-02", periods=27)
    history = _history("A", days)
    feed = _vendor(history)
    feed.loc[bad_day, "volume"] = 0
    evidence = check.vendor_pairs(history, feed, history, days, set(), BAND)
    cohort = _row(days).set_index(["decision_date", "symbol"])
    terms = pd.DataFrame({"symbol": pd.Series(dtype=str), "first_unquoted": pd.Series(dtype="datetime64[ns]")})
    rows, support = check.reconstruct(
        cohort, days, history, _schedule(days), terms, pd.Series(dtype=float), evidence,
    )
    summary = check.direct_counts(support)
    assert support.source.iat[0] == ("complete" if signals and labels else "partial")
    assert rows.loc[0, "outcome"] == pytest.approx(126 / 121 - 1)
    assert rows.loc[0, "rolling"] == pytest.approx(120 / 115 - 1)
    assert rows.loc[0, "sp600"] == pytest.approx(120 / 110 - 1)
    assert summary.loc[0, ["direct", "signals", "labels", "complete"]].tolist() == [
        1, signals, labels, signals * labels,
    ]


def test_lookback_map_rejects_a_one_session_shift_or_an_overlapping_fold(check):
    dates = pd.bdate_range("2019-01-02", periods=28)
    choices = _schedule(dates)
    for wrong in (choices.assign(train_end=dates[19]), pd.concat([choices, choices.iloc[:1]]), choices.iloc[1:]):
        with pytest.raises(WorkflowError):
            check.lookbacks(dates, wrong, np.array([21]))


def test_cash_keeps_its_value_while_delivered_shares_earn_their_own_return(check):
    days = pd.bdate_range("2019-01-02", periods=27)
    target = _history("A", days[:21]).assign(raw_close=10., level=12., close=12.)
    buyer = _history("B", days[21:]).assign(raw_close=16., level=np.linspace(80., 120., 6))
    history = pd.concat([target, buyer], ignore_index=True)
    grid = history.pivot(index="date", columns="symbol", values="close")
    terms = pd.DataFrame([{
        "symbol": "A", "first_unquoted": days[21], "cash": 2., "shares": .5, "successor": "B",
    }])
    start, finish = check.endpoints(_row(days), grid, history, terms, pd.Series(dtype=float))
    assert start[0] == 12. and finish[0] == pytest.approx(16.8)
    with pytest.raises(WorkflowError, match="earlier missing trade"):
        check.endpoints(_row(days), grid, history, terms.assign(first_unquoted=days[22]), pd.Series(dtype=float))


def test_otc_marks_cannot_supply_untraded_entries_or_another_ticker(check):
    days = pd.bdate_range("2019-01-02", periods=27)
    history = pd.concat([_history(symbol, days[:21]) for symbol in ("SPN", "A")])
    grid = history.pivot(index="date", columns="symbol", values="close").reindex(days)
    rows = pd.concat([_row(days).assign(symbol="SPN"), _row(days)], ignore_index=True)
    otc = pd.Series([120., .09, .21], index=days[[20, 21, 26]])
    start, end = check.endpoints(rows, grid, history, pd.DataFrame(columns=["symbol"]), otc)
    assert np.isnan(start).all() and np.isnan(end[1]) and end[0] == .21
    with pytest.raises(WorkflowError, match="calendar"):
        check.endpoints(rows.assign(entry_date=days[22]), grid, history, pd.DataFrame(columns=["symbol"]), otc)


def test_contracts_marks_and_missing_outcomes_do_not_count_as_direct_coverage(check):
    days = pd.bdate_range("2019-01-02", periods=27)
    history = pd.concat([
        _history("A", days[:21]), _history("B", days[:26]), _history("SPN", days[:25]),
    ], ignore_index=True)
    cohort = pd.concat([_row(days).assign(symbol=ticker, outcome=np.nan) for ticker in ("A", "B", "SPN")])
    cohort = cohort.set_index(["decision_date", "symbol"])
    otc = pd.Series([124., 100.], index=days[[24, 26]])
    terms = pd.DataFrame([{"symbol": "A", "first_unquoted": days[21], "cash": 12., "shares": 0.}])
    evidence = check.vendor_pairs(history, _vendor(history), history, days, set(), BAND)
    rows, support = check.reconstruct(cohort, days, history, _schedule(days), terms, otc, evidence)
    assert support.source.tolist() == ["contract", "missing", "otc"]
    assert check.direct_counts(support).empty
    assert rows.outcome.iat[0] == 0. and pd.isna(rows.outcome.iat[1])
    assert rows.outcome.iat[2] == pytest.approx(100 / 121 - 1)


def test_support_only_partitions_ranks_and_reconciles_every_day(check):
    tickers = pd.Index([f"S{n:02}" for n in range(31)])
    day = pd.Timestamp("2019-05-02")
    tier = np.minimum(np.arange(31) // 10, 2)
    classification = pd.DataFrame({
        "industry": "one", "cap_usd": np.arange(31) + 1., "band": tier,
    }, index=tickers)
    priorities = np.arange(31)[None, :]
    # On the small panel the old top name trades places with a middle
    # name. The unavailable last name is excluded before forming tails.
    rows = pd.DataFrame({
        "decision_date": day, "symbol": tickers, "tier": tier, "outcome": 0.,
        "rolling": np.arange(31), "sp600": np.arange(31),
        "entry_date": day + pd.offsets.BDay(), "end_date": day + pd.offsets.BDay(6),
    })
    rows.loc[[23, 29], "sp600"] = [29, 23]
    rows.loc[[23, 29, 30], "outcome"] = [.08, .02, np.nan]
    support = rows[["decision_date", "symbol"]].assign(source="complete")
    support.loc[[29, 30], "source"] = ["partial", "missing"]
    expected = pd.Series([.03], index=[day])
    ranked = check.contributions(rows, support, classification, priorities, expected)
    grouped, claims = check.joint_support([ranked])
    assert claims.empty
    assert grouped.index.tolist() == ["complete", "partial"]
    assert grouped.nonzero.tolist() == [1, 1]
    assert grouped.magnitude.tolist() == [.5, .5]
    assert grouped.joint_bp.tolist() == pytest.approx([400, -100])
    with pytest.raises(WorkflowError, match="daily interaction"):
        check.contributions(rows, support, classification, priorities, -expected)
    with pytest.raises(WorkflowError, match="every observed seat"):
        check.contributions(rows, support.iloc[1:], classification, priorities, expected)


def test_claim_export_preserves_zero_weights_and_equal_year_weighting(check):
    first = pd.DataFrame({
        "decision_date": "2018-01-02", "symbol": ["A", "B"], "entry_date": "2018-01-03",
        "end_date": "2018-01-10", "source": "contract", "outcome": [-.02, .5],
        "annual_coefficient": [-.1, 0], "annual_contribution": [.002, 0],
    })
    second = first.iloc[:1].assign(
        decision_date="2019-01-02", entry_date="2019-01-03", end_date="2019-01-10", source="partial",
    )
    grouped, claims = check.joint_support([first, second])
    assert grouped.joint_bp.sum() == pytest.approx(20)
    assert claims.symbol.tolist() == ["A", "B"]
    assert claims.joint_coefficient.tolist() == [-.05, 0.]
    assert claims.joint_bp.tolist() == [10., 0.]


def test_gap_bounds_restore_fixed_ranks_even_if_the_missing_weight_cancels(check):
    dates = pd.bdate_range("2019-10-21", periods=3)
    daily = pd.Series([.01, .02, .03], index=dates)
    holes = pd.DataFrame({
        "decision_date": dates[[0, 0, 1]], "symbol": ["A", "B", "A"],
        "annual_coefficient": [.02, -.01, 0.], "known_daily": [.04, .04, .05],
        "conditional_daily": [.01, .01, .02],
    })
    limits = check.verify_cap_gaps.daily_limits
    # Three dates per year turn the first two coefficients into +.06 and -.03.
    np.testing.assert_allclose(limits(daily, holes, -1, .5), [[-.035, .10], [.05, .05], [.03, .03]])
    for invalid in (
        holes.assign(symbol="A"), holes.assign(known_daily=[.04, .05, .05]),
        holes.assign(conditional_daily=.02), holes.assign(annual_coefficient=np.nan),
        holes.assign(decision_date=dates + pd.Timedelta(7, unit="D")),
    ):
        with pytest.raises(WorkflowError):
            limits(daily, invalid, -1, .5)


@pytest.mark.parametrize("offset", [-.4, 0., .4])
def test_interval_and_tail_bounds_hold_for_intermediate_missing_returns(check, offset):
    # Fractional counts of each date in four different circular resamples.
    weights = np.array([[2, 1, 1, 0], [0, 2, 2, 0], [0, 0, 1, 3], [1, 1, 1, 1]]) / 4
    paths = np.array([[-4., -4.], [-1., .5], [1., 1.5], [4., 4.]]) + offset
    limits = weights @ paths
    lower, upper, floor = check.verify_cap_gaps.envelope(limits, paths.mean(axis=0), .1)
    assert lower == pytest.approx(np.quantile(limits[:, 1], .05))
    assert upper == pytest.approx(np.quantile(limits[:, 0], .95))
    for first in np.linspace(-1., .5, 7):
        for second in np.linspace(1., 1.5, 5):
            values = np.array([-4., first, second, 4.]) + offset
            draws = weights @ values
            assert lower >= np.quantile(draws, .05) - 1e-14
            assert upper <= np.quantile(draws, .95) + 1e-14
            count = (np.abs(draws - values.mean()) >= abs(values.mean()) - 1e-12).sum()
            assert 0 < floor <= (1 + count) / (1 + len(draws))


def test_tail_floor_omits_boundary_ties_and_rejects_reversed_bounds(check):
    envelope = check.verify_cap_gaps.envelope
    draws = np.array([[-1., 0.], [4., 5.], [-2., -1.], [5., 6.]])
    estimates = np.array([1., 2.])
    assert envelope(draws, estimates, .05)[2] == 3 / 5
    for invalid in (draws[:, ::-1], draws * np.nan, draws[:1]):
        with pytest.raises(WorkflowError):
            envelope(invalid, estimates, .05)


def test_joint_gap_limits_preserve_yearly_blocks_and_check_both_locks(check):
    years = [2018, 2019]
    sim = {"draws": 31, "seed": 17, "block_lengths": [2]}
    streams, draws = {}, []
    dates = pd.DatetimeIndex([pd.Timestamp(year, 1, day) for year in years for day in (2, 3, 4)])
    daily = pd.DataFrame({
        "case": "total", "year": dates.year, "decision_date": dates, "interaction": [-.06, .03, .02, .09, .01, .02],
    })
    holes = daily.iloc[[4]].drop(columns="interaction").assign(
        symbol="A", known_daily=-.01, conditional_daily=.01, annual_coefficient=.01,
    )
    # Reconstruct each draw directly, including the truncated last block.
    paths = np.array([[[-.06, -.06], [.03, .03], [.02, .02]], [[.09, .09], [-.04, .02], [.02, .02]]])
    for year, pair in zip(years, paths):
        generator = np.random.Generator(np.random.PCG64([17, 7, 0, 3, 2, year]))
        starts = generator.integers(3, size=(31, 2), dtype=np.uint16).astype("<u2")
        streams[str(year)] = {"joint_starts": {"2": hashlib.sha256(starts.tobytes()).hexdigest()}}
        indices = np.column_stack([starts[:, 0], (starts[:, 0] + 1) % 3, starts[:, 1]])
        draws.append(pair[indices].mean(axis=1))
    plan = SimpleNamespace(
        protocol={"study": {"years": years, "common_dates": 3}}, lock={"streams": streams},
        inference={"study": {"alpha": .05}, "simulation": sim},
        support={"sensitivity_lower": -1., "sensitivity_upper": 1.},
    )
    mean = paths.mean(axis=(0, 1))
    sensitivity = pd.DataFrame([{"case": "total", "period": "joint", "low": mean[0], "high": mean[1]}])
    gaps = check.verify_cap_gaps
    expected = gaps.envelope(np.mean(draws, axis=0), mean, .05)
    row = gaps.joint_limits(plan, daily, holes, sensitivity).iloc[0]
    assert (row.case, row.block) == ("total", 2)
    assert (row.max_lower_bp, row.min_upper_bp, row.p_floor) == pytest.approx(
        (expected[0] * 1e4, expected[1] * 1e4, expected[2]),
    )
    with pytest.raises(WorkflowError, match="disagree"):
        gaps.joint_limits(plan, daily, holes, sensitivity.assign(low=-1.))
    sim["seed"] += 1
    with pytest.raises(WorkflowError, match="stream"):
        gaps.joint_limits(plan, daily, holes, sensitivity)


def test_claim_export_cannot_modify_verified_bundle_or_prior_file(check, tmp_path, monkeypatch):
    bundle = tmp_path / "verified"
    bundle.mkdir()
    old = tmp_path / "old.csv"
    old.write_text("prior")
    for target in (old, bundle / "extra.csv"):
        monkeypatch.setattr("sys.argv", ["verify", "--artifact-dir", str(bundle), "--claims", str(target)])
        with pytest.raises(SystemExit, match="2"):
            check.main()
    assert old.read_text() == "prior" and not list(bundle.iterdir())


def _claim_prices(check):
    days = pd.bdate_range("2019-04-01", periods=9)
    claims = pd.DataFrame({
        "decision_date": days[[0, 1, 2, 0, 1, 0]], "symbol": ["A", "A", "A", "B", "B", "C"],
        "entry_date": days[[1, 2, 3, 1, 2, 1]], "end_date": days[[6, 7, 8, 6, 7, 6]],
        "outcome": [.1, .2, .15, 0., 0., 0.], "joint_coefficient": [1., 1., 0., 1., 1., 1.],
    })
    exits = pd.DataFrame({
        "symbol": ["A", "B", "C"], "first_unquoted": days[2], "last_ticker": ["A", "B", "C"],
        "last_exchange": ["NYSE", "NYSE", "NASDAQ"], "cash": [2., 10., 3.], "shares": [.5, 0., 0.],
        "delivery_ticker": ["NEW", None, None], "delivery_exchange": ["NYSE", None, None],
        "delivery_listing_price": [16., np.nan, np.nan],
        "successor_price": [16., np.nan, np.nan],
    })
    rows, lookup = check.verify_cap_claims.legs(claims, exits)
    prices = pd.DataFrame({
        "date": days[[1, 1, 2, 6, 7]].strftime("%Y-%m-%d"), "ticker": ["A", "B", "NEW", "NEW", "NEW"],
        "exchange": "NYSE", "listing_price": [10., 10., 16., 18., 20.],
    })
    return rows, lookup, prices


def test_listing_comparison_uses_stock_after_delivery_and_never_prices_nasdaq_with_cta(check):
    rows, lookup, prices = _claim_prices(check)
    checked = check.verify_cap_claims.price_only(rows, lookup, prices)
    assert checked.basis.tolist() == ["listing", "listing", "listing", "cash_only", "unpriced"]
    assert checked.entry_usd.iloc[:4].tolist() == [10., 10., 10., 10.]
    assert checked.end_usd.tolist() == [11., 12., 10., 10., 3.]
    assert checked.gap_bp.iloc[:4].abs().max() < 1e-10
    assert np.isnan(checked.price_only.iat[-1])


def test_secondary_prices_leave_cta_evidence_and_unmatched_rows_untouched(check):
    helper = check.verify_cap_claims
    rows, lookup, prices = _claim_prices(check)
    secondary = lookup.loc[lookup.exchange.eq("NASDAQ"), ["date", "ticker", "exchange"]]
    secondary = secondary.assign(secondary_close=2.5)
    before = helper.price_only(rows, lookup, prices)
    result = helper.price_only(rows, lookup, prices, secondary)
    pd.testing.assert_frame_equal(before, result[before.columns], check_exact=True)
    assert result.secondary_price_only.iloc[:-1].isna().all()
    assert result.secondary_price_only.iloc[-1] == pytest.approx(.2)
    assert result.secondary_gap_bp.iloc[-1] == pytest.approx(2000.)
    assert result.price_only.isna().iloc[-1]
    wrong = prices[["date", "ticker", "exchange"]].assign(secondary_close=3.)
    with pytest.raises(WorkflowError, match="only the Nasdaq"):
        helper.price_only(rows, lookup, prices, pd.concat([secondary, wrong]))
    with pytest.raises(WorkflowError, match="only the Nasdaq"):
        helper.price_only(rows, lookup, prices, secondary.iloc[:0])


def test_secondary_delivery_requires_the_correct_first_session_and_class(check):
    rows, lookup, prices = _claim_prices(check)
    rows = rows.loc[rows.symbol.eq("A")].assign(delivery_listing_price=np.nan, delivery_exchange="NASDAQ")
    lookup = lookup.loc[lookup.row.isin(rows.index)].copy()
    lookup.loc[lookup.ticker.eq("NEW"), "exchange"] = "NASDAQ"
    secondary = prices.loc[prices.ticker.eq("NEW")].rename(columns={"listing_price": "secondary_close"})
    secondary["exchange"] = "NASDAQ"
    prices = prices.loc[prices.ticker.eq("A")]
    result = check.verify_cap_claims.price_only(rows, lookup, prices, secondary)
    assert result.price_only.isna().all()
    assert result.secondary_entry_usd.tolist() == [10., 10.]
    assert result.secondary_end_usd.tolist() == [11., 12.]
    with pytest.raises(WorkflowError, match="first mark"):
        check.verify_cap_claims.price_only(rows.assign(successor_price=15.99), lookup, prices, secondary)
    with pytest.raises(WorkflowError, match="only the Nasdaq"):
        check.verify_cap_claims.price_only(rows, lookup, prices, secondary.assign(ticker="OTHER"))


def test_secondary_sources_require_target_dates_and_traded_successor_quotes(check):
    lookup = pd.DataFrame({
        "role": ["old", "final", "final"], "exchange": ["NASDAQ", "NASDAQ", "NYSE"],
        "date": ["2019-06-26", "2019-07-03", "2019-07-03"], "ticker": ["LION", "ABCB", "Z"],
    })
    exits = pd.DataFrame({
        "last_ticker": ["BIVV"], "last_trade": pd.to_datetime(["2018-03-08"]),
        "last_exchange": ["NASDAQ"], "max_held": [1], "last_price": [104.98],
    })
    targets = pd.DataFrame({
        "date": ["2019-06-26", "2018-03-08"], "ticker": ["LION", "BIVV"], "close": [30.56, 104.98],
    })
    vendor = pd.DataFrame({
        "date": pd.to_datetime(["2019-07-03"]), "symbol": ["ABCB"], "volume": [10], "dollars": [39.040001],
    })
    source = check.verify_cap_claims.secondary_quotes
    result = source(lookup, exits, targets, vendor)
    assert result.set_index("ticker").secondary_close.to_dict() == {"LION": 30.56, "ABCB": 39.04, "BIVV": 104.98}
    for bad in [targets.iloc[:1], targets.assign(date="2019-06-27"), pd.concat([targets, targets])]:
        with pytest.raises(WorkflowError, match="coverage"):
            source(lookup, exits, bad, vendor)
    with pytest.raises(WorkflowError, match="held exit"):
        source(lookup, exits.assign(last_price=100.), targets, vendor)
    with pytest.raises(WorkflowError, match="traded secondary"):
        source(lookup, exits, targets, vendor.assign(volume=0))
    with pytest.raises(WorkflowError, match="Invalid secondary"):
        source(lookup, exits, targets, vendor.assign(dollars=-1.))


def test_contract_evidence_requires_all_quoted_endpoints_and_delivery_day_agreement(check):
    rows, lookup, prices = _claim_prices(check)
    with pytest.raises(WorkflowError, match="listing prices"):
        check.verify_cap_claims.price_only(rows, lookup, prices.iloc[:-1])
    prices.loc[2, "listing_price"] = 15.99
    with pytest.raises(WorkflowError, match="first mark"):
        check.verify_cap_claims.price_only(rows, lookup, prices)


def test_closing_review_unites_held_and_ranked_exits_and_allows_weekends_and_later_filings(check):
    claims = pd.DataFrame({"symbol": ["A", "C"], "joint_coefficient": [.01, 0.]})
    friday, sunday, monday, tuesday = pd.to_datetime(["2019-08-02", "2019-08-04", "2019-08-05", "2019-08-06"])
    exits = pd.DataFrame({
        "symbol": ["A", "B"], "max_held": [0, 1], "cik": ["0000000001", "0000000002"],
        "last_trade": friday, "first_unquoted": monday, "date": [sunday, friday],
        "cash": [0., 25.], "shares": [.5, 0.], "delivery_ticker": ["NEW", None],
    })
    disclosures = pd.DataFrame({
        "symbol": ["B", "A"], "closed": [friday, sunday], "reported": tuesday,
        "cash": [25., 0.], "shares": [0., .5], "ticker": [None, "NEW"],
        "source": [f"https://www.sec.gov/Archives/edgar/data/{issuer}/000000001919000001/d8k.htm"
                   for issuer in [2, 1]],
    })
    compare = check.verify_cap_claims.closing_terms
    compare(claims, exits, disclosures)
    for omitted in (0, 1):
        with pytest.raises(WorkflowError, match="coverage"):
            compare(claims, exits, disclosures.drop(omitted))
    for field, value in [
        ("cash", 1.), ("shares", .51), ("ticker", "OLD"), ("closed", monday), ("reported", friday),
        ("source", disclosures.source.iat[0]), ("source", "https://example.org/wrong.htm"),
    ]:
        wrong = disclosures.copy()
        wrong.loc[1, field] = value
        with pytest.raises(WorkflowError, match="disclosure differs"):
            compare(claims, exits, wrong)
