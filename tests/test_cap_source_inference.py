"""Coverage, as-of comparisons and signed sensitivity algebra."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import cap_source_check as check
from alphaforge.analytics.performance import AnalyticsError


def _funds():
    dates = pd.bdate_range("2019-06-03", periods=6)
    reports = pd.DataFrame({
        "report": ["first", "second"], "pool": "sp400", "manager": "Index fund",
        "as_of": dates[[2, 4]], "period_end": [dates[2], dates[4] + pd.Timedelta(2, unit="D")],
        "filed": pd.Timestamp("2019-09-03"), "rows": 2,
    })
    rows = pd.DataFrame(
        {"first": [np.nan, 16, 32], "second": [np.nan, 17, 52]}, index=["A", "B", "D"],
    )
    events = pd.DataFrame({
        "symbol": ["A", "B", "A", "D"], "index_name": "SP400",
        "effective_date": dates[[0, 0, 3, 3]], "is_member": [True, True, False, True],
    })
    opening = events.loc[:1, ["symbol", "index_name"]]
    decisions = pd.DataFrame({
        "decision_date": dates[[3, 3, 5]], "symbol": ["A", "D", "D"], "tier": [1, 2, 1],
    }).set_index(["decision_date", "symbol"])
    return reports, rows, opening, events, dates, decisions


def _compare(args):
    return check.compare_holdings(
        *args, tiers=["sp500", "sp400", "sp600"], opening_date=pd.Timestamp("2018-12-31"),
    )


def test_transfer_is_effective_before_lag_and_a_late_filing_cannot_grant_a_seat():
    args = _funds()
    original = args[-1].copy()
    counts, differences = _compare(args)
    assert counts.shared.tolist() == [1, 2]
    assert differences.symbol.tolist() == ["A", "D"]
    assert differences.lead_sessions.tolist() == [1, 1]
    assert differences.lagged_decision.eq(args[4][3]).all()
    assert differences.seated_on_common_decision.tolist() == [True, False]
    pd.testing.assert_frame_equal(args[-1], original)


@pytest.mark.parametrize("bad", ["duplicate", "fractional", "misdated", "early", "missing", "unpaired"])
def test_unverifiable_snapshot_locators_fail(bad):
    args = _funds()
    reports, rows = args[:2]
    if bad == "duplicate":
        rows.loc["B", "first"] = 32
    elif bad == "fractional":
        rows.loc["B", "first"] = 1.5
    elif bad == "misdated":
        reports.loc[1, "period_end"] = args[4][5]
    elif bad == "early":
        reports.loc[0, "filed"] = reports.as_of[0]
    elif bad == "missing":
        rows.loc["B", "first"] = np.nan
    else:
        reports.loc[0, "report"] = "unknown"
    with pytest.raises(AnalyticsError):
        _compare(args)


def test_bracketing_catches_reentry_and_does_not_imply_any_exact_effective_date():
    reports, rows, _, changes, days, _ = _funds()
    events = changes.iloc[2:].copy()
    events.loc[4] = ["E", "SP400", days[4], True]
    events.loc[5] = ["C", "SP400", days[3], True]
    events.loc[6] = ["C", "SP400", days[4], False]
    events.loc[7] = ["B", "SP400", days[5], False]
    rows.loc["A", "first"] = 7
    actual = check.bracket_changes(reports, rows, events).set_index("symbol")
    assert actual.at["A", "status"] == "both_sides"
    assert actual.at["D", "status"] == "already_aligned"
    assert actual.at["E", "status"] == "unconfirmed"
    assert actual.at["B", "status"] == "open_interval"
    assert actual.loc["C", "status"].eq("multiple_changes").all()
    assert actual.at["E", "after"] == days[4]


def test_exit_exposure_counts_all_dates_and_respects_opening_classifications():
    names = [f"T{i:02d}" for i in range(30)]
    tiers = np.repeat([0, 1, 2], 10)
    classes = pd.DataFrame({"industry": "X", "cap_usd": 5., "band": tiers}, index=names)
    days = pd.bdate_range("2019-01-03", periods=2)
    scores = pd.DataFrame({
        "symbol": [*names, "Z"], "tier": [*tiers, 2], "outcome": .1,
        "rolling": np.arange(31), "sp600": -np.arange(31),
    })
    scores = pd.concat([scores.assign(decision_date=date) for date in days]).set_index(["decision_date", "symbol"])
    selected = pd.DataFrame({"symbol": ["T20", "T00", "Z"], "decision_date": days[0]})
    keys = np.arange(30)[None, :]
    actual = check.ranked_exposure(selected, scores, classes, keys)
    assert actual.in_opening.tolist() == [True, True, False]
    # Two tails of width two change signs between paths, averaged over two dates.
    assert actual.annual_coefficient.tolist() == [.5, -.5, 0.]
    assert actual.annual_contribution.tolist() == [.05, -.05, 0.]
    with pytest.raises(AnalyticsError, match="decision seat"):
        check.ranked_exposure(selected.assign(symbol="outside"), scores, classes, keys)


def test_one_value_per_fund_after_amendments_including_a_short_position():
    original = pd.DataFrame({
        "series_id": ["S1", "S2", "S1"], "cusip": "000001234", "holding_id": [9, 8, 7],
        "accession_number": ["a", "b", "c"], "report_date": pd.Timestamp("2019-09-30"),
        "filing_date": pd.to_datetime(["2019-11-04", "2019-11-03", "2019-12-04"]),
        "balance": [100., -100., 100.], "currency_value": [15.01, -13., 13.],
        "sub_type": ["NPORT-P", "NPORT-P", "NPORT-P/A"],
    })
    latest = check.fund_marks(original.iloc[::-1])
    assert latest.accession_number.tolist() == ["c", "b"]
    assert latest.unit_value.tolist() == [.13, .13]
    with pytest.raises(AnalyticsError):
        check.fund_marks(original.assign(sub_type="NPORT-P"))
    with pytest.raises(AnalyticsError):
        check.fund_marks(original.assign(balance=100.))


def test_fixed_rank_audit_combines_signed_precision_ranges_and_unresolved_endpoints():
    original = pd.Series({"known": .002, "missing": 3})
    missing = pd.DataFrame({
        "decision_date": "2019-09-20", "symbol": ["A", "B", "C"],
        "annual_coefficient": [.1, -.2, -.01],
    })
    marks = missing.iloc[:2, :2].assign(low=[.1, .3], **{"return": [.11, .31]}, high=[.12, .32])
    result = check.fixed_rank_range(original, missing, marks.iloc[::-1], lower=-1., upper=1.)
    assert result["known_after"] == pytest.approx(.002 + .1 * .11 - .2 * .31)
    assert result["rounding_low"] == pytest.approx(.002 + .1 * .10 - .2 * .32)
    assert result["rounding_high"] == pytest.approx(.002 + .1 * .12 - .2 * .30)
    assert result["scenario_low"] == pytest.approx(result["rounding_low"] - .01)
    assert result["scenario_high"] == pytest.approx(result["rounding_high"] + .01)
    unchanged = check.fixed_rank_range(original, missing, marks.iloc[:0], lower=-1., upper=1.)
    assert unchanged["known_after"] == .002
    assert unchanged["scenario_low"] == pytest.approx(.002 - .31)
    with pytest.raises(AnalyticsError, match="outside"):
        check.fixed_rank_range(original, missing, marks.assign(symbol=["A", "Z"]), lower=-1., upper=1.)


def test_four_cases_keep_years_independent_and_compute_paired_nonadditivity():
    target = {"rule": "interaction", "metric": "spread", "contrast": "index_small_minus_large"}
    rows = pd.DataFrame({
        "case": ["marks", "original", "both", "closes"] * 2, "period": ["2018"] * 4 + ["joint"] * 4,
        "difference": [.03, .03, .04, .04, .02, .01, .06, .03],
        "p": .5, "holm": 1., "low": -.08, "high": .09, **target,
    })
    kwargs = dict(target=target, periods=["2018", "joint"])
    effects = check.focal_comparison(rows, **kwargs)
    both = effects.loc[effects.case.eq("both")]
    assert both.change.tolist() == pytest.approx([.01, .05])
    assert both.nonadditivity.tolist() == pytest.approx([0., .02])
    assert effects.loc[~effects.case.eq("both"), "nonadditivity"].isna().all()
    with pytest.raises(AnalyticsError):
        check.focal_comparison(rows.iloc[1:], **kwargs)
    with pytest.raises(AnalyticsError):
        check.focal_comparison(rows.assign(period="2025"), **kwargs)
