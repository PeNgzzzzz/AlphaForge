"""Nominal-price and calendar safeguards for the two paired perturbations."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.data._validation import DataValidationError
from alphaforge.data.cap_source_check import mark_transition, price_variant
from alphaforge.data.cap_source_events import event_prices, gap_evidence


def _prices():
    dates = pd.bdate_range("2019-01-02", periods=9)
    history = pd.DataFrame({
        "symbol": "A", "date": dates.delete(4), "raw_close": 1.,
        "level": [100., 50.12342549, 51., 52., 53., 54., 55., 56.],
    })
    history["close"] = history.level.round(6)
    other = pd.DataFrame({
        "symbol": "A", "date": dates, "volume": [10, 10, 0, 10, 10, 10, 10, 10, 10],
        "dollars": [1.005, 1.01, 1.003, 1.004, 1.005, 1.003, 1.014, 1.006, 1.0],
    })
    return history, other, dates


def _compare(history, other, dates):
    return price_variant(history, other, dates, relative_tolerance=.01, absolute_usd=.01)


def test_unrounded_levels_and_two_overlaps_never_manufacture_a_trade():
    history, other, dates = _prices()
    original = history.copy()
    adjusted, audit = _compare(history, other.iloc[::-1], dates)
    assert audit.status.tolist() == [
        "no_prior_session", "replaced", "zero_volume", "prior_failed", "no_prior_session",
        "outside_band", "prior_failed", "identical",
    ]
    assert adjusted.at[1, "raw_close"] == 1.01
    assert adjusted.at[1, "level"] == history.at[1, "level"] * 1.01
    assert adjusted.at[1, "close"] == round(history.at[1, "level"] * 1.01, 6)
    assert adjusted.at[1, "close"] != round(history.at[1, "close"] * 1.01, 6)
    pd.testing.assert_frame_equal(history, original)
    pd.testing.assert_frame_equal(adjusted.drop(index=1), history.drop(index=1))
    assert dates[4] not in set(adjusted.date)


def test_prior_copy_is_diagnostic_only_and_excludes_a_half_cent_boundary():
    history, other, dates = _prices()
    history = history.iloc[:3].copy()
    history["raw_close"] = [1.13, 1.135, 1.144]
    other = other.iloc[:3].copy()
    other["dollars"] = [1.13, 1.13, 1.135]
    other["volume"] = 3
    revised, audit = _compare(history, other, dates)
    assert audit.prior_copy.tolist() == [False, False, True]
    assert revised.raw_close.tolist() == [1.13, 1.13, 1.135]


def test_integer_prices_can_be_revalued_and_null_extension_values_fail_at_input():
    dates = pd.bdate_range("2019-01-02", periods=3)
    original = pd.DataFrame({"symbol": "X", "date": dates, "raw_close": 39, "level": 100, "close": 100})
    quotes = pd.DataFrame({"symbol": "X", "date": dates[:2], "dollars": [39., 39.1], "volume": 1})
    quotes["volume"] = quotes.volume.astype("Int64")
    revised, audit = _compare(original, quotes, dates)
    assert revised.raw_close.tolist() == [39., 39.1, 39.]
    assert audit.status.tolist() == ["no_prior_session", "replaced", "absent"]
    assert original.raw_close.eq(39).all()
    quotes.loc[0, "volume"] = pd.NA
    with pytest.raises(DataValidationError, match="price comparison"):
        _compare(original, quotes, dates)


def test_later_prices_and_another_share_class_are_not_anchors():
    history, other, dates = _prices()
    history.loc[1, "raw_close"] = 1.01
    other.loc[1, "dollars"] = 1.
    other.loc[2:, "symbol"] = "A-B"
    full, audit = _compare(history, other, dates)
    truncated, _ = _compare(history.iloc[:2], other.iloc[:2], dates[:2])
    pd.testing.assert_frame_equal(full.iloc[:2], truncated)
    assert audit.prior_copy.sum() == 1 and audit.prior_copy.iloc[1]
    assert audit.status.iloc[1] == "replaced" and audit.status.iloc[2:].eq("absent").all()


@pytest.mark.parametrize("problem", ["duplicate", "negative_volume", "fractional", "nan", "off_grid", "units"])
def test_invalid_price_records_fail(problem):
    history, other, dates = _prices()
    if problem == "duplicate":
        other = pd.concat([other, other.head(1)])
    elif problem == "negative_volume":
        other.loc[0, "volume"] = -1
    elif problem == "fractional":
        other["volume"] = .5
    elif problem == "nan":
        other.loc[0, "dollars"] = np.nan
    elif problem == "off_grid":
        other.loc[0, "date"] = dates[0] - pd.Timedelta(1, unit="D")
    else:
        history.loc[1, "close"] += .01
    with pytest.raises(DataValidationError):
        _compare(history, other, dates)


def _transition():
    days = pd.bdate_range("2019-09-19", periods=10)
    history = pd.DataFrame({
        "date": days[:6], "symbol": "A", "raw_close": [.24, .23, .22, .21, .17, .1501],
        "level": [100., 96., 92., 88., 78., 62.48000041], "close": [100., 96., 92., 88., 78., 62.48],
    })
    observations = pd.DataFrame({
        "date": days[5:9], "settlement": days[6:], "trade_symbol": ["A", "AX", "AX", "AX"],
        "ftd_symbol": ["A", "A", "AX", "AX"], "cusip": "000001234",
        "feed": ["CNMS", "FORF", "FORF", "FORF"], "same_basis": True,
        "reported_volume": [8, 60, 40, 20], "previous_close": [.15, .09, .13, .21],
    })
    scored = pd.DataFrame({
        "decision_date": days[:4], "symbol": ["A", "A", "A", "B"], "tier": 2,
        "entry_date": days[1:5], "end_date": days[6:], "outcome": np.nan,
        "missing_entry": False, "missing_end": True, "rolling": [-2., 1., 3., 0.],
    }).set_index(["decision_date", "symbol"])
    return scored, history, days, observations


def _apply(scored, history, days, observations):
    return mark_transition(
        scored, history, days, observations, symbol="A", successor="AX", cusip="000001234", half_cent=.005,
    )


def test_otc_bridge_changes_only_missing_end_labels_with_a_shared_cusip():
    inputs = _transition()
    scored, history, _, _ = inputs
    saved = [scored.copy(), history.copy()]
    after, prices = _apply(*inputs)
    assert prices.dollars.tolist() == [.09, .13, .21]
    expected = ((62.48000041 / .1501) * np.array([.09, .13, .21])).round(6) / [96., 92., 88.] - 1
    np.testing.assert_array_equal(after.outcome.iloc[:3], expected)
    assert prices.low.lt(prices["return"]).all() and prices.high.gt(prices["return"]).all()
    assert after.missing_end.tolist() == [False, False, False, True] and pd.isna(after.outcome.iloc[3])
    fields = ["tier", "entry_date", "end_date", "missing_entry", "rolling"]
    pd.testing.assert_frame_equal(after[fields], scored[fields])
    pd.testing.assert_frame_equal(scored, saved[0])
    pd.testing.assert_frame_equal(history, saved[1])


@pytest.mark.parametrize(("column", "value"), [
    ("trade_symbol", "A"), ("ftd_symbol", "B"), ("cusip", "000002345"), ("reported_volume", 0),
    ("previous_close", np.nan), ("feed", "CNMS"), ("same_basis", False), ("settlement", pd.NaT),
])
def test_otc_rows_need_identity_volume_basis_and_next_settlement(column, value):
    scored, history, days, observations = _transition()
    observations.loc[1, column] = value
    with pytest.raises(DataValidationError):
        _apply(scored, history, days, observations)


@pytest.mark.parametrize("problem", ["earlier", "already_marked", "entry_gap", "stale", "missing_day", "no_overlap"])
def test_endpoint_stress_rejects_shifted_marks_missing_entries_and_overwrites(problem):
    scored, history, days, observations = _transition()
    if problem == "earlier":
        scored.iloc[0, scored.columns.get_loc("end_date")] = days[5]
    elif problem == "already_marked":
        scored.iloc[0, scored.columns.get_loc("outcome")] = 0.
    elif problem == "entry_gap":
        scored.iloc[0, scored.columns.get_loc("missing_entry")] = True
    elif problem == "stale":
        observations.loc[0, "previous_close"] = .21
    elif problem == "missing_day":
        observations = observations.drop(index=2)
    else:
        history = history.iloc[:-1]
    with pytest.raises(DataValidationError):
        _apply(scored, history, days, observations)


def _event():
    days = pd.bdate_range("2019-07-30", periods=3)
    events = pd.DataFrame({
        "symbol": ["A"], "first_unquoted": [days[1]], "last_trade": [days[0]],
        "last_price": [20.], "successor_price": [42.], "terminal_return": [.05],
    })
    terms = pd.DataFrame({
        "symbol": ["A"], "first_unquoted": [days[1]], "cash": [0.],
        "shares": [.5], "successor": ["B"], "source": ["first"],
    })
    contracts = pd.DataFrame({
        "symbol": ["A"], "checked_cash": [0.], "checked_shares": [.5],
        "checked_successor": ["B"], "corroboration": ["second"],
    })
    quotes = pd.DataFrame({
        "target": "A", "kind": ["last", "delivery", "delivery"], "symbol": ["A", "B", "B"],
        "date": days[[0, 1, 1]], "settlement": days[[1, 2, 2]], "ftd_symbol": ["A", "B", "A"],
        "cusip": ["999999999", "000000001", "999999999"],
        "previous_close": [41., 41., 42.], "identity": ["reused", "stale_name", "renamed"],
    })
    audit = pd.DataFrame({
        "date": days[:2], "symbol": ["A", "B"], "raw_close": [20., 42.], "dollars": [20., 42.],
        "volume": 10, "status": "identical",
    })
    return events, terms, contracts, quotes, audit


def test_same_ticker_cannot_supply_a_previous_issue_or_stale_delivery():
    args = _event()
    matched, legs = event_prices(*args, half_cent=.005)
    assert matched.nscc_return.isna().all()
    assert matched.nscc_delivery.item() == 42.
    assert legs.within_half_cent.sum() == 1
    args[3].loc[0, ["cusip", "previous_close", "identity"]] = ["123456789", 20., "same"]
    matched, _ = event_prices(*args, half_cent=.005)
    assert matched.nscc_return.item() == pytest.approx(.05)
    args[2].loc[0, "checked_shares"] = .51
    with pytest.raises(DataValidationError, match="contractual"):
        event_prices(*args, half_cent=.005)


@pytest.mark.parametrize("problem", ["silent_absence", "ambiguous_leg", "wrong_name", "no_source"])
def test_event_checks_reject_inconsistent_secondary_evidence(problem):
    args = _event()
    quotes = args[3]
    if problem == "silent_absence":
        quotes.loc[0, "identity"] = "absent"
    elif problem == "ambiguous_leg":
        quotes.loc[1, ["identity", "ftd_symbol", "cusip", "previous_close"]] = ["absent", None, None, np.nan]
    elif problem == "wrong_name":
        quotes.loc[2, "ftd_symbol"] = "B"
    else:
        args[2].loc[0, "corroboration"] = None
    with pytest.raises(DataValidationError):
        event_prices(*args, half_cent=.005)


def test_volume_and_the_previous_close_field_do_not_reopen_a_halted_listing():
    days = pd.bdate_range("2019-10-28", periods=3)
    gaps = pd.DataFrame({"symbol": ["A"], "first_missing": [days[1]]})
    observations = pd.DataFrame({
        "gap_symbol": ["A"], "trade_symbol": ["A"], "date": [days[1]], "settlement": [days[2]],
        "reported_volume": [np.nan], "previous_close": [13.33],
    })
    halts = pd.DataFrame({"symbol": ["A"], "halt_date": [days[1]], "resume_date": [days[2]]})
    prices = pd.DataFrame({"symbol": ["A"], "date": [days[1]], "volume": [10], "dollars": [13.33]})
    missing = pd.DataFrame({"symbol": ["A", "A"]})
    book = pd.DataFrame({"symbol": ["A"], "residual": [0.], "remaining": [0], "pending": [0]})
    result = gap_evidence(gaps, observations, halts, prices, missing, book, days)
    assert result.volume.item() == 10 and result.missing_returns.item() == 2
    assert result.resume_date.item() == days[2]
    book["pending"] = 1
    with pytest.raises(DataValidationError, match="exposure"):
        gap_evidence(gaps, observations, halts, prices, missing, book, days)
