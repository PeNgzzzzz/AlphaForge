"""Nominal dollars, total-return factors and dated distributions have different roles."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.data import cap_returns as returns
from alphaforge.data._validation import DataValidationError


def _sample():
    dates = pd.bdate_range("2019-02-08", periods=7)
    history = pd.DataFrame({"symbol": "A", "date": dates, "raw_close": 10., "level": 100., "close": 100.})
    vendor = history[["symbol", "date"]].assign(
        dollars=[10., 10., 10.05, 10., 10., 10., 10.], volume=50,
        adjusted=[5., 5., 5.2, 5.2, 7., 8., 8.],
    )
    return dates, history, vendor


def _replay(dates, history, vendor, **excluded):
    return returns.vendor_histories(
        history, vendor, dates, excluded=excluded, relative_tolerance=.01, absolute_usd=.01,
    )


def test_vendor_gross_applies_only_between_admitted_adjacent_sessions_without_changing_dollars():
    dates, history, vendor = _sample()
    vendor.loc[4, "volume"] = 0
    nominal, total, audit = _replay(dates, history, vendor)
    assert audit.return_status.tolist() == [
        "base", "previous_excluded", "adjusted", "adjusted", "current_excluded", "current_excluded",
        "previous_excluded",
    ]
    assert audit.status.iloc[4:6].to_list() == ["zero_volume", "prior_failed"]
    np.testing.assert_allclose(nominal.level, [100, 100, 100.5, 100, 100, 100, 100])
    np.testing.assert_allclose(total.level, [100, 100, 104, 104, 104, 104, 104])
    pd.testing.assert_series_equal(nominal.raw_close, total.raw_close)
    assert audit.vendor_return.notna().sum() == 2
    assert history.level.eq(100).all()


def test_no_forward_anchor_bridge_across_a_missing_session_or_adjacent_symbol():
    dates, history, vendor = _sample()
    history = pd.concat([history.drop(index=3), history.assign(symbol="B")], ignore_index=True)
    vendor = pd.concat([vendor, vendor.assign(symbol="B", adjusted=8.)])
    _, total, audit = _replay(dates, history, vendor)
    assert audit.return_status.iloc[3:6].tolist() == ["session_gap", "previous_excluded", "adjusted"]
    assert pd.isna(audit.loc[3, "vendor_return"]) and pd.isna(audit.loc[3, "parent_return"])
    # The last traded 10.05 reverts to 10 after the hole, without a new adjusted ratio.
    assert total.level.iloc[2] == pytest.approx(104)
    np.testing.assert_allclose(total.level.iloc[3:6], 104 * 10 / 10.05)
    np.testing.assert_allclose(total.loc[total.symbol.eq("B"), "level"], 100)
    later = vendor.copy()
    later.loc[later.date.ge(dates[4]), "adjusted"] *= 3
    _, changed, _ = _replay(dates, history, later)
    pd.testing.assert_frame_equal(changed.loc[changed.date.lt(dates[4])], total.loc[total.date.lt(dates[4])])


def test_unsupported_tickers_blank_prices_and_same_feed_supplements_remain_in_panel():
    dates, history, vendor = _sample()
    extra = [history.assign(symbol=name) for name in ["B", "C", "D"]]
    rows = pd.concat([history, *extra], ignore_index=True)
    quotes = pd.concat([vendor, vendor.assign(symbol="B"), vendor.assign(symbol="C")], ignore_index=True)
    quotes.loc[2, ["dollars", "adjusted", "volume"]] = np.nan
    nominal, total, audit = _replay(dates, rows, quotes, B="reused_symbol", C="shared_source")
    assert audit.status.iloc[2] == "vendor_blank"
    assert audit.status.iloc[3] == "prior_failed"
    assert audit.groupby("symbol").status.first().to_dict() == {
        "A": "no_prior_session", "B": "reused_symbol", "C": "shared_source", "D": "absent",
    }
    assert len(total) == len(rows)
    pd.testing.assert_frame_equal(nominal.iloc[7:], rows.iloc[7:])
    pd.testing.assert_frame_equal(total.iloc[7:], rows.iloc[7:])


@pytest.mark.parametrize("problem", ["duplicate", "nonfinite", "zero", "partial", "off_calendar"])
def test_reject_corrupt_vendor_rows(problem):
    dates, history, vendor = _sample()
    if problem == "duplicate":
        vendor = pd.concat([vendor, vendor.iloc[[2]]])
    elif problem == "off_calendar":
        vendor.loc[3, "date"] = pd.Timestamp("2019-01-01")
    else:
        vendor.loc[2, "adjusted"] = {"nonfinite": np.inf, "zero": 0., "partial": np.nan}[problem]
    with pytest.raises(DataValidationError):
        _replay(dates, history, vendor)


def test_restore_a_single_observation_preserves_adjustment_and_neighbours():
    dates, history, vendor = _sample()
    other, total, _ = _replay(dates, history, vendor)
    revised = returns.swap_observations(other, history, dates[2], ["A"])
    pd.testing.assert_frame_equal(revised, history)
    assert other.raw_close.iloc[2] == 10.05
    for donor, symbols in [(history, ["A", "A"]), (history, ["B"]), (total, ["A"]), (history.iloc[::-1], ["A"])]:
        with pytest.raises(DataValidationError):
            returns.swap_observations(other, donor, dates[2], symbols)


def test_listing_price_replacement_requires_same_admitted_copy_and_traded_primary_venue():
    dates, history, _ = _sample()
    check = pd.DataFrame([{
        "symbol": "A", "date": dates[3], "listing_price": 9.99, "listing_volume": 27, "dollars": 10.,
        "exchange": "NYSE", "listing_venue": "NYSE", "status": "replaced", "prior_copy": True,
        "consolidated_price": 10.02,
    }])
    restored = returns.reprice_copies(history, check)
    assert restored.loc[3, "close"] == 99.9 and restored.loc[3, "raw_close"] == 9.99
    pd.testing.assert_frame_equal(history.drop(index=3), restored.drop(index=3))
    for values in [
        {"listing_volume": 0}, {"listing_price": np.nan}, {"listing_venue": "BATS"}, {"dollars": 10.1},
        {"prior_copy": False}, {"status": "outside_band"}, {"exchange": "NASDAQ", "listing_venue": "NASDAQ"},
    ]:
        with pytest.raises(DataValidationError):
            returns.reprice_copies(history, check.assign(**values))


def _action():
    dates, history, vendor = _sample()
    vendor["adjusted"] = [1., 1., .7, .7, .7, .7, .7]
    _, total, audit = _replay(dates, history, vendor)
    actions = pd.DataFrame([{
        "symbol": "A", "date": dates[2], "previous": dates[1], "cash": .5, "stock": .1,
        "other": "A/P", "quantity": .2, "source": "https://example.org/filing",
    }])
    tape = pd.DataFrame({
        "symbol": ["A", "A", "A/P"], "date": dates[[1, 2, 2]], "exchange": "NYSE",
        "listing_price": [10., 8., 5.],
    })
    return total, audit, actions, tape, dates


def test_cash_stock_and_second_class_pay_once_on_the_reviewed_date():
    total, audit, actions, tape, dates = _action()
    revised, review = returns.review_actions(total, audit, actions, tape, dates, threshold=.01)
    assert review.reviewed_return.item() == pytest.approx(.03)
    assert review.other_value.item() == 1.
    np.testing.assert_allclose(revised.level, [100, 100, 103, 103, 103, 103, 103])
    pd.testing.assert_series_equal(total.raw_close, revised.raw_close)
    np.testing.assert_allclose(total.level.iloc[2:], 70)


def test_only_explicit_nasdaq_pairs_use_nominal_vendor_prices_without_a_tape():
    total, audit, actions, tape, dates = _action()
    actions = actions.assign(other=None, quantity=0., stock=0.)
    tape = tape.iloc[:2].assign(exchange="NASDAQ", listing_price=np.nan)
    _, rows = returns.review_actions(total, audit, actions, tape, dates, threshold=.01)
    assert rows.reviewed_return.item() == pytest.approx(.055)
    with pytest.raises(DataValidationError):
        returns.review_actions(total, audit, actions, tape.assign(exchange="NYSE"), dates, threshold=.01)


@pytest.mark.parametrize("error", ["leg", "prior", "extra", "missing", "timing", "venue", "terms"])
def test_review_rejects_ambiguous_legs_and_selective_coverage(error):
    total, audit, actions, tape, dates = _action()
    if error == "leg":
        tape = tape.iloc[:2]
    if error == "prior":
        actions = actions.assign(previous=dates[0])
    if error == "extra":
        actions = pd.concat([actions, actions.assign(symbol="B")])
    if error == "missing":
        actions = actions.iloc[:0]
    if error == "timing":
        tape.loc[2, "date"] = dates[3]
    if error == "venue":
        tape.loc[0, "exchange"] = "NASDAQ"
    if error == "terms":
        actions = actions.assign(quantity=-1)
    with pytest.raises(DataValidationError):
        returns.review_actions(total, audit, actions, tape, dates, threshold=.01)
