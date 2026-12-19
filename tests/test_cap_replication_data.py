"""Protect the historical calendar, traded prices and separately valued claims."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli import cap_replication as annual
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_universe import Universe
from alphaforge.data import cap_replication as archive
from alphaforge.data._validation import DataValidationError

DATES = pd.bdate_range("2019-01-02", periods=9).astype("datetime64[ns]")


def test_same_day_transfers_and_opening_replacement_are_atomic():
    opening = pd.DataFrame({"symbol": ["A", "B"], "index_name": ["SP500", "SP400"]})
    changes = pd.DataFrame({
        "symbol": ["C", "A", "B", "B"], "index_name": ["SP500", "SP500", "SP500", "SP400"],
        "is_member": [True, False, True, False], "effective_date": DATES[[0, 0, 3, 3]],
    })
    actual = archive.effective_memberships(opening, changes, DATES)
    assert not actual.symbol.eq("A").any()
    assert actual.loc[actual.effective_date.eq(DATES[0]), "symbol"].to_list() == ["B", "C"]
    assert actual.loc[actual.symbol.eq("B"), "is_member"].to_list() == [True, False, True]
    for bad in [changes.iloc[:3], pd.concat([changes, changes.iloc[:1]]),
                changes.assign(effective_date=DATES[0] - pd.Timedelta(1, unit="D"))]:
        with pytest.raises(DataValidationError):
            archive.effective_memberships(opening, bad, DATES)


def _inputs():
    def security(identifier, prices):
        return pd.DataFrame({
            "permno": identifier, "date": DATES[:len(prices)], "price": prices,
            "daily_return": [np.nan] + [.01] * (len(prices) - 1),
        })

    data = pd.concat([
        security(1, [9, 10, 10, 10]), security(2, [20, 20, 20, 20, 21, 22, 22, 21, 20]),
        security(3, [20, 21, -20, 22, 22, 22, 23, 24, 25]),
    ], ignore_index=True)
    return dict(
        market=data, identifiers=pd.Series(["OLD", "NEW", "HALT"], index=[1, 2, 3]), dates=DATES,
        terms=pd.DataFrame([{
            "symbol": "OLD", "cash": 5., "successor": "NEW", "shares": .25, "first_unquoted": DATES[4],
        }]),
        gaps=pd.DataFrame([{"symbol": "HALT", "first_missing": DATES[2], "through": DATES[2]}]),
        evidence=pd.DataFrame(columns=["symbol", "date"]), first_quotes={}, supplements={},
    )


def test_nominal_settlement_and_total_returns_have_separate_units_and_lifetimes():
    history, terms = archive.traded_levels(**_inputs())
    live = history.pivot(index="date", columns="symbol", values="close")
    labels = archive.outcome_levels(history, terms, DATES)
    assert live.loc[DATES[4]:, "OLD"].isna().all()
    assert np.isnan(labels.at[DATES[2], "HALT"])
    assert live.at[DATES[3], "HALT"] == pytest.approx(102.01)
    assert live.at[DATES[3], "OLD"] == pytest.approx(103.0301)
    for day in (4, 5, 8):
        expected = 103.0301 / 10 * (5 + .25 * 21 * 1.01 ** (day - 4))
        assert labels.at[DATES[day], "OLD"] == round(expected, 6)
    with pytest.raises(DataValidationError, match="Unpriced"):
        archive.outcome_levels(history.loc[~(history.date.eq(DATES[4]) & history.symbol.eq("NEW"))], terms, DATES)


@pytest.mark.parametrize("defect", ["midpoint", "resurrection", "extra_gap", "negative_growth", "missing_ret", "id"])
def test_undeclared_or_malformed_quote_history_fails(defect):
    args = _inputs()
    data = args["market"]
    if defect == "midpoint":
        args["gaps"] = args["gaps"].iloc[:0]
    if defect == "resurrection":
        args["market"] = pd.concat([data, data.iloc[:1].assign(date=DATES[-1])])
    if defect == "extra_gap":
        args["market"] = data.drop(1)
    if defect == "negative_growth":
        data.loc[1, "daily_return"] = -1.
    if defect == "missing_ret":
        data.loc[1, "daily_return"] = np.nan
    if defect == "id":
        args["identifiers"].iloc[-1] = "OLD"
    with pytest.raises(DataValidationError):
        archive.traded_levels(**args)


def test_otc_supplement_requires_overlap_and_positive_volume_and_no_existing_quote():
    prices = pd.DataFrame({"A": [10., np.nan, np.nan, np.nan, 14.]}, index=DATES[:5])
    returns = prices * np.nan
    quotes = pd.DataFrame({
        "date": DATES[:4], "symbol": "A", "close": [10., 11., 12., 13.], "volume": [10, 2, 0, 2],
    })
    spec = {"A": {"first": DATES[1], "last": DATES[3]}}
    with pytest.raises(DataValidationError, match="basis"):
        archive._overlay(prices.copy(), returns.copy(), quotes.assign(close=9.), spec)
    archive._overlay(prices, returns, quotes, spec)
    assert prices.A.iloc[1] == 11 and np.isnan(prices.A.iloc[2]) and np.isnan(returns.A.iloc[2])
    assert returns.A.iloc[3] == pytest.approx(13 / 11 - 1)
    assert returns.A.iloc[4] == pytest.approx(14 / 13 - 1)
    with pytest.raises(DataValidationError, match="basis"):
        archive._overlay(prices, returns, quotes, spec)


def test_a_halt_can_remove_either_endpoint_but_never_move_it_or_change_a_seat():
    history, terms = archive.traded_levels(**_inputs())
    labels = archive.outcome_levels(history, terms, DATES)
    live = history.pivot(index="date", columns="symbol", values="close")
    universe = Universe(live, live.notna(), live.notna(), pd.DataFrame())
    cohort = annual.evaluate_support(universe, labels, DATES[:2], tier=2, delay=1, horizon=1)
    halt = cohort.xs("HALT", level="symbol")
    assert halt.missing_entry.tolist() == [False, True]
    assert halt.missing_end.tolist() == [True, False] and halt.outcome.isna().all()
    assert len(cohort) == 6
    with pytest.raises(WorkflowError, match="boundary"):
        annual.evaluate_support(universe, labels, DATES[-2:], tier=2, delay=1, horizon=1)


@pytest.mark.parametrize("field", ["target_weight", "execution_horizon_remaining_periods", "post_return_weight"])
def test_no_missing_price_waiver_for_pending_signals_plans_or_dust(field):
    inventory = pd.DataFrame({
        "symbol": "HALT", "date": DATES[:2], "parameter_value": 5, "target_weight": 0.,
        "execution_horizon_remaining_periods": 0, "post_return_weight": 0.,
    })
    gaps = _inputs()["gaps"]
    checks = annual.verify_empty_gaps(inventory, gaps, DATES, delay=2)
    assert checks[["pending", "remaining", "residual"]].eq(0).all().all()
    inventory.loc[0 if field == "target_weight" else 1, field] = 1 if "remaining" in field else 1e-14
    with pytest.raises(WorkflowError, match="HALT"):
        annual.verify_empty_gaps(inventory, gaps, DATES, delay=2)
