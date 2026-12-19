"""Hand calculations for trades at the last real close and delivery at the next mark."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.backtest import (
    BacktestError, build_position_ledger, generate_target_weight_orders, run_daily_backtest,
)
from alphaforge.data._validation import DataValidationError

DATES = pd.bdate_range("2025-06-05", periods=8)


def _quotes(symbol, weights, prices, raw):
    return pd.DataFrame({
        "date": DATES[:len(weights)], "symbol": symbol, "portfolio_weight": weights,
        "open": prices, "high": prices, "low": prices, "close": prices,
        "raw_close": raw, "volume": 500,
    })


def _book(old=.4, new=0.):
    return pd.concat([
        _quotes("OLD", [old] * 3, 100., 50.),
        _quotes("NEW", [new] * 2 + [0.] * 6, [100.] * 3 + [125.] + [150.] * 4,
                [10.] * 3 + [12.5] + [15.] * 4),
    ], ignore_index=True)


def _terms(cash=55., shares=0.):
    return pd.DataFrame([{
        "symbol": "OLD", "first_unquoted": DATES[3], "cash": cash,
        "shares": shares, "successor": "NEW" if shares else None,
    }])


def _replay(frame, terms, **kwargs):
    daily, panel = run_daily_backtest(
        frame, settlements=terms, fill_timing="next_close", return_panel=True, **kwargs,
    )
    return daily, panel.set_index(["date", "symbol"])


@pytest.mark.parametrize("weight", [.4, 6.56e-14])
def test_cash_recognizes_every_nonzero_holding_once_without_a_trade(weight):
    frame = _book(old=weight)
    daily, rows = _replay(frame, _terms(), commission_bps=1., slippage_bps=2.)
    old = rows.loc[DATES[3], "OLD"]
    assert old.is_settlement and old[["open", "high", "low", "close", "volume", "raw_close"]].isna().all()
    assert old.asset_return == pytest.approx(.1)
    assert old.previous_effective_weight == old.executed_weight == weight
    assert old.post_return_weight == old.weight_change == old.transaction_cost_contribution == 0
    assert old.cash_received_weight == pytest.approx(weight * 1.1 / (1 + weight * .1), rel=1e-14, abs=0)
    assert old.cancelled_signal_count == 1
    assert (DATES[4], "OLD") not in rows.index
    assert daily.gross_return[3] == pytest.approx(.1 * weight, rel=1e-14, abs=0)
    assert daily.turnover.sum() == weight
    assert daily.transaction_cost.sum() == pytest.approx(.0003 * weight, rel=1e-14, abs=0)
    assert daily.net_nav.iloc[-1] == pytest.approx((1 - .0003 * weight) * (1 + .1 * weight))
    assert daily.gross_exposure.iloc[4:].eq(0).all()


@pytest.mark.parametrize("cash", [0., 5.])
def test_delivery_merges_positions_after_both_returns_and_respects_spent_budget(cash):
    frame = _book(new=.2)
    terms = _terms(cash, 4.)
    daily, rows = _replay(frame, terms, turnover_budget=.6, commission_bps=3.)
    old, new = rows.loc[DATES[3], "OLD"], rows.loc[DATES[3], "NEW"]
    growth = 1 + .2 * .25 + .4 * cash / 50
    assert old.settlement_successor == "NEW" and old.post_return_weight == 0
    assert new.gross_return_contribution == pytest.approx(.2 * .25)
    assert old.stock_delivered_weight == new.stock_received_weight == pytest.approx(.4 / growth)
    assert old.cash_received_weight == pytest.approx(.4 * cash / 50 / growth)
    assert daily.gross_return[3] == pytest.approx(growth - 1)
    assert new.post_return_weight == pytest.approx(.65 / growth)
    assert rows.loc[(DATES[4], "NEW"), "previous_effective_weight"] == new.post_return_weight
    assert daily.gross_return[4] == pytest.approx(.2 * .65 / growth)
    assert daily.turnover[3:].eq(0).all() and daily.transaction_cost[3:].eq(0).all()
    assert daily.turnover_budget_remaining_after[3:].eq(0).all()


def test_out_of_pool_receipt_is_inventory_and_later_sale_pays_normal_costs():
    frame = _book()
    frame = frame.loc[~(frame.symbol.eq("NEW") & frame.date.lt(DATES[3]))]
    terms = _terms(0., 4.)
    daily, rows = _replay(frame, terms, transaction_cost_bps=5.)
    assert rows.loc[(DATES[3], "NEW"), "stock_received_weight"] == .4
    assert daily.turnover[3] == 0 and daily.turnover[4] == .4
    assert daily.transaction_cost[4] == .4 * 5 / 10000
    ledger = build_position_ledger(frame, settlements=terms, fill_timing="next_close")
    credited = ledger.loc[ledger.date.eq(DATES[3]) & ledger.symbol.eq("NEW")].iloc[0]
    assert credited.ending_weight == 0 and credited.post_return_weight == .4
    orders = generate_target_weight_orders(frame, settlements=terms, fill_timing="next_close")
    assert orders.date.tolist() == [DATES[2], DATES[4]]
    assert orders.executed_order_weight.tolist() == [.4, -.4]


def test_cash_arrives_after_the_prior_close_and_cannot_finance_its_orders():
    frame = _book(old=1.)
    frame.loc[frame.symbol.eq("OLD") & frame.date.eq(DATES[1]), "portfolio_weight"] = 0.
    frame.loc[frame.symbol.eq("NEW") & frame.date.isin(DATES[1:3]), "portfolio_weight"] = 1.
    frame["sell"] = ~(frame.symbol.eq("OLD") & frame.date.eq(DATES[2]))
    daily, rows = _replay(frame, _terms(), can_sell_column="sell")
    assert rows.loc[(DATES[3], "OLD"), "sell_limit_applied"]
    assert rows.loc[(DATES[3], "NEW"), "cash_limit_applied"]
    assert daily.turnover.tolist()[2:5] == [1., 0., 1.]
    assert daily.gross_return[3] == pytest.approx(.1)
    assert daily.gross_return[4] == pytest.approx(.2)


@pytest.mark.parametrize("budget", [0., 2.])
def test_last_genuine_fill_then_cancel_unfinished_plan_even_when_flat(budget):
    frame = _book(old=.9)
    frame["rate"] = np.where(frame.date.eq(DATES[2]), 20., 1.)
    daily, rows = _replay(
        frame, _terms(), rebalance_frequency="weekly", execution_horizon_periods=3,
        turnover_budget=budget, commission_bps_column="rate",
    )
    last = rows.loc[DATES[3], "OLD"]
    per_fill = .3 if budget else 0.
    assert last.cancelled_plan_periods == 1 and last.cancelled_plan_target == .9
    assert last.cancelled_signal_count == 1 and last.post_return_weight == 0.
    assert last.executed_weight == pytest.approx(2 * per_fill)
    assert last.weight_change == pytest.approx(per_fill)
    assert last.commission_cost_contribution == pytest.approx(per_fill * 20 / 10000)
    assert daily.turnover.sum() == pytest.approx(2 * per_fill)
    assert daily.turnover[4:].eq(0).all()


def test_exit_does_not_anticipate_terms_or_turn_a_late_signal_into_a_fill():
    frame = _book(old=0.)
    frame.loc[frame.symbol.eq("OLD") & frame.date.eq(DATES[2]), "portfolio_weight"] = 1.
    daily, rows = _replay(frame, _terms())
    assert daily.turnover.sum() == daily.gross_return.sum() == 0
    assert rows.loc[(DATES[3], "OLD"), "cancelled_signal_count"] == 1
    # A scheduled order at the last close must not depend on the next valuation.
    frame.loc[frame.symbol.eq("OLD") & frame.date.eq(DATES[1]), "portfolio_weight"] = .8
    other, changed = _replay(frame, _terms(25.))
    original, regular = _replay(frame, _terms(80.))
    pd.testing.assert_frame_equal(other.iloc[:3], original.iloc[:3], check_exact=True)
    assert regular.loc[(DATES[3], "OLD"), "weight_change"] == changed.loc[(DATES[3], "OLD"), "weight_change"] == .8
    assert other.gross_return[3] == pytest.approx(-.4)
    assert original.gross_return[3] == pytest.approx(.48)


def test_default_guard_and_unrelated_missing_prices_survive_a_declared_exit():
    with pytest.raises(BacktestError, match="held symbols: OLD"):
        run_daily_backtest(_book(), fill_timing="next_close")
    frame = _book(new=.2)
    frame = frame.loc[~(frame.symbol.eq("NEW") & frame.date.eq(DATES[3]))]
    frame = pd.concat([frame, _quotes("OTHER", [0.] * 8, 1., 1.)])
    with pytest.raises(BacktestError, match="held symbols: NEW"):
        _replay(frame, _terms())


@pytest.mark.parametrize("problem", [
    "duplicate", "resumed", "missing_prior", "missing_successor", "negative_cash",
    "nan_price", "missing_units", "zero_volume", "chain", "stale", "short",
    "bool_amount", "bool_price", "infinite_volume", "gap",
])
def test_settlement_does_not_authorize_substitutes_or_ambiguous_exits(problem):
    frame, terms = _book(), _terms(1., 4.)
    if problem == "duplicate":
        terms = pd.concat([terms, terms])
    elif problem == "resumed":
        frame = pd.concat([frame, frame.iloc[:1].assign(date=DATES[-1])])
    elif problem == "missing_prior":
        frame = frame.drop(2)
    elif problem == "gap":
        frame = frame.drop(1)
    elif problem == "missing_successor":
        frame = frame.loc[~(frame.symbol.eq("NEW") & frame.date.eq(DATES[3]))]
    elif problem == "negative_cash":
        terms["cash"] = -1
    elif problem == "nan_price":
        frame.loc[2, "raw_close"] = np.nan
    elif problem == "missing_units":
        frame = frame.drop(columns="raw_close")
    elif problem == "zero_volume":
        frame.loc[2, "volume"] = 0
    elif problem == "infinite_volume":
        frame["volume"] = np.inf
    elif problem == "bool_price":
        frame["raw_close"] = True
    elif problem == "bool_amount":
        terms["shares"] = True
    elif problem == "chain":
        terms["successor"] = "OLD"
    elif problem == "stale":
        terms["first_unquoted"] = DATES[6]
    else:
        frame.loc[0, "portfolio_weight"] = -.2
    with pytest.raises(DataValidationError):
        _replay(frame, terms)


def test_two_exits_can_credit_the_same_existing_position_exactly_once():
    frame = pd.concat([_book(new=.2), _quotes("ALSO", [.1] * 3, 80., 50.)])
    terms = pd.concat([_terms(0., 4.), _terms(0., 2.).assign(symbol="ALSO")])
    daily, rows = _replay(frame, terms, turnover_budget=.7)
    # The 25% gain on .2 offsets the 50% loss on .1. One receipt is
    # worth .4 and the other .05, added to the marked .25 position.
    assert daily.gross_return[3] == pytest.approx(0)
    assert rows.loc[(DATES[3], "NEW"), "stock_received_weight"] == pytest.approx(.45)
    assert rows.loc[(DATES[3], "NEW"), "post_return_weight"] == pytest.approx(.70)
    assert rows.stock_received_weight.sum() == pytest.approx(rows.stock_delivered_weight.sum())
    assert daily.gross_return[4] == pytest.approx(.14)
    assert daily.turnover[3:].sum() == 0


def test_last_close_participation_cap_uses_dollar_price_not_the_return_index():
    daily, rows = _replay(_book(), _terms(), max_participation_rate=.1, participation_notional=25000.)
    last = rows.loc[DATES[3], "OLD"]
    assert last.participation_trade_weight_limit == pytest.approx(.1)
    assert last.weight_change == pytest.approx(.1)
    assert last.executed_weight == pytest.approx(.2)
    assert last.cash_received_weight == pytest.approx(.22 / 1.02)
    assert daily.turnover.sum() == pytest.approx(.2)


def test_before_first_exit_empty_schedule_replays_the_ordinary_path():
    frame = _book().loc[lambda rows: rows.date.lt(DATES[3])]
    daily, rows = _replay(frame, _terms().iloc[:0])
    original = run_daily_backtest(frame, fill_timing="next_close")
    pd.testing.assert_frame_equal(daily, original, check_exact=True)
    assert not rows.is_settlement.any()
    with pytest.raises(DataValidationError, match="schedule"):
        _replay(frame, pd.DataFrame())


def test_explicit_exit_cannot_bridge_a_gap_in_a_received_position():
    quotes = _book()
    gap = quotes.symbol.eq("NEW") & quotes.date.eq(DATES[4])
    extra = _quotes("OTHER", [0.] * 8, 1., 1.)
    with pytest.raises(BacktestError, match="held symbols: NEW"):
        _replay(pd.concat([quotes.loc[~gap], extra]), _terms(0., 4.))


@pytest.mark.parametrize("field", ["max_trade_weight_column", "commission_bps_column"])
def test_execution_options_do_not_restore_a_terminal_price(field):
    with pytest.raises(DataValidationError, match="distinct"):
        _replay(_book(), _terms(), **{field: "close"})


def test_close_can_use_the_last_signal_while_next_close_must_cancel_it():
    frame = _book(old=0.)
    frame.loc[2, "portfolio_weight"] = .3
    terms = _terms()
    today, rows = run_daily_backtest(frame, settlements=terms, return_panel=True, fill_timing="close")
    terminal = rows.loc[rows.is_settlement].iloc[0]
    assert terminal.weight_change == .3 and terminal.cancelled_signal_count == 0
    assert today.gross_return.iloc[3] == pytest.approx(.03)
    delayed, later = _replay(frame, terms)
    assert delayed.turnover.sum() == 0 and later.cancelled_signal_count.sum() == 1
