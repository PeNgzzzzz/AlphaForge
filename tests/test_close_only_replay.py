"""The close-only replay uses precisely the original price, trading and accounting rules."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.backtest import BacktestError, run_daily_backtest
from alphaforge.data._validation import DataValidationError
from alphaforge.data.market_data import validate_traded_closes
from alphaforge.portfolio import build_long_only_weights
from alphaforge.signals.price_signals import add_momentum_signal

DATES = pd.bdate_range("2018-04-02", periods=14).astype("datetime64[ns]")


def _quotes():
    def stock(symbol, prices, nominal):
        return pd.DataFrame({
            "date": DATES[:len(prices)], "symbol": symbol, "close": prices, "raw_close": nominal,
        })

    return pd.concat([
        stock("A", 100. + 4 * np.arange(7), 50. + np.arange(7)),
        stock("B", 100. + np.arange(14), 10. + np.arange(14)),
        stock("C", 100. - np.arange(14), 30. - np.arange(14)),
    ], ignore_index=True)


@pytest.mark.parametrize("shares", [0., 2.])
def test_same_signal_selection_fills_costs_delivery_and_nav_as_full_bars(shares):
    quotes = _quotes()
    full = quotes.assign(open=quotes.close, high=quotes.close, low=quotes.close, volume=500)
    terms = pd.DataFrame([{
        "symbol": "A", "first_unquoted": DATES[7], "cash": 57. - 17. * shares,
        "shares": shares, "successor": "B" if shares else None,
    }])

    def simulate(frame, close_only):
        scored = add_momentum_signal(frame, lookback=2, close_only=close_only)
        targets = build_long_only_weights(
            scored, score_column="momentum_signal_2d", top_n=2, weighting="score",
            max_position_weight=.6, close_only=close_only,
        )
        return run_daily_backtest(
            targets, close_only=close_only, settlements=terms, return_panel=True, fill_timing="next_close",
            execution_horizon_periods=3, max_turnover=1., turnover_budget=2., turnover_budget_frequency="monthly",
            commission_bps=1., slippage_bps=2.,
        )

    reference, original = simulate(full, False)
    actual, panel = simulate(quotes, True)
    pd.testing.assert_frame_equal(actual, reference, check_exact=True)
    pd.testing.assert_frame_equal(panel, original[panel.columns], check_exact=True)
    assert panel.is_settlement.sum() == 1 and actual.transaction_cost.sum() > 0
    exit_row = panel.loc[panel.is_settlement].iloc[0]
    assert exit_row.executed_weight > 0 and exit_row.asset_return == pytest.approx(57 / 56 - 1)
    assert exit_row.stock_delivered_weight == panel.stock_received_weight.sum()
    assert (exit_row.stock_delivered_weight > 0) == (shares > 0)


@pytest.mark.parametrize("field,value", [
    ("raw_close", False), ("close", 0.), ("raw_close", -1.), ("raw_close", np.inf),
    ("close", np.nan), ("date", "2018-04-02 16:00"), ("symbol", " "),
    ("volume", 100.), ("open", 100.), ("return_close", 101.), ("price_adjustment_factor", 1.),
])
def test_no_incomplete_bars_midpoints_or_ambiguous_units(field, value):
    with pytest.raises(DataValidationError):
        validate_traded_closes(_quotes().assign(**{field: value}), source="example")


def test_opt_in_requires_two_closes_and_preserves_missing_price_and_volume_guards():
    quotes = _quotes().assign(portfolio_weight=.2)
    with pytest.raises(DataValidationError, match="missing required OHLCV"):
        run_daily_backtest(quotes)
    with pytest.raises(DataValidationError, match="raw_close"):
        run_daily_backtest(quotes.drop(columns="raw_close"), close_only=True)
    with pytest.raises(DataValidationError, match="boolean"):
        add_momentum_signal(quotes, close_only="False")
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_traded_closes(pd.concat([quotes, quotes.iloc[:1]]), source="duplicate")
    with pytest.raises(BacktestError, match="volume"):
        run_daily_backtest(quotes, close_only=True, max_participation_rate=.1, participation_notional=200.)
    with pytest.raises(BacktestError, match="held symbols: A"):
        run_daily_backtest(quotes, close_only=True)
