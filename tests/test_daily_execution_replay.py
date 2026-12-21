"""Small, exact replays at the boundaries between daily sessions and symbol state."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaforge.backtest import (
    BacktestError,
    build_position_ledger,
    generate_target_weight_orders,
    prepare_daily_backtest_panel,
    run_daily_backtest,
)
from scripts.benchmark_daily_backtest import _assert_exact


def _quotes(symbol: str, weights: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": symbol, "date": pd.bdate_range("2024-01-25", periods=len(weights)),
        "open": 8.0, "high": 8.0, "low": 8.0, "close": 8.0, "raw_close": 8.0,
        "volume": 1000.0, "portfolio_weight": weights,
    })


def test_delayed_reversal_has_one_trade_and_cost_history_across_views() -> None:
    # A 75% turnover cap allows the 50% long to reverse only as far as 25% short.
    frame = _quotes("A", [0.5, -0.5, 0.0, 0.0, 0.0, 0.0]).assign(borrow_bps=20.0)
    execution = dict(fill_timing="next_close", max_turnover=0.75)
    orders = generate_target_weight_orders(frame, **execution)
    ledger = build_position_ledger(frame, borrow_fee_bps_column="borrow_bps", **execution)
    daily, panel = run_daily_backtest(
        frame, **execution, borrow_fee_bps_column="borrow_bps",
        commission_bps=4.0, slippage_bps=2.0, return_panel=True,
    )

    assert orders.date.tolist() == ledger.date.tolist() == frame.date.iloc[2:5].tolist()
    assert orders.executed_order_side.tolist() == ledger.trade_side.tolist() == ["buy", "sell", "buy"]
    assert orders.executed_order_weight.tolist() == ledger.trade_weight.tolist() == [0.5, -0.75, 0.25]
    assert panel.executed_weight.tolist() == [0.0, 0.0, 0.5, -0.25, 0.0, 0.0]
    assert daily.turnover.tolist() == [0.0, 0.0, 0.5, 0.75, 0.25, 0.0]
    borrow = 0.25 * 20 / 10_000 / 252
    assert ledger.borrow_cost_contribution.tolist() == [0.0, borrow, 0.0]
    assert daily.borrow_cost.tolist() == [0.0, 0.0, 0.0, borrow, 0.0, 0.0]
    expected = -daily.turnover * 6 / 10_000 - daily.borrow_cost
    np.testing.assert_allclose(daily.net_return, expected, rtol=0, atol=1e-18)


def test_terminal_return_keeps_the_original_reduction_order_for_drift() -> None:
    """Sorting the appended A row back ahead of B and C changes the next opening weight."""
    dates = pd.bdate_range("2024-01-25", periods=3)
    frame = pd.DataFrame({
        "date": dates.take([0, 0, 0, 1, 1, 2, 2]),
        "symbol": ["A", "B", "C", "B", "C", "B", "C"],
        "close": [100.0, 100.0, 100.0, 55.0, 80.0, 55.0, 80.0],
        "portfolio_weight": [0.5, 0.125, 0.375, 0.0, 0.0, 0.0, 0.0],
    })
    exits = pd.DataFrame([{
        "symbol": "A", "first_unquoted": dates[1], "cash": 60.0, "shares": 0.0, "successor": None,
    }])
    panel = prepare_daily_backtest_panel(
        frame.assign(raw_close=frame.close), settlements=exits, close_only=True,
    )
    cash = 0.5 * (60 / 100 - 1)
    first = 0.125 * (55 / 100 - 1)
    second = 0.375 * (80 / 100 - 1)
    growth = 1 + (first + second + cash)
    assert growth != 1 + (cash + first + second)
    holding = panel.loc[panel.symbol.eq("B")]
    assert holding.post_return_weight.iloc[1] == 0.125 * (0.55 / growth)
    assert holding.previous_effective_weight.iloc[2] == holding.post_return_weight.iloc[1]


def test_flat_short_reopens_at_positive_zero_without_rewriting_the_mark() -> None:
    # A sufficiently small positive close rounds the asset return to -1.
    # Signed zero compares equal in pandas but has a different CSV spelling.
    frame = _quotes("SHORT", [-0.5, 0.0, 0.0]).drop(columns=["open", "high", "low", "volume"])
    frame["close"] = frame["raw_close"] = [10.0, 1e-16, 1e-16]
    panel = prepare_daily_backtest_panel(frame, close_only=True)
    assert panel.asset_return.iloc[1] == -1.0
    assert panel.post_return_weight.iloc[1] == panel.previous_effective_weight.iloc[2] == 0.0
    assert np.signbit(panel.post_return_weight.iloc[1])
    assert not np.signbit(panel.previous_effective_weight.iloc[2])


@pytest.mark.parametrize("changed", [-0.0, np.nextafter(0.0, 1.0)])
def test_benchmark_rejects_signed_zero_and_one_step_differences(changed: float) -> None:
    expected = pd.DataFrame({"weight": [np.nan, 0.0]})
    actual = expected.copy()
    _assert_exact(expected, actual, "panel")
    actual.at[1, "weight"] = changed
    with pytest.raises(AssertionError):
        _assert_exact(expected, actual, "panel")


def test_same_day_exits_merge_after_fills_and_cancel_only_their_own_plans() -> None:
    """Two stock deliveries, two cash legs and an unrelated quote gap on one calendar."""
    buyer = _quotes("BUYER", [0.1875] * 3 + [0.0] * 5)
    frame = pd.concat([
        _quotes("STOCK", [0.1875] * 3), buyer, _quotes("MIX", [0.375] * 3),
        _quotes("CASH", [0.1875] * 3), _quotes("FLAT", [0.0] * 8).iloc[[0, 1, 4, 7]],
    ]).sample(frac=1, random_state=42)
    original = frame.copy()
    exits = pd.DataFrame({
        "symbol": ["STOCK", "MIX", "CASH"], "first_unquoted": buyer.date.iloc[3],
        "cash": [0.0, 4.0, 8.0], "shares": [1.0, 0.5, 0.0],
        "successor": ["BUYER", "BUYER", None],
    })
    daily, panel = run_daily_backtest(
        frame, settlements=exits, fill_timing="next_close", rebalance_frequency="weekly",
        execution_horizon_periods=3, turnover_budget=0.625, commission_bps=2.0, return_panel=True,
    )
    pd.testing.assert_frame_equal(frame, original, check_exact=True)
    # The first two slices fill on the intervals ending Mon/Tue. Each costs
    # 0.3125 turnover. Settlement leaves Wednesday's remaining budget at zero.
    assert daily.turnover.tolist() == [0, 0, 0.3125, 0.3125, 0, 0, 0, 0.125]
    assert daily.transaction_cost.tolist() == [0, 0, 0.0000625, 0.0000625, 0, 0, 0, 0.000025]
    assert daily.gross_return.eq(0.0).all()
    assert daily.turnover_budget_remaining_before.tolist()[3:6] == [0.3125, 0.0, 0.625]
    assert daily.turnover_budget_applied.tolist() == [False] * 4 + [True] + [False] * 3

    terminal = panel.loc[panel.is_settlement]
    assert terminal.index.tolist() == list(range(len(frame), len(frame) + 3))
    assert terminal.symbol.tolist() == ["CASH", "MIX", "STOCK"]
    assert terminal.cash_received_weight.tolist() == [0.125, 0.125, 0.0]
    assert terminal.stock_delivered_weight.tolist() == [0.0, 0.125, 0.125]
    assert terminal.post_return_weight.eq(0.0).all()
    assert terminal.cancelled_plan_target.tolist() == [0.1875, 0.375, 0.1875]
    assert terminal.cancelled_plan_periods.eq(1).all()
    assert terminal.cancelled_signal_count.eq(1).all()
    received = panel.loc[panel.symbol.eq("BUYER")]
    assert received.executed_weight.iloc[3] == 0.125
    assert received.stock_received_weight.iloc[3] == 0.25
    assert received.previous_effective_weight.iloc[4] == 0.375
    assert received.execution_horizon_remaining_periods.tolist() == [0, 0, 3, 2, 1, 0, 0, 3]
    assert received.post_return_weight.iloc[-1] == 0.25


def test_staggered_signed_plans_retain_their_own_targets_through_a_blocked_slice() -> None:
    long = _quotes("LONG", [0.75] + [0.0] * 5).assign(bucket=1, buy=[1, 1, 0, 1, 1, 1])
    short = _quotes("SHORT", [0.0, -0.375] + [0.0] * 4).assign(bucket=2, buy=1)
    frame = pd.concat([short, long]).assign(borrow=252.0)
    daily, panel = run_daily_backtest(
        frame, rebalance_stagger_column="bucket", rebalance_stagger_count=3,
        can_buy_column="buy", execution_horizon_periods=3, partial_rebalance_fraction=0.5,
        borrow_fee_bps_column="borrow", market_impact_bps_per_turnover=4.0, return_panel=True,
    )
    # The blocked second slice consumes one period. The third aims at the
    # original half-sized plan even though the latest delayed signal is zero.
    bought = panel.loc[panel.symbol.eq("LONG")]
    sold = panel.loc[panel.symbol.eq("SHORT")]
    assert bought.buy_limit_applied.tolist() == [False, False, True, False, False, False]
    assert bought.executed_weight.tolist() == [0, 0.125, 0.125, 0.375, 0.3125, 0.25]
    assert sold.executed_weight.tolist() == [0, 0, -0.0625, -0.125, -0.1875, -0.15625]
    assert daily.turnover.tolist() == [0, 0.125, 0.0625, 0.3125, 0.125, 0.09375]
    assert daily.borrow_cost.iloc[3] == 0.125 * 252 / 10_000 / 252
    assert daily.market_impact_cost.iloc[3] == 0.25**2 * 4 / 10_000 + 0.0625**2 * 4 / 10_000


@pytest.mark.parametrize("cap, reason", [(1.0, "held symbols"), (0.0, "pending trades")])
def test_missing_quotes_are_checked_before_new_targets(cap: float, reason: str) -> None:
    frame = pd.concat([
        _quotes("Z", [0.25, 0.25]), _quotes("ANCHOR", [0.0] * 3), _quotes("A", [0.25, 0.25]),
    ])
    with pytest.raises(BacktestError) as error:
        run_daily_backtest(frame, max_turnover=cap, execution_horizon_periods=3)
    assert str(error.value) == f"2024-01-29: missing prices for {reason}: A, Z."


@pytest.mark.parametrize("dtype", ["float32", "Float32", "Float64", "float64"])
def test_target_diagnostics_keep_input_precision_and_account_in_double_precision(dtype: str) -> None:
    frame = _quotes("AAA", [1.0, 1.0, 0.0]).astype({"portfolio_weight": dtype})
    panel = prepare_daily_backtest_panel(frame, execution_horizon_periods=2)
    for field in (
        "short_constrained_target_weight", "tradability_constrained_target_weight",
        "direction_constrained_target_weight", "partial_rebalance_target_weight",
        "execution_horizon_target_weight",
    ):
        assert panel[field].dtype == frame.portfolio_weight.dtype
    assert panel.executed_weight.dtype == np.dtype("float64")
    assert panel.executed_weight.tolist() == [0.0, 0.5, 0.75]


def test_nonrepresentable_numpy_targets_cannot_silently_round() -> None:
    frame = _quotes("AAA", [1.0, 1.0]).astype({"portfolio_weight": "float32"})
    with pytest.raises(TypeError, match="float32"):
        prepare_daily_backtest_panel(frame, execution_horizon_periods=3)
    # Nullable Float32 accepts a lower-precision diagnostic. The fill stays exact.
    panel = prepare_daily_backtest_panel(
        frame.astype({"portfolio_weight": "Float32"}), execution_horizon_periods=3,
    )
    assert panel.executed_weight.iloc[1] == 1 / 3
    assert panel.execution_horizon_target_weight.iloc[1] == np.float32(1 / 3)
