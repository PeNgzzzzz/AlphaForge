"""Tests for the conservative daily backtest engine."""

from __future__ import annotations

import pandas as pd
import pytest

from alphaforge.backtest import (
    BacktestError,
    build_position_ledger,
    generate_target_weight_orders,
    prepare_daily_backtest_panel,
    run_daily_backtest,
)
from alphaforge.features.borrow_join import attach_borrow_availability_asof
from alphaforge.features.trading_status_join import attach_trading_status_asof


def test_prepare_daily_backtest_panel_applies_signal_delay_without_lookahead() -> None:
    """Weights observed on day t should affect returns only after the configured delay."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(frame, signal_delay=1)

    assert panel["effective_weight"].tolist() == pytest.approx([0.0, 0.0, 1.0])
    assert pd.isna(panel.loc[0, "asset_return"])
    assert panel.loc[1, "gross_return_contribution"] == pytest.approx(0.0)
    assert panel.loc[2, "asset_return"] == pytest.approx(0.10)
    assert panel.loc[2, "gross_return_contribution"] == pytest.approx(0.10)


def test_prepare_daily_backtest_panel_supports_next_close_fill_timing() -> None:
    """Next-close fills should add one conservative close-to-close delay."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        fill_timing=" next_close ",
    )

    assert panel["fill_timing"].tolist() == ["next_close"] * 4
    assert panel["fill_delay_periods"].tolist() == [1] * 4
    assert panel["execution_delay_periods"].tolist() == [2] * 4
    assert panel["signal_delayed_target_weight"].tolist() == pytest.approx(
        [0.0, 0.0, 1.0, 1.0]
    )
    assert panel["effective_weight"].tolist() == pytest.approx(
        [0.0, 0.0, 0.0, 1.0]
    )
    assert panel.loc[2, "gross_return_contribution"] == pytest.approx(0.0)
    assert panel.loc[3, "asset_return"] == pytest.approx(0.10)
    assert panel.loc[3, "gross_return_contribution"] == pytest.approx(0.10)


def test_run_daily_backtest_charges_turnover_costs_on_entries_and_exits() -> None:
    """Transaction costs should scale with absolute weight changes."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
            ("2024-01-05", "AAPL", 121.0, 0.0),
        ]
    )

    results = run_daily_backtest(frame, signal_delay=1, transaction_cost_bps=10.0)

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]

    assert third_day["gross_return"] == pytest.approx(0.10)
    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["transaction_cost"] == pytest.approx(0.001)
    assert third_day["net_return"] == pytest.approx(0.099)
    assert fourth_day["gross_return"] == pytest.approx(0.0)
    assert fourth_day["turnover"] == pytest.approx(1.0)
    assert fourth_day["transaction_cost"] == pytest.approx(0.001)


def test_run_daily_backtest_reports_weight_level_implementation_shortfall() -> None:
    """Shortfall should compare delayed target return with realized gross/net return."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(frame, signal_delay=1, max_turnover=0.5)
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        max_turnover=0.5,
        transaction_cost_bps=10.0,
    )

    assert panel["target_return_contribution"].tolist() == pytest.approx(
        [0.0, 0.0, 0.10, 0.10]
    )
    assert panel["gross_return_contribution"].tolist() == pytest.approx(
        [0.0, 0.0, 0.05, 0.10]
    )
    assert panel["gross_implementation_shortfall_contribution"].tolist() == (
        pytest.approx([0.0, 0.0, 0.05, 0.0])
    )

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]

    assert third_day["target_return"] == pytest.approx(0.10)
    assert third_day["gross_return"] == pytest.approx(0.05)
    assert third_day["gross_implementation_shortfall"] == pytest.approx(0.05)
    assert third_day["gross_implementation_shortfall_abs"] == pytest.approx(0.05)
    assert third_day["transaction_cost"] == pytest.approx(0.0005)
    assert third_day["net_implementation_shortfall"] == pytest.approx(0.0505)
    assert fourth_day["target_return"] == pytest.approx(0.10)
    assert fourth_day["gross_implementation_shortfall"] == pytest.approx(0.0)
    # Half invested earns 5% on the portfolio, leaving 0.50 / 1.05 in cash.
    assert fourth_day["turnover"] == pytest.approx(0.50 / 1.05)
    assert fourth_day["net_implementation_shortfall"] == pytest.approx(0.001 * 0.50 / 1.05)


def test_weekly_hold_drifts_without_trades_then_rebalances_from_market_weights() -> None:
    """Two doublings of A turn equal dollar positions into a 4:1 portfolio."""
    frame = _panel_with_weights(
        [
            ("2024-01-05", "A", 100.0, 0.5),
            ("2024-01-05", "B", 100.0, 0.5),
            ("2024-01-08", "A", 200.0, 0.5),
            ("2024-01-08", "B", 100.0, 0.5),
            ("2024-01-09", "A", 400.0, 0.5),
            ("2024-01-09", "B", 100.0, 0.5),
            ("2024-01-15", "A", 400.0, 0.5),
            ("2024-01-15", "B", 100.0, 0.5),
        ]
    )
    panel = prepare_daily_backtest_panel(frame, rebalance_frequency="weekly")
    daily = run_daily_backtest(
        frame, rebalance_frequency="weekly", transaction_cost_bps=10.0
    )

    stock_a = panel.loc[panel["symbol"] == "A"]
    assert stock_a["effective_weight"].tolist() == pytest.approx([0, 0.5, 2 / 3, 0.5])
    assert stock_a["post_return_weight"].tolist() == pytest.approx([0, 2 / 3, 0.8, 0.5])
    assert stock_a["weight_change"].tolist() == pytest.approx([0, 0.5, 0, -0.3])
    assert daily["gross_return"].tolist() == pytest.approx([0, 0.5, 2 / 3, 0])
    assert daily["gross_nav"].iloc[-1] == pytest.approx(2.5)
    assert daily["turnover"].tolist() == pytest.approx([0, 1, 0, 0.6])
    assert daily["trading_cost"].tolist() == pytest.approx([0, 0.001, 0, 0.0006])


def test_blocked_long_short_positions_drift_against_portfolio_equity() -> None:
    """Signed exposures share a denominator that includes residual cash."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "A", 100.0, 0.5),
            ("2024-01-02", "B", 100.0, -0.5),
            ("2024-01-03", "A", 120.0, 0.0),
            ("2024-01-03", "B", 90.0, 0.0),
            ("2024-01-04", "A", 120.0, 0.0),
            ("2024-01-04", "B", 90.0, 0.0),
        ]
    )
    frame["tradable"] = frame["date"] != "2024-01-04"
    panel = prepare_daily_backtest_panel(frame, tradable_column="tradable")
    blocked = panel.loc[panel["date"] == pd.Timestamp("2024-01-04")].set_index("symbol")

    assert blocked.loc["A", "effective_weight"] == pytest.approx(0.60 / 1.15)
    assert blocked.loc["B", "effective_weight"] == pytest.approx(-0.45 / 1.15)
    assert blocked["turnover_contribution"].sum() == 0


def test_drift_rejects_nonpositive_portfolio_value() -> None:
    frame = _panel_with_weights(
        [("2024-01-02", "A", 100.0, -1.0), ("2024-01-03", "A", 200.0, -1.0)]
    )
    with pytest.raises(BacktestError, match="2024-01-03.*gross"):
        run_daily_backtest(frame)


@pytest.mark.parametrize("fee", [10.0, 11.0])
def test_realized_costs_cannot_compound_an_exhausted_book(fee: float) -> None:
    frame = _panel_with_weights([
        ("2024-01-02", "A", 10_000.0, 1.0),
        ("2024-01-03", "A", 10.0, 1.0),
        ("2024-01-04", "A", 20.0, 0.0),
    ])
    with pytest.raises(BacktestError, match="2024-01-03.*net"):
        run_daily_backtest(frame, transaction_cost_bps=fee)


def test_drift_rejects_missing_price_for_held_position() -> None:
    frame = _panel_with_weights(
        [
            ("2024-01-02", "A", 100.0, 1.0),
            ("2024-01-03", "A", 100.0, 0.0),
            ("2024-01-04", "B", 100.0, 0.0),
        ]
    )
    with pytest.raises(BacktestError, match="2024-01-04.*held.*A"):
        run_daily_backtest(frame)


def test_missing_entry_quote_cannot_defer_an_order_to_the_next_observation() -> None:
    """A is due on Wednesday. Its next quote must not earn two days alongside B."""
    frame = _panel_with_weights([
        ("2026-02-03", "A", 100, 1),
        ("2026-02-03", "B", 100, 0),
        ("2026-02-04", "B", 101, 1),
        ("2026-02-05", "A", 150, 0),
        ("2026-02-05", "B", 101, 0),
    ])
    with pytest.raises(BacktestError, match="2026-02-04.*target.*A"):
        run_daily_backtest(frame)


@pytest.mark.parametrize(("delay", "timing"), [(2, "close"), (1, "next_close")])
def test_entry_requires_a_quote_at_the_start_of_the_return_interval(
    delay: int, timing: str,
) -> None:
    frame = _panel_with_weights([
        ("2026-02-03", "A", 100, 1),
        ("2026-02-04", "B", 101, 0),
        ("2026-02-05", "A", 150, 0),
    ])
    with pytest.raises(BacktestError, match="2026-02-05.*previous.*A"):
        run_daily_backtest(frame, signal_delay=delay, fill_timing=timing)


def test_delays_count_portfolio_sessions_even_with_an_intermediate_gap() -> None:
    """Both endpoints exist when the three-session delay expires."""
    frame = _panel_with_weights([
        ("2026-02-02", "A", 80, 1),
        ("2026-02-03", "B", 100, 0),
        ("2026-02-04", "A", 100, 0),
        ("2026-02-05", "A", 110, 0),
        ("2026-02-06", "A", 110, 0),
    ])
    panel = prepare_daily_backtest_panel(frame, signal_delay=2, fill_timing="next_close")
    stock = panel.loc[panel.symbol == "A"].reset_index(drop=True)
    assert pd.isna(stock.loc[1, "asset_return"])
    assert stock.signal_delayed_target_weight.tolist() == [0, 1, 0, 0]
    assert stock.delayed_target_date.iloc[2] == pd.Timestamp("2026-02-02")
    assert pd.isna(stock.delayed_target_date.iloc[3])
    assert stock.effective_weight.tolist() == [0, 0, 1, 0]
    assert stock.gross_return_contribution.tolist() == pytest.approx([0, 0, 0.1, 0])


def test_pending_unfilled_plan_cannot_skip_a_missing_session() -> None:
    frame = _panel_with_weights([
        ("2026-02-06", "A", 100, 1),
        ("2026-02-09", "A", 100, 0),
        ("2026-02-10", "B", 100, 0),
    ])
    frame["limit"] = 0.0
    with pytest.raises(BacktestError, match="2026-02-10.*pending.*A"):
        run_daily_backtest(
            frame, rebalance_frequency="weekly", execution_horizon_periods=2,
            max_trade_weight_column="limit",
        )


def test_prepare_daily_backtest_panel_supports_weekly_rebalance_frequency() -> None:
    """Weekly rebalancing should only allow new trades on weekly rebalance dates."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 1.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
            ("2024-01-08", "AAPL", 146.41, 1.0),
            ("2024-01-09", "AAPL", 161.051, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        rebalance_frequency=" weekly ",
    )

    assert panel["is_rebalance_date"].tolist() == [True, False, False, False, True, False]
    assert panel["effective_weight"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])


def test_prepare_daily_backtest_panel_supports_monthly_rebalance_frequency() -> None:
    """Monthly rebalancing should trigger on the first available date of each month."""
    frame = _panel_with_weights(
        [
            ("2024-01-30", "AAPL", 100.0, 1.0),
            ("2024-01-31", "AAPL", 101.0, 1.0),
            ("2024-02-01", "AAPL", 102.0, 1.0),
            ("2024-02-02", "AAPL", 103.0, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        rebalance_frequency="monthly",
    )

    assert panel["is_rebalance_date"].tolist() == [True, False, True, False]


def test_run_daily_backtest_supports_staggered_rebalancing() -> None:
    """Explicit rebalance buckets should only trade on their active base dates."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
            ("2024-01-05", "AAPL", 100.0, 1.0),
            ("2024-01-02", "MSFT", 100.0, 0.0),
            ("2024-01-03", "MSFT", 100.0, 1.0),
            ("2024-01-04", "MSFT", 100.0, 1.0),
            ("2024-01-05", "MSFT", 100.0, 1.0),
        ]
    )
    frame["rebalance_bucket"] = [0, 0, 0, 0, 1, 1, 1, 1]

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        rebalance_stagger_column="rebalance_bucket",
        rebalance_stagger_count=2,
    )

    aapl_active = panel.loc[
        (panel["date"] == pd.Timestamp("2024-01-04"))
        & (panel["symbol"] == "AAPL")
    ].iloc[0]
    msft_skipped = panel.loc[
        (panel["date"] == pd.Timestamp("2024-01-04"))
        & (panel["symbol"] == "MSFT")
    ].iloc[0]
    msft_active = panel.loc[
        (panel["date"] == pd.Timestamp("2024-01-05"))
        & (panel["symbol"] == "MSFT")
    ].iloc[0]

    assert bool(aapl_active["is_base_rebalance_date"])
    assert bool(aapl_active["is_rebalance_date"])
    assert aapl_active["active_rebalance_stagger_bucket"] == 0
    assert aapl_active["executed_weight"] == pytest.approx(1.0)
    assert not bool(aapl_active["rebalance_stagger_skipped"])

    assert bool(msft_skipped["is_base_rebalance_date"])
    assert not bool(msft_skipped["is_rebalance_date"])
    assert msft_skipped["rebalance_stagger_bucket"] == 1
    assert msft_skipped["active_rebalance_stagger_bucket"] == 0
    assert msft_skipped["executed_weight"] == pytest.approx(0.0)
    assert msft_skipped["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(msft_skipped["rebalance_stagger_skipped"])

    assert bool(msft_active["is_rebalance_date"])
    assert msft_active["active_rebalance_stagger_bucket"] == 1
    assert msft_active["executed_weight"] == pytest.approx(1.0)

    results = run_daily_backtest(
        frame,
        signal_delay=1,
        rebalance_stagger_column="rebalance_bucket",
        rebalance_stagger_count=2,
    )

    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fifth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]
    assert bool(fourth_day["is_base_rebalance_date"])
    assert bool(fourth_day["is_rebalance_date"])
    assert bool(fourth_day["rebalance_stagger_skipped"])
    assert fourth_day["turnover"] == pytest.approx(1.0)
    assert fifth_day["turnover"] == pytest.approx(1.0)


def test_run_daily_backtest_applies_partial_rebalance_fraction() -> None:
    """Partial rebalancing should move weights partway toward constrained targets."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
            ("2024-01-05", "AAPL", 100.0, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        partial_rebalance_fraction=0.5,
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        partial_rebalance_fraction=0.5,
    )

    assert panel["partial_rebalance_target_weight"].tolist() == pytest.approx(
        [0.0, 0.0, 0.5, 0.75]
    )
    assert panel["executed_weight"].tolist() == pytest.approx(
        [0.0, 0.0, 0.5, 0.75]
    )
    assert panel["target_effective_weight_gap"].tolist() == pytest.approx(
        [0.0, 0.0, 0.5, 0.25]
    )
    assert panel["partial_rebalance_applied"].tolist() == [
        False,
        False,
        True,
        True,
    ]

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.5)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.5)
    assert bool(third_day["partial_rebalance_applied"])
    assert fourth_day["target_turnover"] == pytest.approx(0.5)
    assert fourth_day["turnover"] == pytest.approx(0.25)
    assert fourth_day["target_effective_weight_gap"] == pytest.approx(0.25)
    assert bool(fourth_day["partial_rebalance_applied"])


def test_run_daily_backtest_splits_commission_and_slippage_costs() -> None:
    """Commission and slippage should be tracked separately and sum into total cost."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
            ("2024-01-05", "AAPL", 121.0, 0.0),
        ]
    )

    results = run_daily_backtest(
        frame,
        signal_delay=1,
        commission_bps=4.0,
        slippage_bps=6.0,
    )

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]

    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["commission_cost"] == pytest.approx(0.0004)
    assert third_day["slippage_cost"] == pytest.approx(0.0006)
    assert third_day["trading_cost"] == pytest.approx(0.001)
    assert third_day["transaction_cost"] == pytest.approx(0.001)
    assert third_day["realized_commission_bps"] == pytest.approx(4.0)
    assert third_day["realized_slippage_bps"] == pytest.approx(6.0)
    assert third_day["realized_market_impact_bps"] == pytest.approx(0.0)
    assert third_day["realized_trading_cost_bps"] == pytest.approx(10.0)

    no_trade_day = results.loc[results["date"] == pd.Timestamp("2024-01-03")].iloc[0]
    assert no_trade_day["turnover"] == pytest.approx(0.0)
    assert pd.isna(no_trade_day["realized_trading_cost_bps"])


def test_run_daily_backtest_supports_row_level_cost_bps_columns() -> None:
    """Row-level cost bps should price turnover using each executed row's settings."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
            ("2024-01-05", "AAPL", 121.0, 0.0),
        ]
    )
    frame["row_commission_bps"] = [0.0, 0.0, 4.0, 20.0]
    frame["row_slippage_bps"] = [0.0, 0.0, 6.0, 30.0]

    results, panel = run_daily_backtest(
        frame,
        signal_delay=1,
        commission_bps_column="row_commission_bps",
        slippage_bps_column="row_slippage_bps",
        return_panel=True,
    )
    assert panel["commission_rate_bps"].tolist() == frame["row_commission_bps"].tolist()
    assert panel["slippage_rate_bps"].tolist() == frame["row_slippage_bps"].tolist()

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]

    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["commission_cost"] == pytest.approx(0.0004)
    assert third_day["slippage_cost"] == pytest.approx(0.0006)
    assert third_day["transaction_cost"] == pytest.approx(0.001)
    assert fourth_day["turnover"] == pytest.approx(1.0)
    assert fourth_day["commission_cost"] == pytest.approx(0.002)
    assert fourth_day["slippage_cost"] == pytest.approx(0.003)
    assert fourth_day["transaction_cost"] == pytest.approx(0.005)


def test_run_daily_backtest_supports_liquidity_bucket_slippage_model() -> None:
    """Explicit liquidity buckets should map to slippage bps for executed turnover."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
            ("2024-01-05", "AAPL", 121.0, 0.0),
        ]
    )
    frame["liquidity_bucket"] = ["high", "high", "low", "low"]

    results, panel = run_daily_backtest(
        frame,
        signal_delay=1,
        commission_bps=4.0,
        liquidity_bucket_column="liquidity_bucket",
        slippage_bps_by_liquidity_bucket={
            "high": 2.0,
            "low": 12.0,
        },
        return_panel=True,
    )
    assert panel["slippage_rate_bps"].tolist() == [2.0, 2.0, 12.0, 12.0]
    assert "commission_rate_bps" not in panel

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["commission_cost"] == pytest.approx(0.0004)
    assert third_day["slippage_cost"] == pytest.approx(0.0012)
    assert third_day["transaction_cost"] == pytest.approx(0.0016)


def test_run_daily_backtest_charges_market_impact_from_trade_size() -> None:
    """Market impact should scale with the executed row-level weight change."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 0.5),
            ("2024-01-04", "AAPL", 121.0, 0.0),
            ("2024-01-05", "AAPL", 121.0, 0.0),
        ]
    )

    results = run_daily_backtest(
        frame,
        signal_delay=1,
        commission_bps=4.0,
        slippage_bps=6.0,
        market_impact_bps_per_turnover=20.0,
    )

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(0.5)
    assert third_day["commission_cost"] == pytest.approx(0.0002)
    assert third_day["slippage_cost"] == pytest.approx(0.0003)
    assert third_day["market_impact_cost"] == pytest.approx(0.0005)
    assert third_day["transaction_cost"] == pytest.approx(0.001)


def test_run_daily_backtest_blocks_untradable_rebalance_trades() -> None:
    """Untradable rows should keep prior weights and leave target gaps visible."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
            ("2024-01-05", "AAPL", 133.1, 0.0),
            ("2024-01-08", "AAPL", 133.1, 0.0),
        ]
    )
    frame["is_tradable"] = [True, True, True, False, True]

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        tradable_column="is_tradable",
    )
    fourth_panel_row = panel.loc[
        panel["date"] == pd.Timestamp("2024-01-05")
    ].iloc[0]
    assert fourth_panel_row["previous_effective_weight"] == pytest.approx(1.0)
    assert fourth_panel_row["delayed_target_weight"] == pytest.approx(0.0)
    assert fourth_panel_row["executed_weight"] == pytest.approx(1.0)
    assert fourth_panel_row["target_effective_weight_gap"] == pytest.approx(-1.0)
    assert bool(fourth_panel_row["tradability_limit_applied"])

    results = run_daily_backtest(
        frame,
        signal_delay=1,
        tradable_column="is_tradable",
    )

    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]
    assert fourth_day["turnover"] == pytest.approx(0.0)
    assert fourth_day["gross_exposure"] == pytest.approx(1.0)
    assert fourth_day["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(fourth_day["tradability_limit_applied"])


@pytest.mark.parametrize(("timing", "entry"), [("close", 1), ("next_close", 2)])
def test_effective_halt_cannot_cancel_an_earlier_fill(timing: str, entry: int) -> None:
    dates = pd.bdate_range("2026-01-05", periods=entry + 2)
    prices = [100.0] * entry + [40.0, 50.0]
    frame = _panel_with_weights([
        (date, "A", price, 1.0 if date == dates[0] else 0.0)
        for date, price in zip(dates, prices, strict=True)
    ])
    status = pd.DataFrame({
        "symbol": "A", "effective_date": dates[[0, entry]],
        "is_tradable": [True, False], "status_reason": ["regular", "halt"],
    })
    joined = attach_trading_status_asof(frame, status)
    daily, panel = run_daily_backtest(
        joined, tradable_column="trading_is_tradable", fill_timing=timing, return_panel=True,
    )
    assert not panel.trading_is_tradable.iloc[entry]
    assert panel.is_tradable.iloc[entry] and not panel.is_tradable.iloc[entry + 1]
    assert daily.turnover.iloc[entry:].tolist() == [1., 0.]
    assert daily.net_nav.iloc[entry:].tolist() == pytest.approx([0.4, 0.5])
    assert daily.tradability_limit_applied.iloc[entry + 1]


def test_borrow_availability_is_checked_at_the_fill_close_for_each_symbol() -> None:
    dates = pd.bdate_range("2026-01-05", periods=3)
    frame = _panel_with_weights([
        (date, name, 100., -0.5) for name in ("B", "A") for date in dates
    ])
    status = pd.DataFrame({
        "symbol": ["A", "A", "B", "B"], "effective_date": dates[[0, 1, 0, 1]],
        "is_borrowable": [True, False, False, True],
    })
    joined = attach_borrow_availability_asof(frame, status, fields=["is_borrowable"])
    panel = prepare_daily_backtest_panel(joined, shortable_column="borrow_is_borrowable")
    path = panel.pivot(index="date", columns="symbol", values="effective_weight")
    assert path.A.tolist() == [0, -0.5, 0]
    assert path.B.tolist() == [0, 0, -0.5]


@pytest.mark.parametrize(("field", "column"), [
    ("max_trade_weight_column", "volume"), ("commission_bps_column", "effective_weight"),
    ("slippage_bps_column", "close"), ("max_trade_weight_column", "portfolio_weight"),
])
def test_execution_inputs_cannot_use_the_return_end_mark_or_new_decision(
    field: str, column: str,
) -> None:
    panel = _panel_with_weights([
        ("2026-01-05", "A", 100., 1.0), ("2026-01-06", "A", 110., 0.0),
    ])
    with pytest.raises(BacktestError, match=column):
        run_daily_backtest(panel, **{field: column})


@pytest.mark.parametrize("field", ["post_return_weight", "gross_return_contribution", "effective_weight"])
def test_existing_cost_input_cannot_be_replaced_by_the_result_it_will_charge(field: str) -> None:
    frame = _panel_with_weights([
        ("2026-01-05", "A", 100., .5), ("2026-01-06", "A", 200., 0.0),
    ])
    frame[field] = 250.
    with pytest.raises(BacktestError, match=field):
        run_daily_backtest(frame, commission_bps_column=field)


def test_all_execution_outputs_are_protected_from_commission_aliases() -> None:
    """Include new panel diagnostics automatically as the engine evolves."""
    frame = _panel_with_weights([
        ("2026-01-05", "A", 100., .5), ("2026-01-06", "A", 200., 0.),
    ])
    _, panel = run_daily_backtest(frame, return_panel=True)
    for field in panel.columns.difference(frame.columns):
        if field == "commission_rate_bps":
            continue
        with pytest.raises(BacktestError, match=field):
            run_daily_backtest(frame.assign(**{field: 250.}), commission_bps_column=field)


@pytest.mark.parametrize("field", [
    "asset_return", "max_trade_weight", "participation_trade_weight_limit",
])
def test_custom_weight_cannot_be_overwritten_before_the_delay(field: str) -> None:
    frame = _panel_with_weights([
        ("2026-01-05", "A", 100., .5), ("2026-01-06", "A", 200., 0.),
    ]).rename(columns={"portfolio_weight": field})
    with pytest.raises(BacktestError, match=field):
        run_daily_backtest(frame, weight_column=field)


def test_ledger_and_backtest_reject_a_borrow_fee_shadowed_by_the_panel() -> None:
    frame = _panel_with_weights([
        ("2026-01-05", "A", 100., -.5), ("2026-01-06", "A", 100., 0.),
    ]).assign(fill_delay_periods=252.)
    for build in (build_position_ledger, run_daily_backtest):
        with pytest.raises(BacktestError, match="fill_delay_periods"):
            build(frame, borrow_fee_bps_column="fill_delay_periods")


def test_explicit_targets_and_rates_keep_their_own_values() -> None:
    frame = _panel_with_weights([
        ("2026-01-05", "A", 100., .5), ("2026-01-06", "A", 200., 0.),
    ]).rename(columns={"portfolio_weight": "target_weight"})
    daily = run_daily_backtest(
        frame.assign(commission_rate_bps=250., is_tradable=True, max_trade_weight=.5),
        weight_column="target_weight", commission_bps_column="commission_rate_bps",
        tradable_column="is_tradable", max_trade_weight_column="max_trade_weight",
    )
    assert daily.commission_cost.tolist() == pytest.approx([0., .0125])
    assert daily.net_nav.tolist() == pytest.approx([1., 1.4875])


def test_run_daily_backtest_applies_directional_trade_limits() -> None:
    """Explicit buy/sell flags should block only the matching trade direction."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
            ("2024-01-05", "AAPL", 100.0, 1.0),
            ("2024-01-02", "MSFT", 100.0, 0.0),
            ("2024-01-03", "MSFT", 100.0, 1.0),
            ("2024-01-04", "MSFT", 100.0, 0.0),
            ("2024-01-05", "MSFT", 100.0, 0.0),
        ]
    )
    frame["can_buy"] = True
    frame["can_sell"] = True
    frame.loc[
        (frame["date"] == "2024-01-04") & (frame["symbol"] == "AAPL"),
        "can_buy",
    ] = False
    frame.loc[
        (frame["date"] == "2024-01-05") & (frame["symbol"] == "MSFT"),
        "can_sell",
    ] = False

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        can_buy_column="can_buy",
        can_sell_column="can_sell",
    )

    blocked_buy = panel.loc[
        (panel["date"] == pd.Timestamp("2024-01-04"))
        & (panel["symbol"] == "AAPL")
    ].iloc[0]
    assert blocked_buy["previous_effective_weight"] == pytest.approx(0.0)
    assert blocked_buy["delayed_target_weight"] == pytest.approx(1.0)
    assert blocked_buy["direction_constrained_target_weight"] == pytest.approx(0.0)
    assert blocked_buy["executed_weight"] == pytest.approx(0.0)
    assert blocked_buy["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(blocked_buy["buy_limit_applied"])
    assert not bool(blocked_buy["sell_limit_applied"])

    blocked_sell = panel.loc[
        (panel["date"] == pd.Timestamp("2024-01-05"))
        & (panel["symbol"] == "MSFT")
    ].iloc[0]
    assert blocked_sell["previous_effective_weight"] == pytest.approx(1.0)
    assert blocked_sell["delayed_target_weight"] == pytest.approx(0.0)
    assert blocked_sell["direction_constrained_target_weight"] == pytest.approx(1.0)
    assert blocked_sell["executed_weight"] == pytest.approx(1.0)
    assert blocked_sell["target_effective_weight_gap"] == pytest.approx(-1.0)
    assert not bool(blocked_sell["buy_limit_applied"])
    assert bool(blocked_sell["sell_limit_applied"])

    results = run_daily_backtest(
        frame,
        signal_delay=1,
        can_buy_column="can_buy",
        can_sell_column="can_sell",
    )

    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fifth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]
    assert bool(fourth_day["buy_limit_applied"])
    assert not bool(fourth_day["sell_limit_applied"])
    assert bool(fifth_day["sell_limit_applied"])


@pytest.mark.parametrize("restriction", ["can_sell_column", "tradable_column"])
def test_blocked_sale_cannot_fund_a_replacement_or_spend_turnover(
    restriction: str,
) -> None:
    frame = _panel_with_weights([
        ("2026-02-02", "A", 100, 1),
        ("2026-02-02", "B", 100, 0),
        ("2026-02-03", "A", 100, 0),
        ("2026-02-03", "B", 100, 1),
        ("2026-02-04", "A", 100, 0),
        ("2026-02-04", "B", 200, 1),
        ("2026-02-05", "A", 100, 0),
        ("2026-02-05", "B", 200, 1),
    ])
    frame["allowed"] = True
    frame.loc[4, "allowed"] = False
    settings = {restriction: "allowed", "turnover_budget": 3.0}
    daily = run_daily_backtest(frame, transaction_cost_bps=10, **settings)
    assert daily.net_exposure.tolist() == [0, 1, 1, 1]
    assert daily.gross_return.tolist() == [0, 0, 0, 0]
    assert daily.turnover.tolist() == [0, 1, 0, 2]
    assert daily.turnover_budget_remaining_after.tolist() == [3, 2, 2, 0]
    assert daily.transaction_cost.tolist() == pytest.approx([0, 0.001, 0, 0.002])
    assert daily.cash_limit_applied.tolist() == [False, False, True, False]

    orders = generate_target_weight_orders(frame, **settings)
    ledger = build_position_ledger(frame, **settings)
    blocked = orders.loc[orders.date == "2026-02-04"].set_index("symbol")
    assert blocked.executed_order_weight.to_dict() == {"A": 0, "B": 0}
    assert blocked.unfilled_order_weight.to_dict() == {"A": -1, "B": 1}
    assert blocked.cash_limit_applied.to_dict() == {"A": False, "B": True}
    assert ledger.loc[ledger.cash_limit_applied, "symbol"].tolist() == ["B"]


def test_frozen_fractional_book_cannot_spend_rounding_dust() -> None:
    """0.7 + 0.2 + 0.1 leaves a floating-point residue but no tradable cash."""
    frame = _panel_with_weights([
        (date, symbol, 100, weight)
        for date, targets in [
            ("2026-02-02", (0.7, 0.2, 0.1, 0)),
            ("2026-02-03", (0, 0, 0, 1)),
            ("2026-02-04", (0, 0, 0, 1)),
        ]
        for symbol, weight in zip("ABCD", targets)
    ])
    frame["can_sell"] = frame["date"] != "2026-02-04"
    daily = run_daily_backtest(frame, can_sell_column="can_sell", transaction_cost_bps=10)
    assert daily.cash_limit_applied.iloc[-1]
    assert daily.holdings_count.iloc[-1] == 3
    assert daily.turnover.iloc[-1] == 0.0
    assert daily.transaction_cost.iloc[-1] == 0.0


def test_cash_limit_allocates_only_available_proceeds_across_buys() -> None:
    """A sale of 0.2 and cash of 0.2 fund 0.1 in B and 0.3 in C."""
    frame = _panel_with_weights([
        (date, symbol, 100, target)
        for date, targets in [("2026-02-02", (0.8, 0, 0)),
                              ("2026-02-03", (0, 0.25, 0.75)),
                              ("2026-02-04", (0, 0, 0))]
        for symbol, target in zip("ABC", targets)
    ])
    frame["limit"] = 1.0
    frame.loc[6, "limit"] = 0.2
    daily, panel = run_daily_backtest(
        frame, max_trade_weight_column="limit", transaction_cost_bps=10, return_panel=True,
    )
    final = panel.loc[panel.date == "2026-02-04"].set_index("symbol")
    assert final.effective_weight.to_dict() == pytest.approx({"A": 0.6, "B": 0.1, "C": 0.3})
    assert final.cash_limit_applied.to_dict() == {"A": False, "B": True, "C": True}
    assert daily.turnover.iloc[-1] == pytest.approx(0.6)
    assert daily.transaction_cost.iloc[-1] == pytest.approx(0.0006)


def test_turnover_scales_both_legs_of_a_funded_switch() -> None:
    frame = _panel_with_weights([
        ("2026-02-02", "A", 100, 1),
        ("2026-02-02", "B", 100, 0),
        ("2026-02-03", "A", 100, 0),
        ("2026-02-03", "B", 100, 1),
        ("2026-02-04", "A", 100, 0),
        ("2026-02-04", "B", 100, 2),  # A later leveraged target cannot fund today's switch.
    ])
    frame["limit"] = [1, 1, 1, 1, 0.4, 1]
    daily, panel = run_daily_backtest(
        frame, max_trade_weight_column="limit", turnover_budget=1.5, return_panel=True,
    )
    final = panel.loc[panel.date == "2026-02-04"].set_index("symbol")
    assert final.effective_weight.to_dict() == pytest.approx({"A": 0.75, "B": 0.25})
    assert daily.turnover.iloc[-1] == pytest.approx(0.5)
    assert daily.cash_limit_applied.iloc[-1]
    assert daily.turnover_budget_applied.iloc[-1]


@pytest.mark.parametrize("targets", [(1.5, 0.5), (1.5, -0.25)])
def test_cash_limit_preserves_explicit_leverage_and_signed_targets(
    targets: tuple[float, float],
) -> None:
    frame = _panel_with_weights([
        ("2026-02-02", "A", 100, targets[0]),
        ("2026-02-02", "B", 100, targets[1]),
        ("2026-02-03", "A", 100, 0),
        ("2026-02-03", "B", 100, 0),
    ])
    panel = prepare_daily_backtest_panel(frame)
    assert panel.loc[panel.date == "2026-02-03", "effective_weight"].tolist() == list(targets)
    assert not panel.cash_limit_applied.any()


def test_run_daily_backtest_charges_borrow_cost_on_short_exposure() -> None:
    """Borrow fees should apply only to realized short exposure."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 90.0, -0.5),
            ("2024-01-04", "AAPL", 81.0, -0.5),
        ]
    )
    frame["borrow_fee_bps"] = [0.0, 0.0, 252.0]

    results = run_daily_backtest(
        frame,
        signal_delay=1,
        borrow_fee_bps_column="borrow_fee_bps",
    )

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["short_exposure"] == pytest.approx(0.5)
    assert third_day["gross_return"] == pytest.approx(0.05)
    assert third_day["borrow_cost"] == pytest.approx(0.00005)
    assert third_day["transaction_cost"] == pytest.approx(0.00005)
    assert third_day["net_return"] == pytest.approx(0.04995)


def test_run_daily_backtest_blocks_short_targets_when_not_shortable() -> None:
    """Explicit shortable flags should prevent new realized short exposure."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 90.0, -0.5),
            ("2024-01-04", "AAPL", 81.0, -0.5),
        ]
    )
    frame["is_shortable"] = [True, True, False]

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        shortable_column="is_shortable",
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        shortable_column="is_shortable",
    )

    third_panel_row = panel.loc[panel["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_panel_row["delayed_target_weight"] == pytest.approx(-0.5)
    assert third_panel_row["short_constrained_target_weight"] == pytest.approx(0.0)
    assert third_panel_row["executed_weight"] == pytest.approx(0.0)
    assert third_panel_row["target_effective_weight_gap"] == pytest.approx(-0.5)
    assert bool(third_panel_row["short_availability_limit_applied"])

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(0.5)
    assert third_day["turnover"] == pytest.approx(0.0)
    assert third_day["gross_exposure"] == pytest.approx(0.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.5)
    assert bool(third_day["short_availability_limit_applied"])


def test_run_daily_backtest_applies_max_turnover_progressively() -> None:
    """A turnover cap should scale trades toward target weights instead of jumping fully."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        max_turnover=0.5,
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        max_turnover=0.5,
    )

    assert panel["executed_weight"].tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0])
    assert panel["turnover_limit_applied"].tolist() == [False, False, True, False]
    assert panel["target_effective_weight_gap"].tolist() == pytest.approx([0.0, 0.0, 0.5, 0.0])

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.5)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.5)
    assert bool(third_day["turnover_limit_applied"])


def test_run_daily_backtest_applies_monthly_turnover_budget() -> None:
    """A period budget should carry unused turnover and reset on new periods."""
    # 60% doubles to 75% of equity. February spends 25% topping up, leaving 35%.
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 200.0, 1.0),
            ("2024-02-01", "AAPL", 200.0, 0.0),
            ("2024-02-02", "AAPL", 200.0, 0.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        turnover_budget=0.6,
        turnover_budget_frequency="monthly",
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        turnover_budget=0.6,
        turnover_budget_frequency="monthly",
    )

    assert panel["executed_weight"].tolist() == pytest.approx(
        [0.0, 0.0, 0.6, 1.0, 0.65]
    )
    assert panel["turnover_budget_period"].tolist() == [
        "2024-01",
        "2024-01",
        "2024-01",
        "2024-02",
        "2024-02",
    ]
    assert panel["turnover_budget_applied"].tolist() == [
        False,
        False,
        True,
        False,
        True,
    ]

    january_trade = results.loc[
        results["date"] == pd.Timestamp("2024-01-04")
    ].iloc[0]
    assert january_trade["turnover"] == pytest.approx(0.6)
    assert january_trade["target_effective_weight_gap"] == pytest.approx(0.4)
    assert january_trade["turnover_budget_remaining_before"] == pytest.approx(0.6)
    assert january_trade["turnover_budget_remaining_after"] == pytest.approx(0.0)
    assert bool(january_trade["turnover_budget_applied"])

    february_trade = results.loc[
        results["date"] == pd.Timestamp("2024-02-02")
    ].iloc[0]
    assert february_trade["turnover"] == pytest.approx(0.35)
    assert february_trade["target_effective_weight_gap"] == pytest.approx(0.65)
    assert february_trade["turnover_budget_remaining_before"] == pytest.approx(0.35)
    assert february_trade["turnover_budget_remaining_after"] == pytest.approx(0.0)
    assert bool(february_trade["turnover_budget_applied"])


def test_run_daily_backtest_spreads_trades_across_execution_horizon() -> None:
    """Execution horizons should carry a rebalance target across later dates."""
    # The first third doubles to half of equity. Split the remaining half in two.
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 101.0, 1.0),
            ("2024-01-04", "AAPL", 102.0, 1.0),
            ("2024-01-05", "AAPL", 100.0, 1.0),
            ("2024-01-08", "AAPL", 200.0, 1.0),
            ("2024-01-09", "AAPL", 200.0, 1.0),
            ("2024-01-10", "AAPL", 200.0, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        rebalance_frequency="weekly",
        execution_horizon_periods=3,
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        rebalance_frequency="weekly",
        execution_horizon_periods=3,
    )

    assert panel["executed_weight"].tolist() == pytest.approx(
        [0.0, 0.0, 0.0, 0.0, 1 / 3, 0.75, 1.0]
    )
    assert panel["execution_horizon_remaining_periods"].tolist() == [
        0,
        0,
        0,
        0,
        3,
        2,
        1,
    ]
    assert panel["execution_horizon_applied"].tolist() == [
        False,
        False,
        False,
        False,
        True,
        True,
        False,
    ]
    assert panel["is_rebalance_date"].tolist() == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
    ]

    horizon_days = results.loc[
        results["date"].isin(
            pd.to_datetime(["2024-01-08", "2024-01-09", "2024-01-10"])
        )
    ]
    assert horizon_days["turnover"].tolist() == pytest.approx([1 / 3, 0.25, 0.25])
    assert horizon_days["target_effective_weight_gap"].tolist() == pytest.approx(
        [2 / 3, 0.25, 0.0]
    )
    assert horizon_days["execution_horizon_active"].tolist() == [True, True, True]
    assert horizon_days["execution_horizon_applied"].tolist() == [
        True,
        True,
        False,
    ]


def test_run_daily_backtest_applies_row_level_trade_weight_limits() -> None:
    """Explicit row-level trade limits should cap each executed weight change."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )
    frame["max_trade_weight"] = [0.0, 0.0, 0.4, 0.4]

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        max_trade_weight_column="max_trade_weight",
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        max_trade_weight_column="max_trade_weight",
    )

    final_weight = 0.44 / 1.04 + 0.4
    assert panel["executed_weight"].tolist() == pytest.approx([0.0, 0.0, 0.4, final_weight])
    assert panel["turnover_contribution"].tolist() == pytest.approx(
        [0.0, 0.0, 0.4, 0.4]
    )
    assert panel["target_effective_weight_gap"].tolist() == pytest.approx(
        [0.0, 0.0, 0.6, 1 - final_weight]
    )
    assert panel["trade_limit_applied"].tolist() == [False, False, True, True]

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.4)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.6)
    assert bool(third_day["trade_limit_applied"])
    assert not bool(third_day["turnover_limit_applied"])
    assert fourth_day["turnover"] == pytest.approx(0.4)
    assert fourth_day["target_effective_weight_gap"] == pytest.approx(1 - final_weight)
    assert bool(fourth_day["trade_limit_applied"])


def test_run_daily_backtest_applies_participation_caps() -> None:
    """Each symbol starts with zero capacity until its first close is known."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
            ("2024-01-05", "AAPL", 100.0, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        max_participation_rate=0.01,
        participation_notional=2500.0,
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        max_participation_rate=0.01,
        participation_notional=2500.0,
    )

    assert panel["participation_trade_weight_limit"].tolist() == pytest.approx(
        [0.0, 0.4, 0.4, 0.4]
    )
    assert panel["max_trade_weight"].tolist() == pytest.approx([0.0, 0.4, 0.4, 0.4])
    assert panel["executed_weight"].tolist() == pytest.approx([0.0, 0.0, 0.4, 0.8])
    assert panel["participation_limit_applied"].tolist() == [
        False,
        False,
        True,
        True,
    ]
    assert panel["trade_limit_applied"].tolist() == [False, False, True, True]

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.4)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.6)
    assert bool(third_day["participation_limit_applied"])
    assert bool(third_day["trade_limit_applied"])


def test_participation_uses_previous_session_dollar_volume_per_symbol() -> None:
    """A flat symbol returning from a gap has no previous-session quote or capacity."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "MSFT", 50.0, 1.0),
            ("2024-01-04", "MSFT", 60.0, 1.0),
            ("2024-01-04", "AAPL", 110.0, 1.0),
            ("2024-01-05", "AAPL", 120.0, 1.0),
            ("2024-01-05", "MSFT", 60.0, 1.0),
        ]
    )
    frame["volume"] = [1_000, 500, 2_000, 0, 1_000, 1_000]

    panel = prepare_daily_backtest_panel(
        frame, max_participation_rate=0.01, participation_notional=2_500.0
    )

    aapl = panel.loc[panel["symbol"] == "AAPL"]
    msft = panel.loc[panel["symbol"] == "MSFT"]
    assert aapl["participation_trade_weight_limit"].tolist() == pytest.approx(
        [0.0, 0.0, 0.0]
    )
    assert msft["participation_trade_weight_limit"].tolist() == pytest.approx([0.0, 0.1, 0.48])
    assert aapl["effective_weight"].tolist() == [0.0, 0.0, 0.0]
    assert aapl["participation_limit_applied"].tolist() == [False, False, True]
    assert pd.isna(aapl["asset_return"].iloc[1])
    assert pd.isna(aapl["delayed_target_date"].iloc[1])


def test_current_volume_cannot_change_same_period_execution_or_return() -> None:
    """Changing volume at the end of a return interval only affects later trades."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 1.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 110.0, 1.0),
        ]
    )
    changed = frame.copy()
    changed.loc[1, "volume"] = 100.0
    settings = {"max_participation_rate": 0.01, "participation_notional": 2_500.0}

    baseline = run_daily_backtest(frame, **settings)
    perturbed = run_daily_backtest(changed, **settings)

    pd.testing.assert_frame_equal(baseline.iloc[:2], perturbed.iloc[:2])
    assert baseline.loc[1, "gross_return"] == pytest.approx(0.04)
    assert baseline.loc[2, "turnover"] == pytest.approx(0.44)
    assert perturbed.loc[2, "turnover"] == pytest.approx(0.044)


def test_participation_caps_do_not_apply_on_skipped_rebalance_dates() -> None:
    """Non-rebalance dates should not report participation caps as applied."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        rebalance_frequency="weekly",
        max_participation_rate=0.01,
        participation_notional=2500.0,
    )

    third_day = panel.loc[panel["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert not bool(third_day["is_rebalance_date"])
    assert third_day["desired_weight_change"] == pytest.approx(1.0)
    assert third_day["participation_trade_weight_limit"] == pytest.approx(0.4)
    assert not bool(third_day["participation_limit_applied"])
    assert not bool(third_day["trade_limit_applied"])


def test_explicit_trade_limits_can_be_tighter_than_participation_caps() -> None:
    """Participation diagnostics should reflect whether that cap is the tighter cap."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
        ]
    )
    frame["max_trade_weight"] = 0.2

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        max_trade_weight_column="max_trade_weight",
        max_participation_rate=0.01,
        participation_notional=2500.0,
    )

    third_day = panel.loc[panel["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["participation_trade_weight_limit"] == pytest.approx(0.4)
    assert third_day["max_trade_weight"] == pytest.approx(0.2)
    assert third_day["executed_weight"] == pytest.approx(0.2)
    assert not bool(third_day["participation_limit_applied"])
    assert bool(third_day["trade_limit_applied"])


def test_run_daily_backtest_clips_small_trade_weights() -> None:
    """Minimum trade weights should drop nonzero trades below the threshold."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.00),
            ("2024-01-03", "AAPL", 100.0, 0.03),
            ("2024-01-04", "AAPL", 100.0, 0.06),
            ("2024-01-05", "AAPL", 100.0, 0.06),
        ]
    )

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        min_trade_weight=0.05,
    )
    results = run_daily_backtest(
        frame,
        signal_delay=1,
        min_trade_weight=0.05,
    )

    assert panel["desired_weight_change"].tolist() == pytest.approx(
        [0.0, 0.0, 0.03, 0.06]
    )
    assert panel["executed_weight"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.06])
    assert panel["turnover_contribution"].tolist() == pytest.approx(
        [0.0, 0.0, 0.0, 0.06]
    )
    assert panel["target_effective_weight_gap"].tolist() == pytest.approx(
        [0.0, 0.0, 0.03, 0.0]
    )
    assert panel["trade_clip_applied"].tolist() == [False, False, True, False]

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fourth_day = results.loc[results["date"] == pd.Timestamp("2024-01-05")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(0.03)
    assert third_day["turnover"] == pytest.approx(0.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.03)
    assert bool(third_day["trade_clip_applied"])
    assert fourth_day["turnover"] == pytest.approx(0.06)
    assert not bool(fourth_day["trade_clip_applied"])


def test_trade_clipping_runs_after_row_level_trade_limits() -> None:
    """A row-level cap below the minimum trade size should leave the trade unfilled."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
        ]
    )
    frame["max_trade_weight"] = 0.04

    panel = prepare_daily_backtest_panel(
        frame,
        signal_delay=1,
        max_trade_weight_column="max_trade_weight",
        min_trade_weight=0.05,
    )

    third_day = panel.loc[panel["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["desired_weight_change"] == pytest.approx(1.0)
    assert third_day["max_trade_weight"] == pytest.approx(0.04)
    assert third_day["executed_weight"] == pytest.approx(0.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(third_day["trade_limit_applied"])
    assert bool(third_day["trade_clip_applied"])


def test_run_daily_backtest_combines_trade_and_turnover_limits() -> None:
    """Daily turnover limits should scale trades after row-level limits are applied."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-02", "MSFT", 100.0, 0.0),
            ("2024-01-03", "MSFT", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-04", "MSFT", 121.0, 1.0),
        ]
    )
    frame["max_trade_weight"] = [0.0, 0.0, 0.0, 0.0, 0.8, 0.8]

    results = run_daily_backtest(
        frame,
        signal_delay=1,
        max_trade_weight_column="max_trade_weight",
        max_turnover=1.0,
    )

    third_day = results.loc[results["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(2.0)
    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(third_day["trade_limit_applied"])
    assert bool(third_day["turnover_limit_applied"])


def test_run_daily_backtest_aggregates_long_short_weights_and_nav() -> None:
    """Daily aggregation should preserve exposure and cumulative NAV behavior."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.5),
            ("2024-01-03", "AAPL", 110.0, 0.5),
            ("2024-01-02", "MSFT", 100.0, -0.5),
            ("2024-01-03", "MSFT", 90.0, -0.5),
        ]
    )

    results = run_daily_backtest(frame, signal_delay=1, transaction_cost_bps=0.0)
    second_day = results.loc[results["date"] == pd.Timestamp("2024-01-03")].iloc[0]

    assert second_day["gross_return"] == pytest.approx(0.10)
    assert second_day["net_return"] == pytest.approx(0.10)
    assert second_day["gross_exposure"] == pytest.approx(1.0)
    assert second_day["net_exposure"] == pytest.approx(0.0)
    assert second_day["holdings_count"] == 2
    assert second_day["gross_nav"] == pytest.approx(1.10)
    assert second_day["net_nav"] == pytest.approx(1.10)


@pytest.mark.parametrize("weight", [float("inf"), float("-inf")])
def test_nonfinite_targets_cannot_authorize_unbounded_buying_power(weight: float) -> None:
    frame = _panel_with_weights([("2026-02-02", "A", 100, weight)])
    with pytest.raises(BacktestError, match="non-finite.*portfolio_weight"):
        prepare_daily_backtest_panel(frame)


def test_run_daily_backtest_treats_missing_weights_as_zero_exposure() -> None:
    """Missing weight values should be interpreted as flat positions."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, None),
            ("2024-01-03", "AAPL", 110.0, None),
        ]
    )

    results = run_daily_backtest(frame, signal_delay=1)

    assert (results["gross_return"] == 0.0).all()
    assert (results["turnover"] == 0.0).all()
    assert (results["gross_exposure"] == 0.0).all()


def test_run_daily_backtest_preserves_legacy_transaction_cost_compatibility() -> None:
    """Legacy transaction_cost_bps should match commission-only split cost settings."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
        ]
    )

    legacy = run_daily_backtest(frame, signal_delay=1, transaction_cost_bps=10.0)
    split = run_daily_backtest(frame, signal_delay=1, commission_bps=10.0, slippage_bps=0.0)

    pd.testing.assert_frame_equal(legacy, split)


def test_backtest_functions_validate_inputs() -> None:
    """Invalid backtest settings and weight inputs should fail loudly."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 1.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
        ]
    )

    with pytest.raises(BacktestError, match="weight column"):
        run_daily_backtest(frame.drop(columns=["portfolio_weight"]))

    with pytest.raises(BacktestError, match="signal_delay"):
        run_daily_backtest(frame, signal_delay=0)

    with pytest.raises(BacktestError, match="transaction_cost_bps"):
        run_daily_backtest(frame, transaction_cost_bps=-1.0)

    with pytest.raises(BacktestError, match="market_impact_bps_per_turnover"):
        run_daily_backtest(frame, market_impact_bps_per_turnover=-1.0)

    with pytest.raises(BacktestError, match="rebalance_frequency"):
        run_daily_backtest(frame, rebalance_frequency="quarterly")

    with pytest.raises(BacktestError, match="fill_timing"):
        run_daily_backtest(frame, fill_timing="next_open")

    with pytest.raises(BacktestError, match="configured together"):
        run_daily_backtest(
            frame,
            rebalance_stagger_column="rebalance_bucket",
        )

    with pytest.raises(BacktestError, match="rebalance_stagger_count"):
        run_daily_backtest(
            frame.assign(rebalance_bucket=[0, 0]),
            rebalance_stagger_column="rebalance_bucket",
            rebalance_stagger_count=1,
        )

    with pytest.raises(BacktestError, match="rebalance_stagger_column"):
        run_daily_backtest(
            frame,
            rebalance_stagger_column="missing_rebalance_bucket",
            rebalance_stagger_count=2,
        )

    with pytest.raises(BacktestError, match="rebalance_stagger_column"):
        run_daily_backtest(
            frame.assign(rebalance_bucket=[0, 2]),
            rebalance_stagger_column="rebalance_bucket",
            rebalance_stagger_count=2,
        )

    with pytest.raises(BacktestError, match="rebalance_stagger_column"):
        run_daily_backtest(
            frame.assign(rebalance_bucket=[0, 0.5]),
            rebalance_stagger_column="rebalance_bucket",
            rebalance_stagger_count=2,
        )

    with pytest.raises(BacktestError, match="cannot be combined"):
        run_daily_backtest(
            frame,
            transaction_cost_bps=5.0,
            commission_bps=1.0,
        )

    with pytest.raises(BacktestError, match="market_impact_bps_per_turnover"):
        run_daily_backtest(
            frame,
            transaction_cost_bps=5.0,
            market_impact_bps_per_turnover=10.0,
        )

    with pytest.raises(BacktestError, match="commission_bps_column"):
        run_daily_backtest(frame, commission_bps_column="missing_commission_bps")

    with pytest.raises(BacktestError, match="cannot be combined"):
        run_daily_backtest(
            frame.assign(row_commission_bps=1.0),
            commission_bps=1.0,
            commission_bps_column="row_commission_bps",
        )

    with pytest.raises(BacktestError, match="cannot be combined"):
        run_daily_backtest(
            frame.assign(row_slippage_bps=1.0),
            transaction_cost_bps=5.0,
            slippage_bps_column="row_slippage_bps",
        )

    with pytest.raises(BacktestError, match="row_commission_bps"):
        run_daily_backtest(
            frame.assign(row_commission_bps=[1.0, None]),
            commission_bps_column="row_commission_bps",
        )

    with pytest.raises(BacktestError, match="row_slippage_bps"):
        run_daily_backtest(
            frame.assign(row_slippage_bps=[1.0, -1.0]),
            slippage_bps_column="row_slippage_bps",
        )

    with pytest.raises(BacktestError, match="liquidity_bucket_column"):
        run_daily_backtest(
            frame,
            liquidity_bucket_column="missing_liquidity_bucket",
            slippage_bps_by_liquidity_bucket={"high": 2.0},
        )

    with pytest.raises(BacktestError, match="unmapped liquidity bucket"):
        run_daily_backtest(
            frame.assign(liquidity_bucket=["high", "low"]),
            liquidity_bucket_column="liquidity_bucket",
            slippage_bps_by_liquidity_bucket={"high": 2.0},
        )

    with pytest.raises(BacktestError, match="liquidity-bucket slippage"):
        run_daily_backtest(
            frame.assign(liquidity_bucket=["high", "high"]),
            slippage_bps=1.0,
            liquidity_bucket_column="liquidity_bucket",
            slippage_bps_by_liquidity_bucket={"high": 2.0},
        )

    with pytest.raises(BacktestError, match="borrow_fee_bps_column"):
        run_daily_backtest(frame, borrow_fee_bps_column="missing_borrow_fee_bps")

    with pytest.raises(BacktestError, match="borrow_fee_bps"):
        run_daily_backtest(
            frame.assign(borrow_fee_bps=[0.0, None]),
            borrow_fee_bps_column="borrow_fee_bps",
        )

    with pytest.raises(BacktestError, match="borrow_fee_bps"):
        run_daily_backtest(
            frame.assign(borrow_fee_bps=[0.0, -1.0]),
            borrow_fee_bps_column="borrow_fee_bps",
        )

    with pytest.raises(BacktestError, match="shortable_column"):
        run_daily_backtest(frame, shortable_column="missing_is_shortable")

    with pytest.raises(BacktestError, match="tradable_column"):
        run_daily_backtest(frame, tradable_column="missing_is_tradable")

    with pytest.raises(BacktestError, match="can_buy_column"):
        run_daily_backtest(frame, can_buy_column="missing_can_buy")

    with pytest.raises(BacktestError, match="can_sell_column"):
        run_daily_backtest(frame, can_sell_column="missing_can_sell")

    with pytest.raises(BacktestError, match="shortable_column"):
        run_daily_backtest(
            frame.assign(is_shortable=[True, None]),
            shortable_column="is_shortable",
        )

    with pytest.raises(BacktestError, match="tradable_column"):
        run_daily_backtest(
            frame.assign(is_tradable=[True, None]),
            tradable_column="is_tradable",
        )

    with pytest.raises(BacktestError, match="can_buy_column"):
        run_daily_backtest(
            frame.assign(can_buy=[True, None]),
            can_buy_column="can_buy",
        )

    with pytest.raises(BacktestError, match="can_sell_column"):
        run_daily_backtest(
            frame.assign(can_sell=[True, None]),
            can_sell_column="can_sell",
        )

    with pytest.raises(BacktestError, match="shortable_column"):
        run_daily_backtest(
            frame.assign(is_shortable=[True, "yes"]),
            shortable_column="is_shortable",
        )

    with pytest.raises(BacktestError, match="tradable_column"):
        run_daily_backtest(
            frame.assign(is_tradable=[True, "yes"]),
            tradable_column="is_tradable",
        )

    with pytest.raises(BacktestError, match="can_buy_column"):
        run_daily_backtest(
            frame.assign(can_buy=[True, "yes"]),
            can_buy_column="can_buy",
        )

    with pytest.raises(BacktestError, match="can_sell_column"):
        run_daily_backtest(
            frame.assign(can_sell=[True, "yes"]),
            can_sell_column="can_sell",
        )

    with pytest.raises(BacktestError, match="max_trade_weight_column"):
        run_daily_backtest(frame, max_trade_weight_column="missing_max_trade_weight")

    with pytest.raises(BacktestError, match="max_trade_weight"):
        run_daily_backtest(
            frame.assign(max_trade_weight=[1.0, None]),
            max_trade_weight_column="max_trade_weight",
        )

    with pytest.raises(BacktestError, match="max_trade_weight"):
        run_daily_backtest(
            frame.assign(max_trade_weight=[1.0, -0.1]),
            max_trade_weight_column="max_trade_weight",
        )

    with pytest.raises(BacktestError, match="configured together"):
        run_daily_backtest(frame, max_participation_rate=0.10)

    with pytest.raises(BacktestError, match="max_participation_rate"):
        run_daily_backtest(
            frame,
            max_participation_rate=1.10,
            participation_notional=1000.0,
        )

    with pytest.raises(BacktestError, match="partial_rebalance_fraction"):
        run_daily_backtest(frame, partial_rebalance_fraction=0.0)

    with pytest.raises(BacktestError, match="partial_rebalance_fraction"):
        run_daily_backtest(frame, partial_rebalance_fraction=1.1)

    with pytest.raises(BacktestError, match="partial_rebalance_fraction"):
        run_daily_backtest(frame, partial_rebalance_fraction=True)  # type: ignore[arg-type]

    with pytest.raises(BacktestError, match="participation_notional"):
        run_daily_backtest(
            frame,
            max_participation_rate=0.10,
            participation_notional=0.0,
        )

    with pytest.raises(BacktestError, match="min_trade_weight"):
        run_daily_backtest(frame, min_trade_weight=-0.01)

    with pytest.raises(BacktestError, match="execution_horizon_periods"):
        run_daily_backtest(frame, execution_horizon_periods=0)

    with pytest.raises(BacktestError, match="max_turnover"):
        run_daily_backtest(frame, max_turnover=-0.1)

    with pytest.raises(BacktestError, match="turnover_budget"):
        run_daily_backtest(frame, turnover_budget=-0.1)

    with pytest.raises(BacktestError, match="turnover_budget_frequency"):
        run_daily_backtest(
            frame,
            turnover_budget=1.0,
            turnover_budget_frequency="weekly",
        )

    with pytest.raises(BacktestError, match="initial_nav"):
        run_daily_backtest(frame, initial_nav=0.0)

    bad_frame = frame.copy()
    bad_frame["portfolio_weight"] = bad_frame["portfolio_weight"].astype("object")
    bad_frame.loc[0, "portfolio_weight"] = "bad"
    with pytest.raises(BacktestError, match="invalid numeric values"):
        prepare_daily_backtest_panel(bad_frame)


def _panel_with_weights(
    rows: list[tuple[str, str, float, float | None]]
) -> pd.DataFrame:
    """Build a minimal OHLCV panel with an attached target weight column."""
    records = []
    for date, symbol, close, portfolio_weight in rows:
        records.append(
            {
                "date": date,
                "symbol": symbol,
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 1_000.0,
                "portfolio_weight": portfolio_weight,
            }
        )
    return pd.DataFrame(records)
