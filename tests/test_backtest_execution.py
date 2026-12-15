"""Tests for target-weight order diagnostics."""

from __future__ import annotations

import pandas as pd
import pytest

from alphaforge.backtest import BacktestError, generate_target_weight_orders


def test_generate_target_weight_orders_applies_signal_delay_without_lookahead() -> None:
    """A target observed on day t should not create an order until after the delay."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )

    orders = generate_target_weight_orders(frame, signal_delay=1)

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-04")]
    assert orders["symbol"].tolist() == ["AAPL"]
    assert orders["desired_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["executed_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["previous_weight"].tolist() == pytest.approx([0.0])
    assert orders["executed_weight"].tolist() == pytest.approx([1.0])
    assert orders["desired_order_side"].tolist() == ["buy"]
    assert orders["executed_order_side"].tolist() == ["buy"]


def test_generate_target_weight_orders_exposes_skipped_rebalance_orders() -> None:
    """Non-rebalance dates should keep target gaps visible without executing trades."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        rebalance_frequency="weekly",
    )

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-04")]
    assert orders["desired_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.0])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["desired_order_side"].tolist() == ["buy"]
    assert orders["executed_order_side"].tolist() == ["hold"]
    assert not bool(orders["is_rebalance_date"].iloc[0])


def test_equal_price_moves_do_not_create_rounding_orders() -> None:
    """An unchanged fully invested 25/75 book should have only its two entries."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "A", 100.0, 0.25),
            ("2024-01-02", "B", 100.0, 0.75),
            ("2024-01-03", "A", 99.0, 0.25),
            ("2024-01-03", "B", 99.0, 0.75),
            ("2024-01-04", "A", 99.0, 0.25),
            ("2024-01-04", "B", 99.0, 0.75),
        ]
    )
    orders = generate_target_weight_orders(frame)

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-03")] * 2
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.25, 0.75])


def test_generate_target_weight_orders_exposes_turnover_limited_orders() -> None:
    """Turnover caps should show both the executed trade and remaining target gap."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        max_turnover=0.5,
    )

    assert orders["date"].tolist() == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-05"),
    ]
    assert orders["previous_weight"].tolist() == pytest.approx([0.0, 0.55 / 1.05])
    assert orders["desired_order_weight"].tolist() == pytest.approx([1.0, 0.50 / 1.05])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.5, 0.50 / 1.05])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([0.5, 0.0])
    assert orders["realized_turnover_contribution"].tolist() == pytest.approx(
        [0.5, 0.50 / 1.05]
    )
    assert orders["target_return_contribution"].tolist() == pytest.approx([0.10, 0.10])
    assert orders["executed_return_contribution"].tolist() == pytest.approx(
        [0.05, 0.10]
    )
    assert orders["gross_implementation_shortfall"].tolist() == pytest.approx(
        [0.05, 0.0]
    )
    assert orders["turnover_limit_applied"].tolist() == [True, False]


def test_generate_target_weight_orders_exposes_turnover_budget_orders() -> None:
    """Turnover budgets should expose budget-limited orders and remaining budget."""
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

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        turnover_budget=0.6,
        turnover_budget_frequency="monthly",
    )

    assert orders["date"].tolist() == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-02-02"),
    ]
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.6, 0.25, -0.35])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([0.4, 0.0, -0.65])
    assert orders["turnover_budget_period"].tolist() == [
        "2024-01",
        "2024-02",
        "2024-02",
    ]
    assert orders["turnover_budget_applied"].tolist() == [True, False, True]
    assert orders["turnover_budget_remaining_after"].tolist() == pytest.approx(
        [0.0, 0.35, 0.0]
    )


def test_generate_target_weight_orders_exposes_execution_horizon_orders() -> None:
    """Execution horizons should expose carried orders on non-rebalance dates."""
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

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        rebalance_frequency="weekly",
        execution_horizon_periods=3,
    )

    assert orders["date"].tolist() == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-05"),
        pd.Timestamp("2024-01-08"),
        pd.Timestamp("2024-01-09"),
        pd.Timestamp("2024-01-10"),
    ]
    assert orders["executed_order_weight"].tolist() == pytest.approx(
        [0.0, 0.0, 1 / 3, 0.25, 0.25]
    )
    assert orders["unfilled_order_weight"].tolist() == pytest.approx(
        [1.0, 1.0, 2 / 3, 0.25, 0.0]
    )
    assert orders["execution_horizon_remaining_periods"].tolist() == [0, 0, 3, 2, 1]
    assert orders["execution_horizon_applied"].tolist() == [
        False,
        False,
        True,
        True,
        False,
    ]
    assert orders["is_rebalance_date"].tolist() == [False, False, True, False, False]


def test_generate_target_weight_orders_exposes_partial_rebalance_orders() -> None:
    """Partial rebalancing should expose reduced orders and remaining target gaps."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
            ("2024-01-05", "AAPL", 100.0, 1.0),
        ]
    )

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        partial_rebalance_fraction=0.5,
    )

    assert orders["date"].tolist() == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-05"),
    ]
    assert orders["partial_rebalance_target_weight"].tolist() == pytest.approx(
        [0.5, 0.75]
    )
    assert orders["desired_order_weight"].tolist() == pytest.approx([1.0, 0.5])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.5, 0.25])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([0.5, 0.25])
    assert orders["partial_rebalance_applied"].tolist() == [True, True]


def test_generate_target_weight_orders_exposes_trade_limited_orders() -> None:
    """Row-level trade limits should show executed and unfilled order weights."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )
    frame["max_trade_weight"] = [0.0, 0.0, 0.4, 0.4]

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        max_trade_weight_column="max_trade_weight",
    )

    assert orders["date"].tolist() == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-05"),
    ]
    assert orders["max_trade_weight"].tolist() == pytest.approx([0.4, 0.4])
    remaining = 1.0 - 0.44 / 1.04
    assert orders["desired_order_weight"].tolist() == pytest.approx([1.0, remaining])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.4, 0.4])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([0.6, remaining - 0.4])
    assert orders["realized_turnover_contribution"].tolist() == pytest.approx(
        [0.4, 0.4]
    )
    assert orders["trade_limit_applied"].tolist() == [True, True]
    assert orders["turnover_limit_applied"].tolist() == [False, False]


def test_generate_target_weight_orders_exposes_participation_limited_orders() -> None:
    """Participation caps should be visible in target-weight order diagnostics."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
            ("2024-01-05", "AAPL", 100.0, 1.0),
        ]
    )

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        max_participation_rate=0.01,
        participation_notional=2500.0,
    )

    assert orders["date"].tolist() == [
        pd.Timestamp("2024-01-04"),
        pd.Timestamp("2024-01-05"),
    ]
    assert orders["participation_trade_weight_limit"].tolist() == pytest.approx(
        [0.4, 0.4]
    )
    assert orders["max_trade_weight"].tolist() == pytest.approx([0.4, 0.4])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.4, 0.4])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([0.6, 0.2])
    assert orders["participation_limit_applied"].tolist() == [True, True]


def test_generate_target_weight_orders_exposes_trade_clipped_orders() -> None:
    """Minimum trade clipping should be visible in order diagnostics."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.00),
            ("2024-01-03", "AAPL", 100.0, 0.03),
            ("2024-01-04", "AAPL", 100.0, 0.06),
        ]
    )

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        min_trade_weight=0.05,
    )

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-04")]
    assert orders["desired_order_weight"].tolist() == pytest.approx([0.03])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.0])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([0.03])
    assert orders["desired_order_side"].tolist() == ["buy"]
    assert orders["executed_order_side"].tolist() == ["hold"]
    assert orders["trade_clip_applied"].tolist() == [True]


def test_generate_target_weight_orders_exposes_short_availability_limits() -> None:
    """Short availability constraints should leave a visible unfilled order."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 90.0, -0.5),
            ("2024-01-04", "AAPL", 81.0, -0.5),
        ]
    )
    frame["is_shortable"] = [True, True, False]

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        shortable_column="is_shortable",
    )

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-04")]
    assert orders["is_shortable"].tolist() == [False]
    assert orders["delayed_target_weight"].tolist() == pytest.approx([-0.5])
    assert orders["short_constrained_target_weight"].tolist() == pytest.approx([0.0])
    assert orders["desired_order_weight"].tolist() == pytest.approx([-0.5])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.0])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([-0.5])
    assert orders["short_availability_limit_applied"].tolist() == [True]
    assert orders["desired_order_side"].tolist() == ["sell"]
    assert orders["executed_order_side"].tolist() == ["hold"]


def test_generate_target_weight_orders_exposes_tradability_limits() -> None:
    """Untradable rows should leave visible unfilled target-weight orders."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )
    frame["is_tradable"] = [True, True, False]

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        tradable_column="is_tradable",
    )

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-04")]
    assert orders["is_tradable"].tolist() == [False]
    assert orders["tradability_constrained_target_weight"].tolist() == pytest.approx(
        [0.0]
    )
    assert orders["desired_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.0])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["tradability_limit_applied"].tolist() == [True]
    assert orders["desired_order_side"].tolist() == ["buy"]
    assert orders["executed_order_side"].tolist() == ["hold"]


def test_generate_target_weight_orders_exposes_directional_trade_limits() -> None:
    """Direction-specific limits should leave visible unfilled order weight."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )
    frame["can_buy"] = [True, True, False]

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        can_buy_column="can_buy",
    )

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-04")]
    assert orders["is_buyable"].tolist() == [False]
    assert orders["is_sellable"].tolist() == [True]
    assert orders["direction_constrained_target_weight"].tolist() == pytest.approx(
        [0.0]
    )
    assert orders["desired_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["executed_order_weight"].tolist() == pytest.approx([0.0])
    assert orders["unfilled_order_weight"].tolist() == pytest.approx([1.0])
    assert orders["buy_limit_applied"].tolist() == [True]
    assert orders["sell_limit_applied"].tolist() == [False]
    assert orders["desired_order_side"].tolist() == ["buy"]
    assert orders["executed_order_side"].tolist() == ["hold"]


def test_generate_target_weight_orders_exposes_staggered_rebalance_skips() -> None:
    """Inactive stagger buckets should leave visible unfilled order weight."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
            ("2024-01-02", "MSFT", 100.0, 0.0),
            ("2024-01-03", "MSFT", 100.0, 1.0),
            ("2024-01-04", "MSFT", 100.0, 1.0),
        ]
    )
    frame["rebalance_bucket"] = [0, 0, 0, 1, 1, 1]

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        rebalance_stagger_column="rebalance_bucket",
        rebalance_stagger_count=2,
    )

    skipped = orders.loc[orders["symbol"] == "MSFT"].iloc[0]
    assert bool(skipped["is_base_rebalance_date"])
    assert not bool(skipped["is_rebalance_date"])
    assert skipped["rebalance_stagger_bucket"] == 1
    assert skipped["active_rebalance_stagger_bucket"] == 0
    assert skipped["desired_order_weight"] == pytest.approx(1.0)
    assert skipped["executed_order_weight"] == pytest.approx(0.0)
    assert skipped["unfilled_order_weight"] == pytest.approx(1.0)
    assert bool(skipped["rebalance_stagger_skipped"])


def test_generate_target_weight_orders_supports_next_close_fill_timing() -> None:
    """Next-close fills should delay executable target-weight orders by one period."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        fill_timing="next_close",
    )

    assert orders["date"].tolist() == [pd.Timestamp("2024-01-05")]
    assert orders["signal_delayed_target_weight"].tolist() == pytest.approx([1.0])
    assert orders["delayed_target_weight"].tolist() == pytest.approx([1.0])
    assert orders["fill_timing"].tolist() == ["next_close"]
    assert orders["fill_delay_periods"].tolist() == [1]
    assert orders["execution_delay_periods"].tolist() == [2]
    assert orders["executed_order_weight"].tolist() == pytest.approx([1.0])


def test_generate_target_weight_orders_filters_small_diagnostics() -> None:
    """The minimum order threshold should suppress tiny desired and executed deltas."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 0.001),
            ("2024-01-04", "AAPL", 121.0, 0.001),
        ]
    )

    orders = generate_target_weight_orders(
        frame,
        signal_delay=1,
        min_order_weight=0.01,
    )

    assert orders.empty


def test_generate_target_weight_orders_validates_inputs() -> None:
    """Order diagnostics should preserve fail-fast backtest input validation."""
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
        ]
    )

    with pytest.raises(BacktestError, match="min_order_weight"):
        generate_target_weight_orders(frame, min_order_weight=-0.1)

    with pytest.raises(BacktestError, match="fill_timing"):
        generate_target_weight_orders(frame, fill_timing="next_open")

    with pytest.raises(BacktestError, match="configured together"):
        generate_target_weight_orders(
            frame,
            rebalance_stagger_column="rebalance_bucket",
        )

    with pytest.raises(BacktestError, match="weight column"):
        generate_target_weight_orders(frame.drop(columns=["portfolio_weight"]))

    with pytest.raises(BacktestError, match="max_trade_weight_column"):
        generate_target_weight_orders(
            frame,
            max_trade_weight_column="missing_max_trade_weight",
        )

    with pytest.raises(BacktestError, match="shortable_column"):
        generate_target_weight_orders(frame, shortable_column="missing_is_shortable")

    with pytest.raises(BacktestError, match="tradable_column"):
        generate_target_weight_orders(frame, tradable_column="missing_is_tradable")

    with pytest.raises(BacktestError, match="can_buy_column"):
        generate_target_weight_orders(frame, can_buy_column="missing_can_buy")

    with pytest.raises(BacktestError, match="can_sell_column"):
        generate_target_weight_orders(frame, can_sell_column="missing_can_sell")

    with pytest.raises(BacktestError, match="min_trade_weight"):
        generate_target_weight_orders(frame, min_trade_weight=-0.01)


def _panel_with_weights(
    rows: list[tuple[str, str, float, float | None]],
) -> pd.DataFrame:
    """Build a minimal OHLCV panel with an attached target weight column."""
    records = []
    for date, symbol, close, weight in rows:
        records.append(
            {
                "date": date,
                "symbol": symbol,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 1_000,
                "portfolio_weight": weight,
            }
        )
    return pd.DataFrame(records)
