"""Tests for config-driven CLI pipeline assembly helpers."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.pipeline import (
    align_benchmark_to_backtest,
    build_dataset_from_config,
    run_backtest_from_config,
    run_backtest_with_config,
    signal_parameters_from_config,
)
from alphaforge.common import LiquiditySlippageBucketConfig, load_pipeline_config


def test_run_backtest_from_config_attaches_strict_benchmark_columns() -> None:
    """Pipeline backtests should preserve exact-date benchmark-relative diagnostics."""
    config = load_pipeline_config("configs/stage3_benchmark_example.toml")

    backtest = run_backtest_from_config(config)

    assert {
        "benchmark_return",
        "excess_return",
        "benchmark_nav",
        "relative_return",
        "relative_nav",
    }.issubset(backtest.columns)
    assert backtest["benchmark_return"].notna().all()


def test_align_benchmark_to_backtest_rejects_misaligned_dates() -> None:
    """Benchmark attachment should fail loudly instead of silently reindexing."""
    backtest = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "net_return": [0.01, -0.02],
        }
    )
    benchmark = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-04"]),
            "benchmark_return": [0.005, -0.01],
        }
    )

    with pytest.raises(WorkflowError, match="benchmark returns must align exactly"):
        align_benchmark_to_backtest(backtest, benchmark)


def test_build_dataset_from_config_supports_benchmark_features() -> None:
    """Dataset assembly should continue loading required benchmark inputs on demand."""
    base_config = load_pipeline_config("configs/stage3_benchmark_example.toml")
    config = replace(
        base_config,
        dataset=replace(base_config.dataset, benchmark_rolling_window=3),
    )

    dataset = build_dataset_from_config(config)

    assert "rolling_benchmark_beta_3d" in dataset.columns
    assert "rolling_benchmark_correlation_3d" in dataset.columns


def test_preloaded_reporting_benchmark_does_not_enable_unrequested_features() -> None:
    config = load_pipeline_config("configs/stage3_benchmark_example.toml")
    benchmark = pd.read_csv(config.benchmark.path, parse_dates=["date"])
    baseline = build_dataset_from_config(config)
    with_benchmark = build_dataset_from_config(config, benchmark_returns=benchmark)
    pd.testing.assert_frame_equal(with_benchmark, baseline)
    assert "rolling_benchmark_beta_20d" not in with_benchmark


def test_run_backtest_with_config_applies_fill_timing() -> None:
    """Config-driven backtests should preserve explicit fill timing assumptions."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(base_config.backtest, fill_timing="next_close"),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
            ("2024-01-05", "AAPL", 133.1, 1.0),
        ]
    )

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    fourth_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-05")].iloc[0]
    assert third_day["gross_return"] == pytest.approx(0.0)
    assert third_day["gross_exposure"] == pytest.approx(0.0)
    assert fourth_day["gross_return"] == pytest.approx(0.10)
    assert fourth_day["gross_exposure"] == pytest.approx(1.0)


def test_run_backtest_with_config_applies_row_level_cost_bps() -> None:
    """Config-driven backtests should pass row-level cost columns to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            transaction_cost_bps=None,
            commission_bps=0.0,
            slippage_bps=0.0,
            commission_bps_column="row_commission_bps",
            slippage_bps_column="row_slippage_bps",
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
        ]
    )
    frame["row_commission_bps"] = [0.0, 0.0, 4.0]
    frame["row_slippage_bps"] = [0.0, 0.0, 6.0]

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["commission_cost"] == pytest.approx(0.0004)
    assert third_day["slippage_cost"] == pytest.approx(0.0006)
    assert third_day["transaction_cost"] == pytest.approx(0.001)


def test_run_backtest_with_config_applies_liquidity_bucket_slippage() -> None:
    """Config-driven backtests should pass liquidity-bucket slippage settings."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            transaction_cost_bps=None,
            slippage_bps=0.0,
            liquidity_bucket_column="liquidity_bucket",
            slippage_bps_by_liquidity_bucket=(
                LiquiditySlippageBucketConfig("high", 2.0),
                LiquiditySlippageBucketConfig("low", 12.0),
            ),
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 0.0),
        ]
    )
    frame["liquidity_bucket"] = ["high", "high", "low"]

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["slippage_cost"] == pytest.approx(0.0012)


def test_run_backtest_with_config_applies_market_impact_costs() -> None:
    """Config-driven backtests should pass market-impact approximation settings."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            transaction_cost_bps=None,
            slippage_bps=0.0,
            market_impact_bps_per_turnover=20.0,
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 0.5),
            ("2024-01-04", "AAPL", 121.0, 0.0),
        ]
    )

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(0.5)
    assert third_day["market_impact_cost"] == pytest.approx(0.0005)
    assert third_day["transaction_cost"] == pytest.approx(0.0005)


def test_run_backtest_with_config_applies_row_level_trade_limits() -> None:
    """Config-driven backtests should pass row-level trade limits to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            max_trade_weight_column="max_trade_weight",
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )
    frame["max_trade_weight"] = [0.0, 0.0, 0.4]

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.4)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.6)
    assert bool(third_day["trade_limit_applied"])


def test_run_backtest_with_config_applies_participation_caps() -> None:
    """Config-driven backtests should pass participation caps to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            max_participation_rate=0.01,
            participation_notional=2500.0,
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
        ]
    )

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.4)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.6)
    assert bool(third_day["participation_limit_applied"])


def test_run_backtest_with_config_applies_trade_clipping() -> None:
    """Config-driven backtests should pass minimum trade clipping to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            min_trade_weight=0.05,
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.00),
            ("2024-01-03", "AAPL", 100.0, 0.03),
            ("2024-01-04", "AAPL", 100.0, 0.06),
        ]
    )

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(0.03)
    assert third_day["turnover"] == pytest.approx(0.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.03)
    assert bool(third_day["trade_clip_applied"])


def test_run_backtest_with_config_applies_borrow_fee_column() -> None:
    """Config-driven backtests should pass borrow fee columns to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            borrow_fee_bps_column="borrow_fee_bps",
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 90.0, -0.5),
            ("2024-01-04", "AAPL", 81.0, -0.5),
        ]
    )
    frame["borrow_fee_bps"] = [0.0, 0.0, 252.0]

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["short_exposure"] == pytest.approx(0.5)
    assert third_day["borrow_cost"] == pytest.approx(0.00005)


def test_run_backtest_with_config_applies_shortable_column() -> None:
    """Config-driven backtests should pass short availability flags to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            shortable_column="is_shortable",
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 90.0, -0.5),
            ("2024-01-04", "AAPL", 81.0, -0.5),
        ]
    )
    frame["is_shortable"] = [True, True, False]

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(0.0)
    assert third_day["gross_exposure"] == pytest.approx(0.0)
    assert bool(third_day["short_availability_limit_applied"])


def test_run_backtest_with_config_applies_tradable_column() -> None:
    """Config-driven backtests should pass tradability flags to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            tradable_column="is_tradable",
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )
    frame["is_tradable"] = [True, True, False]

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(0.0)
    assert third_day["gross_exposure"] == pytest.approx(0.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(third_day["tradability_limit_applied"])


def test_run_backtest_with_config_applies_directional_trade_columns() -> None:
    """Config-driven backtests should pass buy/sell execution flags to the engine."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            can_buy_column="can_buy",
            can_sell_column="can_sell",
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 110.0, 1.0),
            ("2024-01-04", "AAPL", 121.0, 1.0),
        ]
    )
    frame["can_buy"] = [True, True, False]
    frame["can_sell"] = [True, True, True]

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(0.0)
    assert third_day["gross_exposure"] == pytest.approx(0.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(third_day["buy_limit_applied"])
    assert not bool(third_day["sell_limit_applied"])


def test_run_backtest_with_config_applies_staggered_rebalancing() -> None:
    """Config-driven backtests should pass explicit rebalance buckets."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            rebalance_stagger_column="rebalance_bucket",
            rebalance_stagger_count=2,
        ),
    )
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

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["turnover"] == pytest.approx(1.0)
    assert third_day["gross_exposure"] == pytest.approx(1.0)
    assert third_day["target_effective_weight_gap"] == pytest.approx(1.0)
    assert bool(third_day["is_base_rebalance_date"])
    assert bool(third_day["rebalance_stagger_skipped"])


def test_run_backtest_with_config_applies_partial_rebalance_fraction() -> None:
    """Config-driven backtests should pass partial rebalance settings."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            partial_rebalance_fraction=0.5,
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 100.0, 1.0),
            ("2024-01-04", "AAPL", 100.0, 1.0),
        ]
    )

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.5)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.5)
    assert bool(third_day["partial_rebalance_applied"])


def test_run_backtest_with_config_applies_turnover_budget() -> None:
    """Config-driven backtests should pass turnover budget settings."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            turnover_budget=0.6,
            turnover_budget_frequency="monthly",
        ),
    )
    frame = _panel_with_weights(
        [
            ("2024-01-02", "AAPL", 100.0, 0.0),
            ("2024-01-03", "AAPL", 101.0, 1.0),
            ("2024-01-04", "AAPL", 102.0, 1.0),
        ]
    )

    backtest = run_backtest_with_config(frame, config=config)

    third_day = backtest.loc[backtest["date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert third_day["target_turnover"] == pytest.approx(1.0)
    assert third_day["turnover"] == pytest.approx(0.6)
    assert third_day["target_effective_weight_gap"] == pytest.approx(0.4)
    assert third_day["turnover_budget_period"] == "2024-01"
    assert bool(third_day["turnover_budget_applied"])


def test_run_backtest_with_config_applies_execution_horizon() -> None:
    """Config-driven backtests should pass execution horizon settings."""
    base_config = load_pipeline_config("configs/sample_pipeline.toml")
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            rebalance_frequency="weekly",
            execution_horizon_periods=3,
        ),
    )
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

    backtest = run_backtest_with_config(frame, config=config)

    horizon_days = backtest.loc[
        backtest["date"].isin(
            pd.to_datetime(["2024-01-08", "2024-01-09", "2024-01-10"])
        )
    ]
    assert horizon_days["turnover"].tolist() == pytest.approx([1 / 3, 0.25, 0.25])
    assert horizon_days["execution_horizon_applied"].tolist() == [
        True,
        True,
        False,
    ]


def test_signal_parameters_from_config_keeps_only_explicit_factor_parameters() -> None:
    """Signal metadata should receive only configured factor parameters."""
    config = load_pipeline_config("configs/trend_example.toml")

    assert config.signal is not None
    assert signal_parameters_from_config(config.signal) == {
        "short_window": 2,
        "long_window": 4,
    }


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
