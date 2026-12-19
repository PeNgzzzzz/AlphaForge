"""Split-adjusted returns and as-traded observations use different units."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.backtest import prepare_daily_backtest_panel
from alphaforge.cli.pipeline import build_dataset_from_config
from alphaforge.cli.research_metadata import (
    build_dataset_feature_metadata_from_config,
    build_signal_pipeline_metadata_from_config,
)
from alphaforge.common.config import AlphaForgeConfig, parse_pipeline_config
from alphaforge.data import DataValidationError, apply_split_adjustments
from alphaforge.features import build_research_dataset
from alphaforge.portfolio import build_long_only_weights
from alphaforge.signals import add_mean_reversion_signal, add_momentum_signal, add_trend_signal


@pytest.fixture
def split_config(tmp_path: Path) -> AlphaForgeConfig:
    dates = pd.bdate_range("2026-02-02", periods=5)
    prices = pd.DataFrame(
        [
            (date, symbol, price, price, price, price, volume)
            for date, close, shares_traded in zip(
                dates, [98, 100, 100, 50, 51], [1000, 1000, 1000, 2000, 2000],
            )
            for symbol, price, volume in [("A", close, shares_traded), ("B", 80, 1000)]
        ],
        columns=["date", "symbol", "open", "high", "low", "close", "volume"],
    )
    prices.to_csv(tmp_path / "prices.csv", index=False)
    (tmp_path / "actions.csv").write_text(
        "symbol,ex_date,action_type,split_ratio\nA,2026-02-05,split,2\n", encoding="utf-8",
    )
    (tmp_path / "shares.csv").write_text(
        "symbol,effective_date,shares_outstanding\nA,2026-02-02,1000000\n"
        "A,2026-02-05,2000000\nB,2026-02-02,1000000\n", encoding="utf-8",
    )
    (tmp_path / "fundamentals.csv").write_text(
        "symbol,period_end_date,release_date,metric_name,metric_value\n"
        "A,2025-09-30,2026-02-02,eps,5\nA,2025-12-31,2026-02-04,eps,2.5\n",
        encoding="utf-8",
    )
    return parse_pipeline_config(
        {
            "data": {"path": "prices.csv", "price_adjustment": "split_adjusted"},
            "corporate_actions": {"path": "actions.csv"},
            "shares_outstanding": {"path": "shares.csv"},
            "fundamentals": {"path": "fundamentals.csv"},
            "signal": {"name": "momentum", "lookback": 1},
            "dataset": {
                "include_market_cap": True, "market_cap_bucket_count": 2,
                "valuation_metrics": ["eps"], "average_volume_window": 2,
            },
            "universe": {
                "min_price": 75, "min_average_volume": 1000,
                "min_average_dollar_volume": 95000, "lag": 1,
            },
        },
        config_path=tmp_path / "test.toml",
    )


def test_future_split_preserves_prior_decisions_and_capitalization(
    split_config: AlphaForgeConfig,
) -> None:
    raw_config = replace(split_config, data=replace(split_config.data, price_adjustment="raw"))
    original = build_dataset_from_config(raw_config)
    adjusted = build_dataset_from_config(split_config)
    stable = [
        "date", "symbol", "universe_lagged_close", "rolling_average_volume_2d",
        "daily_dollar_volume", "is_universe_eligible", "market_cap", "market_cap_bucket",
        "valuation_eps_to_price",
    ]
    pd.testing.assert_frame_equal(original[stable], adjusted[stable], check_exact=True)
    stock = adjusted.loc[adjusted.symbol.eq("A")].set_index("date")
    assert stock.is_universe_eligible.tolist() == [False, False, True, True, False]
    assert stock.loc["2026-02-05", "universe_lagged_close"] == 100
    assert stock.loc["2026-02-06", "universe_lagged_close"] == 50
    assert stock.market_cap.tolist() == [98e6, 100e6, 100e6, 100e6, 102e6]
    assert stock.market_cap_bucket.tolist() == [2] * 5
    assert stock.valuation_eps_to_price.iloc[1:4].tolist() == pytest.approx([0.05] * 3)
    assert stock.daily_return.iloc[1:].tolist() == pytest.approx([100 / 98 - 1, 0, 0, 0.02])
    assert stock.forward_return_1d.iloc[:-1].tolist() == pytest.approx(
        stock.daily_return.iloc[1:].tolist()
    )


@pytest.mark.parametrize("window", [1, 2])
def test_future_split_cannot_inflate_prior_volume_filter(
    split_config: AlphaForgeConfig, window: int,
) -> None:
    config = replace(
        split_config,
        universe=replace(
            split_config.universe,
            min_price=None,
            min_average_volume=1500,
            average_volume_window=window,
        ),
    )
    dataset = build_dataset_from_config(config)
    stock = dataset.loc[dataset.symbol.eq("A")].set_index("date")
    assert stock.loc["2026-02-05", f"universe_lagged_average_volume_{window}d"] == 1000
    assert not stock.loc["2026-02-05", "is_universe_eligible"]
    assert stock.loc["2026-02-06", "is_universe_eligible"]


def test_future_split_cannot_break_a_tie_or_change_prior_returns() -> None:
    """Rounding 106 / 3 on only one symbol used to change the top-ranked stock."""
    prices = pd.DataFrame(
        [
            (date, symbol, close, close, close, close, 1000)
            for date, close in zip(pd.bdate_range("2026-02-02", periods=3), [96, 106, 110])
            for symbol in ("A", "B")
        ],
        columns=["date", "symbol", "open", "high", "low", "close", "volume"],
    )
    future_split = pd.DataFrame(
        [{"symbol": "A", "ex_date": "2026-02-05", "action_type": "split", "split_ratio": 3}]
    )

    def decisions(market: pd.DataFrame) -> pd.DataFrame:
        frame = build_research_dataset(market)
        frame = add_momentum_signal(frame, lookback=1, signal_column="momentum")
        frame = add_mean_reversion_signal(frame, lookback=1, signal_column="reversion")
        frame = add_trend_signal(frame, short_window=1, long_window=2, signal_column="trend")
        weights = build_long_only_weights(frame, score_column="momentum", top_n=1)
        panel = prepare_daily_backtest_panel(weights)
        return panel[[
            "symbol", "date", "portfolio_weight", "daily_return", "forward_return_1d",
            "momentum", "reversion", "trend", "asset_return", "gross_return_contribution",
        ]]

    original = decisions(prices)
    assert original.loc[original.portfolio_weight.gt(0), "symbol"].tolist() == ["A", "A"]
    adjusted = decisions(apply_split_adjustments(prices, future_split))
    pd.testing.assert_frame_equal(original, adjusted, check_exact=True)


def test_later_three_for_one_split_cannot_change_participation_limits(
    split_config: AlphaForgeConfig,
) -> None:
    def limits() -> pd.Series:
        frame = build_dataset_from_config(split_config)
        panel = prepare_daily_backtest_panel(
            frame.assign(portfolio_weight=0.0),
            max_participation_rate=0.125,
            participation_notional=100_000,
        )
        return panel["participation_trade_weight_limit"]

    baseline = limits()
    # Multiplying a rounded adjusted price by adjusted volume can shift a binding cap.
    with split_config.corporate_actions.path.open("a", encoding="utf-8") as handle:
        handle.write("A,2026-02-09,split,3\n")
    pd.testing.assert_series_equal(baseline, limits(), check_exact=True)


def test_incomplete_split_panel_cannot_fall_back_to_adjusted_levels(
    split_config: AlphaForgeConfig,
) -> None:
    frame = build_dataset_from_config(split_config).drop(columns="raw_close")
    with pytest.raises(DataValidationError, match="missing raw_close"):
        build_research_dataset(frame, minimum_price=75)


def test_split_adjusted_metadata_identifies_the_units_used(
    split_config: AlphaForgeConfig,
) -> None:
    entries = build_dataset_feature_metadata_from_config(split_config)
    inputs = {entry["column"]: entry["inputs"] for entry in entries}
    assert inputs["market_cap"] == ["shares_outstanding", "raw_close"]
    assert inputs["valuation_eps_to_price"] == ["fundamental_eps", "raw_close"]
    assert inputs["rolling_average_volume_2d"] == ["raw_volume"]
    assert "raw_close" in inputs["is_universe_eligible"]
    assert "raw_volume" in inputs["is_universe_eligible"]
    assert inputs["daily_return"][0] == "return_close"
    assert inputs["forward_return_1d"][0] == "return_close"
    signal = build_signal_pipeline_metadata_from_config(split_config)
    assert signal["factor"]["price_column"] == "return_close"
