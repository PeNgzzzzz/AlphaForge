"""Split-adjusted returns and as-traded observations use different units."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.backtest import BacktestError, prepare_daily_backtest_panel, run_daily_backtest
from alphaforge.cli.pipeline import build_dataset_from_config
from alphaforge.cli.research_metadata import (
    build_dataset_feature_metadata_from_config,
    build_signal_pipeline_metadata_from_config,
)
from alphaforge.common.config import AlphaForgeConfig, ConfigError, parse_pipeline_config
from alphaforge.data import DataValidationError, apply_split_adjustments
from alphaforge.features import build_research_dataset
from alphaforge.portfolio import PortfolioConstructionError, build_long_only_weights
from alphaforge.signals import (
    add_mean_reversion_signal, add_momentum_signal, add_trend_signal, residualize_signal_by_date,
)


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


@pytest.mark.parametrize(("field", "value"), [
    ("return_close", float("nan")), ("return_close", 0.0), ("raw_close", float("inf")),
    ("raw_volume", -1), ("price_adjustment_factor", float("nan")),
    ("return_close", 999.0),
])
def test_corrupt_split_units_fail_before_marks_or_fills(
    split_config: AlphaForgeConfig, field: str, value: float,
) -> None:
    frame = build_dataset_from_config(split_config).assign(portfolio_weight=0.5)
    frame[field] = frame[field].astype(float)
    frame.loc[1, field] = value
    with pytest.raises(DataValidationError, match=field):
        prepare_daily_backtest_panel(frame)


def test_back_adjusted_display_columns_cannot_drive_decisions(
    split_config: AlphaForgeConfig,
) -> None:
    with pytest.raises(ConfigError, match="cross_sectional_residualize_columns.*volume"):
        replace(split_config, signal=replace(
            split_config.signal, cross_sectional_residualize_columns=("volume",),
        ))
    frame = build_dataset_from_config(split_config).assign(portfolio_weight=0.5)
    with pytest.raises(ValueError, match="price_adjustment_factor"):
        residualize_signal_by_date(
            frame, score_column="daily_return", exposure_columns=["price_adjustment_factor"],
        )
    with pytest.raises(PortfolioConstructionError, match="close"):
        build_long_only_weights(frame, score_column="close", top_n=1)
    with pytest.raises(PortfolioConstructionError, match="volume"):
        build_long_only_weights(
            frame, score_column="daily_return", top_n=1, factor_exposure_bounds=[("volume", None, 10.)],
        )
    with pytest.raises(BacktestError, match="price_adjustment_factor"):
        run_daily_backtest(frame, max_trade_weight_column="price_adjustment_factor")
    with pytest.raises(BacktestError, match="volume_adjustment_factor"):
        run_daily_backtest(frame, commission_bps_column="volume_adjustment_factor")
    # The same day's original prices remain usable for delayed decisions.
    weights = build_long_only_weights(frame, score_column="raw_close", top_n=1)
    assert weights.groupby("date").portfolio_weight.sum().eq(1).all()


def test_future_split_preserves_all_trailing_ranges_and_liquidity() -> None:
    prices = pd.DataFrame([
        ("2020-01-02", "A", 100, 102, 98, 100, 120),
        ("2020-01-03", "A", 100, 105, 99, 104, 122),
        ("2020-01-06", "A", 52, 55, 51, 54, 250),
        ("2020-01-07", "A", 53, 54, 50, 52, 246),
    ], columns=["date", "symbol", "open", "high", "low", "close", "volume"])
    splits = pd.DataFrame({
        "symbol": "A", "action_type": "split",
        "ex_date": ["2020-01-06", "2020-01-10"], "split_ratio": [2, 3],
    })
    features = [
        "average_true_range", "normalized_average_true_range", "garman_klass_volatility",
        "parkinson_volatility", "rogers_satchell_volatility", "yang_zhang_volatility",
        "amihud_illiquidity", "relative_volume", "volume_shock", "dollar_volume_shock",
        "dollar_volume_zscore", "relative_dollar_volume",
    ]

    def trailing(actions: pd.DataFrame) -> pd.DataFrame:
        dataset = build_research_dataset(
            apply_split_adjustments(prices, actions),
            **{f"{name}_window": 2 for name in features},
        )
        return dataset[[f"{name}_2d" for name in features]]

    observed = trailing(splits.iloc[:1])
    # Report each range in units traded that day, including history across the split.
    assert observed.average_true_range_2d.iloc[1:].tolist() == pytest.approx([5, 3.5, 4])
    assert observed.normalized_average_true_range_2d.iloc[2] == pytest.approx(3.5 / 54)
    assert observed.relative_volume_2d.iloc[2] == pytest.approx(250 / 242)
    pd.testing.assert_frame_equal(trailing(splits), observed, check_exact=True)


def test_split_adjusted_metadata_identifies_the_units_used(
    split_config: AlphaForgeConfig,
) -> None:
    split_config = replace(split_config, dataset=replace(
        split_config.dataset, average_true_range_window=2, relative_volume_window=2,
        amihud_illiquidity_window=2,
    ))
    entries = build_dataset_feature_metadata_from_config(split_config)
    inputs = {entry["column"]: entry["inputs"] for entry in entries}
    assert inputs["market_cap"] == ["shares_outstanding", "raw_close"]
    assert inputs["valuation_eps_to_price"] == ["fundamental_eps", "raw_close"]
    assert inputs["rolling_average_volume_2d"] == ["raw_volume"]
    assert inputs["average_true_range_2d"] == [
        "raw_high", "raw_low", "previous return_close", "effective_split_factor",
    ]
    assert "effective_split_factor" in inputs["relative_volume_2d"]
    assert inputs["amihud_illiquidity_2d"] == ["daily_return", "raw_close", "raw_volume"]
    assert "raw_close" in inputs["is_universe_eligible"]
    assert "raw_volume" in inputs["is_universe_eligible"]
    assert inputs["daily_return"][0] == "return_close"
    assert inputs["forward_return_1d"][0] == "return_close"
    signal = build_signal_pipeline_metadata_from_config(split_config)
    assert signal["factor"]["price_column"] == "return_close"
