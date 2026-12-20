"""Future-return labels are for diagnostics, never for same-row decisions."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.backtest import BacktestError, run_daily_backtest
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.pipeline import (
    add_signal_from_config,
    build_dataset_from_config,
    build_weights_from_config,
)
from alphaforge.common.config import ConfigError, load_pipeline_config, parse_pipeline_config
from alphaforge.features.metadata import build_research_dataset_feature_metadata
from alphaforge.portfolio import PortfolioConstructionError, build_long_only_weights
from alphaforge.signals import (
    add_momentum_signal,
    apply_cross_sectional_signal_transform,
    residualize_signal_by_date,
)


def test_toml_cannot_residualize_momentum_on_tomorrows_return(tmp_path: Path) -> None:
    example = Path("configs/momentum_example.toml")
    config = example.read_text(encoding="utf-8").replace(
        "../data/", f"{example.resolve().parent.parent.as_posix()}/data/"
    )
    path = tmp_path / "leak.toml"
    path.write_text(
        config.replace(
            "[signal]", '[signal]\ncross_sectional_residualize_columns = ["forward_return_1d"]'
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        ConfigError, match="signal.cross_sectional_residualize_columns.*forward_return_1d",
    ):
        load_pipeline_config(path)


@pytest.mark.parametrize(
    ("section", "settings"),
    [
        ("signal", {
            "name": "momentum", "cross_sectional_neutralize_group_column": "forward_return_2d",
        }),
        ("signal", {
            "name": "momentum",
            "cross_sectional_normalization": "rank",
            "cross_sectional_group_column": "forward_return_2d",
        }),
        ("portfolio", {"position_cap_column": "forward_return_2d"}),
        ("portfolio", {"group_column": "forward_return_2d", "max_group_weight": 0.4}),
        ("portfolio", {
            "factor_exposure_bounds": [{"column": "forward_return_2d", "max": 0.3}],
        }),
        ("backtest", {"commission_bps_column": "forward_return_2d"}),
        ("backtest", {"can_sell_column": "forward_return_2d"}),
        ("backtest", {"max_trade_weight_column": "forward_return_2d"}),
        ("backtest", {
            "rebalance_stagger_column": "forward_return_2d", "rebalance_stagger_count": 2,
        }),
    ],
)
def test_decision_settings_reject_even_precomputed_labels(
    section: str, settings: dict[str, object],
) -> None:
    raw = {"data": {"path": "data/raw/example_strategies_ohlcv.csv"}, section: settings}
    with pytest.raises(ConfigError, match=rf"{section}\..*forward_return_2d"):
        parse_pipeline_config(raw, config_path=Path("test.toml"))


def test_declared_custom_diagnostic_label_cannot_become_a_position_cap() -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    config = replace(
        config, diagnostics=replace(config.diagnostics, forward_return_column="tomorrow")
    )
    with pytest.raises(ConfigError, match="portfolio.position_cap_column.*tomorrow"):
        replace(
            config,
            portfolio=replace(config.portfolio, position_cap_column="tomorrow"),
        )
    with pytest.raises(WorkflowError, match="score_column.*tomorrow"):
        build_weights_from_config(pd.DataFrame(), score_column="tomorrow", config=config)


def test_all_label_columns_are_protected_at_python_entry_points() -> None:
    metadata = build_research_dataset_feature_metadata(forward_horizons=(1, 21))
    labels = [entry["column"] for entry in metadata if entry["role"] == "label"]
    assert labels == ["forward_return_1d", "forward_return_21d"]
    frame = build_dataset_from_config(load_pipeline_config("configs/momentum_example.toml"))
    frame["score"] = frame["close"]
    frame["portfolio_weight"] = 0.0
    for label in labels:
        with pytest.raises(ValueError, match=f"score_column.*{label}"):
            apply_cross_sectional_signal_transform(frame, score_column=label)
        with pytest.raises(ValueError, match=f"exposure_columns.*{label}"):
            residualize_signal_by_date(frame, score_column="score", exposure_columns=[label])
        with pytest.raises(ValueError, match=f"neutralize_group_column.*{label}"):
            apply_cross_sectional_signal_transform(
                frame, score_column="score", neutralize_group_column=label,
            )
        with pytest.raises(ValueError, match=f"signal_column.*{label}"):
            add_momentum_signal(frame, lookback=1, signal_column=label)
        with pytest.raises(PortfolioConstructionError, match=f"score_column.*{label}"):
            build_long_only_weights(frame, score_column=label, top_n=1)
        with pytest.raises(
            PortfolioConstructionError, match=f"factor_exposure_bounds.*{label}",
        ):
            build_long_only_weights(
                frame, score_column="score", top_n=1,
                factor_exposure_bounds=[(label, None, 0.4)],
            )
        with pytest.raises(BacktestError, match=f"weight_column.*{label}"):
            run_daily_backtest(frame, weight_column=label)
        with pytest.raises(BacktestError, match=f"slippage_bps_column.*{label}"):
            run_daily_backtest(frame, slippage_bps_column=label)


def test_future_price_changes_labels_but_preserves_prior_signals_and_weights() -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    prices = pd.read_csv(config.data.path)

    def decide(market: pd.DataFrame) -> pd.DataFrame:
        dataset = build_dataset_from_config(config, market_data=market)
        signaled, score = add_signal_from_config(dataset, config)
        weighted = build_weights_from_config(signaled, score_column=score, config=config)
        return weighted.loc[
            weighted.date <= "2024-01-05",
            ["date", "symbol", score, "portfolio_weight", "forward_return_1d"],
        ]

    baseline = decide(prices)
    changed = prices.date.eq("2024-01-08") & prices.symbol.eq("AAPL")
    prices.loc[changed, ["open", "high", "low", "close"]] *= 1.02
    perturbed = decide(prices)
    assert not baseline.forward_return_1d.equals(perturbed.forward_return_1d)
    pd.testing.assert_frame_equal(
        baseline.drop(columns="forward_return_1d"),
        perturbed.drop(columns="forward_return_1d"),
        check_exact=True,
    )
