"""Accounting, alignment and selection checks for independent OOS portfolios."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.pipeline import load_experiment_inputs
from alphaforge.cli.walk_forward import run_walk_forward_with_details
from alphaforge.research.walk_forward_baselines import (
    equal_weight_targets,
    run_walk_forward_baselines,
)
from alphaforge.common import AlphaForgeConfig, load_pipeline_config
from alphaforge.common.config import MembershipsConfig, UniverseConfig

SETTINGS = dict(parameter_name="lookback", values=[1, 2], train_periods=4, test_periods=2)


@pytest.fixture(scope="module")
def rotation(tmp_path_factory: pytest.TempPathFactory) -> AlphaForgeConfig:
    """Replace B with C on the first test date. Every price is constant."""
    root = tmp_path_factory.mktemp("rotation")
    dates = pd.to_datetime([
        "2020-12-22", "2020-12-23", "2020-12-24", "2020-12-28",
        "2020-12-29", "2020-12-30", "2020-12-31", "2021-01-04",
        "2021-01-05", "2021-01-06", "2021-01-07",
    ])
    prices = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "symbol"])
    prices.to_frame(index=False).assign(
        open=100, high=100, low=100, close=100, volume=1000,
    ).to_csv(root / "prices.csv", index=False)
    members = root / "members.csv"
    members.write_text(
        "symbol,effective_date,index_name,is_member\n"
        "A,2020-12-21,DJIA,true\nB,2020-12-21,DJIA,true\nC,2020-12-21,DJIA,false\n"
        "B,2020-12-29,DJIA,false\nC,2020-12-29,DJIA,true\n", encoding="utf-8",
    )
    config = load_pipeline_config("configs/momentum_example.toml")
    return replace(
        config, data=replace(config.data, path=root / "prices.csv"),
        memberships=MembershipsConfig(path=members),
        universe=UniverseConfig(required_membership_indexes=("DJIA",), lag=1),
        backtest=replace(
            config.backtest, fill_timing="next_close", transaction_cost_bps=10, initial_nav=100,
            turnover_budget=1.5, turnover_budget_frequency="all",
        ),
        diagnostics=replace(config.diagnostics, min_observations=2),
    )


def _path(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    return frame.loc[frame.portfolio.eq(name)].drop(columns="portfolio").reset_index(drop=True)


def test_equal_weight_lag_budget_and_fees_across_year_and_fold(rotation: AlphaForgeConfig) -> None:
    result = run_walk_forward_baselines(rotation, inputs=load_experiment_inputs(rotation), **SETTINGS)
    assert "benchmark_cumulative_return" not in result.summary
    assert result.training_scores.train_mean_ic.isna().all()
    # The one-day signal pays its first entry cost on training day four, the
    # two-day signal on day five. Both fees fall in fold two, a tie won by 1.
    assert result.training_scores.train_selection_score.tolist() == pytest.approx(
        [-0.001, 0, -0.001, -0.001, 0, -0.001]
    )
    assert result.fold_results.selected_parameter_value.tolist() == [2, 1, 1]
    daily = _path(result.oos_daily, "equal_weight")
    assert daily.date.dt.strftime("%Y-%m-%d").tolist() == [
        "2020-12-29", "2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06",
    ]
    assert daily.selected_parameter_value.isna().all()
    assert daily.turnover.tolist() == pytest.approx([0, 1, 0, 0.5, 0, 0])
    assert daily.net_return.tolist() == pytest.approx([0, -0.001, 0, -0.0005, 0, 0])
    assert daily.net_nav.iloc[-1] == pytest.approx(100 * 0.999 * 0.9995)
    totals = result.summary.set_index("portfolio").loc["equal_weight"]
    assert totals.cumulative_return == pytest.approx(0.999 * 0.9995 - 1)
    assert totals.total_transaction_cost == pytest.approx(0.0015)
    yearly = _path(result.yearly, "equal_weight").set_index("year")
    assert yearly.cumulative_return.to_dict() == pytest.approx({2020: -0.001, 2021: -0.0005})
    assert yearly.periods.to_dict() == {2020: 3, 2021: 3}

    # The Dec 29 decision still has B. The Dec 30 signal can first earn the
    # Dec 31 to Jan 4 return. Only half the desired rotation fits the budget.
    positions = _path(result.oos_positions, "equal_weight")
    holdings = positions.pivot(index="date", columns="symbol", values="ending_weight")
    assert holdings.iloc[2].to_dict() == {"A": 0.5, "B": 0.5, "C": 0.0}
    assert holdings.iloc[3].to_dict() == {"A": 0.5, "B": 0.25, "C": 0.25}
    assert holdings.iloc[-1].equals(holdings.iloc[3])
    trades = _path(result.oos_trades, "equal_weight")
    assert trades.decision_parameter_value.isna().all()
    entry = trades.loc[trades.symbol.eq("C")].iloc[0]
    assert entry.decision_date == pd.Timestamp("2020-12-30")
    assert entry.date == pd.Timestamp("2021-01-04")
    assert entry.decision_target_weight == 0.5
    assert entry.trade_weight == 0.25


def test_future_prices_do_not_rank_candidates_or_change_equal_weight_targets(
    rotation: AlphaForgeConfig, tmp_path: Path,
) -> None:
    original = run_walk_forward_baselines(rotation, inputs=load_experiment_inputs(rotation), **SETTINGS)
    bars = pd.read_csv(rotation.data.path)
    changed = bars.symbol.eq("A") & bars.date.ge("2021-01-05")
    bars.loc[changed, ["open", "high", "low", "close"]] = 150
    path = tmp_path / "changed.csv"
    bars.to_csv(path, index=False)
    config = replace(rotation, data=replace(rotation.data, path=path))
    revised = run_walk_forward_baselines(config, inputs=load_experiment_inputs(config), **SETTINGS)
    pd.testing.assert_frame_equal(original.training_scores, revised.training_scores, check_exact=True)
    assert not original.summary.cumulative_return.equals(revised.summary.cumulative_return)
    left = _path(original.oos_positions, "equal_weight")
    right = _path(revised.oos_positions, "equal_weight")
    pd.testing.assert_series_equal(left.delayed_target_weight, right.delayed_target_weight)


def test_each_path_matches_standard_walk_forward_on_the_same_calendar() -> None:
    config = load_pipeline_config("configs/stage4_flagship_example.toml")
    inputs = load_experiment_inputs(config)
    before = inputs.dataset.copy(deep=True)
    study = run_walk_forward_baselines(config, inputs=inputs, **SETTINGS)
    pd.testing.assert_frame_equal(inputs.dataset, before, check_exact=True)
    assert set(study.summary.portfolio) == {"walk_forward", "equal_weight", "fixed_1", "fixed_2"}
    assert study.summary.benchmark_cumulative_return.nunique() == 1
    for name, candidates in [("walk_forward", [1, 2]), ("fixed_1", [1]), ("fixed_2", [2])]:
        settings = {**SETTINGS, "values": candidates}
        expected = run_walk_forward_with_details(config, **settings)
        for field in ("oos_daily", "oos_positions", "oos_trades"):
            # Equal weights have no selected parameter, so the combined column is nullable.
            pd.testing.assert_frame_equal(
                _path(getattr(study, field), name), getattr(expected, field),
                check_exact=True, check_dtype=False,
            )
        if name == "walk_forward":
            pd.testing.assert_frame_equal(study.fold_results, expected.fold_results, check_exact=True)
            columns = ["fold_index", "parameter_value", "train_selection_score", "selected"]
            pd.testing.assert_frame_equal(
                study.training_scores[columns], expected.stability.candidate_folds[columns],
                check_exact=True,
            )
            equal = _path(study.oos_daily, "equal_weight")
            pd.testing.assert_series_equal(equal.benchmark_return, expected.oos_daily.benchmark_return)
            pd.testing.assert_series_equal(equal.date, expected.oos_daily.date)


def test_no_portfolio_trades_keeps_the_full_calendar_and_typed_empty_ledger(rotation: AlphaForgeConfig) -> None:
    config = replace(rotation, backtest=replace(rotation.backtest, turnover_budget=0.0))
    inputs = load_experiment_inputs(config)
    study = run_walk_forward_baselines(config, inputs=inputs, **SETTINGS)

    assert study.oos_daily.groupby("portfolio").size().to_dict() == {
        "walk_forward": 6, "equal_weight": 6, "fixed_1": 6, "fixed_2": 6,
    }
    assert study.oos_positions.ending_weight.eq(0).all()
    assert study.summary.total_turnover.eq(0).all()
    expected = run_walk_forward_with_details(config, inputs=inputs, **SETTINGS).oos_trades
    assert expected.empty and study.oos_trades.empty
    assert study.oos_trades.columns.tolist() == ["portfolio", *expected.columns]
    for field in ("date", "decision_date"):
        assert study.oos_trades[field].dtype == expected[field].dtype == "datetime64[ns]"
    for field in ("selected_parameter_value", "decision_parameter_value"):
        assert study.oos_trades[field].dtype == "float64"


def test_idle_equal_weight_preserves_trade_parameter_types_and_rows(rotation: AlphaForgeConfig) -> None:
    # Each equal-weight order is below the minimum. The single-name paths can trade.
    config = replace(rotation, backtest=replace(rotation.backtest, min_trade_weight=0.8))
    inputs = load_experiment_inputs(config)
    study = run_walk_forward_baselines(config, inputs=inputs, **SETTINGS)
    trades = study.oos_trades
    assert trades.portfolio.drop_duplicates().tolist() == ["walk_forward", "fixed_1", "fixed_2"]
    assert _path(study.oos_daily, "equal_weight").turnover.eq(0).all()
    expected = run_walk_forward_with_details(config, inputs=inputs, **SETTINGS).oos_trades
    expected = expected.astype({"selected_parameter_value": float, "decision_parameter_value": float})
    pd.testing.assert_frame_equal(_path(trades, "walk_forward"), expected, check_exact=True)


def test_equal_weights_use_all_and_only_eligible_rows_even_without_a_score() -> None:
    data = pd.DataFrame({
        "date": [1, 1, 2, 2], "symbol": ["A", "B"] * 2,
        "is_universe_eligible": [False, False, True, False],
        "forward_return_1d": [1, 0, None, 1],
    })
    targets = equal_weight_targets(data)
    assert targets.portfolio_weight.tolist() == [0, 0, 1, 0]
    unfiltered = equal_weight_targets(data.drop(columns="is_universe_eligible"))
    assert unfiltered.portfolio_weight.eq(0.5).all()
    with pytest.raises(WorkflowError, match="boolean eligibility"):
        equal_weight_targets(data.assign(is_universe_eligible=[True, None, True, False]))


def test_incompatible_exposure_fails_instead_of_comparing_unlike_strategies() -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    config = replace(config, portfolio=replace(config.portfolio, exposure=0.5))
    with pytest.raises(WorkflowError, match="100% long-only"):
        run_walk_forward_baselines(config, inputs=load_experiment_inputs(config), **SETTINGS)
