"""Independent checks of training decisions and both timing counterfactuals."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from alphaforge.cli.pipeline import load_experiment_inputs
from alphaforge.cli.walk_forward import run_walk_forward_with_details
from alphaforge.cli.walk_forward_timing import FillTimingStudy, run_fill_timing_study
from alphaforge.common import AlphaForgeConfig, load_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip

SETTINGS = dict(parameter_name="lookback", values=[1, 2], train_periods=4, test_periods=2)
AXES = ["training_fill_timing", "oos_fill_timing"]


@pytest.fixture(scope="module")
def two_stocks(tmp_path_factory: pytest.TempPathFactory) -> AlphaForgeConfig:
    """On day four A falls over one day but rises over two. B always trades at 100."""
    prices = pd.DataFrame({
        "date": pd.bdate_range("2024-01-02", periods=6),
        "A": [100, 110, 120, 115, 126.5, 113.85],
        "B": 100,
    }).melt("date", var_name="symbol", value_name="close")
    path = tmp_path_factory.mktemp("timing") / "prices.csv"
    prices.assign(open=prices.close, high=prices.close, low=prices.close, volume=1000).to_csv(
        path, index=False,
    )
    config = load_pipeline_config("configs/momentum_example.toml")
    return replace(
        config, data=replace(config.data, path=path),
        backtest=replace(config.backtest, transaction_cost_bps=10, initial_nav=100),
        diagnostics=replace(config.diagnostics, min_observations=2),
    )


@pytest.fixture(scope="module")
def study(two_stocks: AlphaForgeConfig) -> FillTimingStudy:
    return run_fill_timing_study(two_stocks, **SETTINGS)


def test_four_paths_match_hand_calculated_holdings_and_net_returns(study: FillTimingStudy) -> None:
    # The one-day winner enters B then switches to A. The two-day winner enters
    # A and holds. With one extra day of delay, each misses the first test return.
    expected = {
        ("close", "close"): (1, "B", [-0.001, -0.1 - 0.002]),
        ("close", "next_close"): (1, "B", [0, -0.001]),
        ("next_close", "close"): (2, "A", [0.1 - 0.001, -0.1]),
        ("next_close", "next_close"): (2, "A", [0, -0.1 - 0.001]),
    }
    assert set(study.paths) == set(expected)
    assert "benchmark_cumulative_return" not in study.summary
    totals = study.summary.set_index(AXES)["cumulative_return"]
    for key, (lookback, first_buy, returns) in expected.items():
        result = study.paths[key]
        assert result.fold_results.selected_parameter_value.tolist() == [lookback]
        assert result.oos_daily.net_return.tolist() == pytest.approx(returns)
        compounded = (1 + returns[0]) * (1 + returns[1]) - 1
        assert totals[key] == pytest.approx(compounded)
        assert result.oos_daily.net_nav.iloc[-1] == pytest.approx(100 * (1 + compounded))
        trade = result.oos_trades.iloc[0]
        assert trade.symbol == first_buy
        assert trade.decision_date == pd.Timestamp("2024-01-05")
        assert trade.date == pd.Timestamp("2024-01-08" if key[1] == "close" else "2024-01-09")


def test_effects_can_change_sign_and_reconcile_in_either_order(study: FillTimingStudy) -> None:
    effects = study.effects
    assert effects.to_dict() == pytest.approx({
        "delay_with_close_training": 0.101898,
        "delay_with_next_close_training": -0.0901,
        "reselection_with_close_oos": 0.091998,
        "reselection_with_next_close_oos": -0.10,
        "interaction": -0.191998,
        "joint_change": 0.001898,
    })
    for first, second in [
        ("delay_with_close_training", "reselection_with_next_close_oos"),
        ("reselection_with_close_oos", "delay_with_next_close_training"),
    ]:
        assert effects[first] + effects[second] == pytest.approx(effects["joint_change"])


def test_future_price_cannot_change_either_training_selection(
    two_stocks: AlphaForgeConfig, study: FillTimingStudy, tmp_path: Path,
) -> None:
    prices = pd.read_csv(two_stocks.data.path)
    first_test = prices.date.eq("2024-01-08") & prices.symbol.eq("A")
    prices.loc[first_test, ["open", "high", "low", "close"]] = 90.0
    path = tmp_path / "changed.csv"
    prices.to_csv(path, index=False)
    changed = replace(two_stocks, data=replace(two_stocks.data, path=path))
    other = run_fill_timing_study(changed, **SETTINGS)
    pd.testing.assert_frame_equal(study.training_scores, other.training_scores, check_exact=True)
    assert not study.summary.cumulative_return.equals(other.summary.cumulative_return)


def test_training_ic_leaves_reselection_effect_zero_and_truncates_incomplete_tail() -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    config = replace(config, backtest=replace(config.backtest, fill_timing="next_close"))
    result = run_fill_timing_study(
        config, parameter_name="lookback", values=[1, 2], train_periods=5, test_periods=2,
        selection_metric="mean_ic",
    )
    for execution in ("close", "next_close"):
        first = result.paths["close", execution].oos_daily
        second = result.paths["next_close", execution].oos_daily
        pd.testing.assert_frame_equal(first, second, check_exact=True)
        assert first.date.tolist() == pd.bdate_range("2024-01-09", periods=4).tolist()
        assert result.effects[f"reselection_with_{execution}_oos"] == 0
    assert result.effects["interaction"] == 0
    assert result.effects["joint_change"] != 0


def test_diagonals_match_standard_runs_with_shared_inputs_and_a_benchmark() -> None:
    config = load_pipeline_config("configs/stage4_flagship_example.toml")
    inputs = load_experiment_inputs(config)
    original = inputs.dataset.copy(deep=True)
    study = run_fill_timing_study(config, **SETTINGS, inputs=inputs)
    pd.testing.assert_frame_equal(original, inputs.dataset, check_exact=True)
    for timing in ("close", "next_close"):
        rule = replace(config, backtest=replace(config.backtest, fill_timing=timing))
        expected = run_walk_forward_with_details(rule, **SETTINGS)
        actual = study.paths[timing, timing]
        for field in ("fold_results", "oos_daily", "oos_positions", "oos_trades"):
            pd.testing.assert_frame_equal(getattr(actual, field), getattr(expected, field), check_exact=True)
        pd.testing.assert_series_equal(actual.overall_summary, expected.overall_summary, check_exact=True)
        scores = study.training_scores.loc[study.training_scores.training_fill_timing.eq(timing)]
        columns = ["fold_index", "parameter_value", "train_selection_score", "selected"]
        pd.testing.assert_frame_equal(
            scores[columns].reset_index(drop=True), expected.stability.candidate_folds[columns],
            check_exact=True,
        )


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("timing-report")
    completed = subprocess.run(
        [sys.executable, "-W", "error", "scripts/study_fill_timing.py", "--artifact-dir", str(output)],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True, text=True, check=True,
    )
    assert completed.stdout == (output / "report.txt").read_text(encoding="utf-8")
    return output


def test_us_study_reproduces_four_returns_with_two_sets_of_training_scores(bundle: Path) -> None:
    report = (bundle / "report.txt").read_text(encoding="utf-8")
    assert "7 of 10 folds" in report and "+6.3827 pp" in report
    metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["base_research_context"]["experiment_fingerprints"]["data"]["sha256"]
    assert metadata["additional_tables"]["training_scores"]["row_count"] == 60
    summary = read_csv_round_trip(bundle / "results.csv").set_index(AXES)
    assert summary.cumulative_return.to_dict() == pytest.approx({
        ("close", "close"): -0.0105834287,
        ("close", "next_close"): 0.0004315994,
        ("next_close", "close"): 0.0044017272,
        ("next_close", "next_close"): 0.0532432339,
    }, abs=1e-9)
    effects = read_csv_round_trip(bundle / "effects.csv").set_index("effect")
    assert effects.at["interaction", "return_delta"] == pytest.approx(0.0378264786)
    scores = read_csv_round_trip(bundle / "training_scores.csv")
    assert scores.train_end.lt(scores.test_start).all()
    assert not scores.duplicated(["training_fill_timing", "fold_index", "parameter_value"]).any()
    folds = read_csv_round_trip(bundle / "fold_results.csv")
    for training, lookbacks in [
        ("close", [5, 5, 20, 20, 20, 20, 10, 10, 5, 5]),
        ("next_close", [20, 20, 20, 5, 5, 5, 5, 5, 5, 5]),
    ]:
        picked = scores.loc[scores.training_fill_timing.eq(training) & scores.selected]
        assert picked.parameter_value.tolist() == lookbacks
        for execution in ("close", "next_close"):
            path = folds.loc[folds.training_fill_timing.eq(training) & folds.oos_fill_timing.eq(execution)]
            assert path.selected_parameter_value.tolist() == lookbacks
            assert path.train_selection_score.tolist() == picked.train_selection_score.tolist()
            assert (1 + path.test_cumulative_return).prod() - 1 == pytest.approx(
                summary.at[(training, execution), "cumulative_return"]
            )


def test_us_study_reconciles_daily_costs_returns_and_trade_origins(bundle: Path) -> None:
    daily = read_csv_round_trip(bundle / "oos_daily.csv")
    positions = read_csv_round_trip(bundle / "oos_positions.csv")
    trades = read_csv_round_trip(bundle / "oos_trades.csv")
    assert (len(daily), len(positions), len(trades)) == (240, 960, 231)
    benchmark = daily.pivot(index="date", columns=AXES, values="benchmark_return")
    assert benchmark.shape == (60, 4)
    assert benchmark.nunique(axis=1, dropna=False).eq(1).all()
    keys = [*AXES, "date"]
    day = daily.set_index(keys)
    gross = positions.groupby(keys).position_return_contribution.sum()
    costs = trades.groupby(keys).trading_cost.sum().reindex(day.index, fill_value=0)
    assert day.transaction_cost.tolist() == pytest.approx(costs.tolist())
    assert day.net_return.tolist() == pytest.approx((gross.reindex(day.index) - costs).tolist())
    # Weekly rebalance dates stay fixed. The same AAPL trade date can use an
    # earlier target and a different size when execution is delayed.
    buys = trades.loc[
        trades.training_fill_timing.eq("close") & trades.symbol.eq("AAPL")
        & trades.date.eq("2026-03-02")
    ].set_index("oos_fill_timing")
    assert buys.decision_date.to_dict() == {"close": "2026-02-27", "next_close": "2026-02-26"}
    assert buys.decision_parameter_value.eq(20).all()
    assert buys.trade_weight.to_dict() == pytest.approx(
        {"close": 0.159048, "next_close": 0.160411}, abs=1e-6,
    )
