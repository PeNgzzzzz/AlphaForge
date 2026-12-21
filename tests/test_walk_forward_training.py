"""Regression checks for sharing a candidate's history between training windows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.backtest import BacktestError
from alphaforge.common import AlphaForgeConfig, WorkflowError, load_pipeline_config
from alphaforge.research import load_experiment_inputs, training, walk_forward as wf


def _record_training_dates(monkeypatch: pytest.MonkeyPatch) -> list[list[pd.Timestamp]]:
    """The summary API runs a single panel for OOS and no fixed-candidate replays."""
    calls = []
    replay = training.run_backtest_with_config

    def record(frame, *, config, return_panel=False):
        if not return_panel:
            calls.append(sorted(frame["date"].unique().tolist()))
        return replay(frame, config=config, return_panel=return_panel)

    monkeypatch.setattr(training, "run_backtest_with_config", record)
    return calls


def test_each_full_history_candidate_runs_once_to_the_last_training_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_pipeline_config("configs/stage4_flagship_example.toml")
    calls = _record_training_dates(monkeypatch)
    # Two training windows end on Jan 8 and Jan 10. Jan 15 is an unfinished tail.
    args = dict(parameter_name="lookback", values=[3, 1, 2], train_periods=5, test_periods=2)
    dates = pd.bdate_range("2024-01-02", periods=7).tolist()
    for _ in range(2):
        calls.clear()
        wf.run_walk_forward_parameter_selection(config, **args)
        assert calls == [dates] * 3


@pytest.mark.parametrize("timing, warmup", [("close", 2), ("next_close", 3), (" close ", 2)])
def test_bounded_history_keeps_each_original_warmup(
    monkeypatch: pytest.MonkeyPatch, timing: str, warmup: int,
) -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    config = replace(config, backtest=replace(config.backtest, fill_timing=timing))
    calls = _record_training_dates(monkeypatch)
    wf.run_walk_forward_parameter_selection(
        config, parameter_name="lookback", values=[2], train_periods=4, test_periods=2,
    )
    dates = pd.bdate_range("2024-01-02", periods=10).tolist()
    assert calls == [dates[max(0, start - warmup):start + 4] for start in (0, 2, 4)]


def test_programmatic_timing_validation_stays_with_the_daily_engine() -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    config = replace(config, backtest=replace(config.backtest, fill_timing="unsupported"))
    with pytest.raises(BacktestError, match="fill_timing must be one of"):
        wf.run_walk_forward_parameter_selection(
            config, parameter_name="lookback", values=[2], train_periods=4, test_periods=2,
        )


def test_missing_held_quote_in_a_later_window_still_stops_training(tmp_path: Path) -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    prices = pd.read_csv(config.data.path)
    path = tmp_path / "gap.csv"
    missing = prices.date.eq("2024-01-09") & prices.symbol.eq("AAPL")
    prices.loc[~missing].to_csv(path, index=False)
    config = replace(
        config,
        data=replace(config.data, path=path),
        backtest=replace(config.backtest, max_turnover=1.0),
    )
    with pytest.raises(BacktestError, match="2024-01-09.*held.*AAPL"):
        wf.run_walk_forward_parameter_selection(
            config, parameter_name="lookback", values=[2], train_periods=4, test_periods=2,
        )


def test_earlier_selection_error_precedes_invalid_later_execution_data(tmp_path: Path) -> None:
    config = load_pipeline_config("configs/trend_example.toml")
    prices = pd.read_csv(config.data.path)
    prices["can_sell"] = "true"
    prices.loc[prices.date.eq("2024-01-10"), "can_sell"] = "unknown"
    path = tmp_path / "invalid_later.csv"
    prices.to_csv(path, index=False)
    config = replace(
        config,
        data=replace(config.data, path=path),
        backtest=replace(config.backtest, can_sell_column="can_sell"),
    )
    args = dict(parameter_name="short_window", values=[1, 2], train_periods=4, test_periods=2)
    # A four-bar trend has no mature IC on the first four dates.
    with pytest.raises(WorkflowError, match="fold 1 has no valid training mean_ic"):
        wf.run_walk_forward_with_details(config, selection_metric="mean_ic", **args)
    with pytest.raises(BacktestError, match="can_sell"):
        wf.run_walk_forward_with_details(config, **args)


def _constrained_config(tmp_path: Path) -> AlphaForgeConfig:
    config = load_pipeline_config("configs/momentum_example.toml")
    prices = pd.read_csv(config.data.path)
    # The first test close is also part of the next training window. The
    # incomplete Jan 15 tail must never enter any execution path.
    prices["tradable"] = "true"
    prices.loc[prices.date.eq("2024-01-09") & prices.symbol.eq("NFLX"), "tradable"] = "false"
    prices.loc[prices.date.eq("2024-01-15"), "tradable"] = "unknown"
    prices["can_sell"] = ~(prices.date.eq("2024-01-09") & prices.symbol.eq("AAPL"))
    prices["commission"] = prices.symbol.map({"AAPL": 2.0, "MSFT": 5.0}).fillna(3.0)
    path = tmp_path / "constrained.csv"
    prices.to_csv(path, index=False)
    return replace(
        config,
        data=replace(config.data, path=path),
        dataset=replace(config.dataset, forward_horizons=(1, 2)),
        diagnostics=replace(config.diagnostics, forward_return_column="forward_return_2d"),
        backtest=replace(
            config.backtest, transaction_cost_bps=None, commission_bps_column="commission",
            slippage_bps=3.0, market_impact_bps_per_turnover=5.0,
            tradable_column="tradable", can_sell_column="can_sell", fill_timing="next_close",
            execution_horizon_periods=2, turnover_budget=1.5, turnover_budget_frequency="all",
        ),
    )


def test_later_prices_cannot_change_earlier_training_scores(tmp_path: Path) -> None:
    config = _constrained_config(tmp_path)
    args = dict(parameter_name="lookback", values=[1, 2], train_periods=5, test_periods=2)
    before = wf.run_walk_forward_with_details(config, selection_metric="mean_ic", **args)
    prices = pd.read_csv(config.data.path)
    mask = prices.date.eq("2024-01-09") & prices.symbol.eq("AAPL")
    prices.loc[mask, ["open", "high", "low", "close"]] *= 0.8
    prices.to_csv(config.data.path, index=False)
    after = wf.run_walk_forward_with_details(config, selection_metric="mean_ic", **args)

    left = before.stability.candidate_folds
    right = after.stability.candidate_folds
    columns = ["parameter_value", "selected", *[c for c in left if c.startswith("train_")]]
    pd.testing.assert_frame_equal(
        left.loc[left.fold_index == 1, columns],
        right.loc[right.fold_index == 1, columns],
        check_exact=True,
    )
    assert not left.train_mean_ic.equals(right.train_mean_ic)


@pytest.mark.parametrize(
    "case, metric",
    [
        ("benchmark", "cumulative_return"),
        ("long_short", "sharpe_ratio"),
        ("constraints", "mean_ic"),
    ],
)
def test_shared_training_matches_independent_replays_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, metric: str,
) -> None:
    if case == "benchmark":
        config = load_pipeline_config("configs/stage4_flagship_example.toml")
    elif case == "long_short":
        config = load_pipeline_config("configs/mean_reversion_example.toml")
        config = replace(config, backtest=replace(config.backtest, partial_rebalance_fraction=0.6))
    else:
        config = _constrained_config(tmp_path)

    inputs = load_experiment_inputs(config)
    original_dataset = inputs.dataset.copy(deep=True)
    options = dict(
        parameter_name="lookback", values=[2, 1, 3], train_periods=5, test_periods=2,
        selection_metric=metric, inputs=inputs,
    )
    actual = wf.run_walk_forward_with_details(config, **options)
    # Exercise the original standalone evaluator once per fold and parameter.
    monkeypatch.setattr(training, "_shared_training_paths", lambda *_: {})
    reference = wf.run_walk_forward_with_details(config, **options)
    pd.testing.assert_frame_equal(inputs.dataset, original_dataset, check_exact=True)
    pd.testing.assert_series_equal(actual.overall_summary, reference.overall_summary, check_exact=True)
    for field in (
        "fold_results", "oos_daily", "oos_positions", "oos_trades",
        "oos_attribution", "oos_cost_sensitivity",
    ):
        pd.testing.assert_frame_equal(
            getattr(actual, field), getattr(reference, field), check_exact=True,
        )
    for field in ("candidate_folds", "by_parameter"):
        pd.testing.assert_frame_equal(
            getattr(actual.stability, field), getattr(reference.stability, field), check_exact=True,
        )


def test_all_cash_ties_keep_the_callers_candidate_order() -> None:
    """Lookbacks longer than the sample all score zero on each training window."""
    config = load_pipeline_config("configs/stage4_flagship_example.toml")
    args = dict(parameter_name="lookback", train_periods=4, test_periods=2)
    for order in ([15, 12], [12, 15]):
        result = wf.run_walk_forward_with_details(config, values=order, **args)
        assert result.fold_results.selected_parameter_value.tolist() == [order[0]] * 3
        assert result.oos_trades.empty
        assert result.oos_daily.net_return.eq(0).all()
