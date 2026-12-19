"""Tests for conservative walk-forward parameter selection."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.analytics import (
    WalkForwardError,
    format_walk_forward_report,
    summarize_relative_performance,
    validate_walk_forward_results,
)
from alphaforge.analytics.performance import format_active_risk
from alphaforge.backtest import BacktestError
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.pipeline import build_dataset_from_config
from alphaforge.cli.walk_forward import (
    evaluate_walk_forward_slice,
    run_walk_forward_parameter_selection,
    run_walk_forward_with_details,
)
from alphaforge.common import AlphaForgeConfig, load_pipeline_config
from alphaforge.data import DataValidationError


def test_oos_benchmark_keeps_first_return_and_cross_fold_peak(tmp_path: Path) -> None:
    """The Tuesday–Friday cash portfolio faces four benchmark returns over two folds."""
    config = load_pipeline_config("configs/stage3_benchmark_example.toml")
    benchmark = pd.read_csv(config.benchmark.path)[["date"]]
    # Large training returns and the last, incomplete Monday must stay out.
    benchmark["market"] = [0.50] * 5 + [0.25, 0.25, 0.25, -0.20] + [-0.9]
    path = tmp_path / "benchmark.csv"
    benchmark.iloc[::-1].to_csv(path, index=False)
    config = replace(
        config,
        benchmark=replace(config.benchmark, path=path, return_column="market"),
        backtest=replace(config.backtest, initial_nav=100.0),
    )
    result = run_walk_forward_with_details(
        config, parameter_name="lookback", values=[2], train_periods=5, test_periods=2
    )
    daily, folds = result.oos_daily, result.fold_results
    assert daily["date"].tolist() == pd.bdate_range("2024-01-09", periods=4).tolist()
    assert daily["net_nav"].eq(100.0).all()
    assert daily["benchmark_nav"].tolist() == pytest.approx([125, 156.25, 195.3125, 156.25])
    assert daily["excess_return"].tolist() == pytest.approx([-0.25, -0.25, -0.25, 0.2])
    assert daily["relative_return"].tolist() == pytest.approx([-0.2, -0.2, -0.2, 0.25])
    assert daily["relative_nav"].tolist() == pytest.approx([80, 64, 51.2, 64])
    assert daily["excess_cumulative_return"].tolist() == pytest.approx([-0.2, -0.36, -0.488, -0.36])
    assert daily["relative_drawdown"].tolist() == pytest.approx([-0.2, -0.36, -0.488, -0.36])
    assert folds["test_benchmark_cumulative_return"].tolist() == pytest.approx([0.5625, 0])
    assert folds["test_excess_cumulative_return"].tolist() == pytest.approx([-0.36, 0])
    assert folds["test_max_relative_drawdown"].tolist() == pytest.approx([-0.36, -0.2])
    assert result.overall_summary["benchmark_cumulative_return"] == pytest.approx(0.5625)
    assert result.overall_summary["excess_cumulative_return"] == pytest.approx(-0.36)
    assert result.overall_summary["max_relative_drawdown"] == pytest.approx(-0.488)
    # All four cash dates are paired. The two folds have different active means,
    # so averaging their tracking errors would lose the between-fold variation.
    assert folds["test_active_observations"].tolist() == [2, 2]
    assert folds["test_tracking_error"].tolist() == pytest.approx([0.0, 0.45 * math.sqrt(126)])
    assert math.isnan(folds.loc[0, "test_information_ratio"])
    assert folds.loc[1, "test_information_ratio"] == pytest.approx(-0.05 / 0.45 * math.sqrt(126))
    assert result.overall_summary["active_observations"] == 4
    assert result.overall_summary["tracking_error"] == pytest.approx(0.225 * math.sqrt(252))
    assert result.overall_summary["information_ratio"] == pytest.approx(
        -0.1375 / 0.225 * math.sqrt(252)
    )


def test_benchmark_uses_net_returns_without_changing_selection_or_execution() -> None:
    config = load_pipeline_config("configs/stage3_benchmark_example.toml")
    args = dict(parameter_name="lookback", values=[1, 2, 3], train_periods=4, test_periods=2)
    result = run_walk_forward_with_details(config, **args)
    baseline = run_walk_forward_with_details(replace(config, benchmark=None), **args)
    pd.testing.assert_frame_equal(result.oos_positions, baseline.oos_positions)
    pd.testing.assert_frame_equal(result.oos_trades, baseline.oos_trades)
    pd.testing.assert_frame_equal(result.fold_results[baseline.fold_results.columns], baseline.fold_results)
    daily = result.oos_daily
    pd.testing.assert_frame_equal(daily[baseline.oos_daily.columns], baseline.oos_daily)
    assert "benchmark_return" not in baseline.oos_daily
    assert "excess_cumulative_return" not in baseline.overall_summary
    assert "test_max_relative_drawdown" not in baseline.fold_results
    for field in ("active_observations", "tracking_error", "information_ratio"):
        assert field not in baseline.overall_summary
        assert f"test_{field}" not in baseline.fold_results
    first = daily.iloc[0]
    assert first["transaction_cost"] > 0
    assert first["excess_return"] == pytest.approx(first["net_return"] - 0.005)
    ratio = daily["net_nav"] / daily["benchmark_nav"]
    assert daily["excess_cumulative_return"].tolist() == pytest.approx((ratio - 1).tolist())
    assert daily["relative_drawdown"].tolist() == pytest.approx(
        (ratio / ratio.cummax().clip(lower=1) - 1).tolist()
    )
    expected = summarize_relative_performance(daily)
    for key in (
        "benchmark_cumulative_return", "excess_cumulative_return",
        "tracking_error", "information_ratio",
    ):
        assert result.overall_summary[key] == pytest.approx(expected[key])


def test_tracking_error_display_distinguishes_zero_from_small_positive_values() -> None:
    assert format_active_risk("tracking_error", 0.0) == "0.00%"
    assert format_active_risk("tracking_error", 1e-7) == "<0.01%"
    assert format_active_risk("tracking_error", 1e-4) == "0.01%"


def test_single_day_folds_pool_returns_for_overall_active_risk() -> None:
    config = load_pipeline_config("configs/stage3_benchmark_example.toml")
    result = run_walk_forward_with_details(
        config, parameter_name="lookback", values=[2], train_periods=7, test_periods=1
    )
    folds, overall = result.fold_results, result.overall_summary
    assert folds["test_active_observations"].tolist() == [1, 1, 1]
    assert folds[["test_tracking_error", "test_information_ratio"]].isna().all().all()
    active = result.oos_daily["net_return"] - result.oos_daily["benchmark_return"]
    assert overall["active_observations"] == 3
    assert overall["tracking_error"] == pytest.approx(active.std(ddof=1) * math.sqrt(252))
    assert overall["information_ratio"] == pytest.approx(
        active.mean() * math.sqrt(252) / active.std(ddof=1)
    )
    text = format_walk_forward_report(folds, overall)
    assert "OOS Active Observations: 3" in text
    assert text.count("N/A") == 6


@pytest.mark.parametrize("missing", [0, 5, 9])
def test_walk_forward_requires_full_benchmark_calendar(tmp_path: Path, missing: int) -> None:
    """Any missing warm-up, test or unfinished date violates the full input contract."""
    config = load_pipeline_config("configs/stage3_benchmark_example.toml")
    path = tmp_path / "missing_date.csv"
    pd.read_csv(config.benchmark.path).drop(index=missing).to_csv(path, index=False)
    config = replace(config, benchmark=replace(config.benchmark, path=path))
    with pytest.raises(WorkflowError, match="align exactly.*missing 1"):
        run_walk_forward_with_details(
            config, parameter_name="lookback", values=[2], train_periods=5, test_periods=2
        )


@pytest.mark.parametrize("bad_return", [-1.0, float("inf")])
def test_walk_forward_rejects_invalid_benchmark_returns(tmp_path: Path, bad_return: float) -> None:
    config = load_pipeline_config("configs/stage3_benchmark_example.toml")
    benchmark = pd.read_csv(config.benchmark.path)
    benchmark.loc[5, "benchmark_return"] = bad_return
    path = tmp_path / "bad_return.csv"
    benchmark.to_csv(path, index=False)
    config = replace(config, benchmark=replace(config.benchmark, path=path))
    with pytest.raises(DataValidationError, match="finite and greater than -1"):
        run_walk_forward_with_details(
            config, parameter_name="lookback", values=[2], train_periods=5, test_periods=2
        )


def test_run_walk_forward_parameter_selection_returns_fold_table_and_summary() -> None:
    """Walk-forward selection should return ordered fold rows and OOS performance."""
    config = load_pipeline_config(Path("configs/momentum_example.toml"))

    fold_results, overall_summary = run_walk_forward_parameter_selection(
        config,
        parameter_name="lookback",
        values=[1, 2, 3],
        train_periods=4,
        test_periods=2,
    )

    assert fold_results["fold_index"].tolist() == [1.0, 2.0, 3.0]
    assert fold_results["parameter_name"].tolist() == ["lookback", "lookback", "lookback"]
    assert fold_results["selection_metric"].tolist() == [
        "cumulative_return",
        "cumulative_return",
        "cumulative_return",
    ]
    # Only the first label in each two-date test window has reached its end.
    assert fold_results["test_joint_coverage_ratio"].tolist() == pytest.approx([0.5] * 3)
    assert overall_summary["periods"] == 6
    assert pd.notna(overall_summary["cumulative_return"])
    assert math.isfinite(float(overall_summary["cumulative_return"]))
    # The winner holds the same stock throughout. Enter once from cash.
    assert fold_results["test_total_turnover"].tolist() == pytest.approx([1, 0, 0])
    assert fold_results["test_transaction_cost"].tolist() == pytest.approx([0.0005, 0, 0])
    assert overall_summary["total_turnover"] == pytest.approx(1.0)
    assert overall_summary["total_transaction_cost"] == pytest.approx(0.0005)


def _switching_momentum_config(tmp_path: Path) -> AlphaForgeConfig:
    """Lookback 2 selects B for the first fold, then lookback 1 selects A."""
    config = load_pipeline_config("configs/momentum_example.toml")
    dates = pd.bdate_range("2024-01-02", periods=8)
    rows = []
    for date, price in zip(dates, [100, 110, 90, 70, 80, 100, 110, 121]):
        for symbol, close in [("A", price), ("B", 100)]:
            rows.append((date, symbol, close, close, close, close, 1000))
    path = tmp_path / "switch.csv"
    pd.DataFrame(
        rows, columns=["date", "symbol", "open", "high", "low", "close", "volume"]
    ).to_csv(path, index=False)
    return replace(
        config,
        data=replace(config.data, path=path),
        backtest=replace(config.backtest, transaction_cost_bps=10.0),
        diagnostics=replace(config.diagnostics, min_observations=2),
    )


def _select_switching_folds_by_ic(
    config: AlphaForgeConfig,
) -> tuple[pd.DataFrame, pd.Series]:
    """Keep winners fixed while varying the execution constraints."""
    return run_walk_forward_parameter_selection(
        config,
        parameter_name="lookback",
        values=[1, 2],
        train_periods=4,
        test_periods=2,
        selection_metric="mean_ic",
    )


def test_walk_forward_charges_entry_and_actual_switch_once(tmp_path: Path) -> None:
    """The new winner already held A in training, but the OOS portfolio held B."""
    config = _switching_momentum_config(tmp_path)
    # Each full-size leg costs 2 + 3 + 5 bps, including its own quadratic impact.
    config = replace(
        config,
        backtest=replace(
            config.backtest,
            transaction_cost_bps=None,
            commission_bps=2,
            slippage_bps=3,
            market_impact_bps_per_turnover=5,
        ),
    )
    folds, summary = run_walk_forward_parameter_selection(
        config, parameter_name="lookback", values=[1, 2], train_periods=4, test_periods=2
    )

    assert folds["selected_parameter_value"].tolist() == [2, 1]
    assert folds["test_total_turnover"].tolist() == pytest.approx([1, 2])
    assert folds["test_transaction_cost"].tolist() == pytest.approx([0.001, 0.002])
    assert folds["test_cumulative_return"].tolist() == pytest.approx(
        [-0.001, (1.10 - 0.002) * 1.10 - 1]
    )
    assert summary["total_turnover"] == pytest.approx(3)
    assert summary["total_transaction_cost"] == pytest.approx(0.003)
    assert summary["cumulative_return"] == pytest.approx(0.999 * 1.098 * 1.10 - 1)
    report = format_walk_forward_report(folds, summary)
    assert "test_total_turnover" in report
    assert "test_transaction_cost" in report


def test_parameter_stability_separates_winner_costs_from_the_fixed_candidate(tmp_path: Path) -> None:
    config = _switching_momentum_config(tmp_path)
    settings = dict(parameter_name="lookback", values=[1, 2], train_periods=4, test_periods=2)
    actual = run_walk_forward_with_details(config, **settings)
    plain = run_walk_forward_with_details(config, **settings, include_stability=False)
    assert plain.stability is None
    for field in ("fold_results", "oos_daily", "oos_positions", "oos_trades"):
        pd.testing.assert_frame_equal(getattr(actual, field), getattr(plain, field))
    pd.testing.assert_series_equal(actual.overall_summary, plain.overall_summary)

    rows = actual.stability.candidate_folds.set_index(["fold_index", "parameter_value"])
    # Candidate 1 entered A during fold 1. The switching portfolio still owns B.
    winner = rows.loc[2, 1]
    assert winner["selected"]
    assert winner["fixed_test_total_turnover"] == winner["fixed_test_transaction_cost"] == 0
    assert winner["fixed_test_cumulative_return"] == pytest.approx(1.1**2 - 1)
    assert winner["realized_test_daily_return"] == pytest.approx(math.sqrt(1.098 * 1.1) - 1)
    assert winner["realized_daily_return_gap"] < winner["daily_return_gap"]
    assert actual.fold_results.iloc[1]["test_transaction_cost"] == pytest.approx(0.002)


def test_fixed_paths_match_single_candidate_runs_with_pending_trades_and_budget(tmp_path: Path) -> None:
    config = _switching_momentum_config(tmp_path)
    config = replace(config, backtest=replace(
        config.backtest, turnover_budget=1.5, turnover_budget_frequency="all", fill_timing="next_close",
    ))
    args = dict(parameter_name="lookback", train_periods=4, test_periods=2)
    actual = run_walk_forward_with_details(config, **args, values=[1, 2], selection_metric="mean_ic")
    rows = actual.stability.candidate_folds
    for value in [1, 2]:
        alone, overall = run_walk_forward_parameter_selection(config, **args, values=[value])
        fixed = rows.loc[rows["parameter_value"] == value]
        for column in ("test_cumulative_return", "test_total_turnover", "test_transaction_cost"):
            assert fixed[f"fixed_{column}"].tolist() == pytest.approx(alone[column].tolist())
        summary = actual.stability.by_parameter.set_index("parameter_value").loc[value]
        assert summary["fixed_oos_cumulative_return"] == pytest.approx(overall["cumulative_return"])
        assert summary["fixed_oos_total_turnover"] == pytest.approx(1.5)
        assert summary["fixed_oos_transaction_cost"] == pytest.approx(0.0015)


def test_oos_tables_reconcile_a_switch_and_preserve_the_summary_api(tmp_path: Path) -> None:
    config = _switching_momentum_config(tmp_path)
    config = replace(
        config,
        backtest=replace(
            config.backtest,
            transaction_cost_bps=None,
            commission_bps=2,
            slippage_bps=3,
            market_impact_bps_per_turnover=5,
            initial_nav=100.0,
        ),
    )
    settings = dict(parameter_name="lookback", values=[1, 2], train_periods=4, test_periods=2)
    result = run_walk_forward_with_details(config, **settings)
    folds, summary = run_walk_forward_parameter_selection(config, **settings)
    pd.testing.assert_frame_equal(result.fold_results, folds)
    pd.testing.assert_series_equal(result.overall_summary, summary)

    daily, positions, trades = result.oos_daily, result.oos_positions, result.oos_trades
    assert daily["date"].tolist() == pd.bdate_range("2024-01-08", periods=4).tolist()
    assert daily["fold_index"].tolist() == [1, 1, 2, 2]
    assert daily["net_nav"].iloc[-1] == pytest.approx(100 * (1 + summary["cumulative_return"]))
    assert positions["symbol"].tolist() == ["A", "B"] * 4
    assert positions["date"].tolist() == daily["date"].repeat(2).tolist()
    assert not positions.duplicated(["date", "symbol"]).any()
    for table in (daily, positions, trades):
        assert not any(name.startswith("forward_return_") for name in table)
        assert "portfolio_weight" not in table
    assert trades["date"].tolist() == pd.to_datetime(
        ["2024-01-08", "2024-01-10", "2024-01-10"]
    ).tolist()
    assert trades["symbol"].tolist() == ["B", "A", "B"]
    assert trades["trade_side"].tolist() == ["buy", "buy", "sell"]
    assert trades["trade_weight"].tolist() == pytest.approx([1, 1, -1])
    assert trades["decision_target_weight"].tolist() == pytest.approx([1, 1, 0])
    assert trades["decision_parameter_value"].tolist() == [2, 1, 1]
    assert trades["commission_cost"].tolist() == pytest.approx([0.0002] * 3)
    assert trades["slippage_cost"].tolist() == pytest.approx([0.0003] * 3)
    assert trades["market_impact_cost"].tolist() == pytest.approx([0.0005] * 3)
    assert trades["trading_cost"].sum() == pytest.approx(summary["total_transaction_cost"])
    by_symbol = result.oos_attribution.set_index(["fold_index", "symbol"])
    assert by_symbol.loc[(2, "B"), "gross_return_contribution"] == 0
    assert by_symbol.loc[(2, "B"), "net_return_contribution"] == pytest.approx(-0.001)
    assert by_symbol.loc[(2, "A"), "trading_cost_contribution"] == pytest.approx(0.001)
    assert by_symbol.groupby(level="fold_index")["net_return_contribution"].sum().tolist() == (
        pytest.approx(folds["test_cumulative_return"].tolist())
    )
    for column in ("turnover", "trading_cost"):
        actual = trades.groupby("date")[column].sum().reindex(daily["date"], fill_value=0)
        assert actual.tolist() == pytest.approx(daily[column].tolist())


@pytest.mark.parametrize("pending_plan", [False, True], ids=["delay", "execution-horizon"])
def test_trade_origin_can_precede_the_current_winner(
    tmp_path: Path, pending_plan: bool
) -> None:
    """Wednesday's buy of B comes from Friday's selection in both scenarios."""
    config = _switching_momentum_config(tmp_path)
    execution = (
        dict(rebalance_frequency="weekly", execution_horizon_periods=3)
        if pending_plan
        else dict(signal_delay=2, fill_timing="next_close")
    )
    config = replace(config, backtest=replace(config.backtest, **execution))
    result = run_walk_forward_with_details(
        config,
        parameter_name="lookback",
        values=[1, 2],
        train_periods=4,
        test_periods=2,
        selection_metric="mean_ic",
    )

    trades = result.oos_trades
    assert trades["symbol"].tolist() == (["B"] * 3 if pending_plan else ["B"])
    assert trades["trade_weight"].sum() == pytest.approx(1.0)
    last = trades.iloc[-1]
    assert last["date"] == pd.Timestamp("2024-01-10")
    assert (last["fold_index"], last["selected_parameter_value"]) == (2, 1)
    assert last["decision_date"] == pd.Timestamp("2024-01-05")
    assert (last["decision_fold_index"], last["decision_parameter_value"]) == (1, 2)
    assert last["decision_target_weight"] == 1.0
    # The fee belongs to the actual execution window, despite the old decision.
    by_symbol = result.oos_attribution.set_index(["fold_index", "symbol"])
    assert by_symbol.loc[(2, "B"), "trading_cost"] == pytest.approx(last["trading_cost"])
    assert by_symbol.loc[(2, "B"), "turnover"] == pytest.approx(abs(last["trade_weight"]))


def test_oos_borrow_cost_survives_nontrading_days_without_creating_trades(
    tmp_path: Path,
) -> None:
    config = _switching_momentum_config(tmp_path)
    prices = pd.read_csv(config.data.path)
    prices["fee"] = 252.0
    prices["commission"] = prices["symbol"].map({"A": 2.0, "B": 4.0})
    prices.to_csv(config.data.path, index=False)
    config = replace(
        config,
        portfolio=replace(
            config.portfolio,
            construction="long_short",
            bottom_n=1,
            long_exposure=0.5,
            short_exposure=0.5,
        ),
        backtest=replace(
            config.backtest,
            rebalance_frequency="weekly",
            transaction_cost_bps=None,
            commission_bps_column="commission",
            borrow_fee_bps_column="fee",
        ),
    )
    result = run_walk_forward_with_details(
        config, parameter_name="lookback", values=[2], train_periods=4, test_periods=2
    )

    daily, positions, trades = result.oos_daily, result.oos_positions, result.oos_trades
    assert trades["trade_weight"].tolist() == pytest.approx([-0.5, 0.5])
    assert trades["commission_cost"].tolist() == pytest.approx([0.0001, 0.0002])
    assert daily["trading_cost"].tolist() == pytest.approx([0.0003, 0, 0, 0])
    assert daily["borrow_cost"].gt(0).all()
    assert daily.loc[0, "borrow_cost"] == pytest.approx(0.5 / 10_000)
    short = positions.loc[positions["symbol"] == "A"]
    assert short["position_side"].tolist() == ["short"] * 4
    assert short["starting_weight"].iloc[1:].tolist() == pytest.approx(
        short["post_return_weight"].iloc[:-1].tolist()
    )
    assert short["trade_side"].tolist() == ["sell", "hold", "hold", "hold"]
    assert short["borrow_cost_contribution"].tolist() == pytest.approx(
        daily["borrow_cost"].tolist()
    )
    assert trades["trading_cost"].sum() + positions["borrow_cost_contribution"].sum() == (
        pytest.approx(result.overall_summary["total_transaction_cost"])
    )
    by_symbol = result.oos_attribution.set_index(["fold_index", "symbol"])
    carried = by_symbol.loc[2, "A"]
    assert carried["turnover"] == carried["trading_cost"] == 0
    assert carried["borrow_cost"] == pytest.approx(daily.loc[2:, "borrow_cost"].sum())
    assert carried["borrow_cost_contribution"] == pytest.approx(
        daily.loc[2, "borrow_cost"] + (1 + daily.loc[2, "net_return"]) * daily.loc[3, "borrow_cost"]
    )
    costs = result.oos_cost_sensitivity.set_index("scenario")
    extra_borrow = short["ending_weight"].abs().to_numpy() * 0.01 / 252
    assert costs.loc["borrow", "total_borrow_cost"] == pytest.approx(
        daily["borrow_cost"].sum() + extra_borrow.sum()
    )
    assert costs.loc["borrow", "cumulative_return"] == pytest.approx(
        math.prod(1 + daily["net_return"] - extra_borrow) - 1
    )


def test_oos_trades_distinguish_partial_execution_from_blocked_targets(tmp_path: Path) -> None:
    """Record only the filled part of each leg and no trades once the budget runs out."""
    config = _switching_momentum_config(tmp_path)
    config = replace(
        config,
        backtest=replace(
            config.backtest,
            turnover_budget=1.5,
            turnover_budget_frequency="all",
            transaction_cost_bps=None,
            market_impact_bps_per_turnover=10.0,
        ),
    )
    result = run_walk_forward_with_details(
        config,
        parameter_name="lookback",
        values=[1, 2],
        train_periods=4,
        test_periods=2,
        selection_metric="mean_ic",
    )
    trades = result.oos_trades
    assert trades["decision_target_weight"].tolist() == pytest.approx([1, 1, 0])
    assert trades["trade_weight"].tolist() == pytest.approx([1, 0.25, -0.25])
    assert trades["market_impact_cost"].tolist() == pytest.approx(
        [0.001, 0.001 * 0.25**2, 0.001 * 0.25**2]
    )
    positions = result.oos_positions
    blocked = positions.loc[positions["date"] == pd.Timestamp("2024-01-11")]
    assert blocked["turnover_budget_applied"].tolist() == [True, True]
    assert blocked["target_position_gap"].ne(0).all()
    assert blocked["trade_weight"].eq(0).all()
    assert result.oos_daily.iloc[-1]["transaction_cost"] == 0
    costs = result.oos_cost_sensitivity.set_index("scenario")
    impact = 0.001 * (1 + 2 * 0.25**2)
    assert costs.loc["double_cost", "total_trading_cost"] == pytest.approx(2 * impact)
    assert costs.loc["combined", "total_trading_cost"] == pytest.approx(impact + 1.5 * 0.0006)


def test_missing_entry_quote_at_a_fold_boundary_fails_on_the_due_date(tmp_path: Path) -> None:
    config = _switching_momentum_config(tmp_path)
    prices = pd.read_csv(config.data.path)
    missing = prices.date.eq("2024-01-10") & prices.symbol.eq("A")
    prices.loc[~missing].to_csv(config.data.path, index=False)
    with pytest.raises(BacktestError, match="2024-01-10.*targets from 2024-01-09.*A"):
        _select_switching_folds_by_ic(config)


def test_blocked_switch_preserves_cash_and_trade_provenance_across_folds(tmp_path: Path) -> None:
    config = _switching_momentum_config(tmp_path)
    prices = pd.read_csv(config.data.path)
    prices["can_sell"] = ~(prices.date.eq("2024-01-10") & prices.symbol.eq("B"))
    prices.to_csv(config.data.path, index=False)
    config = replace(config, backtest=replace(config.backtest, can_sell_column="can_sell"))
    result = run_walk_forward_with_details(
        config, parameter_name="lookback", values=[1, 2], train_periods=4, test_periods=2,
        selection_metric="mean_ic",
    )
    daily = result.oos_daily
    assert daily.net_exposure.tolist() == [1, 1, 1, 1]
    assert daily.turnover.tolist() == [1, 0, 0, 2]
    assert daily.cash_limit_applied.tolist() == [False, False, True, False]
    assert daily.net_return.tolist() == pytest.approx([-0.001, 0, 0, 0.098])
    positions = result.oos_positions
    assert positions.loc[positions.cash_limit_applied, "symbol"].tolist() == ["A"]
    assert result.oos_trades.decision_date.tolist() == list(
        pd.to_datetime(["2024-01-05", "2024-01-10", "2024-01-10"])
    )


def test_weekly_walk_forward_carries_drifted_weights_into_the_next_fold(tmp_path: Path) -> None:
    """A Wednesday fold boundary cannot reset Monday's equal-weight holdings."""
    config = _switching_momentum_config(tmp_path)
    config = replace(
        config,
        portfolio=replace(config.portfolio, top_n=2),
        backtest=replace(config.backtest, rebalance_frequency="weekly"),
    )
    folds, summary = _select_switching_folds_by_ic(config)

    # At the first decision, invest 70 in each stock. A ends the first fold at
    # 100 and the second at 121, while the 70 invested in B is unchanged.
    assert folds["selected_parameter_value"].tolist() == [2, 1]
    assert folds["test_total_turnover"].tolist() == pytest.approx([1, 0])
    assert folds["test_transaction_cost"].tolist() == pytest.approx([0.001, 0])
    assert folds.loc[1, "test_cumulative_return"] == pytest.approx(21 / 170)
    assert summary["cumulative_return"] == pytest.approx((150 / 140 - 0.001) * 191 / 150 - 1)


def test_walk_forward_finishes_pending_weekly_trades_after_winner_change(tmp_path: Path) -> None:
    """A three-day plan for B finishes on Wednesday despite a new signal for A."""
    config = _switching_momentum_config(tmp_path)
    config = replace(
        config,
        backtest=replace(
            config.backtest, rebalance_frequency="weekly", execution_horizon_periods=3
        ),
    )
    folds, summary = _select_switching_folds_by_ic(config)

    assert folds["selected_parameter_value"].tolist() == [2, 1]
    assert folds["test_total_turnover"].tolist() == pytest.approx([2 / 3, 1 / 3])
    assert folds.loc[1, "test_cumulative_return"] == pytest.approx(-0.001 / 3)
    assert summary["cumulative_return"] == pytest.approx((1 - 0.001 / 3) ** 3 - 1)


def test_walk_forward_waits_for_a_scheduled_rebalance_before_entry(tmp_path: Path) -> None:
    """A Tuesday start with no later Monday should stay in cash through all folds."""
    config = _switching_momentum_config(tmp_path)
    config = replace(config, backtest=replace(config.backtest, rebalance_frequency="weekly"))
    folds, summary = run_walk_forward_parameter_selection(
        config, parameter_name="lookback", values=[1], train_periods=5, test_periods=1
    )

    assert folds["test_cumulative_return"].tolist() == pytest.approx([0, 0, 0])
    assert summary["total_turnover"] == 0
    assert summary["total_transaction_cost"] == 0


@pytest.mark.parametrize(("delay", "timing"), [(2, "close"), (1, "next_close")])
def test_walk_forward_keeps_in_flight_targets_across_folds(
    tmp_path: Path, delay: int, timing: str
) -> None:
    """A two-bar delay gives cash, B, B, A, even when the winner changes."""
    config = _switching_momentum_config(tmp_path)
    config = replace(
        config, backtest=replace(config.backtest, signal_delay=delay, fill_timing=timing)
    )
    folds, summary = _select_switching_folds_by_ic(config)

    assert folds["selected_parameter_value"].tolist() == [2, 1]
    assert folds["test_cumulative_return"].tolist() == pytest.approx([-0.001, 0.098])
    assert summary["total_turnover"] == pytest.approx(3)
    assert summary["cumulative_return"] == pytest.approx(0.999 * 1.098 - 1)


def test_walk_forward_shares_turnover_budget_and_drift_across_folds(tmp_path: Path) -> None:
    """Only 0.5 turnover remains for the switch, enough to buy 25% A and sell 25% B."""
    config = _switching_momentum_config(tmp_path)
    config = replace(
        config,
        backtest=replace(
            config.backtest, turnover_budget=1.5, turnover_budget_frequency="all"
        ),
    )
    folds, summary = _select_switching_folds_by_ic(config)

    assert folds["test_total_turnover"].tolist() == pytest.approx([1, 0.5])
    assert folds["test_transaction_cost"].tolist() == pytest.approx([0.001, 0.0005])
    assert summary["total_turnover"] == pytest.approx(1.5)
    assert folds.loc[1, "test_cumulative_return"] == pytest.approx(
        (1.025 - 0.0005) * (1 + 0.10 * 0.275 / 1.025) - 1
    )


def test_run_walk_forward_parameter_selection_supports_mean_ic_selection() -> None:
    """Walk-forward selection should support train-fold IC as the selection metric."""
    config = load_pipeline_config(Path("configs/trend_example.toml"))

    fold_results, _ = run_walk_forward_parameter_selection(
        config,
        parameter_name="short_window",
        values=[1, 2, 3],
        train_periods=6,
        test_periods=2,
        selection_metric="mean_ic",
    )

    assert fold_results["selection_metric"].tolist() == ["mean_ic", "mean_ic"]
    assert fold_results["signal_column"].str.startswith("trend_signal_").all()


def test_mean_ic_selection_is_invariant_to_first_test_close(tmp_path: Path) -> None:
    """A test price must not affect the preceding training IC or its winner."""
    config = load_pipeline_config("configs/momentum_example.toml")
    prices = pd.read_csv(config.data.path)
    prices.loc[
        (prices["date"] == "2024-01-08") & (prices["symbol"] == "NFLX"), "close"
    ] = 97.5
    changed_path = tmp_path / "changed.csv"
    prices.to_csv(changed_path, index=False)
    changed = replace(config, data=replace(config.data, path=changed_path))

    def first_fold(candidate_config: AlphaForgeConfig) -> tuple[pd.Series, pd.DataFrame]:
        result = run_walk_forward_with_details(
            candidate_config,
            parameter_name="lookback",
            values=[1, 2, 3],
            train_periods=4,
            test_periods=2,
            selection_metric="mean_ic",
        )
        candidates = result.stability.candidate_folds
        return result.fold_results.iloc[0], candidates.loc[candidates["fold_index"] == 1]

    baseline, baseline_candidates = first_fold(config)
    perturbed, perturbed_candidates = first_fold(changed)
    assert baseline["test_start"] == "2024-01-08"
    assert baseline["selected_parameter_value"] == 2
    selection = ["selected_parameter_value", "train_selection_score", "train_mean_ic"]
    pd.testing.assert_series_equal(baseline[selection], perturbed[selection])
    assert baseline["test_mean_ic"] != pytest.approx(perturbed["test_mean_ic"])
    training = ["parameter_value", "selected"]
    training.extend(column for column in baseline_candidates if column.startswith("train_"))
    pd.testing.assert_frame_equal(baseline_candidates[training], perturbed_candidates[training])


def test_walk_forward_checks_multi_bar_label_end_per_symbol() -> None:
    """The second future close can fall outside the window for just one symbol."""
    config = load_pipeline_config("configs/momentum_example.toml")
    config = replace(
        config,
        dataset=replace(config.dataset, forward_horizons=(1, 2)),
        diagnostics=replace(
            config.diagnostics,
            forward_return_column="forward_return_2d",
            min_observations=2,
        ),
    )
    prices = pd.read_csv(config.data.path)
    prices = prices.loc[
        ~((prices["date"] == "2024-01-03") & (prices["symbol"] == "NFLX"))
    ]
    panel = build_dataset_from_config(config, market_data=prices)
    panel["portfolio_weight"] = 0.0
    original_labels = panel["forward_return_2d"].copy()

    result = evaluate_walk_forward_slice(
        signaled=panel,
        weighted=panel,
        signal_column="close",
        config=config,
        evaluation_dates=pd.date_range("2024-01-02", periods=3).tolist(),
    )

    assert result["ic_summary"]["valid_periods"] == 1
    assert result["coverage_summary"]["joint_coverage_ratio"] == pytest.approx(3 / 11)
    assert len(result["backtest"]) == 3
    pd.testing.assert_series_equal(panel["forward_return_2d"], original_labels)


def test_walk_forward_rejects_diagnostics_without_a_known_label_horizon() -> None:
    """An existing column alone provides no guarantee about label availability."""
    config = load_pipeline_config("configs/momentum_example.toml")
    config = replace(
        config, diagnostics=replace(config.diagnostics, forward_return_column="daily_return")
    )
    with pytest.raises(WorkflowError, match="diagnostics.forward_return_column"):
        run_walk_forward_parameter_selection(
            config, parameter_name="lookback", values=[2], train_periods=4, test_periods=2
        )


def test_mean_ic_selection_rejects_unobserved_training_labels() -> None:
    """A four-bar trend first exists on the final close of a four-date train fold."""
    config = load_pipeline_config("configs/trend_example.toml")
    with pytest.raises(WorkflowError, match="mean_ic"):
        run_walk_forward_parameter_selection(
            config,
            parameter_name="short_window",
            values=[1, 2, 3],
            train_periods=4,
            test_periods=2,
            selection_metric="mean_ic",
        )


def test_short_folds_can_report_returns_without_a_mature_ic() -> None:
    """Insufficient diagnostic history must not erase a valid return window."""
    config = load_pipeline_config("configs/momentum_example.toml")
    folds, summary = run_walk_forward_parameter_selection(
        config,
        parameter_name="lookback",
        values=[3],
        train_periods=4,
        test_periods=1,
    )

    assert pd.isna(folds.loc[0, "train_mean_ic"])
    assert folds["test_mean_ic"].isna().all()
    assert folds["test_joint_coverage_ratio"].eq(0.0).all()
    assert summary["periods"] == 6
    assert "NaN" in format_walk_forward_report(folds, summary)


def test_run_walk_forward_parameter_selection_rejects_insufficient_dates() -> None:
    """Walk-forward folds should fail loudly when the panel is too short."""
    config = load_pipeline_config(Path("configs/momentum_example.toml"))

    with pytest.raises(WorkflowError, match="train_periods \\+ test_periods"):
        run_walk_forward_parameter_selection(
            config,
            parameter_name="lookback",
            values=[1, 2],
            train_periods=8,
            test_periods=4,
        )


def test_format_walk_forward_report_renders_sections() -> None:
    """Formatted walk-forward reports should include summary and fold sections."""
    fold_results = pd.DataFrame(
        {
            "fold_index": [1.0],
            "parameter_name": ["lookback"],
            "selected_parameter_value": [2.0],
            "signal_column": ["momentum_signal_2d"],
            "selection_metric": ["cumulative_return"],
            "train_start": ["2024-01-02"],
            "train_end": ["2024-01-05"],
            "test_start": ["2024-01-08"],
            "test_end": ["2024-01-09"],
            "train_selection_score": [0.12],
            "train_cumulative_return": [0.12],
            "train_mean_ic": [0.5],
            "test_cumulative_return": [0.03],
            "test_max_drawdown": [-0.01],
            "test_sharpe_ratio": [1.5],
            "test_mean_ic": [0.4],
            "test_joint_coverage_ratio": [0.75],
        }
    )
    overall_summary = pd.Series(
        {
            "periods": 2.0,
            "cumulative_return": 0.03,
            "annualized_return": 0.20,
            "annualized_volatility": 0.10,
            "sharpe_ratio": 1.5,
            "max_drawdown": -0.01,
            "average_turnover": 0.2,
            "total_turnover": 0.4,
            "hit_rate": 0.5,
        }
    )

    rendered = format_walk_forward_report(fold_results, overall_summary)

    assert "Walk-Forward Summary" in rendered
    assert "Performance Summary" in rendered
    assert "Walk-Forward Folds" in rendered
    assert "1.50" in rendered


def test_validate_walk_forward_results_rejects_missing_columns() -> None:
    """Walk-forward result validation should fail loudly on incomplete frames."""
    frame = pd.DataFrame({"fold_index": [1.0]})

    with pytest.raises(WalkForwardError, match="missing required columns"):
        validate_walk_forward_results(frame)


def test_validate_walk_forward_results_rejects_invalid_numeric_values() -> None:
    """Walk-forward validation should preserve invalid numeric fail-fast behavior."""
    frame = pd.DataFrame(
        {
            "fold_index": [1.0],
            "parameter_name": ["lookback"],
            "selected_parameter_value": ["bad"],
            "signal_column": ["momentum_signal_2d"],
            "selection_metric": ["cumulative_return"],
            "train_start": ["2024-01-02"],
            "train_end": ["2024-01-05"],
            "test_start": ["2024-01-08"],
            "test_end": ["2024-01-09"],
            "train_selection_score": [0.12],
            "train_cumulative_return": [0.12],
            "train_mean_ic": [0.5],
            "test_cumulative_return": [0.03],
            "test_max_drawdown": [-0.01],
            "test_sharpe_ratio": [1.5],
            "test_mean_ic": [0.4],
            "test_joint_coverage_ratio": [0.75],
        }
    )

    with pytest.raises(
        WalkForwardError,
        match=(
            "walk-forward results contain invalid numeric values in "
            "'selected_parameter_value'"
        ),
    ):
        validate_walk_forward_results(frame)


def test_validate_walk_forward_results_rejects_empty_string_values() -> None:
    """Walk-forward validation should reject blank required string fields."""
    frame = pd.DataFrame(
        {
            "fold_index": [1.0],
            "parameter_name": ["lookback"],
            "selected_parameter_value": [2.0],
            "signal_column": [" "],
            "selection_metric": ["cumulative_return"],
            "train_start": ["2024-01-02"],
            "train_end": ["2024-01-05"],
            "test_start": ["2024-01-08"],
            "test_end": ["2024-01-09"],
            "train_selection_score": [0.12],
            "train_cumulative_return": [0.12],
            "train_mean_ic": [0.5],
            "test_cumulative_return": [0.03],
            "test_max_drawdown": [-0.01],
            "test_sharpe_ratio": [1.5],
            "test_mean_ic": [0.4],
            "test_joint_coverage_ratio": [0.75],
        }
    )

    with pytest.raises(
        WalkForwardError,
        match="walk-forward results contain missing or empty values in 'signal_column'",
    ):
        validate_walk_forward_results(frame)
