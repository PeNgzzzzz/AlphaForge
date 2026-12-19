"""Audit each independent batch column against the ordinary daily engine."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics.breadth import path_metrics
from alphaforge.analytics.performance import summarize_backtest
from alphaforge.backtest.breadth import EXECUTION, replay_breadth
from alphaforge.backtest.engine import BacktestError
from alphaforge.cli.pipeline import run_backtest_with_config


def test_weekly_replay_matches_inventory_drift_month_roll_and_costs(tmp_path: Path, djia_config) -> None:
    dates = pd.bdate_range("2023-12-14", "2024-01-19")
    index = pd.MultiIndex.from_product([dates, list("ABCD")], names=["date", "symbol"])
    panel = index.to_frame(index=False)
    close = 100 + (np.arange(len(panel)) * 17 % 29)
    panel = panel.assign(open=close, high=close, low=close, close=close, volume=1000)
    panel.to_csv(tmp_path / "prices.csv", index=False)
    config = djia_config(tmp_path / "prices.csv")
    returns = panel.pivot(index="date", columns="symbol", values="close").pct_change(
        fill_method=None,
    ).iloc[1:]
    starts = dates[dates.day_of_week == 0]
    names = np.array([
        [[0, 1], [2, 3], [1, 2], [3, 0], [2, 1]],
        [[0, 1], [0, 1], [1, 0], [1, 0], [2, 3]],
        [[3, 2], [1, 0], [3, 1], [2, 0], [1, 2]],
    ])
    weights = np.array([[0.5, 0.5], [0.6, 0.4], [0.5, 0.5], [0.55, 0.45], [0.6, 0.4]])
    batch = replay_breadth(returns, starts, names, weights, execution=config.backtest)
    metrics = path_metrics(returns.index, batch)
    for draw, picks in enumerate(names):
        book = panel.copy()
        book["portfolio_weight"] = 0.0
        for date, pair, amounts in zip(starts, picks, weights, strict=True):
            decision = dates[dates.get_loc(date) - 2]
            for symbol, weight in zip(returns.columns[pair], amounts, strict=True):
                book.loc[book.date.eq(decision) & book.symbol.eq(symbol), "portfolio_weight"] = weight
        daily, positions = run_backtest_with_config(book, config=config, return_panel=True)
        daily = daily.iloc[1:]
        observed = positions.pivot(index="date", columns="symbol", values="effective_weight").iloc[1:]
        solo = replay_breadth(returns, starts, picks[None], weights, execution=EXECUTION)
        np.testing.assert_allclose(solo.first_weights, observed, atol=1e-13, rtol=0)
        for field in ("net_return", "turnover", "transaction_cost"):
            np.testing.assert_allclose(getattr(batch, field)[:, draw], daily[field], atol=1e-13, rtol=0)
            np.testing.assert_array_equal(getattr(batch, field)[:, draw], getattr(solo, field)[:, 0])
        np.testing.assert_array_equal(batch.budget_limited[:, draw], daily.turnover_budget_applied)
        reference = summarize_backtest(daily)
        for field in ("cumulative_return", "annualized_volatility", "max_drawdown", "total_turnover"):
            assert metrics.at[draw, field] == pytest.approx(reference[field])
        assert metrics.at[draw, "total_transaction_cost"] == pytest.approx(0.0003 * daily.turnover.sum())
        assert metrics.at[draw, "return_2024"] == pytest.approx(
            (1 + daily.loc[daily.date.dt.year.eq(2024), "net_return"]).prod() - 1
        )
    assert batch.budget_limited[:, 0].any()
    assert not np.array_equal(batch.budget_limited[:, 0], batch.budget_limited[:, 1])
    assert np.isnan(batch.effective_names[0]).all()


def test_sub_tolerance_drift_is_corrected_once_without_starting_a_new_plan() -> None:
    dates = pd.bdate_range("2024-01-08", periods=8)
    returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    returns.iloc[3, 0] = 2.4e-12
    result = replay_breadth(
        returns, dates[[0, 5]], np.array([[[0, 1], [0, 1]]]),
        np.full((2, 2), 0.5), execution=EXECUTION,
    )
    drift = np.abs(result.first_weights[4] - 0.5)
    assert ((drift > 0) & (drift < 1e-12)).all()
    np.testing.assert_array_equal(result.first_weights[5], [0.5, 0.5])
    assert result.turnover[5, 0] == drift.sum()
    assert (result.turnover[6:] == 0).all()


def test_budget_exhaustion_does_not_create_an_extra_slice() -> None:
    dates = pd.bdate_range("2024-01-22", periods=10)
    returns = pd.DataFrame(0.0, index=dates, columns=list("ABCD"))
    names = np.array([[[0, 1], [2, 3]]])
    result = replay_breadth(
        returns, dates[[0, 5]], names, np.full((2, 2), 0.5), execution=EXECUTION,
    )
    np.testing.assert_allclose(result.first_weights[0], [1/6, 1/6, 0, 0])
    np.testing.assert_allclose(result.first_weights[2], [0.5, 0.5, 0, 0])
    np.testing.assert_allclose(result.first_weights[7], [0.25] * 4)
    assert result.turnover[:8].sum() == pytest.approx(2)
    assert result.budget_limited[6:8].all()
    # The exhausted 3-day plan has no fourth slice on Feb 1.
    assert result.turnover[8, 0] == 0
    assert result.effective_names[7, 0] == pytest.approx(4)
    assert result.net_return[0, 0] == pytest.approx(-0.0001)


def test_incomplete_plan_uses_a_new_months_budget_on_its_last_slice() -> None:
    dates = pd.bdate_range("2023-01-23", periods=10)
    returns = pd.DataFrame(0.0, index=dates, columns=list("ABCD"))
    result = replay_breadth(
        returns, dates[[0, 5]], np.array([[[0, 1], [2, 3]]]),
        np.full((2, 2), 0.5), execution=EXECUTION,
    )
    np.testing.assert_allclose(result.first_weights[6], [0.25] * 4)
    assert result.budget_limited[6, 0]
    assert dates[7] == pd.Timestamp("2023-02-01")
    assert result.turnover[7, 0] == pytest.approx(1)
    np.testing.assert_allclose(result.first_weights[7], [0, 0, 0.5, 0.5])


@pytest.mark.parametrize("bad", ["weight", "cash", "duplicate", "negative", "price", "rule", "start"])
def test_batch_rejects_invalid_or_unsupported_inputs(bad: str) -> None:
    dates = pd.bdate_range("2024-01-01", periods=5)
    returns = pd.DataFrame(0.0, index=dates, columns=["A", "B"])
    starts = dates[:1]
    names = np.array([[[0, 1]]])
    weights = np.array([[0.5, 0.5]])
    execution = EXECUTION
    if bad == "weight":
        weights[0] = [0.61, 0.39]
    elif bad == "cash":
        weights[0] = [0.4, 0.4]
    elif bad == "duplicate":
        names[0, 0] = [0, 0]
    elif bad == "negative":
        names[0, 0] = [0, -1]
    elif bad == "price":
        returns.iloc[3, 1] = np.nan
    elif bad == "rule":
        execution = replace(EXECUTION, partial_rebalance_fraction=0.5)
    else:
        starts = starts + pd.Timedelta(9, unit="D")
    with pytest.raises(BacktestError):
        replay_breadth(returns, starts, names, weights, execution=execution)
