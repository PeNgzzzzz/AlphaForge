"""Small, independently checkable examples for the locked signal diagnostics."""

import math

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import (
    FactorDiagnosticsError, compute_ic_series, compute_quantile_bucket_returns, summarize_ic,
)
from alphaforge.analytics.momentum_diagnostics import (
    daily_response, hac_mean_se, rank_groups, rank_ic, summarize_response,
)
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_panel import market_states, scores_at_age


def test_batched_rank_ic_and_quintiles_agree_with_existing_factor_tools() -> None:
    rng = np.random.default_rng(20)
    scores, returns = rng.normal(size=(2, 6, 10))
    raw = pd.DataFrame({
        "date": np.repeat(pd.bdate_range("2024-01-02", periods=6), 10),
        "symbol": np.tile(list("ABCDEFGHIJ"), 6),
        "score": scores.ravel(), "outcome": returns.ravel(),
    })
    fields = {"signal_column": "score", "forward_return_column": "outcome"}
    expected = compute_ic_series(raw, **fields, method="spearman")
    buckets = compute_quantile_bucket_returns(raw, **fields, n_quantiles=5)
    _, groups = rank_groups(scores, 5)
    rows = daily_response(scores, groups, returns, 5)
    np.testing.assert_allclose(rows.rank_ic, expected.ic, atol=1e-14, rtol=0)
    result = summarize_response(rows, np.ones(6, dtype=bool), quantiles=5, hac_lags=2)
    np.testing.assert_allclose([result[f"q{i}"] for i in range(1, 6)], buckets.mean_forward_return)
    legacy = summarize_ic(expected)
    for field, name in [("mean_rank_ic", "mean_ic"), ("ic_std", "ic_std"),
                        ("ic_ir", "ic_ir"), ("positive_ic_rate", "positive_ic_ratio")]:
        assert result[field] == pytest.approx(legacy[name])


def test_average_rank_ic_and_ticker_tie_break_use_the_origin_pool() -> None:
    scores = np.array([[1, 1, 3, 1, np.nan]])
    returns = np.array([[0, 0, 2, 1, 99]], dtype=float)
    ranks, groups = rank_groups(scores, 2)
    np.testing.assert_equal(ranks, [[2, 3, 1, 4, np.nan]])
    np.testing.assert_equal(groups, [[2, 1, 2, 1, np.nan]])
    row = daily_response(scores, groups, returns, 2).iloc[0]
    assert row.observations == 4 and row.q2 == 1 and row.q1 == 0.5
    # Paired average ranks [2,2,4,2] and [1.5,1.5,4,3].
    assert row.rank_ic == pytest.approx(3 / np.sqrt(3 * 4.5))
    returns[0, 0] = np.nan
    with pytest.raises(FactorDiagnosticsError, match="eligible"):
        daily_response(scores, groups, returns, 2)


def test_undefined_ic_flat_scores_and_empty_strata_remain_visible() -> None:
    scores = np.array([[1, 1, 1, 1], [4, 3, 2, 1]], dtype=float)
    _, groups = rank_groups(scores, 2)
    rows = daily_response(scores, groups, scores[::-1], 2)
    assert rows.rank_ic.isna().all() and rows.q1.isna().tolist() == [True, False]
    assert rows.spread.iloc[1] == 0
    for present in (True, False):
        totals = summarize_response(rows, np.full(2, present), quantiles=2, hac_lags=20)
        assert totals["valid_ic_days"] == 0 and totals["group_days"] == int(present)
        assert totals["origins"] == 2 * int(present)
        for key in ["ic_ir", "mean_rank_ic", "positive_ic_rate", "ic_hac_se", "spread_hac_se"]:
            assert math.isnan(totals[key])
        if not present:
            assert math.isnan(totals["adjacent_rises"]) and math.isnan(totals["strict_monotone_rate"])


def test_daily_monotonicity_differs_from_monotonicity_of_mean_groups() -> None:
    scores = np.tile(np.arange(5, dtype=float), (2, 1))
    _, groups = rank_groups(scores, 5)
    returns = np.array([[0, 2, 4, 6, 8], [0, 2, 1, 4, 5]], dtype=float)
    rows = daily_response(scores, groups, returns, 5)
    assert rows.adjacent_rises.tolist() == [4, 3]
    result = summarize_response(rows, np.full(2, True), quantiles=5, hac_lags=1)
    assert result["adjacent_rises"] == 4 and result["strict_monotone_rate"] == 0.5
    assert result["spread"] == 6.5 and result["positive_spread_rate"] == 1


def test_hac_measures_lags_in_sessions_even_for_filtered_samples() -> None:
    # Deviations are -1 and +1. The intervening day has zero contribution.
    values = np.array([2.0, np.nan, 4.0])
    assert hac_mean_se(values, 1) == pytest.approx(np.sqrt(2) / 2)
    assert hac_mean_se(values, 2) == pytest.approx(np.sqrt(2 - 2 / 3) / 2)
    assert hac_mean_se(values[[0, 2]], 1) == pytest.approx(0.5)
    assert hac_mean_se(np.full(7, 0.1), 20) == 0
    assert math.isnan(hac_mean_se(np.array([np.nan, 1.0]), 20))
    rows = pd.DataFrame({
        "rank_ic": values / 5, "spread": [2.0, -3, 4.0], "adjacent_rises": 1, "q1": 0, "q2": 1,
    })
    result = summarize_response(rows, np.array([True, False, True]), quantiles=2, hac_lags=1)
    assert result["ic_hac_se"] == pytest.approx(np.sqrt(2) / 10)
    assert result["spread_hac_se"] == pytest.approx(np.sqrt(2) / 2)


def test_age_holds_the_starting_lookback_and_reranks_only_common_names() -> None:
    short = np.array([[4, 3, 2, 1, np.nan], [3, 1, np.nan, 2, 9], [2, 3, 4, np.nan, 1]])
    fixed = {5: short, 20: -short}
    lookbacks = np.array([5, 20, 5])
    initial = scores_at_age(fixed, lookbacks, 0)
    later = scores_at_age(fixed, lookbacks, 1)
    np.testing.assert_equal(later, [short[1], -short[2]])
    # Common triples [4,3,1] vs [3,1,2] and [-3,-1,-9] vs [-2,-3,-1].
    np.testing.assert_allclose(rank_ic(initial[:-1], later), [0.5, -1])
    assert math.isnan(rank_ic(np.array([[1, np.nan]]), np.array([[2, 4]]))[0])


def test_spy_state_uses_prior_compounded_returns_and_sample_volatility() -> None:
    dates = pd.bdate_range("2024-02-01", periods=6)
    market = pd.DataFrame({"date": dates, "benchmark_return": [0, 0, 0.125, -0.125, 0.4, 0.3]})
    threshold = np.std([0.125, -0.125], ddof=1) * np.sqrt(252)
    states = market_states(market, dates, window=2, high_volatility=threshold)
    assert states.index.equals(dates[2:]) and states.market_asof.tolist() == list(dates[1:-1])
    assert states.trend.tolist() == ["down", "up", "down", "up"]
    assert states.volatility.tolist() == ["low", "low", "high", "high"]
    assert states.loc[dates[4], "spy_return"] == pytest.approx(-0.125**2)
    assert states.loc[dates[4], "spy_volatility"] == pytest.approx(threshold)
    market.loc[4:, "benchmark_return"] = -0.02
    changed = market_states(market, dates, window=2, high_volatility=threshold)
    pd.testing.assert_frame_equal(states.iloc[:-1], changed.iloc[:-1], check_exact=True)
    for invalid in [None, market.iloc[1:], market.iloc[::-1], market.assign(benchmark_return=-1.0)]:
        with pytest.raises(WorkflowError, match="SPY"):
            market_states(invalid, dates, window=2, high_volatility=threshold)


def test_invalid_rank_and_hac_inputs_fail_loudly() -> None:
    with pytest.raises(FactorDiagnosticsError, match="equal-sized"):
        rank_groups(np.array([[1, 2, 3]], dtype=float), 2)
    with pytest.raises(FactorDiagnosticsError, match="align"):
        rank_ic(np.zeros((2, 4)), np.zeros((2, 3)))
    with pytest.raises(FactorDiagnosticsError):
        rank_ic(np.array([[1, np.inf]]), np.array([[2, 4]]))
    with pytest.raises(FactorDiagnosticsError):
        hac_mean_se(np.array([0.0, np.inf]), 2)
    with pytest.raises(FactorDiagnosticsError):
        hac_mean_se(np.array([0.0, 1.0]), True)
