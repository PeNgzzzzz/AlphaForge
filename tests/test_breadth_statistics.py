"""Hand-check compounding, ranking gaps and concentration risk for matched draws."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics.breadth import compare_breadth, path_metrics
from alphaforge.analytics.performance import AnalyticsError
from alphaforge.backtest.breadth import BreadthReplay


def test_each_book_compounds_before_comparison_and_includes_the_opening_peak() -> None:
    net = np.array([[-0.2, 0.4], [0.1, -0.3], [0.05, 0.1]])
    batch = BreadthReplay(
        net, np.ones_like(net), np.full_like(net, 0.0003), np.zeros_like(net, dtype=bool),
        np.array([[2, 3], [2, 2], [3, 2]], dtype=float), np.empty((3, 3)),
    )
    dates = pd.to_datetime(["2023-12-28", "2023-12-29", "2024-01-02"])
    metrics = path_metrics(dates, batch)
    assert metrics.cumulative_return.tolist() == pytest.approx([0.8 * 1.1 * 1.05 - 1, 1.4 * 0.7 * 1.1 - 1])
    assert metrics.max_drawdown.tolist() == pytest.approx([-0.2, -0.3])
    assert metrics.annualized_volatility.tolist() == pytest.approx(net.std(axis=0, ddof=1) * np.sqrt(252))
    assert metrics.return_2023.tolist() == pytest.approx([-0.12, -0.02])
    assert metrics.return_2024.tolist() == pytest.approx([0.05, 0.1])
    assert metrics.mean_effective_names.tolist() == pytest.approx([7 / 3, 7 / 3])
    batch.effective_names[:, 1] = np.nan
    with pytest.raises(AnalyticsError, match="cash"):
        path_metrics(dates, batch)
    batch.net_return[0, 0] = -1
    with pytest.raises(AnalyticsError, match="net returns"):
        path_metrics(dates, batch)


def _paths() -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked, random = [], []
    for rule, weighting, k in product(("fixed", "rolling"), ("equal", "score"), (2, 4)):
        full = k == 4 and weighting == "equal"
        spec = {
            "rule": rule, "weighting": weighting, "holdings": k,
            "annualized_volatility": 0.1, "max_drawdown": -0.2, "mean_effective_names": k,
            "total_turnover": 2, "total_transaction_cost": 0.0006, "budget_limited_days": 1,
        }
        observed = 0.15 if full else 0.1
        ranked.append(dict(spec, cumulative_return=observed, return_2023=observed))
        for control in ["weekly", "persistent"]:
            returns = [0.15] * 4 if full else [0.0, 0.1, 0.2, 0.4]
            for draw, value in enumerate(returns):
                random.append(dict(
                    spec, control=control, draw=draw, cumulative_return=value, return_2023=value,
                ))
    return pd.DataFrame(ranked), pd.DataFrame(random)


def test_linear_quantiles_tie_midrank_and_additive_net_gap() -> None:
    ranked, random = _paths()
    summary, yearly = compare_breadth(ranked, random.iloc[::-1], holdings=[2, 4], draws=4)
    assert len(summary) == len(yearly) == 16
    assert yearly.year.eq(2023).all()
    row = summary.query("rule=='fixed' and holdings==2 and control=='weekly'").iloc[0]
    assert row.random_return_p05 == pytest.approx(0.015)
    assert row.random_return_p95 == pytest.approx(0.37)
    assert row.random_return_median == pytest.approx(0.15)
    assert row.return_percentile == pytest.approx(1.5 / 4)
    assert row.ranking_gap == pytest.approx(-0.05)
    assert row.gap_to_pool == pytest.approx(row.ranking_gap + row.random_gap_to_pool)
    assert summary.query("holdings==4 and weighting=='equal'").return_percentile.eq(0.5).all()
    assert summary.query("holdings==4 and weighting=='score'").ranking_gap.lt(0).all()


@pytest.mark.parametrize("bad", ["policy", "draw", "ranked", "missing", "return", "pool"])
def test_incomplete_or_inconsistent_control_sets_are_rejected(bad: str) -> None:
    ranked, random = _paths()
    if bad == "policy":
        random = random.query("control=='weekly'")
    elif bad == "draw":
        random.loc[0, "draw"] = 1
    elif bad == "ranked":
        ranked = ranked.iloc[:-1]
    elif bad == "missing":
        random = random.iloc[1:]
    elif bad == "return":
        random.loc[0, "cumulative_return"] = np.nan
    elif bad == "pool":
        random.loc[random.holdings.eq(4), "max_drawdown"] = -0.1
    with pytest.raises(AnalyticsError):
        compare_breadth(ranked, random, holdings=[2, 4], draws=4)
