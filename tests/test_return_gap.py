"""Hand calculations for matched budget effects and capital-based return attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics.performance import AnalyticsError
from alphaforge.analytics.return_gap import compute_return_gap


def _one_day() -> pd.DataFrame:
    # The monthly budget costs the pool one point, so differencing only
    # the selected portfolio's two returns gives a wrong attribution.
    net = {
        "pool_equal": (0.05, 0.04),
        "fixed_equal": (0.10, 0.13),
        "fixed_score": (0.08, 0.12),
        "rolling_equal": (0.02, 0.095),
        "rolling_score": (0.07, 0.15),
    }
    return pd.DataFrame([
        {
            "portfolio": name, "budget": budget, "date": "2022-12-30",
            "gross_return": value, "net_return": value, "transaction_cost": 0.0,
        }
        for name, values in net.items()
        for budget, value in zip(("off", "monthly"), values, strict=True)
    ])


def test_all_five_components_and_both_change_orders_reconcile() -> None:
    result = compute_return_gap(_one_day()).query("period == 'full'").set_index("effect")
    net = result.net_contribution
    assert net.to_dict() == pytest.approx({
        "selection_fixed_off": 0.05, "weighting_fixed_off": -0.02,
        "selection_fixed_monthly": 0.09, "weighting_fixed_monthly": -0.01,
        "selection_rolling_off": -0.03, "weighting_rolling_off": 0.05,
        "selection_rolling_monthly": 0.055, "weighting_rolling_monthly": 0.055,
        "budget_fixed": 0.05, "budget_rolling": 0.09,
        "dynamic_off": -0.01, "dynamic_monthly": 0.03,
        "interaction": 0.04, "fixed_gap": 0.08, "observed_gap": 0.11,
    })
    assert result.component.sum() == 5
    assert net[result.component].sum() == pytest.approx(0.11)
    assert net.interaction == pytest.approx(net.dynamic_monthly - net.dynamic_off)
    assert net.interaction == pytest.approx(net.budget_rolling - net.budget_fixed)
    assert net.fixed_gap + net.dynamic_monthly == pytest.approx(net.observed_gap)
    base = net.selection_fixed_off + net.weighting_fixed_off
    assert base + net.dynamic_off + net.budget_rolling == pytest.approx(net.observed_gap)


def test_fees_and_annual_contributions_use_each_books_own_prior_net_wealth() -> None:
    first = _one_day()
    second = first.assign(date="2023-01-03", gross_return=0.0, net_return=0.0)
    # Both paths pay 1% on day two, but on different amounts of capital.
    rolling = second.portfolio.eq("rolling_score") & second.budget.eq("monthly")
    pool = second.portfolio.eq("pool_equal") & second.budget.eq("monthly")
    second.loc[rolling, ["gross_return", "transaction_cost", "net_return"]] = [-0.04, 0.01, -0.05]
    second.loc[pool, ["gross_return", "transaction_cost", "net_return"]] = [0.03, 0.01, 0.02]
    rows = pd.concat([second, first], ignore_index=True)
    original = rows.copy(deep=True)
    result = compute_return_gap(rows)
    pd.testing.assert_frame_equal(rows, original, check_exact=True)
    observed = result.query("effect == 'observed_gap'").set_index("period")
    year = observed.loc["2023"]
    assert year.gross_contribution == pytest.approx(-0.04 * 1.15 - 0.03 * 1.04)
    assert year.cost_contribution == pytest.approx(-0.01 * (1.15 - 1.04))
    assert year.net_contribution == pytest.approx(-0.05 * 1.15 - 0.02 * 1.04)
    assert observed.loc["full", "net_contribution"] == pytest.approx(1.15 * 0.95 - 1.04 * 1.02)
    assert result.net_contribution.tolist() == pytest.approx(
        (result.gross_contribution + result.cost_contribution).tolist()
    )
    fields = ["gross_contribution", "cost_contribution", "net_contribution"]
    years = result.loc[result.period.ne("full")].groupby("effect")[fields].sum()
    full = result.loc[result.period.eq("full")].set_index("effect")[fields]
    pd.testing.assert_frame_equal(years, full.sort_index(), check_exact=False, atol=1e-14, rtol=0)


def test_no_budget_effect_gives_zero_interaction_and_no_penalty_for_the_pool() -> None:
    off = _one_day().query("budget == 'off'")
    paths = pd.concat([off, off.assign(budget="monthly")], ignore_index=True)
    result = compute_return_gap(paths).query("period == 'full'").set_index("effect")
    assert result.loc[["interaction", "budget_fixed", "budget_rolling"], "net_contribution"].eq(0).all()
    assert result.at["dynamic_monthly", "net_contribution"] == pytest.approx(-0.01)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "date", "intraday", "unknown"])
def test_paths_must_match_one_to_one_on_daily_dates(bad: str) -> None:
    rows = _one_day()
    if bad == "missing":
        rows = rows.iloc[1:]
    elif bad == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]], ignore_index=True)
    elif bad == "unknown":
        rows.loc[0, "budget"] = "other"
    else:
        rows.loc[0, "date"] = "2023-01-03" if bad == "date" else "2022-12-30 15:00"
    with pytest.raises(AnalyticsError):
        compute_return_gap(rows)


@pytest.mark.parametrize("field, value", [
    ("net_return", np.nan), ("gross_return", np.inf), ("transaction_cost", -0.1),
    ("net_return", 0.12), ("net_return", -1.0),
])
def test_invalid_returns_do_not_silently_disappear_from_the_gap(field: str, value: float) -> None:
    rows = _one_day()
    rows.loc[0, field] = value
    if value == -1.0:
        rows.loc[0, "gross_return"] = -1.0
    with pytest.raises(AnalyticsError):
        compute_return_gap(rows)
