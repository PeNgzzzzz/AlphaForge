"""Reprice a fixed set of trades and shorts without reselecting signals."""

from __future__ import annotations

import math
from statistics import mean, stdev

import pandas as pd
import pytest

from alphaforge.analytics import AnalyticsError, CostShocks, compute_oos_cost_sensitivity


@pytest.fixture
def daily() -> pd.DataFrame:
    # Entry, a short held without trading, a cross-fold rotation, then cash.
    rows = pd.DataFrame({
        "date": pd.bdate_range("2026-01-05", periods=4),
        "fold_index": [1, 1, 2, 2],
        "selected_parameter_value": [2, 2, 5, 5],
        "gross_return": [-0.03, 0.02, -0.06, 0.0],
        "turnover": [1.0, 0.0, 2.0, 0.0],
        "target_turnover": [1.5, 1.0, 2.0, 1.0],
        "short_exposure": [0.5, 0.6, 0.0, 0.0],
        "commission_cost": [0.0001, 0.0, 0.0006, 0.0],
        "slippage_cost": [0.0002, 0.0, 0.0008, 0.0],
        "market_impact_cost": [0.0003, 0.0, 0.0012, 0.0],
        "borrow_cost": [0.00005, 0.00006, 0.0, 0.0],
    })
    rows["trading_cost"] = rows[["commission_cost", "slippage_cost", "market_impact_cost"]].sum(axis=1)
    rows["transaction_cost"] = rows["trading_cost"] + rows["borrow_cost"]
    rows["net_return"] = rows["gross_return"] - rows["transaction_cost"]
    return rows


def test_cost_scenarios_reprice_realized_turnover_and_daily_short_exposure(daily: pd.DataFrame) -> None:
    original = daily.copy()
    table = compute_oos_cost_sensitivity(daily).set_index("scenario")
    pd.testing.assert_frame_equal(daily, original)
    assert table.index.tolist() == [
        "baseline", "no_cost", "half_cost", "double_cost",
        "commission", "slippage", "borrow", "combined",
    ]
    assert table["periods"].eq(4).all()
    assert table["total_turnover"].eq(3.0).all()
    assert table["status"].eq("ok").all()
    base = table.loc["baseline"]
    assert base["total_transaction_cost"] == pytest.approx(0.00331)
    assert base["return_delta"] == 0.0
    # Commission and slippage apply to both legs of the rotation. Borrow
    # accrues every day on effective shorts, including the zero-turnover day.
    assert table.loc["commission", "total_trading_cost"] == pytest.approx(0.0032 + 0.0003)
    assert table.loc["slippage", "total_trading_cost"] == pytest.approx(0.0032 + 0.0015)
    assert table.loc["borrow", "total_borrow_cost"] == pytest.approx(0.00011 + 1.1 * 0.01 / 252)
    for scenario, scale in [("no_cost", 0), ("half_cost", 0.5), ("baseline", 1), ("double_cost", 2)]:
        path = [-0.03 - scale * 0.00065, 0.02 - scale * 0.00006, -0.06 - scale * 0.0026, 0.0]
        row = table.loc[scenario]
        expected_return = math.prod(1 + value for value in path) - 1
        assert row["cumulative_return"] == pytest.approx(expected_return)
        assert row["total_transaction_cost"] == pytest.approx(scale * 0.00331)
        assert row["sharpe_ratio"] == pytest.approx(mean(path) / stdev(path) * math.sqrt(252))
        # The path never recovers the pre-return peak, even across the fold boundary.
        assert row["max_drawdown"] == pytest.approx(expected_return)
        assert row["return_delta"] == pytest.approx(expected_return - base["cumulative_return"])


def test_custom_joint_shock_recompounds_instead_of_subtracting_fee_totals(daily: pd.DataFrame) -> None:
    shocks = CostShocks(commission_bps=2, slippage_bps=3, annual_borrow_bps=252)
    table = compute_oos_cost_sensitivity(daily, shocks=shocks).set_index("scenario")
    combined = table.loc["combined"]
    returns = [-0.03 - 0.00065 - 0.0005 - 0.00005, 0.02 - 0.00006 - 0.00006, -0.06 - 0.0026 - 0.001, 0]
    assert combined["total_transaction_cost"] == pytest.approx(0.00331 + 0.0015 + 0.00011)
    assert combined["cumulative_return"] == pytest.approx(math.prod(1 + x for x in returns) - 1)
    assert combined["return_delta"] != pytest.approx(-0.00161)
    assert combined["sharpe_ratio"] == pytest.approx(mean(returns) / stdev(returns) * math.sqrt(252))


def test_zero_increases_reproduce_baseline_even_with_nonzero_fees(daily: pd.DataFrame) -> None:
    table = compute_oos_cost_sensitivity(daily, shocks=CostShocks(0, 0, 0)).set_index("scenario")
    for name in ("commission", "slippage", "borrow", "combined"):
        pd.testing.assert_series_equal(table.loc[name], table.loc["baseline"], check_names=False)


def test_only_stressed_paths_with_non_positive_growth_are_unavailable(daily: pd.DataFrame) -> None:
    table = compute_oos_cost_sensitivity(
        daily, shocks=CostShocks(commission_bps=5000)
    ).set_index("scenario")
    assert table.loc["baseline", "status"] == "ok"
    for name in ("commission", "combined"):
        assert table.loc[name, "status"] == "non_positive_growth"
        metrics = ["cumulative_return", "sharpe_ratio", "max_drawdown", "return_delta"]
        assert table.loc[name, metrics].isna().all()


@pytest.mark.parametrize("days", [1, 3])
def test_cash_and_one_day_have_undefined_sharpe(daily: pd.DataFrame, days: int) -> None:
    idle = daily.iloc[[3] * days].copy()
    idle["date"] = pd.bdate_range("2026-03-02", periods=days)
    result = compute_oos_cost_sensitivity(idle)
    assert result["sharpe_ratio"].isna().all()
    metrics = ["total_transaction_cost", "cumulative_return", "return_delta", "max_drawdown"]
    assert result[metrics].eq(0).all().all()


@pytest.mark.parametrize("invalid", [-0.01, float("inf"), float("nan"), True, "broken"])
def test_shocks_must_be_finite_nonnegative_numbers(invalid: object) -> None:
    with pytest.raises(AnalyticsError, match="commission_bps"):
        CostShocks(commission_bps=invalid)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("short_exposure", -0.1), ("turnover", float("nan")), ("net_return", 0.0),
        ("trading_cost", 0.0), ("commission_cost", 0.0), ("slippage_cost", -0.1),
        ("borrow_cost", float("inf")), ("gross_return", float("inf")),
        ("transaction_cost", 0.2), ("date", pd.Timestamp("2026-01-06")),
    ],
)
def test_sensitivity_rejects_inconsistent_or_invalid_paths(
    daily: pd.DataFrame, field: str, value: object
) -> None:
    daily.loc[0, field] = value
    with pytest.raises(AnalyticsError):
        compute_oos_cost_sensitivity(daily)


def test_incomplete_cost_components_or_ambiguous_dates_fail(daily: pd.DataFrame) -> None:
    with pytest.raises(AnalyticsError, match="market_impact_cost"):
        compute_oos_cost_sensitivity(daily.drop(columns="market_impact_cost"))
    with pytest.raises(AnalyticsError, match="short_exposure"):
        compute_oos_cost_sensitivity(daily.drop(columns="short_exposure"))
    with pytest.raises(AnalyticsError, match="date"):
        compute_oos_cost_sensitivity(daily.iloc[::-1])


@pytest.mark.parametrize(
    "dates",
    [
        pd.date_range("2026-01-05", periods=4, freq="h"),
        pd.date_range("2026-01-05", periods=4, tz="UTC"),
    ],
)
def test_cost_sensitivity_requires_calendar_dates(daily: pd.DataFrame, dates: pd.DatetimeIndex) -> None:
    with pytest.raises(AnalyticsError, match="date"):
        compute_oos_cost_sensitivity(daily.assign(date=dates))


def test_aggregate_trading_cost_is_sufficient_for_older_ledgers(daily: pd.DataFrame) -> None:
    aggregate = daily.drop(columns=["commission_cost", "slippage_cost", "market_impact_cost"])
    pd.testing.assert_frame_equal(
        compute_oos_cost_sensitivity(aggregate), compute_oos_cost_sensitivity(daily)
    )


def test_invalid_baseline_cannot_anchor_the_comparison(daily: pd.DataFrame) -> None:
    daily.loc[0, "gross_return"] = -1
    daily.loc[0, "net_return"] = -1 - daily.loc[0, "transaction_cost"]
    with pytest.raises(AnalyticsError, match="positive baseline"):
        compute_oos_cost_sensitivity(daily)


@pytest.mark.parametrize("column", ["turnover", "short_exposure"])
def test_charged_costs_require_a_nonzero_fee_basis(daily: pd.DataFrame, column: str) -> None:
    daily.loc[0, column] = 0
    with pytest.raises(AnalyticsError, match=column):
        compute_oos_cost_sensitivity(daily)
