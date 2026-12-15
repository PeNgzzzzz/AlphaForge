"""Reprice a realized daily walk-forward path without changing its executions."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

import numpy as np
import pandas as pd

from alphaforge.analytics.performance import AnalyticsError, TRADING_DAYS_PER_YEAR, summarize_backtest
from alphaforge.common.validation import normalize_finite_float, parse_numeric_series, require_columns


@dataclass(frozen=True)
class CostShocks:
    """Additional basis points per unit of turnover or per year of short exposure."""

    commission_bps: float = 1.0
    slippage_bps: float = 5.0
    annual_borrow_bps: float = 100.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = normalize_finite_float(
                getattr(self, field.name), parameter_name=field.name, error_factory=AnalyticsError
            )
            if value < 0:
                raise AnalyticsError(f"{field.name} must be non-negative.")
            object.__setattr__(self, field.name, value)


def compute_oos_cost_sensitivity(
    daily: pd.DataFrame, *, shocks: CostShocks = CostShocks()
) -> pd.DataFrame:
    """Compare full-period returns for fixed winners, realized trades and short weights."""
    path = _checked_cost_path(daily)
    scenarios = [
        ("baseline", 1.0, 0.0, 0.0, 0.0),
        ("no_cost", 0.0, 0.0, 0.0, 0.0),
        ("half_cost", 0.5, 0.0, 0.0, 0.0),
        ("double_cost", 2.0, 0.0, 0.0, 0.0),
        ("commission", 1.0, shocks.commission_bps, 0.0, 0.0),
        ("slippage", 1.0, 0.0, shocks.slippage_bps, 0.0),
        ("borrow", 1.0, 0.0, 0.0, shocks.annual_borrow_bps),
        ("combined", 1.0, shocks.commission_bps, shocks.slippage_bps, shocks.annual_borrow_bps),
    ]
    total_turnover = path["turnover"].sum()
    rows = []
    for name, scale, commission, slippage, borrow in scenarios:
        # Scaling keeps the original per-trade impact and heterogeneous fee
        # schedules. Extra fees apply to filled turnover and daily short exposure.
        trading = path["trading_cost"] * scale + path["turnover"] * ((commission + slippage) / 10_000)
        borrow_cost = path["borrow_cost"] * scale + path["short_exposure"] * (
            borrow / 10_000 / TRADING_DAYS_PER_YEAR
        )
        costs = trading + borrow_cost
        net = path["gross_return"] - costs
        total_cost = costs.sum()
        if not np.isfinite(net).all() or not math.isfinite(total_cost):
            raise AnalyticsError(f"Non-finite return or cost in scenario {name}.")
        # A shock can exhaust the portfolio. Do not compound through zero or
        # discard the other scenarios. Cost sums still describe the fixed path.
        invalid = (net <= -1.0).any()
        if invalid and name == "baseline":
            raise AnalyticsError("Cost sensitivity requires positive baseline net growth.")
        metrics = {} if invalid else summarize_backtest(
            pd.DataFrame({"net_return": net, "turnover": path["turnover"]})
        )
        rows.append({
            "scenario": name,
            "cost_multiplier": scale,
            "commission_add_bps": commission,
            "slippage_add_bps": slippage,
            "annual_borrow_add_bps": borrow,
            "periods": len(path),
            "total_turnover": total_turnover,
            "total_trading_cost": trading.sum(),
            "total_borrow_cost": borrow_cost.sum(),
            "total_transaction_cost": total_cost,
            "cumulative_return": metrics.get("cumulative_return", math.nan),
            "sharpe_ratio": metrics.get("sharpe_ratio", math.nan),
            "max_drawdown": metrics.get("max_drawdown", math.nan),
            "status": "non_positive_growth" if invalid else "ok",
        })
    result = pd.DataFrame(rows)
    result["return_delta"] = result["cumulative_return"] - result.loc[0, "cumulative_return"]
    return result


def _checked_cost_path(daily: pd.DataFrame) -> pd.DataFrame:
    """Validate the accounting inputs, including aggregate-only historical ledgers."""
    columns = [
        "gross_return", "net_return", "turnover", "short_exposure",
        "trading_cost", "borrow_cost", "transaction_cost",
    ]
    components = ["commission_cost", "slippage_cost", "market_impact_cost"]
    if any(column in daily for column in components):
        columns.extend(components)
    require_columns(daily.columns, ["date", *columns], source="oos_daily", error_factory=AnalyticsError)
    dates = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="coerce")
    if daily.empty or dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing:
        raise AnalyticsError("Cost sensitivity requires unique, increasing test dates.")
    # The parser's format applies to strings. Already-parsed timestamps can
    # otherwise charge multiple days of borrow for a single trading session.
    if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise AnalyticsError("Cost sensitivity requires timezone-naive, date-only observations.")
    path = daily[columns].copy().reset_index(drop=True)
    for column in columns:
        path[column] = parse_numeric_series(
            path[column], column_name=column, source="oos_daily",
            require_finite=True, error_factory=AnalyticsError,
        )
        if column not in ("gross_return", "net_return") and (path[column] < 0).any():
            raise AnalyticsError(f"oos_daily contains negative {column}.")
    checks = {
        "transaction_cost": path["trading_cost"] + path["borrow_cost"],
        "net_return": path["gross_return"] - path["transaction_cost"],
    }
    if "commission_cost" in path:
        checks["trading_cost"] = path[components].sum(axis=1)
    for cost, exposure in [("trading_cost", "turnover"), ("borrow_cost", "short_exposure")]:
        if (path[cost].gt(0) & path[exposure].eq(0)).any():
            raise AnalyticsError(f"oos_daily contains positive {cost} without {exposure}.")
    for column, expected in checks.items():
        if not np.allclose(path[column], expected, rtol=1e-9, atol=1e-12):
            raise AnalyticsError(f"oos_daily does not reconcile on {column}.")
    return path
