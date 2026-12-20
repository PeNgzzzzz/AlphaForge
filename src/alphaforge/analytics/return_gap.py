"""Attribute a compounded return gap to matched portfolio counterfactuals."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from alphaforge.analytics.attribution import compute_oos_attribution, summarize_oos_attribution
from alphaforge.analytics.performance import AnalyticsError
from alphaforge.common.validation import parse_numeric_series, require_columns

PORTFOLIOS = ("pool_equal", "fixed_equal", "fixed_score", "rolling_equal", "rolling_score")
BUDGETS = ("off", "monthly")
COMPONENTS = (
    "selection_fixed_off", "weighting_fixed_off", "budget_fixed", "dynamic_off", "interaction",
)
_KEYS = ["portfolio", "budget"]
_VALUES = ["gross_contribution", "cost_contribution", "net_contribution"]


def _effects(totals: pd.DataFrame) -> pd.DataFrame:
    """Difference like-for-like paths, including the budget response of the pool."""
    effects = {}
    gaps = {}
    for budget in BUDGETS:
        pool = totals.loc["pool_equal", budget]
        for rule in ("fixed", "rolling"):
            equal = totals.loc[f"{rule}_equal", budget]
            score = totals.loc[f"{rule}_score", budget]
            # Same rank and breadth for this pair. Only target sizing changes.
            effects[f"selection_{rule}_{budget}"] = equal - pool
            effects[f"weighting_{rule}_{budget}"] = score - equal
            gaps[rule, budget] = score - pool
        effects[f"dynamic_{budget}"] = gaps["rolling", budget] - gaps["fixed", budget]

    for rule in ("fixed", "rolling"):
        effects[f"budget_{rule}"] = gaps[rule, "monthly"] - gaps[rule, "off"]
    effects["interaction"] = effects["dynamic_monthly"] - effects["dynamic_off"]
    effects["fixed_gap"] = gaps["fixed", "monthly"]
    effects["observed_gap"] = gaps["rolling", "monthly"]
    table = pd.DataFrame(effects).T.rename_axis("effect")
    table["component"] = table.index.isin(COMPONENTS)
    if not np.allclose(
        table.loc[table.component, _VALUES].sum(), effects["observed_gap"], rtol=0, atol=1e-12,
    ):
        raise AnalyticsError("Return gap components do not reconcile.")
    return table.reset_index()


def compute_return_gap(daily: pd.DataFrame) -> pd.DataFrame:
    """Return full and calendar-year contributions on the original OOS capital base.

    Only component rows are additive. Other rows are conditional comparisons
    and totals. Costs have a negative sign on each path before differencing.
    """
    fields = ["gross_return", "transaction_cost", "net_return"]
    columns = [*_KEYS, "date", *fields]
    require_columns(daily.columns, columns, source="return gap", error_factory=AnalyticsError)
    rows = daily[columns].copy()
    for field in fields:
        rows[field] = parse_numeric_series(
            rows[field], column_name=field, source="return gap",
            require_finite=True, error_factory=AnalyticsError,
        )
    rows["date"] = pd.to_datetime(rows.date, format="%Y-%m-%d", errors="coerce")
    if (
        rows.isna().any().any() or not pd.api.types.is_datetime64_dtype(rows.date)
        or rows.duplicated([*_KEYS, "date"]).any()
        or not rows.date.eq(rows.date.dt.normalize()).all()
    ):
        raise AnalyticsError("Expected one complete row per path and daily date.")
    paths = rows.groupby(_KEYS, sort=False)
    if set(paths.groups) != set(product(PORTFOLIOS, BUDGETS)) or not (
        paths.size() == rows.date.nunique()
    ).all():
        raise AnalyticsError("All ten paths must cover the same OOS dates.")
    if (
        (rows.net_return <= -1).any()
        or (rows.transaction_cost < 0).any()
        or not np.allclose(
            rows.gross_return - rows.transaction_cost, rows.net_return, rtol=0, atol=1e-12,
        )
    ):
        raise AnalyticsError("Invalid gross return, trading cost or net growth in gap attribution.")

    rows = rows.sort_values([*_KEYS, "date"])
    rows["growth"] = 1 + rows.net_return
    paths = rows.groupby(_KEYS, sort=False)
    rows["wealth"] = paths["growth"].cumprod()
    # Each book earns and pays on its own prior net wealth. Keep the same
    # starting capital across years so the annual pieces add to the full gap.
    prior = paths["wealth"].shift(fill_value=1.0)
    rows["gross_contribution"] = prior * rows.gross_return
    rows["cost_contribution"] = -prior * rows.transaction_cost
    rows["net_contribution"] = prior * rows.net_return
    if not np.isfinite(rows[_VALUES]).all().all():
        raise AnalyticsError("Non-finite path contribution in gap attribution.")

    totals = paths[_VALUES].sum()
    if not np.allclose(
        totals.net_contribution, paths["wealth"].last() - 1, rtol=0, atol=1e-12,
    ):
        raise AnalyticsError("Linked path contributions differ from compounded net returns.")
    periods = {"full": _effects(totals)}
    for year, part in rows.groupby(rows.date.dt.year):
        periods[str(year)] = _effects(part.groupby(_KEYS)[_VALUES].sum())
    combined = pd.concat(periods, names=["period"])
    return combined.reset_index(level="period").reset_index(drop=True)


def attribute_gap_by_symbol(
    ledgers: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    effects: pd.DataFrame,
) -> pd.DataFrame:
    """Apply the same contrasts to reconciled, initial-capital symbol contributions."""
    if set(ledgers) != set(product(PORTFOLIOS, BUDGETS)):
        raise AnalyticsError("Symbol attribution requires all ten portfolio ledgers.")
    paths = {}
    for key, (daily, positions, trades) in ledgers.items():
        folds = compute_oos_attribution(daily, positions, trades)
        by_symbol = summarize_oos_attribution(folds).set_index("symbol")
        paths[key] = pd.DataFrame({
            "gross_contribution": by_symbol.gross_return_contribution,
            "cost_contribution": -(
                by_symbol.trading_cost_contribution + by_symbol.borrow_cost_contribution
            ),
            "net_contribution": by_symbol.net_return_contribution,
        })
    symbols = {}
    for symbol, paths_for_symbol in pd.concat(paths, names=_KEYS).groupby(level="symbol"):
        if len(paths_for_symbol) != len(ledgers):
            raise AnalyticsError(f"Missing path for symbol {symbol} in gap attribution.")
        symbols[symbol] = _effects(paths_for_symbol.droplevel("symbol"))
    table = pd.concat(symbols, names=["symbol"]).reset_index(level="symbol").reset_index(drop=True)
    expected = effects.loc[effects.period.eq("full")].set_index("effect")[_VALUES]
    actual = table.groupby("effect")[_VALUES].sum().reindex(expected.index)
    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise AnalyticsError("Symbol contributions do not reconcile to the full return gap.")
    return table
