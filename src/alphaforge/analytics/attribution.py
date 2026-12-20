"""Reconcile realized walk-forward returns to individual symbols."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.analytics.performance import AnalyticsError
from alphaforge.common.validation import (
    normalize_non_empty_string_series,
    parse_numeric_series,
    require_columns,
)

_RAW = ["turnover", "trading_cost", "borrow_cost"]
_LINKED = [
    "gross_return_contribution",
    "trading_cost_contribution",
    "borrow_cost_contribution",
    "net_return_contribution",
]


def compute_oos_attribution(
    daily: pd.DataFrame, positions: pd.DataFrame, trades: pd.DataFrame
) -> pd.DataFrame:
    """Return one row per observed fold and symbol, scaled to the fold's opening NAV."""
    fields = ["fold_index", "gross_return", "net_return", *_RAW]
    if "short_exposure" in daily:
        fields.append("short_exposure")
    path = _checked_table(daily, "oos_daily", ["date"], fields).set_index("date")
    if path.empty or not path.index.is_monotonic_increasing:
        raise AnalyticsError("oos_daily requires increasing test dates.")
    folds = path["fold_index"]
    if folds.iloc[0] != 1 or not folds.diff().iloc[1:].isin([0, 1]).all():
        raise AnalyticsError("oos_daily requires consecutive fold_index values starting at 1.")
    if (path["net_return"] <= -1).any():
        raise AnalyticsError("OOS attribution requires positive daily net growth.")
    rows = _symbol_rows(path, positions, trades)

    # Each day's return is earned on the preceding close's NET wealth. Reset
    # the reporting basis at a fold boundary, without changing any holdings.
    growth = (1.0 + path["net_return"]).groupby(folds).cumprod()
    prior = growth.groupby(folds).shift(fill_value=1.0)
    factor = rows["date"].map(prior)
    rows["gross_return_contribution"] = factor * rows["position_return_contribution"]
    rows["trading_cost_contribution"] = factor * rows["trading_cost"]
    rows["borrow_cost_contribution"] = factor * rows["borrow_cost"]
    rows["net_return_contribution"] = (
        rows["gross_return_contribution"]
        - rows["trading_cost_contribution"]
        - rows["borrow_cost_contribution"]
    )
    result = rows.groupby(["fold_index", "symbol"], as_index=False)[[*_RAW, *_LINKED]].sum()
    fold_growth = growth.groupby(folds).last()
    _reconcile(
        result.groupby("fold_index")["net_return_contribution"].sum(),
        fold_growth - 1.0,
        "fold net return",
    )
    # A repeated symbol in later folds has a different starting capital base.
    start = fold_growth.cumprod().shift(fill_value=1.0)
    result["fold_start_growth"] = result["fold_index"].map(start)
    return result


def summarize_oos_attribution(attribution: pd.DataFrame) -> pd.DataFrame:
    """Express all fold contributions in units of the initial OOS portfolio."""
    scaled = _checked_table(
        attribution, "oos_attribution", ["fold_index", "symbol"],
        ["fold_start_growth", *_RAW, *_LINKED],
    )
    _reconcile(
        scaled["gross_return_contribution"]
        - scaled["trading_cost_contribution"]
        - scaled["borrow_cost_contribution"],
        scaled["net_return_contribution"],
        "net_return_contribution",
    )
    net = scaled.groupby("fold_index")["net_return_contribution"].sum()
    if net.empty or net.index.tolist() != list(range(1, len(net) + 1)):
        raise AnalyticsError("oos_attribution requires consecutive folds starting at 1.")
    start = (1.0 + net).cumprod().shift(fill_value=1.0)
    _reconcile(scaled["fold_start_growth"], scaled["fold_index"].map(start), "fold_start_growth")
    scaled[_LINKED] = scaled[_LINKED].mul(scaled["fold_start_growth"], axis=0)
    return scaled.groupby("symbol", as_index=False)[[*_RAW, *_LINKED]].sum()


def _checked_table(
    frame: pd.DataFrame, name: str, keys: list[str], fields: list[str]
) -> pd.DataFrame:
    columns = [*keys, *fields]
    require_columns(frame.columns, columns, source=name, error_factory=AnalyticsError)
    rows = frame[columns].copy()
    for column in columns:
        if column == "date":
            rows[column] = pd.to_datetime(rows[column], format="%Y-%m-%d", errors="coerce")
            if rows[column].isna().any():
                raise AnalyticsError(f"{name} contains an invalid date.")
            continue
        if column == "symbol":
            rows[column] = normalize_non_empty_string_series(
                rows[column], column_name=column, source=name, error_factory=AnalyticsError
            )
            continue
        if column == "asset_return":
            rows[column] = rows[column].mask(rows[column].eq(""))
        rows[column] = parse_numeric_series(
            rows[column], column_name=column, source=name, require_finite=True,
            allow_missing=column == "asset_return", error_factory=AnalyticsError,
        )
        if ("cost" in column or column == "turnover") and (rows[column] < 0).any():
            raise AnalyticsError(f"{name} contains negative {column}.")
    if rows.duplicated(keys).any():
        raise AnalyticsError(f"{name} contains duplicate {', '.join(keys)} keys.")
    return rows


def _check_positions(positions: pd.DataFrame) -> pd.DataFrame:
    fields = [
        "fold_index", "trade_weight", "position_return_contribution",
        "borrow_cost_contribution", "transaction_cost_contribution",
    ]
    if {"ending_weight", "asset_return", "starting_weight", "post_return_weight"}.intersection(positions):
        fields.extend(["ending_weight", "asset_return"])
    if "starting_weight" in positions or "post_return_weight" in positions:
        fields.append("starting_weight")
    if "post_return_weight" in positions:
        fields.append("post_return_weight")
    rows = _checked_table(positions, "oos_positions", ["date", "symbol"], fields)
    if "starting_weight" in rows:
        _reconcile(
            rows["starting_weight"] + rows["trade_weight"], rows["ending_weight"],
            "starting_weight + trade_weight = ending_weight",
        )
    if "ending_weight" in rows:
        # A newly listed symbol with zero exposure can lack a previous close.
        if (rows["ending_weight"].ne(0) & rows["asset_return"].isna()).any():
            raise AnalyticsError("A held position is missing asset_return.")
        _reconcile(
            rows["ending_weight"] * rows["asset_return"].fillna(0),
            rows["position_return_contribution"],
            "position_return_contribution",
        )
    return rows.set_index(["date", "symbol"])


def _check_trades(trades: pd.DataFrame) -> pd.DataFrame:
    fields = ["fold_index", "trade_weight", "trading_cost"]
    if "starting_weight" in trades or "ending_weight" in trades:
        fields.extend(["starting_weight", "ending_weight"])
    costs = ["commission_cost", "slippage_cost", "market_impact_cost"]
    if any(column in trades for column in costs):
        fields.extend(costs)
    rows = _checked_table(trades, "oos_trades", ["date", "symbol"], fields)
    if rows["trade_weight"].eq(0).any():
        raise AnalyticsError("oos_trades requires nonzero trade_weight.")
    if "commission_cost" in rows:
        _reconcile(rows[costs].sum(axis=1), rows["trading_cost"], "trading_cost")
    return rows.set_index(["date", "symbol"])


def _check_inventory(path: pd.DataFrame, holdings: pd.DataFrame) -> None:
    """Rebuild closing weights and carry each nonzero position to the next test date."""
    dates = holdings.index.get_level_values("date")
    gross_growth = 1 + dates.map(path["gross_return"])
    if (gross_growth <= 0).any():
        raise AnalyticsError("OOS inventory requires positive gross growth.")
    drifted = holdings["ending_weight"] * ((1 + holdings["asset_return"].fillna(0)) / gross_growth)
    _reconcile(holdings["post_return_weight"], drifted, "post_return_weight")

    # Align on the portfolio calendar. A group shift alone could skip a missing
    # quote, and resetting the shift per fold would silently discard inventory.
    carried = holdings.loc[
        (dates != path.index[-1]) & holdings["post_return_weight"].ne(0), "post_return_weight",
    ].reset_index()
    carried["date"] = carried["date"].map(path.index.to_series().shift(-1))
    opening = carried.set_index(["date", "symbol"])["post_return_weight"]
    if not opening.index.isin(holdings.index).all():
        raise AnalyticsError("A carried position is missing from the next test date.")
    _reconcile(holdings["starting_weight"], opening.reindex(holdings.index, fill_value=0.), "starting_weight")


def _symbol_rows(
    path: pd.DataFrame, positions: pd.DataFrame, trades: pd.DataFrame
) -> pd.DataFrame:
    """Match executions by test date and symbol, independent of the decision date."""
    holdings = _check_positions(positions)
    fills = _check_trades(trades)
    for table, name in [(holdings, "oos_positions"), (fills, "oos_trades")]:
        dates = table.index.get_level_values("date")
        if not dates.isin(path.index).all():
            raise AnalyticsError(f"{name} contains a date outside the test period.")
        if not np.array_equal(table["fold_index"], dates.map(path["fold_index"])):
            raise AnalyticsError(f"{name} disagrees with oos_daily on fold_index.")
    if not path.index.isin(holdings.index.get_level_values("date")).all():
        raise AnalyticsError("oos_positions does not cover every test date.")
    if "post_return_weight" in holdings:
        _check_inventory(path, holdings)
    if "short_exposure" in path and "ending_weight" in holdings:
        shorts = holdings["ending_weight"].clip(upper=0).abs().groupby(level="date").sum()
        _reconcile(shorts, path["short_exposure"], "short_exposure")
    executed = holdings.loc[holdings["trade_weight"].ne(0), "trade_weight"]
    if len(executed) != len(fills) or not executed.index.isin(fills.index).all():
        raise AnalyticsError("oos_trades must match every nonzero position trade exactly once.")
    _reconcile(fills["trade_weight"].reindex(executed.index), executed, "trade_weight")
    for column in ("starting_weight", "ending_weight"):
        if column in fills and column in holdings:
            _reconcile(fills[column], holdings[column].reindex(fills.index), column)

    # Only confirmed non-trading positions get zero trading fees. They can
    # still earn a return and pay a borrow fee, including across a split.
    holdings["turnover"] = holdings["trade_weight"].abs()
    holdings["trading_cost"] = fills["trading_cost"].reindex(holdings.index, fill_value=0.0)
    holdings["borrow_cost"] = holdings["borrow_cost_contribution"]
    _reconcile(
        holdings["transaction_cost_contribution"],
        holdings["trading_cost"] + holdings["borrow_cost"],
        "transaction_cost_contribution",
    )
    totals = holdings.groupby(level="date")[["position_return_contribution", *_RAW]].sum()
    _reconcile(totals["position_return_contribution"], path["gross_return"], "gross_return")
    for column in _RAW:
        _reconcile(totals[column], path[column], column)
    _reconcile(
        path["gross_return"] - path["trading_cost"] - path["borrow_cost"],
        path["net_return"],
        "net_return",
    )
    return holdings.reset_index()


def _reconcile(actual: pd.Series, expected: pd.Series, metric: str) -> None:
    if not np.allclose(actual, expected, rtol=1e-9, atol=1e-12):
        raise AnalyticsError(f"OOS attribution does not reconcile on {metric}.")
