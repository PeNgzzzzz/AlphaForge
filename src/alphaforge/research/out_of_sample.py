"""Decision dates, continuous test portfolios and the ledgers they produce."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from alphaforge.analytics import compute_drawdown_series
from alphaforge.backtest.ledger import label_position_rows
from alphaforge.common import AlphaForgeConfig, WorkflowError
from alphaforge.common.config import BacktestConfig
from alphaforge.research.pipeline import (
    attach_benchmark_to_backtest,
    require_backtest_config,
    run_backtest_with_config,
)

OOS_BENCHMARK_COLUMNS = (
    "benchmark_return",
    "excess_return",
    "benchmark_nav",
    "relative_return",
    "relative_nav",
    "excess_cumulative_return",
    "relative_drawdown",
)


def attach_oos_benchmark(
    daily: pd.DataFrame, benchmark: pd.DataFrame, *, initial_nav: float
) -> pd.DataFrame:
    """Start both paths before the first test return and keep peaks across windows."""
    attached = attach_benchmark_to_backtest(daily, benchmark, initial_nav=initial_nav)
    relative = compute_drawdown_series(attached, return_column="relative_return")
    # Daily excess is an arithmetic spread. Relative wealth compounds growth ratios.
    attached["excess_cumulative_return"] = relative["nav"] - 1.0
    attached["relative_drawdown"] = relative["drawdown"]
    return attached


# The execution panel also contains research features and future labels. Only
# expose accounting fields, including flat inventory and blocked target changes.
_POSITION_FIELDS = [
    "date",
    "symbol",
    "previous_effective_weight",
    "delayed_target_date",
    "delayed_target_weight",
    "weight_change",
    "effective_weight",
    "post_return_weight",
    "target_effective_weight_gap",
    "asset_return",
    "gross_return_contribution",
    "turnover_contribution",
    "short_exposure",
    "borrow_fee_bps",
    "borrow_cost_contribution",
    "transaction_cost_contribution",
    "is_rebalance_date",
    "execution_horizon_active",
    "execution_horizon_remaining_periods",
    "short_availability_limit_applied",
    "tradability_limit_applied",
    "buy_limit_applied",
    "sell_limit_applied",
    "rebalance_stagger_skipped",
    "participation_limit_applied",
    "trade_limit_applied",
    "trade_clip_applied",
    "cash_limit_applied",
    "turnover_limit_applied",
    "turnover_budget_applied",
]

_TRADE_COSTS = {
    "commission_cost_contribution": "commission_cost",
    "slippage_cost_contribution": "slippage_cost",
    "market_impact_cost_contribution": "market_impact_cost",
    "trading_cost_contribution": "trading_cost",
}


def build_oos_tables(
    daily: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    backtest: BacktestConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep only completed test dates and distinguish execution and decision folds."""
    context = calendar.drop(columns="decision_date")
    oos_daily = context.merge(daily, on="date", validate="one_to_one")
    if len(oos_daily) != len(context):
        raise WorkflowError("A walk-forward test date has no daily backtest result.")

    fields = [*_POSITION_FIELDS, *_TRADE_COSTS]
    if backtest is not None:
        if backtest.commission_bps_column:
            fields.append("commission_rate_bps")
        if backtest.slippage_bps_column or backtest.liquidity_bucket_column:
            fields.append("slippage_rate_bps")
    rows = panel.loc[panel["date"].isin(context["date"]), fields]
    ledger = label_position_rows(rows).sort_values(["date", "symbol"], kind="mergesort")
    # Warm-up targets are cash placeholders, with no corresponding decision.
    ledger["delayed_target_date"] = ledger["delayed_target_date"].where(
        ledger["delayed_target_date"].isin(calendar["decision_date"])
    )
    positions = context.merge(
        ledger.drop(columns=list(_TRADE_COSTS)), on="date", validate="one_to_many"
    )

    # A pending plan keeps its original signal across skipped rebalance dates.
    # Carry only the provenance of that plan, never prices or actual weights.
    scheduled = ledger["is_rebalance_date"]
    source = ledger[["delayed_target_date", "delayed_target_weight"]].where(
        scheduled, axis=0
    ).groupby(ledger["symbol"], sort=False).ffill()
    trades = ledger.loc[
        ledger["trade_weight"].ne(0.0),
        [
            "date",
            "symbol",
            "trade_side",
            "starting_weight",
            "trade_weight",
            "ending_weight",
            "turnover_contribution",
            *_TRADE_COSTS,
        ],
    ].rename(columns={"turnover_contribution": "turnover", **_TRADE_COSTS})
    trades["decision_date"] = source.loc[trades.index, "delayed_target_date"]
    trades["decision_target_weight"] = source.loc[trades.index, "delayed_target_weight"]
    decisions = calendar.set_index("decision_date")
    trades["decision_fold_index"] = trades["decision_date"].map(decisions["fold_index"])
    trades["decision_parameter_value"] = trades["decision_date"].map(
        decisions["selected_parameter_value"]
    )
    if trades["decision_fold_index"].isna().any():
        raise WorkflowError("A walk-forward trade has no originating parameter decision.")
    trades = context.merge(trades, on="date", validate="one_to_many")
    return oos_daily, positions, trades


def _decision_dates(fold: dict[str, list[pd.Timestamp]]) -> list[pd.Timestamp]:
    # The final test close is the next decision date. The engine applies the
    # fill delay, so pending orders from an earlier winner can cross the split.
    return [fold["train_dates"][-1], *fold["test_dates"][:-1]]


def build_decision_calendar(
    folds: list[dict[str, list[pd.Timestamp]]],
    selected_candidates: list[dict[str, Any]],
    parameter_name: str,
) -> pd.DataFrame:
    """Map each test close to its prior decision without executing a test portfolio."""
    calendar = []
    for index, (fold, winner) in enumerate(zip(folds, selected_candidates, strict=True), start=1):
        calendar.append(pd.DataFrame({
            "date": fold["test_dates"],
            "decision_date": _decision_dates(fold),
            "fold_index": index,
            "parameter_name": parameter_name,
            "selected_parameter_value": winner["parameter_value"],
            "signal_column": winner["signal_column"],
        }))
    return pd.concat(calendar, ignore_index=True)


def _oos_inputs(
    folds: list[dict[str, list[pd.Timestamp]]],
    selected_candidates: list[dict[str, Any]],
    parameter_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Start from cash, switching targets only after each training close."""
    first_decision = folds[0]["train_dates"][-1]
    last_close = folds[-1]["test_dates"][-1]
    prices = selected_candidates[0]["weighted"]

    # Preserve calendar phase and price/volume history without taking hypothetical
    # training positions or spending any of the OOS turnover budget.
    warmup = prices.loc[prices["date"] < first_decision].assign(portfolio_weight=0.0)
    parts = [warmup]
    for fold, winner in zip(folds, selected_candidates, strict=True):
        weighted = winner["weighted"]
        parts.append(weighted.loc[weighted["date"].isin(_decision_dates(fold))])
    # The final mark is needed to earn the last return. No exit is forced.
    parts.append(prices.loc[prices["date"] == last_close].assign(portfolio_weight=0.0))
    return pd.concat(parts, ignore_index=True), build_decision_calendar(folds, selected_candidates, parameter_name)


def run_out_of_sample_backtest(
    config: AlphaForgeConfig,
    *,
    folds: list[dict[str, list[pd.Timestamp]]],
    selected_candidates: list[dict[str, Any]],
    parameter_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the realized ledgers, releasing the full panel before fixed-path replays."""
    targets, calendar = _oos_inputs(folds, selected_candidates, parameter_name)
    daily, panel = run_backtest_with_config(targets, config=config, return_panel=True)
    return build_oos_tables(daily, panel, calendar=calendar, backtest=require_backtest_config(config))


def fixed_candidate_folds(
    config: AlphaForgeConfig,
    candidates: list[dict[str, Any]],
    folds: list[dict[str, list[pd.Timestamp]]],
    parameter_name: str,
    realized: pd.DataFrame,
) -> pd.DataFrame:
    """Run each fixed parameter once, preserving its own inventory and fee history."""
    results = []
    metrics = ["net_return", "turnover", "transaction_cost"]
    for candidate in candidates:
        value = candidate["parameter_value"]
        if realized["selected_parameter_value"].eq(value).all():
            path = realized[["date", "fold_index", *metrics]]
        else:
            targets, calendar = _oos_inputs(folds, [candidate] * len(folds), parameter_name)
            daily = run_backtest_with_config(targets, config=config)
            path = calendar[["date", "fold_index"]].merge(
                daily[["date", *metrics]], on="date", validate="one_to_one"
            )
        # Grouped products and sums would otherwise silently skip missing values.
        if (
            not path["date"].equals(realized["date"])
            or not np.isfinite(path[metrics]).all().all()
            or (path["net_return"] <= -1).any()
        ):
            raise WorkflowError(f"Invalid fixed-parameter OOS path for {parameter_name}={value}.")
        totals = path.assign(growth=1 + path["net_return"]).groupby("fold_index").agg(
            fixed_test_cumulative_return=("growth", "prod"),
            fixed_test_total_turnover=("turnover", "sum"),
            fixed_test_transaction_cost=("transaction_cost", "sum"),
        )
        totals["fixed_test_cumulative_return"] -= 1
        totals["parameter_value"] = value
        results.append(totals.reset_index())
    return pd.concat(results, ignore_index=True)
