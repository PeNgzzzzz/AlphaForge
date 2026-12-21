"""Project the continuous walk-forward backtest into auditable out-of-sample tables."""

from __future__ import annotations

import pandas as pd

from alphaforge.analytics import compute_drawdown_series
from alphaforge.backtest.ledger import label_position_rows
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.pipeline import attach_benchmark_to_backtest
from alphaforge.common.config import BacktestConfig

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
