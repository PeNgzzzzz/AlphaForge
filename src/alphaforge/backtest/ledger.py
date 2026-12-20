"""Weight-based position ledger utilities for daily backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.backtest.engine import (
    BacktestError,
    _attach_borrow_cost_fields,
    _check_execution_inputs,
    _normalize_optional_column_name,
    prepare_daily_backtest_panel,
)
from alphaforge.backtest.settlements import SETTLEMENT_FIELDS, carry_execution_rates
from alphaforge.common.validation import (
    normalize_non_negative_float as _common_non_negative_float,
)

_INVENTORY_SUMMARY_COLUMNS = [
    "gross_exposure",
    "net_exposure",
    "short_exposure",
    "holdings_count",
    "target_holdings_count",
    "target_effective_weight_gap",
]


def build_position_ledger(
    frame: pd.DataFrame,
    *,
    settlements: pd.DataFrame | None = None,
    weight_column: str = "portfolio_weight",
    signal_delay: int = 1,
    fill_timing: str = "close",
    rebalance_frequency: str = "daily",
    rebalance_stagger_column: str | None = None,
    rebalance_stagger_count: int | None = None,
    partial_rebalance_fraction: float = 1.0,
    shortable_column: str | None = None,
    tradable_column: str | None = None,
    can_buy_column: str | None = None,
    can_sell_column: str | None = None,
    max_trade_weight_column: str | None = None,
    max_participation_rate: float | None = None,
    participation_notional: float | None = None,
    min_trade_weight: float | None = None,
    execution_horizon_periods: int = 1,
    max_turnover: float | None = None,
    turnover_budget: float | None = None,
    turnover_budget_frequency: str = "monthly",
    borrow_fee_bps_column: str | None = None,
    min_position_weight: float = 0.0,
) -> pd.DataFrame:
    """Build a weight-based position ledger from target portfolio weights.

    ``ending_weight`` equals ``starting_weight`` plus ``trade_weight`` before the
    day's return. ``post_return_weight`` becomes the next day's starting weight.
    With explicit settlements, this last field includes incoming stock
    and clears the predecessor after its terminal return.
    The ledger does not model share counts, fill prices or intraday execution.
    """
    min_position_weight = _normalize_non_negative_float(
        min_position_weight,
        parameter_name="min_position_weight",
    )
    panel = prepare_daily_backtest_panel(
        frame,
        settlements=settlements,
        weight_column=weight_column,
        signal_delay=signal_delay,
        fill_timing=fill_timing,
        rebalance_frequency=rebalance_frequency,
        rebalance_stagger_column=rebalance_stagger_column,
        rebalance_stagger_count=rebalance_stagger_count,
        partial_rebalance_fraction=partial_rebalance_fraction,
        shortable_column=shortable_column,
        tradable_column=tradable_column,
        can_buy_column=can_buy_column,
        can_sell_column=can_sell_column,
        max_trade_weight_column=max_trade_weight_column,
        max_participation_rate=max_participation_rate,
        participation_notional=participation_notional,
        min_trade_weight=min_trade_weight,
        execution_horizon_periods=execution_horizon_periods,
        max_turnover=max_turnover,
        turnover_budget=turnover_budget,
        turnover_budget_frequency=turnover_budget_frequency,
    )
    borrow_fee_bps_column = _normalize_optional_column_name(
        borrow_fee_bps_column, parameter_name="borrow_fee_bps_column",
    )
    _check_execution_inputs(frame, weight_column.strip(), borrow_fee_bps_column=borrow_fee_bps_column)
    if settlements is not None:
        carry_execution_rates(panel, borrow_fee_bps_column)
    panel = _attach_borrow_cost_fields(
        panel,
        borrow_fee_bps_column=borrow_fee_bps_column,
        source="position ledger input",
    )

    ledger = panel.loc[
        :,
        [
            "date",
            "symbol",
            "target_weight",
            "signal_delayed_target_weight",
            "delayed_target_weight",
            "is_shortable",
            "is_tradable",
            "is_buyable",
            "is_sellable",
            "short_constrained_target_weight",
            "tradability_constrained_target_weight",
            "direction_constrained_target_weight",
            "partial_rebalance_target_weight",
            "execution_horizon_periods",
            "execution_horizon_remaining_periods",
            "execution_horizon_target_weight",
            "fill_timing",
            "fill_delay_periods",
            "execution_delay_periods",
            "rebalance_stagger_bucket",
            "active_rebalance_stagger_bucket",
            "previous_effective_weight",
            "participation_trade_weight_limit",
            "max_trade_weight",
            "weight_change",
            "effective_weight",
            "post_return_weight",
            "asset_return",
            "target_return_contribution",
            "gross_return_contribution",
            "gross_implementation_shortfall_contribution",
            "borrow_fee_bps",
            "short_exposure",
            "borrow_cost_contribution",
            "target_effective_weight_gap",
            "target_effective_weight_gap_abs",
            "turnover_contribution",
            "is_base_rebalance_date",
            "is_rebalance_date",
            "short_availability_limit_applied",
            "tradability_limit_applied",
            "buy_limit_applied",
            "sell_limit_applied",
            "rebalance_stagger_skipped",
            "partial_rebalance_applied",
            "execution_horizon_active",
            "execution_horizon_applied",
            "participation_limit_applied",
            "trade_limit_applied",
            "trade_clip_applied",
            "cash_limit_applied",
            "turnover_limit_applied",
            "turnover_budget_period",
            "turnover_budget_remaining_before",
            "turnover_budget_remaining_after",
            "turnover_budget_applied",
            *(SETTLEMENT_FIELDS if settlements is not None else []),
        ],
    ].copy()
    ledger = label_position_rows(ledger)

    active_mask = (
        ledger["starting_weight"].abs().gt(min_position_weight)
        | ledger["trade_weight"].abs().gt(min_position_weight)
        | ledger["ending_weight"].abs().gt(min_position_weight)
        | ledger["target_position_gap"].abs().gt(min_position_weight)
    )
    if settlements is not None:
        active_mask |= ledger["stock_received_weight"].gt(min_position_weight) | ledger["is_settlement"]
    return (
        ledger.loc[active_mask]
        .sort_values(["date", "symbol"], kind="mergesort")
        .reset_index(drop=True)
    )


def label_position_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Give already executed panel rows the ledger's weight names and side labels."""
    ledger = rows.rename(
        columns={
            "previous_effective_weight": "starting_weight",
            "weight_change": "trade_weight",
            "effective_weight": "ending_weight",
            "gross_return_contribution": "position_return_contribution",
            "gross_implementation_shortfall_contribution": (
                "gross_implementation_shortfall"
            ),
            "target_effective_weight_gap": "target_position_gap",
            "target_effective_weight_gap_abs": "target_position_gap_abs",
        }
    )
    ledger["trade_side"] = _classify_trade_side(ledger["trade_weight"])
    ledger["position_side"] = _classify_position_side(ledger["ending_weight"])
    return ledger


def summarize_inventory_path(backtest: pd.DataFrame) -> pd.Series:
    """Summarize a daily weight-level inventory path from backtest results."""
    missing_columns = [
        column
        for column in _INVENTORY_SUMMARY_COLUMNS
        if column not in backtest.columns
    ]
    if missing_columns:
        joined_columns = ", ".join(missing_columns)
        raise BacktestError(
            "inventory path summary input is missing required columns: "
            f"{joined_columns}."
        )

    periods = int(len(backtest))
    if periods == 0:
        return pd.Series(
            {
                "periods": 0,
                "invested_periods": 0,
                "invested_period_ratio": float("nan"),
                "average_gross_exposure": float("nan"),
                "peak_gross_exposure": float("nan"),
                "average_abs_net_exposure": float("nan"),
                "peak_abs_net_exposure": float("nan"),
                "average_short_exposure": float("nan"),
                "peak_short_exposure": float("nan"),
                "average_holdings": float("nan"),
                "peak_holdings": float("nan"),
                "average_target_holdings": float("nan"),
                "peak_target_holdings": float("nan"),
                "average_target_effective_weight_gap": float("nan"),
                "peak_target_effective_weight_gap": float("nan"),
            }
        )

    numeric_columns = {
        column: _require_inventory_numeric_series(backtest[column], column_name=column)
        for column in _INVENTORY_SUMMARY_COLUMNS
    }
    gross_exposure = numeric_columns["gross_exposure"]
    abs_net_exposure = numeric_columns["net_exposure"].abs()
    short_exposure = numeric_columns["short_exposure"]
    holdings_count = numeric_columns["holdings_count"]
    target_holdings_count = numeric_columns["target_holdings_count"]
    target_gap = numeric_columns["target_effective_weight_gap"]
    invested_periods = int(gross_exposure.gt(0.0).sum())

    return pd.Series(
        {
            "periods": periods,
            "invested_periods": invested_periods,
            "invested_period_ratio": invested_periods / periods,
            "average_gross_exposure": float(gross_exposure.mean()),
            "peak_gross_exposure": float(gross_exposure.max()),
            "average_abs_net_exposure": float(abs_net_exposure.mean()),
            "peak_abs_net_exposure": float(abs_net_exposure.max()),
            "average_short_exposure": float(short_exposure.mean()),
            "peak_short_exposure": float(short_exposure.max()),
            "average_holdings": float(holdings_count.mean()),
            "peak_holdings": float(holdings_count.max()),
            "average_target_holdings": float(target_holdings_count.mean()),
            "peak_target_holdings": float(target_holdings_count.max()),
            "average_target_effective_weight_gap": float(target_gap.mean()),
            "peak_target_effective_weight_gap": float(target_gap.max()),
        }
    )


def _normalize_non_negative_float(value: float, *, parameter_name: str) -> float:
    """Validate non-negative float parameters."""
    return _common_non_negative_float(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def _classify_trade_side(trade_weight: pd.Series) -> pd.Series:
    """Classify signed weight trades into simple side labels."""
    side = pd.Series("hold", index=trade_weight.index, dtype="object")
    side.loc[trade_weight.gt(0.0)] = "buy"
    side.loc[trade_weight.lt(0.0)] = "sell"
    return side


def _classify_position_side(weight: pd.Series) -> pd.Series:
    """Classify signed ending weights into simple position labels."""
    side = pd.Series("flat", index=weight.index, dtype="object")
    side.loc[weight.gt(0.0)] = "long"
    side.loc[weight.lt(0.0)] = "short"
    return side


def _require_inventory_numeric_series(
    series: pd.Series,
    *,
    column_name: str,
) -> pd.Series:
    """Parse an inventory summary input column and reject missing values."""
    parsed = pd.to_numeric(series, errors="coerce")
    invalid_values = parsed.isna() | ~np.isfinite(parsed.astype(float))
    if invalid_values.any():
        raise BacktestError(
            "inventory path summary input contains missing or invalid numeric "
            f"values in '{column_name}'."
        )
    return parsed.astype(float)
