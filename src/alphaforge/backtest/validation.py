"""Input roles and parameter validation shared by backtests, orders and ledgers."""

from __future__ import annotations

import pandas as pd

from alphaforge.backtest.settlements import SETTLEMENT_FIELDS
from alphaforge.common.errors import AlphaForgeError
from alphaforge.common.validation import (
    normalize_choice_string as _common_choice_string,
    normalize_decision_column,
    normalize_non_negative_float as _common_non_negative_float,
    normalize_optional_non_negative_float as _common_optional_non_negative_float,
    normalize_positive_float as _common_positive_float,
    normalize_positive_int as _common_positive_int,
    parse_numeric_series,
)
from alphaforge.data.market_data import MARKET_FIELDS, validate_price_panel

_TURNOVER_BUDGET_FREQUENCIES = {"all", "annual", "monthly"}
ASOF_FLAGS = {"trading_is_tradable", "borrow_is_borrowable"}
# Rates are read after the execution panel is built. A user-supplied column
# with one of these names would have been replaced by a calculated value.
_PANEL_OUTPUTS = frozenset(SETTLEMENT_FIELDS) | {
    "asset_return", "target_weight", "signal_delayed_target_weight", "delayed_target_weight",
    "delayed_target_date", "fill_timing", "fill_delay_periods", "execution_delay_periods",
    "is_base_rebalance_date", "is_rebalance_date", "active_rebalance_stagger_bucket",
    "short_constrained_target_weight", "tradability_constrained_target_weight",
    "direction_constrained_target_weight", "partial_rebalance_target_weight",
    "execution_horizon_periods", "execution_horizon_remaining_periods", "execution_horizon_target_weight",
    "execution_horizon_active", "execution_horizon_applied", "participation_trade_weight_limit",
    "previous_effective_weight", "executed_weight", "effective_weight", "post_return_weight",
    "desired_weight_change", "weight_change", "target_turnover_contribution",
    "target_effective_weight_gap", "target_effective_weight_gap_abs",
    "short_availability_limit_applied", "tradability_limit_applied", "buy_limit_applied",
    "sell_limit_applied", "rebalance_stagger_skipped", "partial_rebalance_applied",
    "participation_limit_applied", "trade_limit_applied", "trade_clip_applied", "cash_limit_applied",
    "turnover_limit_applied", "turnover_budget_period", "turnover_budget_remaining_before",
    "turnover_budget_remaining_after", "turnover_budget_applied",
    "target_return_contribution", "gross_return_contribution", "turnover_contribution",
    "commission_cost_contribution", "slippage_cost_contribution", "market_impact_cost_contribution",
    "trading_cost_contribution", "gross_implementation_shortfall_contribution",
    "gross_implementation_shortfall_contribution_abs", "transaction_cost_contribution",
    "short_exposure", "borrow_cost_contribution",
}
# These fields also have an explicit input role. Read them only in that role.
_PANEL_INPUT_ROLES = {
    "is_shortable": "shortable_column", "is_tradable": "tradable_column",
    "is_buyable": "can_buy_column", "is_sellable": "can_sell_column",
    "rebalance_stagger_bucket": "rebalance_stagger_column", "max_trade_weight": "max_trade_weight_column",
    "commission_rate_bps": "commission_bps_column", "slippage_rate_bps": "slippage_bps_column",
    "borrow_fee_bps": "borrow_fee_bps_column",
}
_RESERVED_INPUTS = MARKET_FIELDS | _PANEL_OUTPUTS | {"daily_return", "log_return", "portfolio_weight"}
RESERVED_WEIGHTS = (MARKET_FIELDS | _PANEL_OUTPUTS | set(_PANEL_INPUT_ROLES)) - {"target_weight"}


class BacktestError(AlphaForgeError):
    """Raised when daily backtest inputs or settings are invalid."""


def check_execution_inputs(
    frame: pd.DataFrame, weight_column: str, **columns: str | None,
) -> None:
    """Keep rates and execution constraints separate from the results they determine."""
    for option, column in columns.items():
        if column is None:
            continue
        if column not in frame:
            raise BacktestError(f"daily backtest input is missing {option} '{column}'.")
        role = _PANEL_INPUT_ROLES.get(column)
        if column == weight_column or column in _RESERVED_INPUTS or (role is not None and role != option):
            raise BacktestError(f"{option} cannot use the price, target or backtest output '{column}'.")
        if column in ASOF_FLAGS and option not in {
            "shortable_column", "tradable_column", "can_buy_column", "can_sell_column",
        }:
            raise BacktestError(f"{option} cannot use the effective-date flag '{column}'.")


def prepare_backtest_input(
    frame: pd.DataFrame,
    *,
    weight_column: str,
    source: str,
    close_only: bool = False,
) -> pd.DataFrame:
    """Validate the price panel and parse the selected weight column."""
    if weight_column not in frame.columns:
        raise BacktestError(f"{source} is missing the weight column '{weight_column}'.")

    panel = validate_price_panel(frame, source=source, close_only=close_only)
    panel[weight_column] = parse_numeric_series(
        panel[weight_column],
        column_name=weight_column,
        source=source,
        error_factory=BacktestError,
        allow_missing=True,
        require_finite=True,
    ).fillna(0.0)
    return panel


def normalize_positive_int(value: int, *, parameter_name: str) -> int:
    """Validate positive integer parameters."""
    return _common_positive_int(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def normalize_non_negative_float(value: float, *, parameter_name: str) -> float:
    """Validate non-negative float parameters."""
    return _common_non_negative_float(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def normalize_positive_float(value: float, *, parameter_name: str) -> float:
    """Validate strictly positive float parameters."""
    return _common_positive_float(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def normalize_optional_non_negative_float(
    value: float | None, *, parameter_name: str
) -> float | None:
    """Validate optional non-negative float parameters."""
    return _common_optional_non_negative_float(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def _normalize_optional_participation_rate(
    value: float | None,
    *,
    parameter_name: str,
) -> float | None:
    """Validate optional participation rates constrained to [0.0, 1.0]."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise BacktestError(f"{parameter_name} must be a float in [0.0, 1.0].")
    rate = normalize_non_negative_float(value, parameter_name=parameter_name)
    if rate > 1.0:
        raise BacktestError(f"{parameter_name} must be a float in [0.0, 1.0].")
    return rate


def normalize_partial_rebalance_fraction(
    value: float,
    *,
    parameter_name: str,
) -> float:
    """Validate partial rebalance fractions constrained to (0.0, 1.0]."""
    if isinstance(value, bool):
        raise BacktestError(f"{parameter_name} must be a float in (0.0, 1.0].")
    fraction = normalize_positive_float(value, parameter_name=parameter_name)
    if fraction > 1.0:
        raise BacktestError(f"{parameter_name} must be a float in (0.0, 1.0].")
    return fraction


def normalize_optional_column_name(
    value: str | None,
    *,
    parameter_name: str,
) -> str | None:
    """Validate optional input column names."""
    if value is None:
        return None
    return normalize_decision_column(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def resolve_participation_inputs(
    *,
    max_participation_rate: float | None,
    participation_notional: float | None,
) -> tuple[float | None, float | None]:
    """Validate participation-cap inputs that must be configured together."""
    max_participation_rate = _normalize_optional_participation_rate(
        max_participation_rate,
        parameter_name="max_participation_rate",
    )
    participation_notional = (
        normalize_positive_float(
            participation_notional,
            parameter_name="participation_notional",
        )
        if participation_notional is not None
        else None
    )
    if (max_participation_rate is None) != (participation_notional is None):
        raise BacktestError(
            "max_participation_rate and participation_notional must be configured together."
        )
    return max_participation_rate, participation_notional


def resolve_rebalance_stagger_inputs(
    *,
    rebalance_stagger_column: str | None,
    rebalance_stagger_count: int | None,
) -> int:
    """Validate optional staggered-rebalance settings configured as a pair."""
    if (rebalance_stagger_column is None) != (rebalance_stagger_count is None):
        raise BacktestError(
            "rebalance_stagger_column and rebalance_stagger_count "
            "must be configured together."
        )
    if rebalance_stagger_count is None:
        return 1
    count = normalize_positive_int(
        rebalance_stagger_count,
        parameter_name="rebalance_stagger_count",
    )
    if count < 2:
        raise BacktestError("rebalance_stagger_count must be at least 2.")
    return count


def normalize_rebalance_frequency(value: str) -> str:
    """Validate supported rebalance schedule choices."""
    return _common_choice_string(
        value,
        parameter_name="rebalance_frequency",
        choices={"daily", "weekly", "monthly"},
        error_factory=BacktestError,
    )


def normalize_turnover_budget_frequency(value: str) -> str:
    """Validate supported turnover budget period choices."""
    return _common_choice_string(
        value,
        parameter_name="turnover_budget_frequency",
        choices=_TURNOVER_BUDGET_FREQUENCIES,
        error_factory=BacktestError,
    )


def normalize_fill_timing(value: str) -> str:
    """Validate supported daily close-to-close fill timing choices."""
    return _common_choice_string(
        value,
        parameter_name="fill_timing",
        choices={"close", "next_close"},
        error_factory=BacktestError,
    )
