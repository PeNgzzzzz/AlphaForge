"""Conservative daily backtesting utilities."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from alphaforge.backtest.settlements import (
    SETTLEMENT_FIELDS,
    add_settlement_rows,
    carry_execution_rates,
    deliver,
)
from alphaforge.common.errors import AlphaForgeError
from alphaforge.common.validation import (
    normalize_choice_string as _common_choice_string,
    normalize_decision_column,
    normalize_non_negative_float as _common_non_negative_float,
    normalize_non_empty_string as _common_non_empty_string,
    normalize_optional_non_negative_float as _common_optional_non_negative_float,
    normalize_positive_float as _common_positive_float,
    normalize_positive_int as _common_positive_int,
    parse_numeric_series,
)
from alphaforge.data.adjusted_prices import as_traded_columns, return_close_column
from alphaforge.data.market_data import MARKET_FIELDS, validate_price_panel

_BORROW_COST_TRADING_DAYS_PER_YEAR = 252.0
_TURNOVER_LIMIT_TOLERANCE = 1e-12
_TURNOVER_BUDGET_FREQUENCIES = {"all", "annual", "monthly"}
_ASOF_FLAGS = {"trading_is_tradable", "borrow_is_borrowable"}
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
_RESERVED_WEIGHTS = (MARKET_FIELDS | _PANEL_OUTPUTS | set(_PANEL_INPUT_ROLES)) - {"target_weight"}


class BacktestError(AlphaForgeError):
    """Raised when daily backtest inputs or settings are invalid."""


def _check_execution_inputs(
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
        if column in _ASOF_FLAGS and option not in {
            "shortable_column", "tradable_column", "can_buy_column", "can_sell_column",
        }:
            raise BacktestError(f"{option} cannot use the effective-date flag '{column}'.")


def prepare_daily_backtest_panel(
    frame: pd.DataFrame,
    *,
    settlements: pd.DataFrame | None = None,
    close_only: bool = False,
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
) -> pd.DataFrame:
    """Prepare per-symbol daily backtest fields from target portfolio weights.

    Timing convention:
    - periods are the sorted union of dates across symbols
    - ``asset_return`` requires closes on adjacent portfolio dates ``t-1`` and ``t``
    - ``target_weight`` on date ``t`` is observed at the close of ``t``
    - ``signal_delayed_target_weight`` on date ``t`` is the signal-delayed target
    - ``delayed_target_weight`` on date ``t`` is the fill-timing-adjusted desired allocation
    - ``delayed_target_date`` is the symbol's close that supplied that target
    - ``is_base_rebalance_date`` is the date-level rebalance schedule
    - ``is_rebalance_date`` is the row-level schedule after optional staggering
    - ``previous_effective_weight`` is the prior close's drifted weight before trading
    - ``short_constrained_target_weight`` clips negative desired allocations
      to zero when an explicit shortable flag says the row is not shortable
    - ``tradability_constrained_target_weight`` keeps the drifted pre-trade
      weight when an explicit tradable flag says the row cannot trade
    - ``direction_constrained_target_weight`` keeps the drifted pre-trade
      weight when explicit buy/sell flags block the desired trade direction
    - ``partial_rebalance_target_weight`` moves only a configured fraction from
      the drifted pre-trade weight toward the constrained target on rebalance rows
    - ``execution_horizon_target_weight`` moves toward the constrained target
      over multiple close-to-close periods when an execution horizon is configured
    - participation caps use the previous session's close times volume,
      with zero capacity if that symbol has no quote on that session
    - joined trading and borrow flags use that same previous close. Custom
      execution columns must already describe the interval starting there
    - ``executed_weight`` on date ``t`` applies the rebalance schedule,
      short availability, tradability, direction-specific execution flags,
      partial rebalance fraction, execution horizon, row-level trade /
      participation limits, trade clipping, available long-only buying power,
      turnover limit, and optional period turnover budget
    - ``effective_weight`` on date ``t`` is the executed allocation used for return ``t``
    - ``post_return_weight`` marks that allocation to market after return ``t``
      using gross portfolio growth and zero interest on residual cash
    - optional long-only ``settlements`` require as-traded ``raw_close``.
      A terminal row has no quote. It earns the consideration return
      after any genuine prior-close fills and delivers inventory at t.
    - ``gross_implementation_shortfall`` compares the return from the
      fill-timing-adjusted target weight to the realized gross return before
      transaction and borrow costs
    """
    signal_delay = _normalize_positive_int(signal_delay, parameter_name="signal_delay")
    fill_timing = _normalize_fill_timing(fill_timing)
    rebalance_frequency = _normalize_rebalance_frequency(rebalance_frequency)
    rebalance_stagger_column = _normalize_optional_column_name(
        rebalance_stagger_column,
        parameter_name="rebalance_stagger_column",
    )
    rebalance_stagger_count = _resolve_rebalance_stagger_inputs(
        rebalance_stagger_column=rebalance_stagger_column,
        rebalance_stagger_count=rebalance_stagger_count,
    )
    partial_rebalance_fraction = _normalize_partial_rebalance_fraction(
        partial_rebalance_fraction,
        parameter_name="partial_rebalance_fraction",
    )
    shortable_column = _normalize_optional_column_name(
        shortable_column,
        parameter_name="shortable_column",
    )
    tradable_column = _normalize_optional_column_name(
        tradable_column,
        parameter_name="tradable_column",
    )
    can_buy_column = _normalize_optional_column_name(
        can_buy_column,
        parameter_name="can_buy_column",
    )
    can_sell_column = _normalize_optional_column_name(
        can_sell_column,
        parameter_name="can_sell_column",
    )
    max_trade_weight_column = _normalize_optional_column_name(
        max_trade_weight_column,
        parameter_name="max_trade_weight_column",
    )
    max_participation_rate, participation_notional = _resolve_participation_inputs(
        max_participation_rate=max_participation_rate,
        participation_notional=participation_notional,
    )
    min_trade_weight = _normalize_optional_non_negative_float(
        min_trade_weight,
        parameter_name="min_trade_weight",
    )
    execution_horizon_periods = _normalize_positive_int(
        execution_horizon_periods,
        parameter_name="execution_horizon_periods",
    )
    max_turnover = _normalize_optional_non_negative_float(
        max_turnover,
        parameter_name="max_turnover",
    )
    turnover_budget = _normalize_optional_non_negative_float(
        turnover_budget,
        parameter_name="turnover_budget",
    )
    turnover_budget_frequency = _normalize_turnover_budget_frequency(
        turnover_budget_frequency
    )

    weight_column = normalize_decision_column(
        weight_column, parameter_name="weight_column", error_factory=BacktestError,
    )
    if weight_column in _RESERVED_WEIGHTS:
        raise BacktestError(f"weight_column cannot use a price or backtest output '{weight_column}'.")
    if close_only and max_participation_rate is not None:
        raise BacktestError("Participation limits require observed volume.")
    panel = _prepare_backtest_input(
        frame,
        close_only=close_only,
        weight_column=weight_column,
        source="daily backtest input",
    )
    fill_delay_periods = _fill_delay_periods(fill_timing)
    execution_delay = signal_delay + fill_delay_periods
    deliveries = {}
    if settlements is not None:
        panel, deliveries = add_settlement_rows(
            panel, settlements, weight_column=weight_column, execution_delay=execution_delay,
            close_only=close_only,
            execution_fields=[shortable_column, tradable_column, can_buy_column, can_sell_column,
                              rebalance_stagger_column, max_trade_weight_column],
        )
    _check_execution_inputs(
        frame, weight_column, shortable_column=shortable_column, tradable_column=tradable_column,
        can_buy_column=can_buy_column, can_sell_column=can_sell_column,
        rebalance_stagger_column=rebalance_stagger_column, max_trade_weight_column=max_trade_weight_column,
    )
    shortable_values = _prepare_shortable_values(
        panel,
        column_name=shortable_column,
        source="daily backtest input",
    )
    tradable_values = _prepare_tradable_values(
        panel,
        column_name=tradable_column,
        source="daily backtest input",
    )
    can_buy_values = _prepare_can_buy_values(
        panel,
        column_name=can_buy_column,
        source="daily backtest input",
    )
    can_sell_values = _prepare_can_sell_values(
        panel,
        column_name=can_sell_column,
        source="daily backtest input",
    )
    rebalance_stagger_values = _prepare_rebalance_stagger_values(
        panel,
        column_name=rebalance_stagger_column,
        rebalance_stagger_count=rebalance_stagger_count,
        source="daily backtest input",
    )
    explicit_max_trade_weight = _prepare_max_trade_weight_values(
        panel,
        column_name=max_trade_weight_column,
        source="daily backtest input",
    )
    sessions = pd.DatetimeIndex(panel["date"].unique()).sort_values()
    previous_session = panel["date"].map(sessions.to_series().shift(1))
    by_symbol = panel.groupby("symbol", sort=False)
    consecutive = by_symbol["date"].shift(1).eq(previous_session)
    panel["participation_trade_weight_limit"] = (
        _prepare_participation_trade_weight_limit(
            panel,
            consecutive=consecutive,
            use_nominal=settlements is not None,
            max_participation_rate=max_participation_rate,
            participation_notional=participation_notional,
        )
    )
    panel["max_trade_weight"] = pd.concat(
        [explicit_max_trade_weight, panel["participation_trade_weight_limit"]],
        axis=1,
    ).min(axis=1)
    close_by_symbol = by_symbol[return_close_column(panel)]
    panel["asset_return"] = close_by_symbol.pct_change(fill_method=None).where(consecutive)
    for events in deliveries.values():
        for event in events:
            panel.at[event.row, "asset_return"] = event.terminal_return
    panel["target_weight"] = panel[weight_column]
    decision_dates, targets = _session_targets(panel, sessions, execution_delay)
    panel["signal_delayed_target_weight"] = (
        _session_targets(panel, sessions, signal_delay)[1] if fill_delay_periods else targets
    )
    panel["fill_timing"] = fill_timing
    panel["fill_delay_periods"] = fill_delay_periods
    panel["execution_delay_periods"] = execution_delay
    panel["delayed_target_date"] = decision_dates
    panel["delayed_target_weight"] = targets
    # A flag first effective at t cannot block a t-1 fill. Keep the original
    # joined observations intact for decisions and expose the applied flags.
    for output, name, values in (
        ("is_shortable", shortable_column, shortable_values),
        ("is_tradable", tradable_column, tradable_values),
        ("is_buyable", can_buy_column, can_buy_values),
        ("is_sellable", can_sell_column, can_sell_values),
    ):
        if name in _ASOF_FLAGS:
            values = values.groupby(panel["symbol"], sort=False).shift(fill_value=False)
            values = values.where(consecutive, False)
        panel[output] = values.to_numpy()
    panel["rebalance_stagger_bucket"] = rebalance_stagger_values.to_numpy()
    panel["short_constrained_target_weight"] = panel["delayed_target_weight"].mask(
        panel["delayed_target_weight"].lt(0.0) & ~panel["is_shortable"],
        0.0,
    )
    panel["tradability_constrained_target_weight"] = panel[
        "short_constrained_target_weight"
    ]
    panel["direction_constrained_target_weight"] = panel[
        "tradability_constrained_target_weight"
    ]
    panel["partial_rebalance_target_weight"] = panel[
        "direction_constrained_target_weight"
    ]
    rebalance_dates = _build_rebalance_date_lookup(
        panel["date"],
        rebalance_frequency=rebalance_frequency,
    )
    panel["is_base_rebalance_date"] = panel["date"].map(rebalance_dates).astype(bool)
    active_rebalance_stagger_buckets = _build_active_rebalance_stagger_lookup(
        rebalance_dates,
        rebalance_stagger_count=rebalance_stagger_count,
    )
    panel["active_rebalance_stagger_bucket"] = (
        panel["date"].map(active_rebalance_stagger_buckets).fillna(-1).astype("int64")
    )
    panel["is_rebalance_date"] = panel["is_base_rebalance_date"] & panel[
        "rebalance_stagger_bucket"
    ].eq(panel["active_rebalance_stagger_bucket"])
    panel["previous_effective_weight"] = 0.0
    panel["executed_weight"] = 0.0
    panel["effective_weight"] = 0.0
    panel["post_return_weight"] = 0.0
    panel["gross_return_contribution"] = 0.0
    panel["desired_weight_change"] = 0.0
    panel["weight_change"] = 0.0
    panel["target_turnover_contribution"] = 0.0
    panel["turnover_contribution"] = 0.0
    panel["target_effective_weight_gap"] = 0.0
    panel["target_effective_weight_gap_abs"] = 0.0
    panel["short_availability_limit_applied"] = False
    panel["tradability_limit_applied"] = False
    panel["buy_limit_applied"] = False
    panel["sell_limit_applied"] = False
    panel["rebalance_stagger_skipped"] = False
    panel["partial_rebalance_applied"] = False
    panel["execution_horizon_periods"] = execution_horizon_periods
    panel["execution_horizon_remaining_periods"] = 0
    panel["execution_horizon_target_weight"] = panel[
        "partial_rebalance_target_weight"
    ]
    panel["execution_horizon_active"] = False
    panel["execution_horizon_applied"] = False
    panel["participation_limit_applied"] = False
    panel["trade_limit_applied"] = False
    panel["trade_clip_applied"] = False
    panel["cash_limit_applied"] = False
    panel["turnover_limit_applied"] = False
    panel["turnover_budget_period"] = ""
    panel["turnover_budget_remaining_before"] = np.nan
    panel["turnover_budget_remaining_after"] = np.nan
    panel["turnover_budget_applied"] = False

    held_weights: dict[str, float] = {}
    execution_horizon_target_by_symbol: dict[str, float] = {}
    execution_horizon_remaining_by_symbol: dict[str, int] = {}
    turnover_budget_remaining_by_period: dict[str, float] = {}
    # A missing row cannot appear in a left-aligned target panel. Check the
    # original decision set as well, including entries from a flat portfolio.
    nonzero_targets = panel.loc[panel["target_weight"].ne(0), ["date", "symbol"]]
    target_symbols = {
        date: set(symbols)
        for date, symbols in nonzero_targets.groupby("date", sort=False)["symbol"]
    }
    previous_quotes: set[str] = set()
    retired: set[str] = set()
    for session_index, date in enumerate(sessions):
        date_mask = panel["date"] == date
        day_symbols = panel.loc[date_mask, "symbol"]
        quoted = set(day_symbols)
        missing = held_weights.keys() - quoted
        if missing:
            raise BacktestError(
                f"{date.date()}: missing prices for held symbols: {', '.join(sorted(missing))}."
            )
        missing = execution_horizon_target_by_symbol.keys() - quoted
        if missing:
            raise BacktestError(
                f"{date.date()}: missing prices for pending trades: {', '.join(sorted(missing))}."
            )
        if session_index >= execution_delay:
            decision = sessions[session_index - execution_delay]
            # Only completed exits invalidate subsequent delayed targets.
            required = target_symbols.get(decision, set()) - retired
            missing = required - quoted
            if missing:
                raise BacktestError(
                    f"{date.date()}: missing prices for targets from {decision.date()}: "
                    f"{', '.join(sorted(missing))}."
                )
            missing = required - previous_quotes
            if missing:
                raise BacktestError(
                    f"{date.date()}: missing previous session prices "
                    f"({sessions[session_index - 1].date()}) for targets from {decision.date()}: "
                    f"{', '.join(sorted(missing))}."
                )
        previous_quotes = quoted
        previous_effective_weight = day_symbols.map(held_weights).fillna(0.0).astype(float)
        delayed_target_weight = panel.loc[date_mask, "delayed_target_weight"].astype(
            float
        )
        desired_weight_change = delayed_target_weight - previous_effective_weight
        is_base_rebalance_date = bool(
            panel.loc[date_mask, "is_base_rebalance_date"].iloc[0]
        )
        can_rebalance = panel.loc[date_mask, "is_rebalance_date"].astype(bool)
        pending_horizon_target_weight = (
            day_symbols.map(execution_horizon_target_by_symbol).astype(float)
        )
        pending_horizon_remaining_periods = (
            day_symbols.map(execution_horizon_remaining_by_symbol)
            .fillna(0)
            .astype("int64")
        )
        pending_horizon_active = pending_horizon_remaining_periods.gt(0)
        can_execute = can_rebalance | pending_horizon_active
        allow_execution = bool(can_execute.any())
        execution_plan_target_weight = delayed_target_weight.mask(
            ~can_rebalance & pending_horizon_active,
            pending_horizon_target_weight,
        ).mask(~can_execute, previous_effective_weight)
        short_availability_limit_applied = pd.Series(
            False,
            index=desired_weight_change.index,
            dtype="bool",
        )
        short_availability_limit_applied = (
            can_execute
            & execution_plan_target_weight.lt(0.0)
            & ~panel.loc[date_mask, "is_shortable"]
        )
        short_constrained_target_weight = execution_plan_target_weight.mask(
            short_availability_limit_applied,
            0.0,
        )
        tradability_limit_applied = pd.Series(
            False,
            index=desired_weight_change.index,
            dtype="bool",
        )
        tradability_constrained_target_weight = short_constrained_target_weight.copy()
        tradability_limit_applied = (
            can_execute
            & ~panel.loc[date_mask, "is_tradable"]
            & short_constrained_target_weight.ne(previous_effective_weight)
        )
        tradability_constrained_target_weight = (
            short_constrained_target_weight.mask(
                tradability_limit_applied,
                previous_effective_weight,
            )
        )
        buy_limit_applied = pd.Series(
            False,
            index=desired_weight_change.index,
            dtype="bool",
        )
        sell_limit_applied = pd.Series(
            False,
            index=desired_weight_change.index,
            dtype="bool",
        )
        direction_constrained_target_weight = tradability_constrained_target_weight.copy()
        direction_desired_weight_change = (
            direction_constrained_target_weight - previous_effective_weight
        )
        buy_limit_applied = (
            can_execute
            & direction_desired_weight_change.gt(0.0)
            & ~panel.loc[date_mask, "is_buyable"]
        )
        sell_limit_applied = (
            can_execute
            & direction_desired_weight_change.lt(0.0)
            & ~panel.loc[date_mask, "is_sellable"]
        )
        direction_limit_applied = buy_limit_applied | sell_limit_applied
        direction_constrained_target_weight = (
            direction_constrained_target_weight.mask(
                direction_limit_applied,
                previous_effective_weight,
            )
        )
        rebalance_stagger_skipped = (
            is_base_rebalance_date
            & ~can_rebalance
            & delayed_target_weight.ne(previous_effective_weight)
        )
        direction_constrained_target_weight = direction_constrained_target_weight.mask(
            ~can_execute,
            previous_effective_weight,
        )
        partial_rebalance_target_weight = direction_constrained_target_weight.copy()
        partial_rebalance_applied = pd.Series(
            False,
            index=desired_weight_change.index,
            dtype="bool",
        )
        if partial_rebalance_fraction < 1.0:
            partial_desired_weight_change = (
                direction_constrained_target_weight - previous_effective_weight
            )
            partial_rebalance_applied = (
                can_rebalance & partial_desired_weight_change.ne(0.0)
            )
            partial_rebalance_target_weight = partial_rebalance_target_weight.mask(
                can_rebalance,
                previous_effective_weight
                + (partial_desired_weight_change * partial_rebalance_fraction),
            )
        execution_horizon_plan_target_weight = partial_rebalance_target_weight.mask(
            ~can_rebalance & pending_horizon_active,
            execution_plan_target_weight,
        )
        execution_horizon_plan_gap = (
            execution_horizon_plan_target_weight - previous_effective_weight
        )
        execution_horizon_has_plan = (
            can_execute
            & execution_horizon_plan_gap.abs().gt(_TURNOVER_LIMIT_TOLERANCE)
        )
        execution_horizon_remaining_periods = pd.Series(
            0,
            index=desired_weight_change.index,
            dtype="int64",
        )
        if execution_horizon_periods > 1:
            execution_horizon_remaining_periods = pending_horizon_remaining_periods.mask(
                can_rebalance,
                execution_horizon_periods,
            ).where(execution_horizon_has_plan, 0)
        execution_horizon_active = (
            execution_horizon_periods > 1
        ) & execution_horizon_remaining_periods.gt(0)
        horizon_desired_weight_change = (
            partial_rebalance_target_weight - previous_effective_weight
        )
        execution_horizon_target_weight = partial_rebalance_target_weight.copy()
        execution_horizon_applied = pd.Series(
            False,
            index=desired_weight_change.index,
            dtype="bool",
        )
        if execution_horizon_periods > 1:
            safe_remaining_periods = (
                execution_horizon_remaining_periods.mask(
                    execution_horizon_remaining_periods.eq(0),
                    1,
                )
                .astype(float)
            )
            execution_horizon_applied = (
                execution_horizon_active
                & execution_horizon_remaining_periods.gt(1)
                & horizon_desired_weight_change.abs().gt(_TURNOVER_LIMIT_TOLERANCE)
            )
            execution_horizon_target_weight = previous_effective_weight + (
                horizon_desired_weight_change / safe_remaining_periods
            )
            execution_horizon_target_weight = execution_horizon_target_weight.mask(
                ~can_execute,
                previous_effective_weight,
            )
        execution_desired_weight_change = (
            execution_horizon_target_weight - previous_effective_weight
        )
        participation_limit_applied = pd.Series(
            False,
            index=desired_weight_change.index,
            dtype="bool",
        )
        if allow_execution:
            participation_trade_weight_limit = panel.loc[
                date_mask,
                "participation_trade_weight_limit",
            ]
            participation_binds = participation_trade_weight_limit.le(
                panel.loc[date_mask, "max_trade_weight"]
            )
            participation_limit_applied = (
                can_execute
                & execution_desired_weight_change.abs().gt(
                    participation_trade_weight_limit
                )
                & participation_binds
            )
        trade_limited_target_weight, trade_limit_applied = _apply_trade_weight_limit(
            previous_effective_weight,
            execution_horizon_target_weight,
            max_trade_weight=panel.loc[date_mask, "max_trade_weight"],
            allow_rebalance=allow_execution,
        )
        clipped_target_weight, trade_clip_applied = _apply_min_trade_weight_clip(
            previous_effective_weight,
            trade_limited_target_weight,
            min_trade_weight=min_trade_weight,
            allow_rebalance=allow_execution,
        )
        funded_weight, cash_limit_applied = _apply_cash_limit(
            previous_effective_weight,
            clipped_target_weight,
            delayed_target_weight=delayed_target_weight,
        )
        turnover_limited_weight, turnover_limit_applied = _apply_turnover_limit(
            previous_effective_weight,
            funded_weight,
            max_turnover=max_turnover,
            allow_rebalance=allow_execution,
        )
        turnover_budget_period = ""
        turnover_budget_remaining_before = np.nan
        turnover_budget_remaining_after = np.nan
        executed_weight = turnover_limited_weight
        turnover_budget_applied = False
        if turnover_budget is not None:
            turnover_budget_period = _turnover_budget_period_key(
                pd.Timestamp(date),
                frequency=turnover_budget_frequency,
            )
            turnover_budget_remaining_before = (
                turnover_budget_remaining_by_period.setdefault(
                    turnover_budget_period,
                    turnover_budget,
                )
            )
            executed_weight, turnover_budget_applied = _apply_turnover_limit(
                previous_effective_weight,
                turnover_limited_weight,
                max_turnover=turnover_budget_remaining_before,
                allow_rebalance=allow_execution,
            )
            realized_budget_turnover = float(
                (executed_weight - previous_effective_weight).abs().sum()
            )
            turnover_budget_remaining_after = max(
                0.0,
                turnover_budget_remaining_before - realized_budget_turnover,
            )
            if turnover_budget_remaining_after <= _TURNOVER_LIMIT_TOLERANCE:
                turnover_budget_remaining_after = 0.0
            turnover_budget_remaining_by_period[
                turnover_budget_period
            ] = turnover_budget_remaining_after

        weight_change = executed_weight - previous_effective_weight
        target_effective_weight_gap = delayed_target_weight - executed_weight

        panel.loc[date_mask, "previous_effective_weight"] = previous_effective_weight.to_numpy()
        panel.loc[date_mask, "executed_weight"] = executed_weight.to_numpy()
        panel.loc[date_mask, "effective_weight"] = executed_weight.to_numpy()
        panel.loc[date_mask, "desired_weight_change"] = desired_weight_change.to_numpy()
        panel.loc[date_mask, "weight_change"] = weight_change.to_numpy()
        panel.loc[date_mask, "tradability_constrained_target_weight"] = (
            tradability_constrained_target_weight.to_numpy()
        )
        panel.loc[date_mask, "short_constrained_target_weight"] = (
            short_constrained_target_weight.to_numpy()
        )
        panel.loc[date_mask, "direction_constrained_target_weight"] = (
            direction_constrained_target_weight.to_numpy()
        )
        panel.loc[date_mask, "partial_rebalance_target_weight"] = (
            partial_rebalance_target_weight.to_numpy()
        )
        panel.loc[date_mask, "execution_horizon_remaining_periods"] = (
            execution_horizon_remaining_periods.to_numpy()
        )
        panel.loc[date_mask, "execution_horizon_target_weight"] = (
            execution_horizon_target_weight.to_numpy()
        )
        panel.loc[date_mask, "execution_horizon_active"] = (
            execution_horizon_active.to_numpy()
        )
        panel.loc[date_mask, "execution_horizon_applied"] = (
            execution_horizon_applied.to_numpy()
        )
        panel.loc[date_mask, "target_turnover_contribution"] = desired_weight_change.abs().to_numpy()
        panel.loc[date_mask, "turnover_contribution"] = weight_change.abs().to_numpy()
        panel.loc[date_mask, "target_effective_weight_gap"] = target_effective_weight_gap.to_numpy()
        panel.loc[date_mask, "target_effective_weight_gap_abs"] = target_effective_weight_gap.abs().to_numpy()
        panel.loc[date_mask, "short_availability_limit_applied"] = short_availability_limit_applied.to_numpy()
        panel.loc[date_mask, "tradability_limit_applied"] = tradability_limit_applied.to_numpy()
        panel.loc[date_mask, "buy_limit_applied"] = buy_limit_applied.to_numpy()
        panel.loc[date_mask, "sell_limit_applied"] = sell_limit_applied.to_numpy()
        panel.loc[date_mask, "rebalance_stagger_skipped"] = (
            rebalance_stagger_skipped.to_numpy()
        )
        panel.loc[date_mask, "partial_rebalance_applied"] = (
            partial_rebalance_applied.to_numpy()
        )
        panel.loc[date_mask, "participation_limit_applied"] = participation_limit_applied.to_numpy()
        panel.loc[date_mask, "trade_limit_applied"] = trade_limit_applied.to_numpy()
        panel.loc[date_mask, "trade_clip_applied"] = trade_clip_applied.to_numpy()
        panel.loc[date_mask, "cash_limit_applied"] = cash_limit_applied.to_numpy()
        panel.loc[date_mask, "turnover_limit_applied"] = turnover_limit_applied
        panel.loc[date_mask, "turnover_budget_period"] = turnover_budget_period
        panel.loc[date_mask, "turnover_budget_remaining_before"] = (
            turnover_budget_remaining_before
        )
        panel.loc[date_mask, "turnover_budget_remaining_after"] = (
            turnover_budget_remaining_after
        )
        panel.loc[date_mask, "turnover_budget_applied"] = turnover_budget_applied

        # Only trades change units. Mark them to market *after* earning today's
        # return. Fees are a separate deduction from net returns in run_daily_backtest.
        asset_returns = panel.loc[date_mask, "asset_return"].fillna(0.0).to_numpy()
        weights = executed_weight.to_numpy()
        contributions = weights * asset_returns
        gross_growth = 1.0 + contributions.sum()
        if not np.isfinite(gross_growth) or gross_growth <= 0.0:
            raise BacktestError(
                f"{date.date()}: gross portfolio growth must be finite and positive "
                "to carry positions forward."
            )
        # Form the ratio first so identical asset and portfolio growth leave
        # the weight exactly unchanged, without creating a rounding order.
        relative_growth = (1.0 + asset_returns) / gross_growth
        post_return_weights = weights * relative_growth
        panel.loc[date_mask, "gross_return_contribution"] = contributions
        panel.loc[date_mask, "post_return_weight"] = post_return_weights
        if execution_horizon_periods > 1:
            for row_index, symbol in zip(
                execution_horizon_remaining_periods.index,
                day_symbols.tolist(),
            ):
                if not bool(can_execute.loc[row_index]):
                    continue
                remaining_periods = int(execution_horizon_remaining_periods.loc[row_index])
                next_remaining_periods = remaining_periods - 1
                plan_target = float(execution_horizon_plan_target_weight.loc[row_index])
                ending_weight = float(executed_weight.loc[row_index])
                if (
                    next_remaining_periods > 0
                    and abs(plan_target - ending_weight) > _TURNOVER_LIMIT_TOLERANCE
                ):
                    execution_horizon_target_by_symbol[symbol] = plan_target
                    execution_horizon_remaining_by_symbol[symbol] = (
                        next_remaining_periods
                    )
                else:
                    execution_horizon_target_by_symbol.pop(symbol, None)
                    execution_horizon_remaining_by_symbol.pop(symbol, None)

        if date in deliveries:
            deliver(
                panel, deliveries[date], gross_growth,
                execution_horizon_target_by_symbol, execution_horizon_remaining_by_symbol,
            )
            retired.update(event.symbol for event in deliveries[date])
            post_return_weights = panel.loc[date_mask, "post_return_weight"].to_numpy()
        held_weights = {
            symbol: weight
            for symbol, weight in zip(day_symbols, post_return_weights)
            if weight != 0.0
        }

    panel["target_return_contribution"] = (
        panel["delayed_target_weight"] * panel["asset_return"].fillna(0.0)
    )
    panel["gross_implementation_shortfall_contribution"] = (
        panel["target_return_contribution"] - panel["gross_return_contribution"]
    )
    panel["gross_implementation_shortfall_contribution_abs"] = panel[
        "gross_implementation_shortfall_contribution"
    ].abs()

    return panel


def run_daily_backtest(
    frame: pd.DataFrame,
    *,
    settlements: pd.DataFrame | None = None,
    close_only: bool = False,
    weight_column: str = "portfolio_weight",
    signal_delay: int = 1,
    fill_timing: str = "close",
    rebalance_frequency: str = "daily",
    rebalance_stagger_column: str | None = None,
    rebalance_stagger_count: int | None = None,
    partial_rebalance_fraction: float = 1.0,
    transaction_cost_bps: float | None = None,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
    commission_bps_column: str | None = None,
    slippage_bps_column: str | None = None,
    liquidity_bucket_column: str | None = None,
    slippage_bps_by_liquidity_bucket: Mapping[str, float] | None = None,
    market_impact_bps_per_turnover: float = 0.0,
    borrow_fee_bps_column: str | None = None,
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
    initial_nav: float = 1.0,
    return_panel: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Run a daily backtest from target weights.

    With ``return_panel=True``, return the daily results and their underlying
    per-symbol panel, including trading and borrow cost contributions and
    the effective rates of variable commission and slippage models.
    With ``close_only=True``, supply positive return-index ``close`` and
    traded ``raw_close`` instead of OHLCV. Volume participation is unavailable.
    For long-only exit settlement, supply nominal ``raw_close`` and terms
    keyed by symbol with first_unquoted, cash, shares and successor.
    """
    signal_delay = _normalize_positive_int(signal_delay, parameter_name="signal_delay")
    fill_timing = _normalize_fill_timing(fill_timing)
    rebalance_frequency = _normalize_rebalance_frequency(rebalance_frequency)
    (
        commission_bps,
        slippage_bps,
        commission_bps_column,
        slippage_bps_column,
        liquidity_bucket_column,
        slippage_bps_by_liquidity_bucket,
        market_impact_bps_per_turnover,
    ) = _resolve_cost_bps(
        transaction_cost_bps=transaction_cost_bps,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        commission_bps_column=commission_bps_column,
        slippage_bps_column=slippage_bps_column,
        liquidity_bucket_column=liquidity_bucket_column,
        slippage_bps_by_liquidity_bucket=slippage_bps_by_liquidity_bucket,
        market_impact_bps_per_turnover=market_impact_bps_per_turnover,
    )
    borrow_fee_bps_column = _normalize_optional_column_name(
        borrow_fee_bps_column,
        parameter_name="borrow_fee_bps_column",
    )
    execution_horizon_periods = _normalize_positive_int(
        execution_horizon_periods,
        parameter_name="execution_horizon_periods",
    )
    max_turnover = _normalize_optional_non_negative_float(
        max_turnover,
        parameter_name="max_turnover",
    )
    turnover_budget = _normalize_optional_non_negative_float(
        turnover_budget,
        parameter_name="turnover_budget",
    )
    turnover_budget_frequency = _normalize_turnover_budget_frequency(
        turnover_budget_frequency
    )
    initial_nav = _normalize_positive_float(initial_nav, parameter_name="initial_nav")

    panel = prepare_daily_backtest_panel(
        frame,
        settlements=settlements,
        close_only=close_only,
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
    if settlements is not None:
        carry_execution_rates(
            panel, commission_bps_column, slippage_bps_column, liquidity_bucket_column, borrow_fee_bps_column,
        )
    _check_execution_inputs(
        frame, weight_column.strip(), commission_bps_column=commission_bps_column,
        slippage_bps_column=slippage_bps_column, liquidity_bucket_column=liquidity_bucket_column,
        borrow_fee_bps_column=borrow_fee_bps_column,
    )
    commission_bps_values = _prepare_cost_bps_values(
        panel,
        column_name=commission_bps_column,
        default_bps=commission_bps,
        parameter_name="commission_bps_column",
        source="daily backtest input",
    )
    slippage_bps_values = _prepare_cost_bps_values(
        panel,
        column_name=slippage_bps_column,
        default_bps=slippage_bps,
        parameter_name="slippage_bps_column",
        source="daily backtest input",
    )
    if liquidity_bucket_column is not None:
        slippage_bps_values = _prepare_liquidity_bucket_slippage_bps_values(
            panel,
            column_name=liquidity_bucket_column,
            slippage_bps_by_bucket=slippage_bps_by_liquidity_bucket,
            source="daily backtest input",
        )
    panel["commission_cost_contribution"] = (
        panel["turnover_contribution"] * commission_bps_values / 10_000.0
    )
    panel["slippage_cost_contribution"] = (
        panel["turnover_contribution"] * slippage_bps_values / 10_000.0
    )
    panel["market_impact_cost_contribution"] = (
        panel["turnover_contribution"]
        * (market_impact_bps_per_turnover * panel["turnover_contribution"])
        / 10_000.0
    )
    panel["trading_cost_contribution"] = (
        panel["commission_cost_contribution"]
        + panel["slippage_cost_contribution"]
        + panel["market_impact_cost_contribution"]
    )
    panel = _attach_borrow_cost_fields(
        panel,
        borrow_fee_bps_column=borrow_fee_bps_column,
        source="daily backtest input",
    )
    panel["transaction_cost_contribution"] = (
        panel["trading_cost_contribution"] + panel["borrow_cost_contribution"]
    )
    daily = (
        panel.groupby("date", sort=True)
        .agg(
            gross_return=("gross_return_contribution", "sum"),
            target_return=("target_return_contribution", "sum"),
            gross_implementation_shortfall=(
                "gross_implementation_shortfall_contribution",
                "sum",
            ),
            gross_implementation_shortfall_abs=(
                "gross_implementation_shortfall_contribution_abs",
                "sum",
            ),
            target_turnover=("target_turnover_contribution", "sum"),
            turnover=("turnover_contribution", "sum"),
            commission_cost=("commission_cost_contribution", "sum"),
            slippage_cost=("slippage_cost_contribution", "sum"),
            market_impact_cost=("market_impact_cost_contribution", "sum"),
            borrow_cost=("borrow_cost_contribution", "sum"),
            gross_exposure=("effective_weight", lambda values: values.abs().sum()),
            short_exposure=("short_exposure", "sum"),
            net_exposure=("effective_weight", "sum"),
            gross_target_exposure=(
                "delayed_target_weight",
                lambda values: values.abs().sum(),
            ),
            target_net_exposure=("delayed_target_weight", "sum"),
            holdings_count=(
                "effective_weight",
                lambda values: int(values.ne(0.0).sum()),
            ),
            target_holdings_count=(
                "delayed_target_weight",
                lambda values: int(values.ne(0.0).sum()),
            ),
            target_effective_weight_gap=("target_effective_weight_gap_abs", "sum"),
            is_base_rebalance_date=("is_base_rebalance_date", "max"),
            is_rebalance_date=("is_rebalance_date", "max"),
            short_availability_limit_applied=(
                "short_availability_limit_applied",
                "max",
            ),
            tradability_limit_applied=("tradability_limit_applied", "max"),
            buy_limit_applied=("buy_limit_applied", "max"),
            sell_limit_applied=("sell_limit_applied", "max"),
            rebalance_stagger_skipped=("rebalance_stagger_skipped", "max"),
            partial_rebalance_applied=("partial_rebalance_applied", "max"),
            execution_horizon_active=("execution_horizon_active", "max"),
            execution_horizon_applied=("execution_horizon_applied", "max"),
            participation_limit_applied=("participation_limit_applied", "max"),
            trade_limit_applied=("trade_limit_applied", "max"),
            trade_clip_applied=("trade_clip_applied", "max"),
            cash_limit_applied=("cash_limit_applied", "max"),
            turnover_limit_applied=("turnover_limit_applied", "max"),
            turnover_budget_period=("turnover_budget_period", "first"),
            turnover_budget_remaining_before=(
                "turnover_budget_remaining_before",
                "first",
            ),
            turnover_budget_remaining_after=(
                "turnover_budget_remaining_after",
                "first",
            ),
            turnover_budget_applied=("turnover_budget_applied", "max"),
        )
        .reset_index()
    )

    daily["transaction_cost"] = (
        daily["commission_cost"]
        + daily["slippage_cost"]
        + daily["market_impact_cost"]
        + daily["borrow_cost"]
    )
    daily["trading_cost"] = (
        daily["commission_cost"]
        + daily["slippage_cost"]
        + daily["market_impact_cost"]
    )
    daily["realized_commission_bps"] = _cost_bps_per_realized_turnover(
        daily["commission_cost"],
        daily["turnover"],
    )
    daily["realized_slippage_bps"] = _cost_bps_per_realized_turnover(
        daily["slippage_cost"],
        daily["turnover"],
    )
    daily["realized_market_impact_bps"] = _cost_bps_per_realized_turnover(
        daily["market_impact_cost"],
        daily["turnover"],
    )
    daily["realized_trading_cost_bps"] = _cost_bps_per_realized_turnover(
        daily["trading_cost"],
        daily["turnover"],
    )
    daily["net_return"] = daily["gross_return"] - daily["transaction_cost"]
    exhausted = ~np.isfinite(daily["net_return"]) | daily["net_return"].le(-1.0)
    if exhausted.any():
        date = daily.loc[exhausted, "date"].iloc[0]
        raise BacktestError(
            f"{date.date()}: net portfolio growth must be finite and positive after costs."
        )
    daily["net_implementation_shortfall"] = (
        daily["target_return"] - daily["net_return"]
    )
    daily["gross_nav"] = initial_nav * (1.0 + daily["gross_return"]).cumprod()
    daily["net_nav"] = initial_nav * (1.0 + daily["net_return"]).cumprod()

    if return_panel:
        # Keep the actual pricing inputs, including rows with no executions.
        if commission_bps_column is not None:
            panel["commission_rate_bps"] = commission_bps_values
        if slippage_bps_column is not None or liquidity_bucket_column is not None:
            panel["slippage_rate_bps"] = slippage_bps_values
        return daily, panel
    return daily


def _cost_bps_per_realized_turnover(
    cost: pd.Series,
    turnover: pd.Series,
) -> pd.Series:
    """Convert realized weight-turnover costs to bps, leaving no-trade days missing."""
    cost_values = cost.astype(float)
    turnover_values = turnover.astype(float)
    realized_bps = pd.Series(np.nan, index=cost.index, dtype="float64")
    valid_turnover = turnover_values.gt(_TURNOVER_LIMIT_TOLERANCE)
    realized_bps.loc[valid_turnover] = (
        cost_values.loc[valid_turnover]
        / turnover_values.loc[valid_turnover]
        * 10_000.0
    )
    return realized_bps


def _session_targets(
    panel: pd.DataFrame, sessions: pd.DatetimeIndex, delay: int,
) -> tuple[pd.Series, pd.Series]:
    """Look up each decision on the portfolio calendar without filling across gaps."""
    decision = panel["date"].map(sessions.to_series().shift(delay))
    keys = pd.MultiIndex.from_frame(panel[["date", "symbol"]])
    requested = pd.MultiIndex.from_arrays([decision, panel["symbol"]])
    weights = panel["target_weight"].set_axis(keys).reindex(requested).set_axis(panel.index)
    return decision.where(weights.notna()), weights.fillna(0.0)


def _prepare_backtest_input(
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


def _normalize_positive_int(value: int, *, parameter_name: str) -> int:
    """Validate positive integer parameters."""
    return _common_positive_int(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def _normalize_non_negative_float(value: float, *, parameter_name: str) -> float:
    """Validate non-negative float parameters."""
    return _common_non_negative_float(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def _normalize_positive_float(value: float, *, parameter_name: str) -> float:
    """Validate strictly positive float parameters."""
    return _common_positive_float(
        value,
        parameter_name=parameter_name,
        error_factory=BacktestError,
    )


def _normalize_optional_non_negative_float(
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
    rate = _normalize_non_negative_float(value, parameter_name=parameter_name)
    if rate > 1.0:
        raise BacktestError(f"{parameter_name} must be a float in [0.0, 1.0].")
    return rate


def _normalize_partial_rebalance_fraction(
    value: float,
    *,
    parameter_name: str,
) -> float:
    """Validate partial rebalance fractions constrained to (0.0, 1.0]."""
    if isinstance(value, bool):
        raise BacktestError(f"{parameter_name} must be a float in (0.0, 1.0].")
    fraction = _normalize_positive_float(value, parameter_name=parameter_name)
    if fraction > 1.0:
        raise BacktestError(f"{parameter_name} must be a float in (0.0, 1.0].")
    return fraction


def _normalize_optional_column_name(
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


def _resolve_participation_inputs(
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
        _normalize_positive_float(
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


def _resolve_rebalance_stagger_inputs(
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
    count = _normalize_positive_int(
        rebalance_stagger_count,
        parameter_name="rebalance_stagger_count",
    )
    if count < 2:
        raise BacktestError("rebalance_stagger_count must be at least 2.")
    return count


def _normalize_rebalance_frequency(value: str) -> str:
    """Validate supported rebalance schedule choices."""
    return _common_choice_string(
        value,
        parameter_name="rebalance_frequency",
        choices={"daily", "weekly", "monthly"},
        error_factory=BacktestError,
    )


def _normalize_turnover_budget_frequency(value: str) -> str:
    """Validate supported turnover budget period choices."""
    return _common_choice_string(
        value,
        parameter_name="turnover_budget_frequency",
        choices=_TURNOVER_BUDGET_FREQUENCIES,
        error_factory=BacktestError,
    )


def _normalize_fill_timing(value: str) -> str:
    """Validate supported daily close-to-close fill timing choices."""
    return _common_choice_string(
        value,
        parameter_name="fill_timing",
        choices={"close", "next_close"},
        error_factory=BacktestError,
    )


def _fill_delay_periods(fill_timing: str) -> int:
    """Map close-to-close fill timing labels to extra target delay periods."""
    if fill_timing == "close":
        return 0
    if fill_timing == "next_close":
        return 1
    raise BacktestError(f"Unsupported fill_timing: {fill_timing}.")


def _resolve_cost_bps(
    *,
    transaction_cost_bps: float | None,
    commission_bps: float,
    slippage_bps: float,
    commission_bps_column: str | None,
    slippage_bps_column: str | None,
    liquidity_bucket_column: str | None,
    slippage_bps_by_liquidity_bucket: Mapping[str, float] | None,
    market_impact_bps_per_turnover: float,
) -> tuple[
    float,
    float,
    str | None,
    str | None,
    str | None,
    dict[str, float] | None,
    float,
]:
    """Resolve legacy and split transaction cost inputs."""
    commission_bps_column = _normalize_optional_column_name(
        commission_bps_column,
        parameter_name="commission_bps_column",
    )
    slippage_bps_column = _normalize_optional_column_name(
        slippage_bps_column,
        parameter_name="slippage_bps_column",
    )
    liquidity_bucket_column = _normalize_optional_column_name(
        liquidity_bucket_column,
        parameter_name="liquidity_bucket_column",
    )
    slippage_bps_by_liquidity_bucket = (
        _normalize_slippage_bps_by_liquidity_bucket(
            slippage_bps_by_liquidity_bucket,
        )
    )
    commission_bps = _normalize_non_negative_float(
        commission_bps,
        parameter_name="commission_bps",
    )
    slippage_bps = _normalize_non_negative_float(
        slippage_bps,
        parameter_name="slippage_bps",
    )
    market_impact_bps_per_turnover = _normalize_non_negative_float(
        market_impact_bps_per_turnover,
        parameter_name="market_impact_bps_per_turnover",
    )

    if transaction_cost_bps is not None:
        if (
            commission_bps != 0.0
            or slippage_bps != 0.0
            or commission_bps_column is not None
            or slippage_bps_column is not None
            or liquidity_bucket_column is not None
            or slippage_bps_by_liquidity_bucket is not None
            or market_impact_bps_per_turnover != 0.0
        ):
            raise BacktestError(
                "transaction_cost_bps cannot be combined with commission_bps, "
                "slippage_bps, commission_bps_column, slippage_bps_column, "
                "liquidity_bucket_column, slippage_bps_by_liquidity_bucket, "
                "or market_impact_bps_per_turnover."
            )
        return (
            _normalize_non_negative_float(
                transaction_cost_bps,
                parameter_name="transaction_cost_bps",
            ),
            0.0,
            None,
            None,
            None,
            None,
            0.0,
        )

    if commission_bps_column is not None and commission_bps != 0.0:
        raise BacktestError(
            "commission_bps cannot be combined with commission_bps_column."
        )
    if slippage_bps_column is not None and slippage_bps != 0.0:
        raise BacktestError(
            "slippage_bps cannot be combined with slippage_bps_column."
        )
    if (liquidity_bucket_column is None) != (
        slippage_bps_by_liquidity_bucket is None
    ):
        raise BacktestError(
            "liquidity_bucket_column and slippage_bps_by_liquidity_bucket "
            "must be configured together."
        )
    if liquidity_bucket_column is not None and (
        slippage_bps != 0.0 or slippage_bps_column is not None
    ):
        raise BacktestError(
            "liquidity-bucket slippage cannot be combined with slippage_bps "
            "or slippage_bps_column."
        )

    return (
        commission_bps,
        slippage_bps,
        commission_bps_column,
        slippage_bps_column,
        liquidity_bucket_column,
        slippage_bps_by_liquidity_bucket,
        market_impact_bps_per_turnover,
    )


def _normalize_slippage_bps_by_liquidity_bucket(
    values: Mapping[str, float] | None,
) -> dict[str, float] | None:
    """Validate explicit liquidity-bucket slippage bps settings."""
    if values is None:
        return None
    if not isinstance(values, Mapping) or not values:
        raise BacktestError(
            "slippage_bps_by_liquidity_bucket must be a non-empty mapping."
        )

    normalized: dict[str, float] = {}
    for raw_bucket, raw_bps in values.items():
        bucket = _common_non_empty_string(
            raw_bucket,
            parameter_name="slippage_bps_by_liquidity_bucket key",
            error_factory=BacktestError,
        )
        if bucket in normalized:
            raise BacktestError(
                "slippage_bps_by_liquidity_bucket contains duplicate "
                f"bucket '{bucket}'."
            )
        normalized[bucket] = _normalize_non_negative_float(
            raw_bps,
            parameter_name=f"slippage_bps_by_liquidity_bucket.{bucket}",
        )
    return normalized


def _prepare_cost_bps_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    default_bps: float,
    parameter_name: str,
    source: str,
) -> pd.Series:
    """Return scalar or row-level bps values for a transaction-cost component."""
    if column_name is None:
        return pd.Series(default_bps, index=panel.index, dtype="float64")
    if column_name not in panel.columns:
        raise BacktestError(f"{source} is missing {parameter_name} '{column_name}'.")

    parsed = pd.to_numeric(panel[column_name], errors="coerce")
    invalid_values = (
        parsed.isna()
        | (parsed < 0.0)
        | (parsed == float("inf"))
        | (parsed == float("-inf"))
    )
    if invalid_values.any():
        raise BacktestError(
            f"{source} contains missing, invalid, or negative values in "
            f"{parameter_name} '{column_name}'."
        )
    return parsed.astype(float)


def _prepare_liquidity_bucket_slippage_bps_values(
    panel: pd.DataFrame,
    *,
    column_name: str,
    slippage_bps_by_bucket: Mapping[str, float] | None,
    source: str,
) -> pd.Series:
    """Return slippage bps from explicit row-level liquidity bucket labels."""
    if slippage_bps_by_bucket is None:
        raise BacktestError(
            "slippage_bps_by_liquidity_bucket is required when "
            "liquidity_bucket_column is set."
        )
    if column_name not in panel.columns:
        raise BacktestError(
            f"{source} is missing liquidity_bucket_column '{column_name}'."
        )

    parsed: list[float] = []
    for value in panel[column_name].tolist():
        if pd.isna(value):
            raise BacktestError(
                f"{source} contains missing values in "
                f"liquidity_bucket_column '{column_name}'."
            )
        bucket = str(value).strip()
        if not bucket:
            raise BacktestError(
                f"{source} contains empty values in "
                f"liquidity_bucket_column '{column_name}'."
            )
        if bucket not in slippage_bps_by_bucket:
            raise BacktestError(
                f"{source} contains unmapped liquidity bucket '{bucket}' in "
                f"liquidity_bucket_column '{column_name}'."
            )
        parsed.append(float(slippage_bps_by_bucket[bucket]))
    return pd.Series(parsed, index=panel.index, dtype="float64")


def _prepare_shortable_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    source: str,
) -> pd.Series:
    """Return strict row-level flags for whether short targets are allowed."""
    return _prepare_bool_values(
        panel,
        column_name=column_name,
        parameter_name="shortable_column",
        source=source,
        default=True,
    )


def _prepare_tradable_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    source: str,
) -> pd.Series:
    """Return strict row-level flags for whether trades can execute."""
    return _prepare_bool_values(
        panel,
        column_name=column_name,
        parameter_name="tradable_column",
        source=source,
        default=True,
    )


def _prepare_can_buy_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    source: str,
) -> pd.Series:
    """Return strict row-level flags for whether positive trades are allowed."""
    return _prepare_bool_values(
        panel,
        column_name=column_name,
        parameter_name="can_buy_column",
        source=source,
        default=True,
    )


def _prepare_can_sell_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    source: str,
) -> pd.Series:
    """Return strict row-level flags for whether negative trades are allowed."""
    return _prepare_bool_values(
        panel,
        column_name=column_name,
        parameter_name="can_sell_column",
        source=source,
        default=True,
    )


def _prepare_rebalance_stagger_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    rebalance_stagger_count: int,
    source: str,
) -> pd.Series:
    """Return explicit zero-based stagger buckets for row-level rebalancing."""
    if column_name is None:
        return pd.Series(0, index=panel.index, dtype="int64")
    if column_name not in panel.columns:
        raise BacktestError(
            f"{source} is missing rebalance_stagger_column '{column_name}'."
        )

    parsed = pd.to_numeric(panel[column_name], errors="coerce")
    finite = np.isfinite(parsed)
    integer_like = parsed.mod(1).eq(0)
    invalid_values = (
        parsed.isna()
        | ~finite
        | ~integer_like
        | parsed.lt(0)
        | parsed.ge(rebalance_stagger_count)
    )
    if invalid_values.any():
        upper = rebalance_stagger_count - 1
        raise BacktestError(
            f"{source} contains missing or invalid values in "
            f"rebalance_stagger_column '{column_name}'; expected integers "
            f"from 0 to {upper}."
        )
    return parsed.astype("int64")


def _prepare_bool_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    parameter_name: str,
    source: str,
    default: bool,
) -> pd.Series:
    """Return strict row-level boolean values for optional execution flags."""
    if column_name is None:
        return pd.Series(default, index=panel.index, dtype="bool")
    if column_name not in panel.columns:
        raise BacktestError(f"{source} is missing {parameter_name} '{column_name}'.")

    parsed: list[bool] = []
    for value in panel[column_name].tolist():
        if pd.isna(value):
            raise BacktestError(
                f"{source} contains missing boolean values in "
                f"{parameter_name} '{column_name}'."
            )
        if isinstance(value, (bool, np.bool_)):
            parsed.append(bool(value))
            continue
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            if value in {0, 1}:
                parsed.append(bool(value))
                continue
        if isinstance(value, (float, np.floating)):
            if np.isfinite(value) and value in {0.0, 1.0}:
                parsed.append(bool(int(value)))
                continue
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1"}:
                parsed.append(True)
                continue
            if normalized in {"false", "0"}:
                parsed.append(False)
                continue
        raise BacktestError(
            f"{source} contains invalid boolean values in "
            f"{parameter_name} '{column_name}'; expected bool/0/1/true/false."
        )
    return pd.Series(parsed, index=panel.index, dtype="bool")


def _attach_borrow_cost_fields(
    panel: pd.DataFrame,
    *,
    borrow_fee_bps_column: str | None,
    source: str,
) -> pd.DataFrame:
    """Attach explicit annualized short borrow fee diagnostics to a panel."""
    borrow_fee_bps_column = _normalize_optional_column_name(
        borrow_fee_bps_column,
        parameter_name="borrow_fee_bps_column",
    )
    borrow_fee_bps_values = _prepare_cost_bps_values(
        panel,
        column_name=borrow_fee_bps_column,
        default_bps=0.0,
        parameter_name="borrow_fee_bps_column",
        source=source,
    )
    enriched = panel.copy()
    enriched["borrow_fee_bps"] = borrow_fee_bps_values.to_numpy()
    enriched["short_exposure"] = enriched["effective_weight"].clip(upper=0.0).abs()
    enriched["borrow_cost_contribution"] = (
        enriched["short_exposure"]
        * borrow_fee_bps_values
        / 10_000.0
        / _BORROW_COST_TRADING_DAYS_PER_YEAR
    )
    return enriched


def _prepare_participation_trade_weight_limit(
    panel: pd.DataFrame,
    *,
    consecutive: pd.Series,
    use_nominal: bool,
    max_participation_rate: float | None,
    participation_notional: float | None,
) -> pd.Series:
    """Limit trades using dollar volume known at the start of the return interval."""
    if max_participation_rate is None:
        return pd.Series(float("inf"), index=panel.index, dtype="float64")
    if participation_notional is None:
        raise BacktestError(
            "participation_notional is required when max_participation_rate is set."
        )
    close_column, volume_column = as_traded_columns(panel)
    if use_nominal:
        # Settlement quotes can carry a rebased return index in close.
        # Volume and price must refer to the same as-traded share units.
        close_column = "raw_close"
        observed = panel.loc[~panel.is_settlement, close_column]
        values = parse_numeric_series(
            observed, column_name=close_column, source="participation input",
            error_factory=BacktestError, require_finite=True, allow_missing=False,
        )
        if values.le(0).any():
            raise BacktestError("Participation requires a positive as-traded close.")
    dollar_volume = panel[close_column].astype(float) * panel[volume_column]
    prior_dollar_volume = dollar_volume.groupby(panel["symbol"], sort=False).shift(1)
    prior_dollar_volume = prior_dollar_volume.where(consecutive, 0.0)
    return prior_dollar_volume * max_participation_rate / participation_notional


def _prepare_max_trade_weight_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    source: str,
) -> pd.Series:
    """Return explicit row-level absolute trade-weight limits."""
    if column_name is None:
        return pd.Series(float("inf"), index=panel.index, dtype="float64")
    if column_name not in panel.columns:
        raise BacktestError(
            f"{source} is missing max_trade_weight_column '{column_name}'."
        )

    parsed = pd.to_numeric(panel[column_name], errors="coerce")
    invalid_values = (
        parsed.isna()
        | (parsed < 0.0)
        | (parsed == float("inf"))
        | (parsed == float("-inf"))
    )
    if invalid_values.any():
        raise BacktestError(
            f"{source} contains missing, invalid, or negative values in "
            f"max_trade_weight_column '{column_name}'."
        )
    return parsed.astype(float)


def _build_rebalance_date_lookup(
    dates: pd.Series,
    *,
    rebalance_frequency: str,
) -> dict[pd.Timestamp, bool]:
    """Map each unique date to whether it is a rebalance date."""
    unique_dates = pd.Series(pd.Index(dates).unique()).sort_values().reset_index(drop=True)
    if rebalance_frequency == "daily":
        return {pd.Timestamp(date): True for date in unique_dates}

    if rebalance_frequency == "weekly":
        grouped = unique_dates.groupby(unique_dates.dt.to_period("W-SUN"), sort=False)
    else:
        grouped = unique_dates.groupby(unique_dates.dt.to_period("M"), sort=False)

    rebalance_dates = {pd.Timestamp(group.iloc[0]) for _, group in grouped}
    return {pd.Timestamp(date): pd.Timestamp(date) in rebalance_dates for date in unique_dates}


def _build_active_rebalance_stagger_lookup(
    rebalance_dates: Mapping[pd.Timestamp, bool],
    *,
    rebalance_stagger_count: int,
) -> dict[pd.Timestamp, int]:
    """Map each date to the active stagger bucket, or -1 on non-rebalance dates."""
    active_buckets: dict[pd.Timestamp, int] = {}
    rebalance_ordinal = 0
    for date in sorted(rebalance_dates):
        if rebalance_dates[date]:
            active_buckets[pd.Timestamp(date)] = (
                rebalance_ordinal % rebalance_stagger_count
            )
            rebalance_ordinal += 1
        else:
            active_buckets[pd.Timestamp(date)] = -1
    return active_buckets


def _turnover_budget_period_key(date: pd.Timestamp, *, frequency: str) -> str:
    """Return the state key for a configured turnover budget period."""
    if frequency == "all":
        return "all"
    if frequency == "annual":
        return str(date.to_period("Y"))
    return str(date.to_period("M"))


def _apply_trade_weight_limit(
    previous_weight: pd.Series,
    delayed_target_weight: pd.Series,
    *,
    max_trade_weight: pd.Series,
    allow_rebalance: bool,
) -> tuple[pd.Series, pd.Series]:
    """Move toward target weights subject to per-row absolute trade limits."""
    trade_limit_applied = pd.Series(False, index=previous_weight.index, dtype="bool")
    if not allow_rebalance:
        return previous_weight.copy(), trade_limit_applied

    desired_trade = delayed_target_weight - previous_weight
    trade_limit_applied = desired_trade.abs().gt(max_trade_weight)
    limited_trade = desired_trade.clip(
        lower=-max_trade_weight,
        upper=max_trade_weight,
    )
    return previous_weight + limited_trade, trade_limit_applied


def _apply_min_trade_weight_clip(
    previous_weight: pd.Series,
    target_weight: pd.Series,
    *,
    min_trade_weight: float | None,
    allow_rebalance: bool,
) -> tuple[pd.Series, pd.Series]:
    """Drop nonzero trade-weight changes below the minimum execution threshold."""
    trade_clip_applied = pd.Series(False, index=previous_weight.index, dtype="bool")
    if not allow_rebalance or min_trade_weight is None or min_trade_weight == 0.0:
        return target_weight.copy(), trade_clip_applied

    desired_trade = target_weight - previous_weight
    trade_clip_applied = desired_trade.abs().lt(min_trade_weight) & desired_trade.ne(
        0.0
    )
    clipped_trade = desired_trade.mask(trade_clip_applied, 0.0)
    return previous_weight + clipped_trade, trade_clip_applied


def _apply_cash_limit(
    previous_weight: pd.Series,
    proposed_weight: pd.Series,
    *,
    delayed_target_weight: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Fund long-only buys from unallocated weight and executable sales."""
    unchanged = pd.Series(False, index=previous_weight.index, dtype="bool")
    # Only today's delayed target can authorize leverage. Signed books have
    # separate short/borrow rules and a buy may be a required short cover.
    ceiling = max(1.0, float(delayed_target_weight.sum()))
    if (
        proposed_weight.sum() <= ceiling + _TURNOVER_LIMIT_TOLERANCE
        or previous_weight.lt(0).any()
        or proposed_weight.lt(0).any()
        or delayed_target_weight.lt(0).any()
    ):
        return proposed_weight, unchanged

    trades = proposed_weight - previous_weight
    buys = trades.gt(0)
    if not buys.any():
        return proposed_weight, unchanged

    # Keep frozen holdings and sells intact. Subsequent turnover limits
    # scale the entire funded trade vector, including the proceeds it uses.
    after_sales = previous_weight.where(buys, proposed_weight)
    available = ceiling - float(after_sales.sum())
    if available <= _TURNOVER_LIMIT_TOLERANCE:
        # Rounding a fully invested book must not create a position or a fee.
        return after_sales, buys
    scale = available / float(trades[buys].sum())
    return proposed_weight.where(~buys, previous_weight + trades * scale), buys


def _apply_turnover_limit(
    previous_weight: pd.Series,
    delayed_target_weight: pd.Series,
    *,
    max_turnover: float | None,
    allow_rebalance: bool,
) -> tuple[pd.Series, bool]:
    """Move toward target weights subject to rebalance schedule and turnover limit."""
    if not allow_rebalance:
        return previous_weight.copy(), False

    desired_trade = delayed_target_weight - previous_weight
    desired_turnover = float(desired_trade.abs().sum())
    if (
        max_turnover is None
        or desired_turnover <= _TURNOVER_LIMIT_TOLERANCE
        or desired_turnover <= max_turnover + _TURNOVER_LIMIT_TOLERANCE
    ):
        return delayed_target_weight.copy(), False

    scaling = max_turnover / desired_turnover
    executed_weight = previous_weight + desired_trade * scaling
    return executed_weight, True
