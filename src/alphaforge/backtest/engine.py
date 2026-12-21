"""Conservative daily backtesting utilities."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from alphaforge.backtest.settlements import (
    SETTLEMENT_FIELDS,
    Delivery,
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
    rebalance_dates = _build_rebalance_date_lookup(
        panel["date"], rebalance_frequency=rebalance_frequency,
    )
    active_buckets = _build_active_rebalance_stagger_lookup(
        rebalance_dates, rebalance_stagger_count=rebalance_stagger_count,
    )
    _execute_sessions(
        panel, sessions, deliveries,
        execution_delay=execution_delay,
        base_rebalance=panel["date"].map(rebalance_dates).astype(bool),
        active_bucket=panel["date"].map(active_buckets).fillna(-1).astype("int64"),
        partial_rebalance_fraction=partial_rebalance_fraction,
        execution_horizon_periods=execution_horizon_periods,
        min_trade_weight=min_trade_weight,
        max_turnover=max_turnover,
        turnover_budget=turnover_budget,
        turnover_budget_frequency=turnover_budget_frequency,
    )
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


class _SessionIndex:
    """Locate quotes without assuming a rectangular panel or contiguous days."""

    def __init__(self, panel: pd.DataFrame, sessions: pd.DatetimeIndex, delay: int) -> None:
        self.sessions = sessions
        self.delay = delay
        # Within each day keep the validated row order, including appended exits.
        self.rows = panel.groupby("date", sort=False).indices
        self.codes, self.names = pd.factorize(panel["symbol"], sort=False)
        self.nonzero = panel["target_weight"].ne(0).to_numpy(dtype=bool)
        self.retired = np.zeros(len(self.names), dtype=bool)
        self.last_quote = np.full(len(self.names), -1, dtype=np.intp)

    def _names(self, codes: np.ndarray) -> str:
        return ", ".join(sorted(self.names.take(codes)))

    def advance(
        self, index: int, held: np.ndarray, remaining: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Require both interval endpoints, even for a new order from cash."""
        date = self.sessions[index]
        rows = self.rows[date]
        symbols = self.codes[rows]
        if index >= self.delay:
            decision = self.sessions[index - self.delay]
            original = self.rows[decision]
            required = self.codes[original[self.nonzero[original]]]
            required = required[~self.retired[required]]
            missing_previous = required[self.last_quote[required] != index - 1]

        self.last_quote[symbols] = index
        if index and len(rows) < len(self.names):
            # Every holding or pending plan had a row on the preceding day.
            previous = self.codes[self.rows[self.sessions[index - 1]]]
            absent = previous[self.last_quote[previous] != index]
            missing = absent[held[absent] != 0.0]
            if missing.size:
                raise BacktestError(
                    f"{date.date()}: missing prices for held symbols: {self._names(missing)}."
                )
            missing = absent[remaining[absent] > 0]
            if missing.size:
                raise BacktestError(
                    f"{date.date()}: missing prices for pending trades: {self._names(missing)}."
                )
        if index >= self.delay:
            missing = required[self.last_quote[required] != index]
            if missing.size:
                raise BacktestError(
                    f"{date.date()}: missing prices for targets from {decision.date()}: "
                    f"{self._names(missing)}."
                )
            if missing_previous.size:
                raise BacktestError(
                    f"{date.date()}: missing previous session prices "
                    f"({self.sessions[index - 1].date()}) for targets from {decision.date()}: "
                    f"{self._names(missing_previous)}."
                )
        return rows, symbols


class _ExecutionTrace:
    """Per-row buffers in the original panel order, separate from symbol state."""

    def __init__(self, delayed: pd.Series) -> None:
        size = len(delayed)

        def target_column() -> np.ndarray | pd.Series:
            # The old diagnostics inherited the delayed input's dtype. Keep
            # pandas' checked assignment for nonstandard and nullable dtypes.
            if delayed.dtype == np.dtype("float64"):
                return np.empty(size)
            return delayed.copy()

        self.short_target = target_column()
        self.tradable_target = target_column()
        self.direction_target = target_column()
        self.partial_target = target_column()
        self.horizon_target = target_column()
        self.previous = np.empty(size)
        self.executed = np.empty(size)
        self.closing = np.empty(size)
        self.gross = np.empty(size)
        self.horizon = np.zeros(size, dtype=np.int64)
        self.short_blocked = np.zeros(size, dtype=bool)
        self.frozen = np.zeros(size, dtype=bool)
        self.buy_blocked = np.zeros(size, dtype=bool)
        self.sell_blocked = np.zeros(size, dtype=bool)
        self.partial_applied = np.zeros(size, dtype=bool)
        self.horizon_applied = np.zeros(size, dtype=bool)
        self.participation_limited = np.zeros(size, dtype=bool)
        self.trade_limited = np.zeros(size, dtype=bool)
        self.clipped = np.zeros(size, dtype=bool)
        self.cash_limited = np.zeros(size, dtype=bool)
        self.turnover_limited = np.zeros(size, dtype=bool)
        self.budget_period = np.full(size, "", dtype=object)
        self.budget_before = np.full(size, np.nan)
        self.budget_after = np.full(size, np.nan)
        self.budget_limited = np.zeros(size, dtype=bool)

    def attach(
        self, panel: pd.DataFrame, targets: np.ndarray, base_rebalance: pd.Series,
        active_bucket: pd.Series, rebalance: pd.Series, execution_horizon_periods: int,
    ) -> None:
        """Attach completed columns in public schema order. No buffer changes after this."""
        panel["short_constrained_target_weight"] = pd.Series(self.short_target, copy=False)
        panel["tradability_constrained_target_weight"] = pd.Series(self.tradable_target, copy=False)
        panel["direction_constrained_target_weight"] = pd.Series(self.direction_target, copy=False)
        panel["partial_rebalance_target_weight"] = pd.Series(self.partial_target, copy=False)
        panel["is_base_rebalance_date"] = base_rebalance
        panel["active_rebalance_stagger_bucket"] = active_bucket
        panel["is_rebalance_date"] = rebalance
        panel["previous_effective_weight"] = pd.Series(self.previous, copy=False)
        panel["executed_weight"] = pd.Series(self.executed, copy=False)
        panel["effective_weight"] = panel["executed_weight"]
        panel["post_return_weight"] = pd.Series(self.closing, copy=False)
        panel["gross_return_contribution"] = pd.Series(self.gross, copy=False)
        panel["desired_weight_change"] = targets - self.previous
        panel["weight_change"] = self.executed - self.previous
        panel["target_turnover_contribution"] = panel["desired_weight_change"].abs()
        panel["turnover_contribution"] = panel["weight_change"].abs()
        panel["target_effective_weight_gap"] = targets - self.executed
        panel["target_effective_weight_gap_abs"] = panel["target_effective_weight_gap"].abs()
        panel["short_availability_limit_applied"] = self.short_blocked
        panel["tradability_limit_applied"] = self.frozen
        panel["buy_limit_applied"] = self.buy_blocked
        panel["sell_limit_applied"] = self.sell_blocked
        panel["rebalance_stagger_skipped"] = base_rebalance & ~rebalance & (targets != self.previous)
        panel["partial_rebalance_applied"] = self.partial_applied
        panel["execution_horizon_periods"] = execution_horizon_periods
        panel["execution_horizon_remaining_periods"] = pd.Series(self.horizon, copy=False)
        panel["execution_horizon_target_weight"] = pd.Series(self.horizon_target, copy=False)
        panel["execution_horizon_active"] = self.horizon > 0
        panel["execution_horizon_applied"] = self.horizon_applied
        panel["participation_limit_applied"] = self.participation_limited
        panel["trade_limit_applied"] = self.trade_limited
        panel["trade_clip_applied"] = self.clipped
        panel["cash_limit_applied"] = self.cash_limited
        panel["turnover_limit_applied"] = self.turnover_limited
        panel["turnover_budget_period"] = self.budget_period
        panel["turnover_budget_remaining_before"] = pd.Series(self.budget_before, copy=False)
        panel["turnover_budget_remaining_after"] = pd.Series(self.budget_after, copy=False)
        panel["turnover_budget_applied"] = self.budget_limited


def _execute_sessions(
    panel: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    deliveries: dict[pd.Timestamp, list[Delivery]],
    *,
    execution_delay: int,
    base_rebalance: pd.Series,
    active_bucket: pd.Series,
    partial_rebalance_fraction: float,
    execution_horizon_periods: int,
    min_trade_weight: float | None,
    max_turnover: float | None,
    turnover_budget: float | None,
    turnover_budget_frequency: str,
) -> None:
    """Carry symbol state through time and write the execution columns once."""
    quotes = _SessionIndex(panel, sessions, execution_delay)
    held = np.zeros(len(quotes.names))
    pending = np.zeros_like(held)
    remaining = np.zeros(len(held), dtype=np.int64)
    budgets: dict[str, float] = {}

    rebalance = base_rebalance & panel["rebalance_stagger_bucket"].eq(active_bucket)
    scheduled = rebalance.to_numpy(dtype=bool)
    targets = panel["delayed_target_weight"].to_numpy(dtype=float)
    returns = panel["asset_return"].fillna(0.0).to_numpy()
    shortable = panel["is_shortable"].to_numpy(dtype=bool)
    tradable = panel["is_tradable"].to_numpy(dtype=bool)
    buyable = panel["is_buyable"].to_numpy(dtype=bool)
    sellable = panel["is_sellable"].to_numpy(dtype=bool)
    participation = panel["participation_trade_weight_limit"].to_numpy(dtype=float)
    trade_limit = panel["max_trade_weight"].to_numpy(dtype=float)

    trace = _ExecutionTrace(panel["delayed_target_weight"])
    for index, date in enumerate(sessions):
        rows, symbols = quotes.advance(index, held, remaining)
        previous = held[symbols]
        target = targets[rows]
        trace.previous[rows] = previous

        # A scheduled rebalance replaces the old plan. Otherwise only a pending
        # order may trade, and today's restrictions can block its installment.
        reset = scheduled[rows]
        continuing = ~reset & (remaining[symbols] > 0)
        active = reset | continuing
        requested = np.where(reset, target, np.where(continuing, pending[symbols], previous))
        short_blocked = active & (requested < 0.0) & ~shortable[rows]
        allowed = np.where(short_blocked, 0.0, requested)
        trace.short_blocked[rows] = short_blocked
        trace.short_target[rows] = allowed

        blocked = active & ~tradable[rows] & (allowed != previous)
        tradable_target = np.where(blocked, previous, allowed)
        trace.frozen[rows] = blocked
        trace.tradable_target[rows] = tradable_target

        buy_blocked = active & (tradable_target > previous) & ~buyable[rows]
        sell_blocked = active & (tradable_target < previous) & ~sellable[rows]
        directed = np.where(buy_blocked | sell_blocked, previous, tradable_target)
        trace.buy_blocked[rows] = buy_blocked
        trace.sell_blocked[rows] = sell_blocked
        trace.direction_target[rows] = directed
        partial = directed
        if partial_rebalance_fraction < 1.0:
            trace.partial_applied[rows] = reset & (directed != previous)
            partial = np.where(
                reset, previous + (directed - previous) * partial_rebalance_fraction, directed,
            )
        trace.partial_target[rows] = partial

        step = partial
        if execution_horizon_periods > 1:
            plan = np.where(continuing, requested, partial)
            has_plan = active & (np.abs(plan - previous) > _TURNOVER_LIMIT_TOLERANCE)
            periods = np.where(reset, execution_horizon_periods, remaining[symbols])
            periods = np.where(has_plan, periods, 0)
            trace.horizon[rows] = periods
            gap = partial - previous
            trace.horizon_applied[rows] = (
                (periods > 1) & (np.abs(gap) > _TURNOVER_LIMIT_TOLERANCE)
            )
            step = np.where(active, previous + gap / np.maximum(periods, 1), previous)
        trace.horizon_target[rows] = step

        weights = previous
        if active.any():
            trade = step - previous
            limit = trade_limit[rows]
            capacity = participation[rows]
            trade_size = np.abs(trade)
            trace.participation_limited[rows] = active & (trade_size > capacity) & (capacity <= limit)
            trace.trade_limited[rows] = trade_size > limit
            weights = previous + np.clip(trade, -limit, limit)
            if min_trade_weight:
                limited = weights - previous
                clip = (np.abs(limited) < min_trade_weight) & (limited != 0.0)
                trace.clipped[rows] = clip
                weights = previous + np.where(clip, 0.0, limited)
            weights, cash_limit = _apply_cash_limit(previous, weights, target)
            trace.cash_limited[rows] = cash_limit
            weights, capped = _apply_turnover_limit(previous, weights, max_turnover)
            trace.turnover_limited[rows] = capped

        if turnover_budget is not None:
            period = _turnover_budget_period_key(date, frequency=turnover_budget_frequency)
            before = budgets.get(period, turnover_budget)
            weights, capped = _apply_turnover_limit(previous, weights, before)
            after = before - float(np.abs(weights - previous).sum())
            budgets[period] = after if after > _TURNOVER_LIMIT_TOLERANCE else 0.0
            trace.budget_period[rows] = period
            trace.budget_before[rows] = before
            trace.budget_after[rows] = budgets[period]
            trace.budget_limited[rows] = capped

        trace.executed[rows] = weights
        asset_returns = returns[rows]
        contributions = weights * asset_returns
        gross_growth = 1.0 + contributions.sum()
        if not np.isfinite(gross_growth) or gross_growth <= 0.0:
            raise BacktestError(
                f"{date.date()}: gross portfolio growth must be finite and positive "
                "to carry positions forward."
            )
        # Divide first to preserve exact weights when asset and book growth match.
        trace.gross[rows] = contributions
        trace.closing[rows] = weights * ((1.0 + asset_returns) / gross_growth)
        if execution_horizon_periods > 1:
            unfinished = (periods > 1) & (np.abs(plan - weights) > _TURNOVER_LIMIT_TOLERANCE)
            pending[symbols] = np.where(unfinished, plan, 0.0)
            remaining[symbols] = np.where(unfinished, periods - 1, 0)

        if date in deliveries:
            deliver(
                panel, deliveries[date], gross_growth, executed=trace.executed, closing=trace.closing,
                codes=quotes.codes, targets=pending, remaining=remaining,
            )
            for event in deliveries[date]:
                quotes.retired[quotes.codes[event.row]] = True
        # Only nonzero positions carry. Keep a signed zero on the closing
        # mark, but reopen a flat symbol at +0.0 as in an empty portfolio.
        marked = trace.closing[rows]
        held[symbols] = np.where(marked != 0.0, marked, 0.0)

    trace.attach(panel, targets, base_rebalance, active_bucket, rebalance, execution_horizon_periods)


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
    # Add new columns without duplicating the entire execution history.
    enriched = panel.copy(deep=False)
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


def _apply_cash_limit(
    previous: np.ndarray, proposed: np.ndarray, target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fund long-only buys from unallocated weight and executable sales."""
    # Only today's delayed target can authorize leverage. Signed books have
    # separate short/borrow rules and a buy may be a required short cover.
    ceiling = max(1.0, float(target.sum()))
    if (
        proposed.sum() <= ceiling + _TURNOVER_LIMIT_TOLERANCE
        or (previous < 0).any()
        or (proposed < 0).any()
        or (target < 0).any()
    ):
        return proposed, np.zeros(len(previous), dtype=bool)

    trades = proposed - previous
    buys = trades > 0
    if not buys.any():
        return proposed, buys

    # Keep frozen holdings and sells intact. Subsequent turnover limits
    # scale the entire funded trade vector, including the proceeds it uses.
    after_sales = np.where(buys, previous, proposed)
    available = ceiling - float(after_sales.sum())
    if available <= _TURNOVER_LIMIT_TOLERANCE:
        # Rounding a fully invested book must not create a position or a fee.
        return after_sales, buys
    scale = available / float(trades[buys].sum())
    return np.where(buys, previous + trades * scale, proposed), buys


def _apply_turnover_limit(
    previous: np.ndarray, proposed: np.ndarray, limit: float | None,
) -> tuple[np.ndarray, bool]:
    """Scale the funded trades together when a session or period cap binds."""
    if limit is None:
        return proposed, False
    trade = proposed - previous
    turnover = float(np.abs(trade).sum())
    if turnover <= limit + _TURNOVER_LIMIT_TOLERANCE:
        return proposed, False
    return previous + trade * (limit / turnover), True
