"""Sequential trading, marked inventory and pending plans across sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.backtest.constraints import TURNOVER_LIMIT_TOLERANCE, apply_cash_limit, apply_turnover_limit
from alphaforge.backtest.schedule import turnover_budget_period_key
from alphaforge.backtest.settlements import Delivery, deliver
from alphaforge.backtest.validation import BacktestError


def classify_trade_side(trade_weight: pd.Series) -> pd.Series:
    """Classify signed weight trades into simple side labels."""
    side = pd.Series("hold", index=trade_weight.index, dtype="object")
    side.loc[trade_weight.gt(0.0)] = "buy"
    side.loc[trade_weight.lt(0.0)] = "sell"
    return side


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


def execute_sessions(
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
            has_plan = active & (np.abs(plan - previous) > TURNOVER_LIMIT_TOLERANCE)
            periods = np.where(reset, execution_horizon_periods, remaining[symbols])
            periods = np.where(has_plan, periods, 0)
            trace.horizon[rows] = periods
            gap = partial - previous
            trace.horizon_applied[rows] = (
                (periods > 1) & (np.abs(gap) > TURNOVER_LIMIT_TOLERANCE)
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
            weights, cash_limit = apply_cash_limit(previous, weights, target)
            trace.cash_limited[rows] = cash_limit
            weights, capped = apply_turnover_limit(previous, weights, max_turnover)
            trace.turnover_limited[rows] = capped

        if turnover_budget is not None:
            period = turnover_budget_period_key(date, frequency=turnover_budget_frequency)
            before = budgets.get(period, turnover_budget)
            weights, capped = apply_turnover_limit(previous, weights, before)
            after = before - float(np.abs(weights - previous).sum())
            budgets[period] = after if after > TURNOVER_LIMIT_TOLERANCE else 0.0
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
            unfinished = (periods > 1) & (np.abs(plan - weights) > TURNOVER_LIMIT_TOLERANCE)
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
