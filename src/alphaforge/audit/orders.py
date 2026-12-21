"""Size signed orders one security at a time, then allocate the available weight."""

from __future__ import annotations

from dataclasses import dataclass
from math import copysign, isfinite

import numpy as np
import pandas as pd

from alphaforge.audit.inputs import Exit, LedgerError, Quote, flag_columns
from alphaforge.common.config import BacktestConfig

# The rule used by the strategy for pending orders, available funds and turnover.
EPS = 1e-12


@dataclass(frozen=True)
class Plan:
    decision: pd.Timestamp | None
    target: float
    goal: float
    periods: int


@dataclass
class Order:
    start: float
    delayed: float
    scheduled: bool
    plan: Plan | None
    weight: float
    clipped: bool = False
    cash_limited: bool = False

    @property
    def trade(self) -> float:
        return self.weight - self.start

    def scale(self, scale: float) -> None:
        self.weight = self.start + self.trade * scale

    def remainder(self) -> Plan | None:
        plan = self.plan
        if plan and plan.periods > 1 and abs(plan.goal - self.weight) > EPS:
            return Plan(plan.decision, plan.target, plan.goal, plan.periods - 1)
        return None


def _order(
    config: BacktestConfig, start: float, quote: Quote, previous: Quote | None,
    decision: pd.Timestamp | None, target: float, active_bucket: int, pending: Plan | None,
) -> Order:
    scheduled = quote.bucket == active_bucket
    if not scheduled and pending is None:
        return Order(start, target, False, None, start)

    # Joined flags describe a close. Other execution inputs already describe the interval.
    flags = list(quote.flags)
    for i, name in enumerate(flag_columns(config)):
        if name in {"trading_is_tradable", "borrow_is_borrowable"}:
            flags[i] = previous.flags[i] if previous else False
    shortable, tradable, buy, sell = flags
    goal = target if scheduled else pending.goal
    if not shortable:
        goal = max(goal, 0.0)
    if not tradable or (goal > start and not buy) or (goal < start and not sell):
        goal = start

    if scheduled:
        if config.partial_rebalance_fraction < 1:
            goal = start + (goal - start) * config.partial_rebalance_fraction
        periods = config.execution_horizon_periods
        if periods == 1 or abs(goal - start) <= EPS:
            periods = 0
        pending = Plan(decision, target, goal, periods)
    elif abs(pending.goal - start) <= EPS:
        pending = Plan(pending.decision, pending.target, pending.goal, 0)

    if config.execution_horizon_periods > 1:
        goal = start + (goal - start) / max(1, pending.periods)
    trade = goal - start
    limit = quote.limit
    if config.max_participation_rate is not None:
        value = previous.nominal * previous.volume if previous else 0.0
        limit = min(limit, value * config.max_participation_rate / config.participation_notional)
    trade = copysign(min(abs(trade), limit), trade)
    # The minimum is tested on the change in representable portfolio weight.
    # Adding a size cap of 0.1 to 0.4, for example, changes it by just under 0.1.
    order = Order(start, target, scheduled, pending, start + trade)
    if config.min_trade_weight:
        order.clipped = 0 < abs(order.trade) < config.min_trade_weight
        order.scale(0.0 if order.clipped else 1.0)
    return order


def _cap(orders: list[Order], limit: float | None) -> bool:
    if limit is None:
        return False
    turnover = float(np.sum([abs(order.trade) for order in orders]))
    if turnover <= limit + EPS:
        return False
    for order in orders:
        order.scale(limit / turnover)
    return True


def _fund(orders: list[Order]) -> None:
    """Reserve sales proceeds first. Signed portfolios have no long-only cash rule."""
    if any(min(order.start, order.delayed, order.weight) < 0 for order in orders):
        return
    ceiling = max(1.0, float(np.sum([order.delayed for order in orders])))
    reserved = float(np.sum([min(order.start, order.weight) for order in orders]))
    available = ceiling - reserved
    buys = [order for order in orders if order.trade > 0]
    requested = float(np.sum([order.trade for order in buys]))
    if requested > available + EPS:
        for order in buys:
            order.cash_limited = True
            order.scale(available / requested if available > EPS else 0.0)


class OrderBook:
    """Carry the rebalance phase, installments and period budget across all folds."""

    def __init__(self, config: BacktestConfig):
        self.config = config
        self.pending: dict[str, Plan] = {}
        self.weights: dict[str, float] = {}
        self.ordinal = -1
        self.last_rebalance = None
        self.period = None
        self.remaining = None

    def _bucket(self, date: pd.Timestamp) -> int:
        frequency = self.config.rebalance_frequency
        key = date
        if frequency == "weekly":
            key = date.isocalendar()[:2]
        elif frequency == "monthly":
            key = (date.year, date.month)
        if key == self.last_rebalance:
            return -1
        self.last_rebalance = key
        self.ordinal += 1
        return self.ordinal % (self.config.rebalance_stagger_count or 1)

    def execute(
        self, date: pd.Timestamp, quotes: dict[str, Quote], previous: dict[str, Quote],
        decision: pd.Timestamp | None, targets: dict[str, Quote],
    ) -> tuple[dict[str, Order], dict]:
        bucket = self._bucket(date)
        if missing := (self.pending.keys() | self.weights.keys()) - quotes.keys():
            raise LedgerError(f"{date.date()} missing quotes for positions or plans {sorted(missing)}.")
        orders = {}
        for symbol, quote in quotes.items():
            target = targets[symbol].target if symbol in targets else 0.0
            orders[symbol] = _order(
                self.config, self.weights.get(symbol, 0.0), quote, previous.get(symbol),
                decision if symbol in targets else None, target, bucket, self.pending.get(symbol),
            )
        batch = list(orders.values())
        _fund(batch)

        frequency = self.config.turnover_budget_frequency
        period = {"monthly": date.strftime("%Y-%m"), "annual": str(date.year), "all": "all"}[frequency]
        if self.period != period:
            self.period, self.remaining = period, self.config.turnover_budget
        before = self.remaining
        capped = _cap(batch, self.config.max_turnover)
        budget_limited = _cap(batch, before)
        if before is not None:
            left = before - float(np.sum([abs(order.trade) for order in batch]))
            self.remaining = left if left > EPS else 0.0
        self.pending = {
            name: plan for name, order in orders.items() if (plan := order.remainder()) is not None
        }
        return orders, {
            "turnover_limit_applied": capped, "turnover_budget_applied": budget_limited,
            "turnover_budget_remaining_before": before, "turnover_budget_remaining_after": self.remaining,
        }

    def carry(self, orders: dict[str, Order], positions: dict[str, dict], events: dict[str, Exit]) -> None:
        """Keep sizing in binary64 weight space for discontinuous minimum sizes.

        The cash book marks actual units separately. Converting those amounts
        back to sizing weights can move a trade across a strict cutoff by one bit.
        """
        growth = 1 + float(np.sum([row["gross_return_contribution"] for row in positions.values()]))
        if not isfinite(growth) or growth <= 0:
            raise LedgerError("Invalid growth for sizing orders.")
        self.weights = {}
        for name, row in positions.items():
            if name not in events:
                factor = (1 + (row["asset_return"] or 0.0)) / growth
                weight = orders[name].weight * factor
                if weight:
                    self.weights[name] = weight
        # Apply each stock leg after marking the successor's own holdings.
        # The cash journal's independently converted receipts are for comparison only.
        for name, event in events.items():
            if event.successor is not None:
                received = orders[name].weight * (event.stock_factor / growth)
                if received:
                    self.weights[event.successor] = self.weights.get(event.successor, 0.0) + received
