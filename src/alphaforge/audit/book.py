"""An independent, cash-funded book in units of initial NAV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import fsum, isfinite

import pandas as pd

from alphaforge.audit.inputs import Exit, LedgerError, Quote, exits_by_date, quotes, settings
from alphaforge.audit.orders import EPS, Order, OrderBook
from alphaforge.common.config import BacktestConfig


@dataclass
class Session:
    daily: dict
    positions: dict[str, dict]
    orders: dict[str, Order]
    cash: dict


def _charges(order: Order, quote: Quote, impact_bps: float) -> dict[str, float]:
    size = abs(order.trade)
    commission = size * quote.commission / 10_000
    slippage = size * quote.slippage / 10_000
    impact = size ** 2 * impact_bps / 10_000
    short = max(-order.weight, 0.0)
    borrow = short * quote.borrow / (252 * 10_000)
    trading = commission + slippage + impact
    return {
        "short_exposure": short, "borrow_fee_bps": quote.borrow,
        "commission_cost_contribution": commission, "slippage_cost_contribution": slippage,
        "market_impact_cost_contribution": impact, "trading_cost_contribution": trading,
        "borrow_cost_contribution": borrow, "transaction_cost_contribution": trading + borrow,
    }


def _totals(positions: dict[str, dict]) -> dict[str, float]:
    def total(key: str) -> float:
        return fsum(row[key] for row in positions.values())

    totals = {
        "net_exposure": total("effective_weight"),
        "gross_exposure": fsum(abs(row["effective_weight"]) for row in positions.values()),
        "short_exposure": total("short_exposure"),
        "turnover": total("turnover_contribution"),
    }
    for fee in ("commission", "slippage", "market_impact", "trading", "borrow", "transaction"):
        cost = total(f"{fee}_cost_contribution")
        totals[f"{fee}_cost"] = cost
        if fee not in {"borrow", "transaction"}:
            rate = "trading_cost" if fee == "trading" else fee
            totals[f"realized_{rate}_bps"] = (
                cost * 10_000 / totals["turnover"] if totals["turnover"] > EPS else None
            )
    return totals


def _mark(
    amount: float, prior: Quote | None, current: Quote, event: Exit | None, market: dict[str, Quote],
) -> tuple[float | None, float, float, float]:
    """Return interval return, marked inventory, cash and shares delivered at the end."""
    if prior is None:
        if amount:
            raise LedgerError("Missing a starting quote for nonzero exposure.")
        return None, 0.0, 0.0, 0.0
    if event:
        # Deal terms are per actual share, even when price is a rebased return index.
        shares = amount / prior.nominal
        stock = event.shares * market[event.successor].nominal if event.successor else 0.0
        change = (event.cash + stock) / prior.nominal - 1
        return change, 0.0, shares * event.cash, shares * stock
    units = amount / prior.price
    return current.price / prior.price - 1, units * current.price, 0.0, 0.0


def replay(
    frame: pd.DataFrame, config: BacktestConfig, *, weight_column: str = "portfolio_weight",
    settlements: pd.DataFrame | None = None, close_only: bool = False,
) -> Iterator[Session]:
    """Start entirely in cash and carry marked values, never reported weights."""
    config = settings(config)
    sessions = quotes(frame, config, weight_column, close_only=close_only, settling=settlements is not None)
    exits = exits_by_date(settlements, sessions, close_only=close_only)
    delay = config.signal_delay + int(config.fill_timing == "next_close")
    dates = list(sessions)
    book = OrderBook(config)
    retired = set()
    previous = {}
    holdings = {}
    cash = gross = net = config.initial_nav

    for i, date in enumerate(dates):
        market = sessions[date]
        events = exits.get(date, {})
        # A genuine fill on the last close uses that close's flags and rates.
        inputs = {**market, **{name: previous[name] for name in events}}
        decision = dates[i - delay] if i >= delay else None
        targets = sessions.get(decision, {})
        signals = sessions[dates[i - config.signal_delay]] if i >= config.signal_delay else {}
        for symbol, quote in targets.items():
            if quote.target and symbol not in retired and (symbol not in inputs or symbol not in previous):
                raise LedgerError(f"{date.date()} {symbol} missing price for target from {decision.date()}.")
        orders, budget = book.execute(date, inputs, previous, decision, targets)
        buys = gross * fsum(order.trade for order in orders.values() if order.trade > 0)
        sales = gross * fsum(-order.trade for order in orders.values() if order.trade < 0)
        funded = fsum([cash, sales, -buys])
        if buys and all(min(o.start, o.delayed, o.weight) >= 0 for o in orders.values()):
            credit = max(0.0, fsum(o.delayed for o in orders.values()) - 1)
            # Turnover caps can slow a reduction of pre-existing leverage.
            # A capped batch may leave debt outstanding but cannot add to it.
            if funded < min(cash, -credit * gross) - EPS * gross:
                raise LedgerError(f"{date.date()} orders exceed available cash plus authorized leverage.")

        positions, marks, payments, deliveries = {}, {}, {}, {}
        for name, order in orders.items():
            quote = inputs[name]
            event = events.get(name)
            amount = holdings.get(name, 0.0)
            invested = amount + order.trade * gross if order.weight else 0.0
            change, marks[name], payment, stock = _mark(invested, previous.get(name), quote, event, market)
            payments[name] = payment
            if event and event.successor:
                successor = event.successor
                deliveries[successor] = deliveries.get(successor, 0.0) + stock
            row = positions[name] = {
                "previous_effective_weight": amount / gross, "weight_change": order.trade,
                "executed_weight": order.weight, "effective_weight": invested / gross,
                "target_weight": 0.0 if event else quote.target,
                "fill_timing": config.fill_timing, "execution_delay_periods": delay,
                "signal_delayed_target_weight": signals[name].target if name in signals else 0.0,
                "delayed_target_date": decision if name in targets else None,
                "delayed_target_weight": order.delayed,
                "target_effective_weight_gap": order.delayed - order.weight,
                "is_rebalance_date": order.scheduled, "cash_limit_applied": order.cash_limited,
                "trade_clip_applied": order.clipped,
                "turnover_limit_applied": budget["turnover_limit_applied"],
                "turnover_budget_applied": budget["turnover_budget_applied"],
                "execution_horizon_remaining_periods": order.plan.periods if order.plan else 0,
                "execution_horizon_active": bool(order.plan and order.plan.periods > 0),
                "asset_return": change, "gross_return_contribution": order.weight * (change or 0.0),
                "turnover_contribution": abs(order.trade),
                **_charges(order, quote, config.market_impact_bps_per_turnover),
            }
            if config.commission_bps_column:
                row["commission_rate_bps"] = quote.commission
            if config.slippage_bps_column or config.liquidity_bucket_column:
                row["slippage_rate_bps"] = quote.slippage
            if settlements is not None:
                cancelled = book.pending.pop(name, None) if event else None
                stale = dates[max(0, i - delay + 1):i] if event else ()
                row.update(
                    is_settlement=bool(event), settlement_successor=event.successor if event else None,
                    cash_received_weight=payment, stock_delivered_weight=stock,
                    cancelled_plan_target=cancelled.goal if cancelled else None,
                    cancelled_plan_periods=cancelled.periods if cancelled else 0,
                    cancelled_signal_count=sum(
                        name in sessions[d] and sessions[d][name].target != 0 for d in stale
                    ),
                )

        # Receipts cannot fund earlier trades or earn a second return on delivery.
        for name, value in deliveries.items():
            marks[name] += value
        proceeds = fsum(payments.values())
        closing_cash = funded + proceeds
        inventory = fsum(marks.values())
        closing = closing_cash + inventory
        if not isfinite(closing) or closing <= 0:
            raise LedgerError(f"{date.date()} invalid gross NAV.")
        for name, row in positions.items():
            row["post_return_weight"] = marks[name] / closing
            if settlements is not None:
                row["cash_received_weight"] /= closing
                row["stock_delivered_weight"] /= closing
                row["stock_received_weight"] = deliveries.get(name, 0.0) / closing

        daily = _totals(positions)
        growth = closing / gross
        # Costs compound on the separate net path. They never consume buying power.
        net_return = growth - 1 - daily["transaction_cost"]
        net *= 1 + net_return
        if not isfinite(net) or net <= 0:
            raise LedgerError(f"{date.date()} invalid net NAV.")
        daily.update(
            date=date, gross_return=growth - 1, net_return=net_return, gross_nav=closing,
            holdings_count=sum(o.weight != 0 for o in orders.values()),
            net_nav=net, cash_limit_applied=any(order.cash_limited for order in orders.values()),
            trade_clip_applied=any(order.clipped for order in orders.values()),
            **budget,
        )
        cash_path = dict(
            opening_nav=gross, opening_cash=cash, purchases=buys, sales=sales,
            cash_after_trades=funded, settlement_cash=proceeds, closing_cash=closing_cash,
            closing_inventory=inventory,
        )
        book.carry(orders, positions)
        yield Session(daily, positions, orders, cash_path)
        previous, holdings, cash, gross = market, marks, closing_cash, closing
        retired.update(events)
