"""Check a recorded sequence of winners against candidate targets and exported ledgers."""

from __future__ import annotations

from math import fsum, prod
from typing import TYPE_CHECKING

import pandas as pd

from alphaforge.audit.book import Session, replay
from alphaforge.audit.checks import Table, check, check_cash, number
from alphaforge.audit.inputs import LedgerError
from alphaforge.common.config import BacktestConfig

if TYPE_CHECKING:
    from alphaforge.research.training import WalkForwardDesign


_POSITION_NAMES = {
    "previous_effective_weight": "starting_weight", "weight_change": "trade_weight",
    "effective_weight": "ending_weight", "gross_return_contribution": "position_return_contribution",
    "target_effective_weight_gap": "target_position_gap",
}
_FEES = ("commission_cost", "slippage_cost", "market_impact_cost", "trading_cost")
_TRADE_FIELDS = {
    "starting_weight", "ending_weight", "trade_weight", "trade_side", "turnover",
    "decision_date", "decision_target_weight", "decision_fold_index", "decision_parameter_value",
    "fold_index", "parameter_name", "selected_parameter_value", "signal_column", *_FEES,
}


def _chosen_targets(design: WalkForwardDesign, folds: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Select weights at each decision close without reading the realized position table."""
    if not folds.columns.is_unique or folds.empty or len(folds) != len(design.folds):
        raise LedgerError("Expected exactly one result per training fold.")
    candidates = {c["parameter_value"]: c for c in design.candidates}
    if not candidates or len(candidates) != len(design.candidates):
        raise LedgerError("Expected a nonempty grid of distinct candidates.")
    prices = design.candidates[0]["weighted"]
    calendar = sorted(prices.date.unique())
    previous = dict(zip(calendar[1:], calendar[:-1], strict=True))
    decisions, tests = {}, {}
    for i, (fold, row) in enumerate(zip(design.folds, folds.to_dict("records"), strict=True), 1):
        value = number(row.get("selected_parameter_value"), f"fold {i} selected_parameter_value")
        if value not in candidates:
            raise LedgerError(f"Fold {i} selected a value outside the candidate grid.")
        context = dict(
            fold_index=i, selected_parameter_value=int(value), parameter_name=design.parameter_name,
            signal_column=candidates[value]["signal_column"],
        )
        train, test = fold["train_dates"], fold["test_dates"]
        check(f"fold {i}", row, {
            **context, "selection_metric": design.selection_metric,
            "train_start": train[0], "train_end": train[-1], "test_start": test[0], "test_end": test[-1],
        })
        prior = train[-1]
        if tests and prior != next(reversed(tests)):
            raise LedgerError(f"Fold {i} does not continue from the previous test close.")
        for date in test:
            if date in tests or prior in decisions or previous.get(date) != prior:
                raise LedgerError(f"Fold {i} requires consecutive test intervals.")
            decisions[prior] = tests[date] = context
            prior = date

    # Warm-up and the final mark have zero targets. The final holdings still drift.
    marks = prices.loc[(prices.date <= max(tests)) & ~prices.date.isin(decisions)]
    pieces = [marks.assign(portfolio_weight=0.0)]
    for value, candidate in candidates.items():
        dates = [d for d, c in decisions.items() if c["selected_parameter_value"] == value]
        weights = candidate["weighted"]
        pieces.append(weights.loc[weights.date.isin(dates)])
    frame = pd.concat(pieces, ignore_index=True)
    keys = ["date", "symbol"]
    expected = pd.MultiIndex.from_frame(prices.loc[prices.date <= max(tests), keys])
    actual = pd.MultiIndex.from_frame(frame[keys])
    if not actual.sort_values().equals(expected.sort_values()):
        raise LedgerError("Candidate quotes do not span the expected date-symbol keys.")
    return frame, decisions, tests


def _check_rows(
    session: Session, positions: Table, trades: Table, context: dict, decisions: dict,
) -> None:
    date = session.daily["date"]
    rows = []
    for symbol, expected in session.positions.items():
        where = f"{date.date()} {symbol}"
        row = positions.take(date, symbol)
        position = {_POSITION_NAMES.get(k, k): v for k, v in expected.items()}
        for name in ("target_weight", "executed_weight", "fill_timing", "execution_delay_periods",
                     "signal_delayed_target_weight"):
            del position[name]
        costs = {name: position.pop(f"{name}_contribution") for name in _FEES}
        if position["delayed_target_date"] not in decisions:
            position["delayed_target_date"] = None
        check(f"positions {where}", row, {**context, **position})
        rows.append({key: row[_POSITION_NAMES.get(key, key)] for key in (
            "previous_effective_weight", "effective_weight", "post_return_weight",
        )})

        # The reference orders determine the set of required trade keys.
        order = session.orders[symbol]
        signed, held = order.trade, order.weight
        side = "buy" if signed > 0 else "sell" if signed < 0 else "hold"
        check(f"positions {where}", row, {
            "trade_side": side, "position_side": "long" if held > 0 else "short" if held < 0 else "flat",
        })
        if signed == 0:
            continue
        plan = order.plan
        if not plan or plan.decision not in decisions:
            raise LedgerError(f"{where} trade without a decision.")
        source = decisions[plan.decision]
        trade = trades.take(date, symbol)
        check(f"trades {where}", trade, {
            **context, **costs, "trade_side": side, "decision_date": plan.decision,
            "decision_target_weight": plan.target, "decision_fold_index": source["fold_index"],
            "decision_parameter_value": source["selected_parameter_value"],
            "starting_weight": position["starting_weight"], "ending_weight": position["ending_weight"],
            "trade_weight": position["trade_weight"], "turnover": position["turnover_contribution"],
        })
        if float(trade["trade_weight"]) != float(row["trade_weight"]):
            raise LedgerError(f"trades {where} trade_weight differs from the position.")
    check_cash(session, rows)


def verify_walk_forward_ledger(
    design: WalkForwardDesign, *, config: BacktestConfig, folds: pd.DataFrame,
    daily: pd.DataFrame, positions: pd.DataFrame, trades: pd.DataFrame,
) -> pd.DataFrame:
    """Reprice the declared winners, carrying one cash account across all test dates."""
    frame, decisions, tests = _chosen_targets(design, folds)
    days = Table("daily", daily, symbols=False)
    ledger = Table("positions", positions, symbols=True)
    fills = Table("trades", trades, symbols=True)
    if missing := _TRADE_FIELDS - fills.columns.keys():
        raise LedgerError(f"trades missing columns {sorted(missing)}.")
    result = []
    for session in replay(frame, config):
        date = session.daily["date"]
        if date not in tests:
            continue
        context = tests[date]
        _check_rows(session, ledger, fills, context, decisions)
        check(f"daily {date.date()}", {"date": date, **days.take(date)}, {**session.daily, **context})
        result.append({**context, **session.daily, **session.cash})
    for table in (days, ledger, fills):
        table.finish()
    path = pd.DataFrame(result)
    for i, row in enumerate(folds.to_dict("records"), 1):
        period = path.loc[path.fold_index.eq(i)]
        check(f"fold {i}", row, {
            "test_total_turnover": fsum(period.turnover),
            "test_transaction_cost": fsum(period.transaction_cost),
            "test_cumulative_return": prod(1 + period.net_return) - 1,
        })
    return path
