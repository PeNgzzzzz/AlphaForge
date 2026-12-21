"""Keyed comparisons of reported rows with independent interval accounts."""

from __future__ import annotations

from math import fsum, isclose, isfinite

import numpy as np
import pandas as pd

from alphaforge.audit.book import Session, replay
from alphaforge.audit.inputs import LedgerError
from alphaforge.common.config import BacktestConfig
from alphaforge.data._validation import parse_daily_dates

# Reference quantities and cash are accumulated separately from engine weights.
TOLERANCE = 1e-12
_SIGNED_FIELDS = {
    "weight_change", "trade_weight", "executed_weight", "turnover", "turnover_contribution",
    "cash_received_weight", "stock_received_weight", "stock_delivered_weight",
}


def number(value: object, where: str) -> float:
    try:
        if not isinstance(value, (bool, np.bool_)):
            result = float(value)
            if isfinite(result):
                return result
    except (ValueError, TypeError, OverflowError):
        pass
    raise LedgerError(f"{where} requires a finite number, got {value!r}.")


def check(where: str, observed: dict, expected: dict) -> None:
    """Allow only structural blanks and finite numbers within accounting tolerance."""
    for column, wanted in expected.items():
        if column not in observed:
            raise LedgerError(f"{where} missing {column}.")
        value = observed[column]
        if wanted is None:
            ok = pd.isna(value) or value == ""
        elif pd.isna(value):
            ok = False
        elif isinstance(wanted, pd.Timestamp):
            ok = value == (wanted.date().isoformat() if isinstance(value, str) else wanted)
        elif isinstance(wanted, bool):
            ok = str(value) == str(wanted)
        elif isinstance(wanted, str):
            ok = value == wanted
        else:
            actual = number(value, f"{where} {column}")
            ok = isfinite(wanted) and isclose(actual, wanted, abs_tol=TOLERANCE, rel_tol=TOLERANCE)
            if isinstance(wanted, int):
                ok = actual == wanted
            if column in _SIGNED_FIELDS or column.endswith(("_cost", "_cost_contribution")):
                # Even sub-tolerance trades, receipts and costs must exist on the correct side.
                ok = ok and (actual > 0) == (wanted > 0) and (actual < 0) == (wanted < 0)
        if not ok:
            raise LedgerError(f"{where} {column}: expected {wanted!r}, observed {value!r}.")


class Table:
    """Consume each date or date-symbol key once, independent of file ordering."""

    def __init__(self, name: str, frame: pd.DataFrame, *, symbols: bool):
        keys = ["date", "symbol"] if symbols else ["date"]
        if not frame.columns.is_unique or not set(keys) <= set(frame):
            raise LedgerError(f"{name} requires unique columns including {keys}.")
        dates = parse_daily_dates(frame.date, source=name, dataset_label=name)
        self.name = name
        self.columns = {key: frame[key].to_numpy() for key in frame if key not in keys}
        self.index = {}
        names = frame.symbol.to_numpy() if symbols else None
        for i, date in enumerate(dates):
            symbol = names[i] if symbols else None
            if symbols and (not isinstance(symbol, str) or not symbol.strip()):
                raise LedgerError(f"{name} invalid symbol on {date.date()}.")
            if (date, symbol) in self.index:
                raise LedgerError(f"{name} duplicate row on {date.date()} {symbol or ''}.")
            self.index[date, symbol] = i

    def take(self, date: pd.Timestamp, symbol: str | None = None) -> dict:
        index = self.index.pop((date, symbol), None)
        if index is None:
            raise LedgerError(f"{self.name} missing row on {date.date()} {symbol or ''}.")
        return {column: values[index] for column, values in self.columns.items()}

    def finish(self) -> None:
        if self.index:
            date, symbol = next(iter(self.index))
            raise LedgerError(f"{self.name} unexpected row on {date.date()} {symbol or ''}.")


def check_cash(session: Session, rows: list[dict]) -> None:
    """Compare the funded account to the residual of the reported inventory."""
    cash, daily = session.cash, session.daily
    for key, balance, nav in (
        ("previous_effective_weight", "opening_cash", cash["opening_nav"]),
        ("effective_weight", "cash_after_trades", cash["opening_nav"]),
        ("post_return_weight", "closing_cash", daily["gross_nav"]),
    ):
        implied = 1 - fsum(float(row[key]) for row in rows)
        check(str(daily["date"].date()), {balance: implied}, {balance: cash[balance] / nav})


def verify_daily_ledger(
    frame: pd.DataFrame, daily: pd.DataFrame, panel: pd.DataFrame, *,
    config: BacktestConfig = BacktestConfig(), weight_column: str = "portfolio_weight",
    settlements: pd.DataFrame | None = None, close_only: bool = False,
) -> pd.DataFrame:
    """Verify a complete daily backtest and its unfiltered return_panel=True rows."""
    days = Table("daily", daily, symbols=False)
    ledger = Table("panel", panel, symbols=True)
    result = []
    for session in replay(
        frame, config, weight_column=weight_column, settlements=settlements, close_only=close_only,
    ):
        date = session.daily["date"]
        rows = []
        for symbol, expected in session.positions.items():
            row = ledger.take(date, symbol)
            check(f"panel {date.date()} {symbol}", row, expected)
            rows.append(row)
        check_cash(session, rows)
        check(f"daily {date.date()}", {"date": date, **days.take(date)}, session.daily)
        result.append({**session.daily, **session.cash})
    days.finish()
    ledger.finish()
    return pd.DataFrame(result)
