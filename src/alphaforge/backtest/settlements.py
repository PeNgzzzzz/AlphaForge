"""One-time terminal returns and delivery of cash or successor inventory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError
from alphaforge.data.exit_claims import validate_exit_terms
from alphaforge.data.market_data import CANONICAL_OHLCV_COLUMNS

SETTLEMENT_FIELDS = [
    "is_settlement", "settlement_successor", "cash_received_weight",
    "stock_delivered_weight", "stock_received_weight", "cancelled_plan_target",
    "cancelled_plan_periods", "cancelled_signal_count",
]
_QUOTE_FIELDS = {*CANONICAL_OHLCV_COLUMNS, "raw_close", "raw_volume", "return_close"}


@dataclass(frozen=True)
class Delivery:
    symbol: str
    row: int
    successor_row: int | None
    cash_factor: float
    stock_factor: float

    @property
    def terminal_return(self) -> float:
        return self.cash_factor + self.stock_factor - 1.0


def _nominal(panel: pd.DataFrame, row: int, *, close_only: bool) -> float:
    value = panel.at[row, "raw_close"]
    if isinstance(value, (bool, np.bool_)):
        raise DataValidationError("Invalid as-traded settlement price.")
    try:
        close = float(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Invalid as-traded settlement price.") from exc
    if not np.isfinite(close) or close <= 0:
        raise DataValidationError("Settlement requires a positive genuine quote.")
    if not close_only:
        volume = panel.at[row, "volume"]
        if not np.isfinite(volume) or volume <= 0:
            raise DataValidationError("Settlement requires a positive genuine quote.")
    return close


def carry_execution_rates(panel: pd.DataFrame, *fields: str | None) -> None:
    """On terminal rows charge any scheduled d−1 trade at its last quoted rates."""
    for name in fields:
        if name in _QUOTE_FIELDS or name in SETTLEMENT_FIELDS:
            raise DataValidationError("Settlement costs need distinct rate or bucket columns.")
        if name is not None and name in panel:
            previous = panel.groupby("symbol", sort=False)[name].shift()
            panel.loc[panel.is_settlement, name] = previous.loc[panel.is_settlement]


def add_settlement_rows(
    panel: pd.DataFrame, exits: pd.DataFrame, *, weight_column: str,
    execution_delay: int, execution_fields: list[str | None], close_only: bool = False,
) -> tuple[pd.DataFrame, dict[pd.Timestamp, list[Delivery]]]:
    """Append unpriced accounting rows only after the real bars have been validated."""
    if "raw_close" not in panel or weight_column == "raw_close" or set(SETTLEMENT_FIELDS) & set(panel):
        raise DataValidationError("Expected raw_close and no precomputed settlement fields.")
    if set(execution_fields) & (_QUOTE_FIELDS | set(SETTLEMENT_FIELDS)):
        raise DataValidationError("Settlement execution fields must be distinct from price and event fields.")
    if panel[weight_column].lt(0).any():
        raise DataValidationError("Exit settlement supports long-only portfolios.")
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    terms = validate_exit_terms(
        exits if "max_contingent" in exits else exits.assign(max_contingent=0.0),
        set(panel.symbol), dates, allow_empty=True,
    )
    quotes = pd.MultiIndex.from_frame(panel[["date", "symbol"]])
    lifetimes = panel.groupby("symbol", sort=False).date.agg(["min", "max", "size"])
    events: dict[pd.Timestamp, list[Delivery]] = {}
    final_rows, cancelled = [], []
    for event in terms.itertuples():
        date = event.first_unquoted
        position = dates.get_loc(date)
        previous = dates[position - 1]
        first, last, count = lifetimes.loc[event.symbol]
        if last != previous:
            raise DataValidationError("An exit must immediately follow the last genuine quote.")
        if count != position - dates.get_loc(first):
            raise DataValidationError("An exit cannot explain an intermittent quote gap.")
        row = quotes.get_loc((previous, event.symbol))
        price = _nominal(panel, row, close_only=close_only)
        destination = None
        stock = 0.0
        if event.shares:
            key = (date, event.successor)
            if key not in quotes:
                raise DataValidationError("Missing successor close on the settlement date.")
            destination = quotes.get_loc(key)
            stock = float(event.shares) * _nominal(panel, destination, close_only=close_only)
        delivery = Delivery(event.symbol, len(panel) + len(final_rows), destination,
                            float(event.cash) / price, stock / price)
        if not np.isfinite(delivery.terminal_return) or delivery.terminal_return <= -1:
            raise DataValidationError("Invalid settlement value relative to the last close.")
        events.setdefault(date, []).append(delivery)
        final_rows.append(row)
        # Decisions requiring a fill on or after the exit are never routed.
        stale = dates[max(0, position - execution_delay + 1):position]
        cancelled.append(int((
            panel.symbol.eq(event.symbol) & panel.date.isin(stale) & panel[weight_column].ne(0)
        ).sum()))

    # On row d any actual trade is at d-1. Retain its execution attributes.
    # No synthetic OHLCV, feature, target decision or forward label at d.
    fields = [name for name in execution_fields if name is not None and name in panel]
    entries = panel.loc[final_rows, list(dict.fromkeys(["symbol", *fields]))].copy()
    entries["date"] = terms.first_unquoted.to_numpy()
    entries[weight_column] = 0.0
    result = pd.concat([panel, entries], ignore_index=True) if final_rows else panel
    result["is_settlement"] = result.index >= len(panel)
    result["settlement_successor"] = pd.Series(pd.NA, index=result.index, dtype="string")
    result["cash_received_weight"] = 0.0
    result["stock_delivered_weight"] = 0.0
    result["stock_received_weight"] = 0.0
    result["cancelled_plan_target"] = np.nan
    result["cancelled_plan_periods"] = 0
    result["cancelled_signal_count"] = 0
    if final_rows:
        result.loc[result.is_settlement, "settlement_successor"] = terms.successor.to_numpy()
        result.loc[result.is_settlement, "cancelled_signal_count"] = cancelled
    return result, events


def deliver(
    panel: pd.DataFrame, events: list[Delivery], gross_growth: float,
    targets: dict[str, float], remaining: dict[str, int],
) -> None:
    """Convert after the interval return. Only the next interval can spend the proceeds."""
    for event in events:
        row = event.row
        weight = panel.at[row, "executed_weight"]
        panel.at[row, "post_return_weight"] = 0.0
        panel.at[row, "cash_received_weight"] = weight * (event.cash_factor / gross_growth)
        if event.successor_row is not None:
            # Its previous inventory has already earned today's return.
            received = weight * (event.stock_factor / gross_growth)
            panel.at[row, "stock_delivered_weight"] = received
            panel.at[event.successor_row, "stock_received_weight"] += received
            panel.at[event.successor_row, "post_return_weight"] += received
        if event.symbol in targets:
            panel.at[row, "cancelled_plan_target"] = targets.pop(event.symbol)
            panel.at[row, "cancelled_plan_periods"] = remaining.pop(event.symbol)
