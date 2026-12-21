"""Input contracts shared by the two ledger audits. No execution outputs enter here."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import inf, isfinite
from numbers import Real

import pandas as pd

from alphaforge.common.config import BacktestConfig
from alphaforge.common.errors import AlphaForgeError
from alphaforge.common.validation import (
    normalize_choice_string,
    normalize_decision_column,
    normalize_positive_int,
    parse_numeric_series,
)
from alphaforge.data.exit_claims import validate_exit_terms
from alphaforge.data.market_data import MARKET_FIELDS, validate_price_panel


class LedgerError(AlphaForgeError):
    """An incomplete ledger or a disagreement with the reference book."""


@dataclass(frozen=True, slots=True)
class Quote:
    price: float
    nominal: float
    volume: float
    target: float
    bucket: int
    limit: float
    commission: float
    slippage: float
    borrow: float
    flags: tuple[bool, ...]


@dataclass(frozen=True)
class Exit:
    cash: float
    stock_value: float
    last_price: float
    successor: str | None

    @property
    def stock_factor(self) -> float:
        return self.stock_value / self.last_price


def flag_columns(config: BacktestConfig) -> tuple[str | None, ...]:
    return (config.shortable_column, config.tradable_column, config.can_buy_column, config.can_sell_column)


def settings(config: BacktestConfig) -> BacktestConfig:
    """Validate direct Python settings as well as settings loaded from TOML."""
    if not isinstance(config, BacktestConfig):
        raise LedgerError("Supply a BacktestConfig for the reference ledger.")
    choices = {
        "fill_timing": {"close", "next_close"},
        "rebalance_frequency": {"daily", "weekly", "monthly"},
        "turnover_budget_frequency": {"monthly", "annual", "all"},
    }
    normalized = {}
    for field in fields(config):
        name = field.name
        value = getattr(config, name)
        if value is None and field.default is None:
            continue
        if name in choices:
            normalized[name] = normalize_choice_string(
                value, parameter_name=name, choices=choices[name], error_factory=LedgerError,
            )
        elif name.endswith("_column"):
            normalized[name] = normalize_decision_column(
                value, parameter_name=name, error_factory=LedgerError,
            )
        elif name in {"signal_delay", "execution_horizon_periods", "rebalance_stagger_count"}:
            normalize_positive_int(value, parameter_name=name, error_factory=LedgerError)
        elif name != "slippage_bps_by_liquidity_bucket":
            if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value < 0:
                raise LedgerError(f"Invalid {name}.")
    config = replace(config, **normalized)
    if config.initial_nav <= 0 or not 0 < config.partial_rebalance_fraction <= 1:
        raise LedgerError("Invalid initial NAV or partial rebalance fraction.")
    if (config.max_participation_rate is None) != (config.participation_notional is None) or (
        config.max_participation_rate is not None
        and (config.max_participation_rate > 1 or config.participation_notional <= 0)
    ):
        raise LedgerError("Invalid participation settings.")
    count = config.rebalance_stagger_count
    if (config.rebalance_stagger_column is None) != (count is None) or (count is not None and count < 2):
        raise LedgerError("Invalid stagger settings.")
    if bool(config.slippage_bps_by_liquidity_bucket) != bool(config.liquidity_bucket_column):
        raise LedgerError("Supply both the liquidity bucket column and its rates.")
    commission = (config.commission_bps, config.commission_bps_column)
    slippage = (config.slippage_bps, config.slippage_bps_column, config.liquidity_bucket_column)
    split = any((*commission, *slippage, config.market_impact_bps_per_turnover))
    legacy_with_split = config.transaction_cost_bps is not None and split
    if all(commission) or sum(map(bool, slippage)) > 1 or legacy_with_split:
        raise LedgerError("Ambiguous trading rates.")
    return config


def _flag(value: object) -> bool:
    if isinstance(value, str):
        value = value.strip().lower()
    if not pd.isna(value):
        if value in (True, "1", "true"):
            return True
        if value in (False, "0", "false"):
            return False
    raise LedgerError(f"Invalid trading flag {value!r}.")


def quotes(
    frame: pd.DataFrame, config: BacktestConfig, weight_column: str,
    *, close_only: bool, settling: bool,
) -> dict[pd.Timestamp, dict[str, Quote]]:
    """Group genuine dated inputs, preserving missing sessions and return-index units."""
    if close_only and config.max_participation_rate is not None:
        raise LedgerError("Participation requires volume.")
    if {"weight_change", "executed_weight", "post_return_weight"}.intersection(frame):
        raise LedgerError("Use the original targets and quotes as inputs, before execution.")
    data = validate_price_panel(frame, source="reference quotes", close_only=close_only)
    weight_column = normalize_decision_column(
        weight_column, parameter_name="weight_column", error_factory=LedgerError,
    )
    roles = {f.name: getattr(config, f.name) for f in fields(config) if f.name.endswith("_column")}
    for name, column in {"weight_column": weight_column, **roles}.items():
        if column is None and name != "weight_column":
            continue
        reused_target = column == weight_column and name != "weight_column"
        if column not in data or column in MARKET_FIELDS or reused_target:
            raise LedgerError(f"Invalid {name} {column!r}.")

    def numbers(column: str | None, default: float) -> pd.Series | float:
        if column is None:
            return default
        values = parse_numeric_series(
            data[column], column_name=column, require_finite=True,
            source="reference quotes", error_factory=LedgerError,
        )
        if values.lt(0).any():
            raise LedgerError(f"Negative values in {column}.")
        return values.astype(float)

    rows = data[["date", "symbol"]].copy()
    rows["price"] = data.get("return_close", data.close).astype(float)
    if settling and "raw_close" not in data:
        raise LedgerError("Exit accounting requires raw_close.")
    nominal = settling or "return_close" in data
    rows["nominal"] = numbers("raw_close", 0) if nominal else rows.price
    rows["volume"] = 0.0 if close_only else data["raw_volume" if "return_close" in data else "volume"]
    rows["target"] = parse_numeric_series(
        data[weight_column], column_name=weight_column, allow_missing=True,
        require_finite=True, source="reference quotes", error_factory=LedgerError,
    ).fillna(0).astype(float)
    if settling and (rows.target.lt(0).any() or rows.nominal.le(0).any()):
        raise LedgerError("Settlements require long-only targets and positive nominal prices.")
    rows["bucket"] = numbers(config.rebalance_stagger_column, 0)
    if (rows.bucket % 1 != 0).any() or rows.bucket.ge(config.rebalance_stagger_count or 1).any():
        raise LedgerError("Invalid stagger bucket.")
    rows["limit"] = numbers(config.max_trade_weight_column, inf)
    commission = config.transaction_cost_bps or config.commission_bps
    rows["commission"] = numbers(config.commission_bps_column, commission)
    rows["slippage"] = numbers(config.slippage_bps_column, config.slippage_bps)
    if config.liquidity_bucket_column:
        rates = {b.bucket: b.slippage_bps for b in config.slippage_bps_by_liquidity_bucket}
        if len(rates) != len(config.slippage_bps_by_liquidity_bucket) or any(
            not isfinite(v) or v < 0 for v in rates.values()
        ):
            raise LedgerError("Invalid liquidity rates.")
        rows["slippage"] = data[config.liquidity_bucket_column].astype("string").str.strip().map(rates)
        if rows.slippage.isna().any():
            raise LedgerError("Unmapped liquidity bucket.")
    rows["borrow"] = numbers(config.borrow_fee_bps_column, 0)
    for i, name in enumerate(flag_columns(config)):
        rows[f"flag_{i}"] = True if name is None else data[name].map(_flag)
    sessions = {}
    for date, symbol, *values in rows.sort_values("date", kind="stable").itertuples(index=False, name=None):
        sessions.setdefault(date, {})[symbol] = Quote(*values[:-4], tuple(values[-4:]))
    return sessions


def exits_by_date(
    settlements: pd.DataFrame | None,
    sessions: dict[pd.Timestamp, dict[str, Quote]],
    *, close_only: bool,
) -> dict[pd.Timestamp, dict[str, Exit]]:
    if settlements is None:
        return {}
    dates = list(sessions)
    symbols = {symbol for day in sessions.values() for symbol in day}
    terms = validate_exit_terms(
        settlements if "max_contingent" in settlements else settlements.assign(max_contingent=0),
        symbols, pd.DatetimeIndex(dates), allow_empty=True,
    )
    events = {}
    for term in terms.itertuples():
        date, symbol = term.first_unquoted, term.symbol
        index = dates.index(date)
        lifetime = [i for i, day in enumerate(sessions.values()) if symbol in day]
        if lifetime != list(range(lifetime[0], index)):
            raise LedgerError(f"{symbol} must exit immediately after continuous genuine quotes.")
        quotes = [sessions[dates[index - 1]][symbol]]
        successor = term.successor if term.shares else None
        stock = 0.0
        if successor is not None:
            if successor not in sessions[date]:
                raise LedgerError(f"{date.date()} missing successor {successor}.")
            quotes.append(sessions[date][successor])
            stock = term.shares * quotes[-1].nominal
        if not close_only and any(q.volume <= 0 for q in quotes):
            raise LedgerError("Exit accounting requires genuine traded prices.")
        events.setdefault(date, {})[symbol] = Exit(term.cash, stock, quotes[0].nominal, successor)
    return events
