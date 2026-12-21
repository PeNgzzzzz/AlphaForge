"""Resolve fee models and charge realized trades and short exposure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from alphaforge.backtest.constraints import TURNOVER_LIMIT_TOLERANCE
from alphaforge.backtest.settlements import carry_execution_rates
from alphaforge.backtest.validation import (
    BacktestError,
    check_execution_inputs,
    normalize_non_negative_float,
    normalize_optional_column_name,
)
from alphaforge.common.validation import normalize_non_empty_string

_BORROW_COST_TRADING_DAYS_PER_YEAR = 252.0


@dataclass(frozen=True)
class TradingCosts:
    """Validated scalar rates and optional row-level overrides, all in basis points."""

    commission_bps: float
    slippage_bps: float = 0.0
    commission_bps_column: str | None = None
    slippage_bps_column: str | None = None
    liquidity_bucket_column: str | None = None
    slippage_bps_by_liquidity_bucket: dict[str, float] | None = None
    market_impact_bps_per_turnover: float = 0.0


def resolve_cost_bps(
    *,
    transaction_cost_bps: float | None,
    commission_bps: float,
    slippage_bps: float,
    commission_bps_column: str | None,
    slippage_bps_column: str | None,
    liquidity_bucket_column: str | None,
    slippage_bps_by_liquidity_bucket: Mapping[str, float] | None,
    market_impact_bps_per_turnover: float,
) -> TradingCosts:
    """Resolve legacy and split transaction cost inputs."""
    commission_bps_column = normalize_optional_column_name(
        commission_bps_column,
        parameter_name="commission_bps_column",
    )
    slippage_bps_column = normalize_optional_column_name(
        slippage_bps_column,
        parameter_name="slippage_bps_column",
    )
    liquidity_bucket_column = normalize_optional_column_name(
        liquidity_bucket_column,
        parameter_name="liquidity_bucket_column",
    )
    slippage_bps_by_liquidity_bucket = (
        _normalize_slippage_bps_by_liquidity_bucket(
            slippage_bps_by_liquidity_bucket,
        )
    )
    commission_bps = normalize_non_negative_float(
        commission_bps,
        parameter_name="commission_bps",
    )
    slippage_bps = normalize_non_negative_float(
        slippage_bps,
        parameter_name="slippage_bps",
    )
    market_impact_bps_per_turnover = normalize_non_negative_float(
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
        return TradingCosts(
            commission_bps=normalize_non_negative_float(
                transaction_cost_bps, parameter_name="transaction_cost_bps",
            ),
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

    return TradingCosts(
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        commission_bps_column=commission_bps_column,
        slippage_bps_column=slippage_bps_column,
        liquidity_bucket_column=liquidity_bucket_column,
        slippage_bps_by_liquidity_bucket=slippage_bps_by_liquidity_bucket,
        market_impact_bps_per_turnover=market_impact_bps_per_turnover,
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
        bucket = normalize_non_empty_string(
            raw_bucket,
            parameter_name="slippage_bps_by_liquidity_bucket key",
            error_factory=BacktestError,
        )
        if bucket in normalized:
            raise BacktestError(
                "slippage_bps_by_liquidity_bucket contains duplicate "
                f"bucket '{bucket}'."
            )
        normalized[bucket] = normalize_non_negative_float(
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


def attach_borrow_cost_fields(
    panel: pd.DataFrame,
    *,
    borrow_fee_bps_column: str | None,
    source: str,
) -> pd.DataFrame:
    """Attach explicit annualized short borrow fee diagnostics to a panel."""
    borrow_fee_bps_column = normalize_optional_column_name(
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


def attach_costs(
    panel: pd.DataFrame,
    *,
    frame: pd.DataFrame,
    weight_column: str,
    rates: TradingCosts,
    borrow_fee_bps_column: str | None,
    has_settlements: bool,
    include_rates: bool,
) -> pd.DataFrame:
    """Charge fills after positions are marked. Retain variable rates for ledger exports."""
    commission_bps_column = rates.commission_bps_column
    slippage_bps_column = rates.slippage_bps_column
    liquidity_bucket_column = rates.liquidity_bucket_column
    if has_settlements:
        carry_execution_rates(
            panel, commission_bps_column, slippage_bps_column, liquidity_bucket_column, borrow_fee_bps_column,
        )
    check_execution_inputs(
        frame, weight_column.strip(), commission_bps_column=commission_bps_column,
        slippage_bps_column=slippage_bps_column, liquidity_bucket_column=liquidity_bucket_column,
        borrow_fee_bps_column=borrow_fee_bps_column,
    )
    commission_bps_values = _prepare_cost_bps_values(
        panel,
        column_name=commission_bps_column,
        default_bps=rates.commission_bps,
        parameter_name="commission_bps_column",
        source="daily backtest input",
    )
    slippage_bps_values = _prepare_cost_bps_values(
        panel,
        column_name=slippage_bps_column,
        default_bps=rates.slippage_bps,
        parameter_name="slippage_bps_column",
        source="daily backtest input",
    )
    if liquidity_bucket_column is not None:
        slippage_bps_values = _prepare_liquidity_bucket_slippage_bps_values(
            panel,
            column_name=liquidity_bucket_column,
            slippage_bps_by_bucket=rates.slippage_bps_by_liquidity_bucket,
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
        * (rates.market_impact_bps_per_turnover * panel["turnover_contribution"])
        / 10_000.0
    )
    panel["trading_cost_contribution"] = (
        panel["commission_cost_contribution"]
        + panel["slippage_cost_contribution"]
        + panel["market_impact_cost_contribution"]
    )
    panel = attach_borrow_cost_fields(
        panel,
        borrow_fee_bps_column=borrow_fee_bps_column,
        source="daily backtest input",
    )
    panel["transaction_cost_contribution"] = (
        panel["trading_cost_contribution"] + panel["borrow_cost_contribution"]
    )
    if include_rates:
        # Keep the actual pricing inputs, including rows with no executions.
        if commission_bps_column is not None:
            panel["commission_rate_bps"] = commission_bps_values
        if slippage_bps_column is not None or liquidity_bucket_column is not None:
            panel["slippage_rate_bps"] = slippage_bps_values
    return panel


def cost_bps_per_realized_turnover(
    cost: pd.Series,
    turnover: pd.Series,
) -> pd.Series:
    """Convert realized weight-turnover costs to bps, leaving no-trade days missing."""
    cost_values = cost.astype(float)
    turnover_values = turnover.astype(float)
    realized_bps = pd.Series(np.nan, index=cost.index, dtype="float64")
    valid_turnover = turnover_values.gt(TURNOVER_LIMIT_TOLERANCE)
    realized_bps.loc[valid_turnover] = (
        cost_values.loc[valid_turnover]
        / turnover_values.loc[valid_turnover]
        * 10_000.0
    )
    return realized_bps
