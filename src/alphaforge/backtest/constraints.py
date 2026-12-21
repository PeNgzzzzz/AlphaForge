"""Execution flags, capacity and portfolio-wide funding and turnover limits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.backtest.validation import BacktestError
from alphaforge.common.validation import parse_numeric_series
from alphaforge.data.adjusted_prices import as_traded_columns

TURNOVER_LIMIT_TOLERANCE = 1e-12


def prepare_rebalance_stagger_values(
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


def prepare_bool_values(
    panel: pd.DataFrame,
    *,
    column_name: str | None,
    parameter_name: str,
    source: str,
) -> pd.Series:
    """Return strict row-level boolean values for optional execution flags."""
    if column_name is None:
        return pd.Series(True, index=panel.index, dtype="bool")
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


def prepare_participation_trade_weight_limit(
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


def prepare_max_trade_weight_values(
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


def apply_cash_limit(
    previous: np.ndarray, proposed: np.ndarray, target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fund long-only buys from unallocated weight and executable sales."""
    # Only today's delayed target can authorize leverage. Signed books have
    # separate short/borrow rules and a buy may be a required short cover.
    ceiling = max(1.0, float(target.sum()))
    if (
        proposed.sum() <= ceiling + TURNOVER_LIMIT_TOLERANCE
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
    if available <= TURNOVER_LIMIT_TOLERANCE:
        # Rounding a fully invested book must not create a position or a fee.
        return after_sales, buys
    scale = available / float(trades[buys].sum())
    return np.where(buys, previous + trades * scale, proposed), buys


def apply_turnover_limit(
    previous: np.ndarray, proposed: np.ndarray, limit: float | None,
) -> tuple[np.ndarray, bool]:
    """Scale the funded trades together when a session or period cap binds."""
    if limit is None:
        return proposed, False
    trade = proposed - previous
    turnover = float(np.abs(trade).sum())
    if turnover <= limit + TURNOVER_LIMIT_TOLERANCE:
        return proposed, False
    return previous + trade * (limit / turnover), True
