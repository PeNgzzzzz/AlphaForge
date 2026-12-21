"""Batch equal-calendar portfolios under the locked DJIA execution assumptions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.backtest.constraints import TURNOVER_LIMIT_TOLERANCE as _TOL
from alphaforge.backtest.validation import BacktestError
from alphaforge.common.config import BacktestConfig

# Reject any different execution contract. The general engine remains the
# reference for signal timing, positions, turnover and net performance.
EXECUTION = BacktestConfig(
    signal_delay=1, fill_timing="next_close", rebalance_frequency="weekly",
    commission_bps=1.0, slippage_bps=2.0, execution_horizon_periods=3,
    max_turnover=1.0, turnover_budget=2.0, turnover_budget_frequency="monthly",
)


@dataclass(frozen=True)
class BreadthReplay:
    """Columns are independent books. Retain the first book's weights for audit."""

    net_return: np.ndarray
    turnover: np.ndarray
    transaction_cost: np.ndarray
    budget_limited: np.ndarray
    effective_names: np.ndarray
    first_weights: np.ndarray


def _fund_buys(held: np.ndarray, proposed: np.ndarray) -> None:
    """Keep sales and scale buys when some old positions cannot yet be sold."""
    over = proposed.sum(axis=1) > 1 + _TOL
    if over.any():
        before, after = held[over], proposed[over]
        sold = np.minimum(before, after)
        buys = after - sold
        available = 1 - sold.sum(axis=1)
        required = buys.sum(axis=1)
        scale = np.divide(
            available, required, out=np.zeros_like(available),
            where=(available > _TOL) & (required > 0),
        )
        proposed[over] = sold + buys * scale[:, None]


def _limit(
    held: np.ndarray, proposed: np.ndarray, cap: float | np.ndarray,
) -> np.ndarray:
    """Apply a proportional cap in place and flag affected portfolios."""
    change = proposed - held
    volume = np.abs(change).sum(axis=1)
    limited = volume > cap + _TOL
    if limited.any():
        scale = np.divide(cap, volume, where=limited, out=np.ones_like(volume))
        proposed[limited] = held[limited] + change[limited] * scale[limited, None]
    return limited


def replay_breadth(
    returns: pd.DataFrame, starts: pd.DatetimeIndex, names: np.ndarray, weights: np.ndarray,
    *, execution: BacktestConfig,
) -> BreadthReplay:
    """Replay pre-lagged targets [book, scheduled date, rank] with shared rank weights."""
    if execution != EXECUTION:
        raise BacktestError("Batch replay supports only the frozen DJIA execution settings.")
    dates = returns.index
    assets = returns.to_numpy(dtype=float)
    if (
        returns.empty or not isinstance(dates, pd.DatetimeIndex)
        or not dates.is_monotonic_increasing or not dates.is_unique or dates.hasnans
        or not returns.columns.is_unique or not np.isfinite(assets).all() or (assets <= -1).any()
        or starts.empty or not starts.is_unique or not starts.is_monotonic_increasing
        or not starts.isin(dates).all()
    ):
        raise BacktestError("Invalid return panel or scheduled dates for breadth replay.")
    if (
        names.ndim != 3 or not names.size or names.shape[1:] != weights.shape
        or len(weights) != len(starts) or not np.issubdtype(names.dtype, np.integer)
        or names.min() < 0 or names.max() >= len(returns.columns)
        or (np.diff(np.sort(names, axis=2), axis=2) == 0).any()
        or not np.isfinite(weights).all() or (weights <= 0).any()
        or (weights > 0.6 + _TOL).any()
        or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=_TOL)
    ):
        raise BacktestError("Expected distinct names and fully invested, capped rank weights.")

    count = names.shape[0]
    shape = (len(dates), count)
    result = BreadthReplay(
        np.empty(shape), np.empty(shape), np.empty(shape), np.zeros(shape, dtype=bool),
        np.full(shape, np.nan), np.empty(assets.shape),
    )
    held = np.zeros((count, assets.shape[1]))
    target = np.zeros_like(held)
    remaining = np.zeros_like(held, dtype=np.int8)
    rows = np.arange(count)[:, None]
    months = dates.to_period("M")
    budget = np.empty(count)
    fee = (execution.commission_bps + execution.slippage_bps) / 10_000
    for day, event in enumerate(starts.get_indexer(dates)):
        if day == 0 or months[day] != months[day - 1]:
            budget.fill(execution.turnover_budget)
        if event >= 0:
            target.fill(0.0)
            target[rows, names[:, event]] = weights[event]
            remaining.fill(execution.execution_horizon_periods)

        traded = held
        if remaining.any():
            # A symbol that completed its plan must be allowed to drift while
            # another symbol's remaining slices carry across a fold or month.
            gap = target - held
            active = remaining > 0
            remaining[np.abs(gap) <= _TOL] = 0
            traded = held + np.where(active, gap / np.maximum(remaining, 1), 0.0)
            _fund_buys(held, traded)
            _limit(held, traded, execution.max_turnover)
            result.budget_limited[day] = _limit(held, traded, budget)
            remaining = np.where(
                (remaining > 1) & (np.abs(target - traded) > _TOL), remaining - 1, 0,
            )

        volume = np.abs(traded - held).sum(axis=1)
        budget -= volume
        budget[budget <= _TOL] = 0
        gross = (traded * assets[day]).sum(axis=1)
        result.first_weights[day] = traded[0]
        result.turnover[day] = volume
        result.transaction_cost[day] = volume * fee
        result.net_return[day] = gross - result.transaction_cost[day]
        if (result.net_return[day] <= -1).any() or not np.isfinite(result.net_return[day]).all():
            raise BacktestError("Non-positive or invalid net growth in breadth replay.")
        squares = (traded ** 2).sum(axis=1)
        np.divide(traded.sum(axis=1) ** 2, squares, out=result.effective_names[day], where=squares > 0)
        # Match the daily engine's gross price drift and separate fee deduction.
        held = traded * ((1 + assets[day]) / (1 + gross[:, None]))
    return result
