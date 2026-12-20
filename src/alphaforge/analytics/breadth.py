"""Compare ranked portfolios to matched random books on the same OOS calendar."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.analytics.performance import AnalyticsError, TRADING_DAYS_PER_YEAR
from alphaforge.backtest.breadth import BreadthReplay

_KEYS = ["rule", "weighting", "holdings"]
_RISK = ["annualized_volatility", "max_drawdown"]
_ACTIVITY = ["mean_effective_names", "total_turnover", "total_transaction_cost", "budget_limited_days"]


def path_metrics(dates: pd.DatetimeIndex, books: BreadthReplay) -> pd.DataFrame:
    """Compound each book separately. A calendar boundary never resets a portfolio."""
    net = books.net_return
    if (
        net.ndim != 2 or len(dates) != len(net) or len(dates) < 2
        or not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans
        or not np.isfinite(net).all() or (net <= -1).any()
    ):
        raise AnalyticsError("Invalid net returns or calendar for breadth statistics.")
    growth = 1 + net
    nav = growth.cumprod(axis=0)
    peaks = np.maximum(1, np.maximum.accumulate(nav, axis=0))
    invested = np.isfinite(books.effective_names).sum(axis=0)
    if not invested.all():
        raise AnalyticsError("Cannot compare a breadth path that stayed in cash.")
    metrics = pd.DataFrame({
        "cumulative_return": nav[-1] - 1,
        "annualized_volatility": net.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR),
        "max_drawdown": (nav / peaks - 1).min(axis=0),
        "total_turnover": books.turnover.sum(axis=0),
        "total_transaction_cost": books.transaction_cost.sum(axis=0),
        "budget_limited_days": books.budget_limited.sum(axis=0),
        "mean_effective_names": np.nansum(books.effective_names, axis=0) / invested,
    })
    for year in dates.year.unique():
        metrics[f"return_{year}"] = growth[dates.year == year].prod(axis=0) - 1
    if not np.isfinite(metrics).all().all():
        raise AnalyticsError("Non-finite metric in breadth comparison.")
    return metrics


def _compare(observed: float, controls: np.ndarray, pool: float) -> dict:
    """Empirical percentile with half credit for ties, including the full-pool control."""
    low, median, high = np.quantile(controls, [0.05, 0.5, 0.95], method="linear")
    diff = observed - controls
    return {
        "momentum_return": observed, "pool_return": pool,
        "random_return_p05": low, "random_return_median": median, "random_return_p95": high,
        "return_percentile": ((diff > 1e-12).sum() + 0.5 * (abs(diff) <= 1e-12).sum()) / len(diff),
        "ranking_gap": observed - median, "random_gap_to_pool": median - pool,
        "gap_to_pool": observed - pool,
    }


def compare_breadth(
    momentum: pd.DataFrame, random: pd.DataFrame, *, holdings: list[int], draws: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare like-for-like returns; keep both random policies and every width."""
    expected = pd.MultiIndex.from_product([["fixed", "rolling"], ["equal", "score"], holdings])
    ranked = momentum.set_index(_KEYS)
    periods = [name for name in ranked if name.startswith("return_")]
    if (
        not ranked.index.is_unique or not ranked.index.sort_values().equals(expected.sort_values())
        or random[_KEYS + ["control", "draw"]].isna().any().any()
        or not np.isfinite(ranked).all().all()
        or not np.isfinite(random[ranked.columns]).all().all()
    ):
        raise AnalyticsError("Incomplete or invalid breadth comparisons.")
    pool = ranked.loc[("fixed", "equal", max(holdings))]
    rows, years = [], []
    for key, part in random.groupby([*_KEYS, "control"], sort=False):
        if (
            key[:3] not in ranked.index or key[3] not in {"weekly", "persistent"}
            or not np.array_equal(np.sort(part.draw.to_numpy()), np.arange(draws))
        ):
            raise AnalyticsError("Missing, repeated or unexpected random path.")
        observed = ranked.loc[key[:3]]
        if key[1:3] == ("equal", max(holdings)) and not (
            np.allclose(observed, pool, rtol=0, atol=1e-12)
            and np.allclose(part[ranked.columns], pool.to_numpy(), rtol=0, atol=1e-12)
        ):
            raise AnalyticsError("Full-pool equal weights must match under every permutation.")

        info = dict(zip([*_KEYS, "control"], key, strict=True), draws=draws)
        summary = _compare(
            observed.cumulative_return, part.cumulative_return.to_numpy(), pool.cumulative_return,
        )
        row = {**info, **summary}
        for field in [*_RISK, *_ACTIVITY]:
            row[f"momentum_{field}"] = observed[field]
            row[f"random_{field}_median"] = part[field].median()
        for field in _RISK:
            row[f"random_{field}_p05"], row[f"random_{field}_p95"] = part[field].quantile([0.05, 0.95])
        rows.append(row)
        for period in periods:
            years.append({
                **info, "year": int(period.removeprefix("return_")),
                **_compare(observed[period], part[period].to_numpy(), pool[period]),
            })
    if len(rows) != 2 * len(ranked):
        raise AnalyticsError("Both random policies are required for every portfolio.")
    return pd.DataFrame(rows), pd.DataFrame(years)
