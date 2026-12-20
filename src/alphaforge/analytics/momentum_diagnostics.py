"""Cross-sectional responses on aligned session-by-symbol matrices."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from alphaforge.analytics.factor_diagnostics import FactorDiagnosticsError
from alphaforge.common.validation import normalize_positive_int


def rank_ic(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Spearman per session, ranking both sides only on their common names."""
    if left.ndim != 2 or left.shape != right.shape or np.isinf(left).any() or np.isinf(right).any():
        raise FactorDiagnosticsError("Expected aligned rank inputs without infinite values.")
    paired = np.isfinite(left) & np.isfinite(right)
    midrank = (paired.sum(axis=1, keepdims=True) + 1) / 2

    def centered_ranks(values: np.ndarray) -> np.ndarray:
        ranks = pd.DataFrame(np.where(paired, values, np.nan)).rank(axis=1, method="average")
        return np.where(paired, ranks.to_numpy() - midrank, 0.0)

    x, y = centered_ranks(left), centered_ranks(right)
    scale = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    return np.divide(
        (x * y).sum(axis=1), scale, out=np.full(len(left), np.nan), where=scale > 0,
    )


def rank_groups(scores: np.ndarray, quantiles: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank 1 is strongest. Input columns are in ascending ticker order for ties."""
    normalize_positive_int(quantiles, parameter_name="quantiles", error_factory=FactorDiagnosticsError)
    if scores.ndim != 2 or quantiles < 2 or np.isinf(scores).any():
        raise FactorDiagnosticsError("Expected a score matrix and at least two groups.")
    sizes = np.isfinite(scores).sum(axis=1, keepdims=True)
    if (sizes < quantiles).any() or (sizes % quantiles).any():
        raise FactorDiagnosticsError("Eligible counts must divide into equal-sized groups.")
    ranks = pd.DataFrame(scores).rank(axis=1, method="first", ascending=False).to_numpy()
    groups = quantiles - (ranks - 1) // (sizes // quantiles)
    # Ticker order alone carries no information on a flat day.
    groups[np.nanmax(scores, axis=1) == np.nanmin(scores, axis=1)] = np.nan
    return ranks, groups


def daily_response(
    scores: np.ndarray, groups: np.ndarray, returns: np.ndarray, quantiles: int,
) -> pd.DataFrame:
    """Keep the entire origin cohort, even if a member exits before the label ends."""
    if scores.shape != groups.shape or scores.shape != returns.shape:
        raise FactorDiagnosticsError("Scores, groups and returns must align.")
    eligible = np.isfinite(scores)
    if not np.isfinite(returns[eligible]).all():
        raise FactorDiagnosticsError("Missing or invalid return for an eligible name.")
    buckets = {}
    for quantile in range(1, quantiles + 1):
        selected = groups == quantile
        count = selected.sum(axis=1)
        total = np.where(selected, returns, 0.0).sum(axis=1)
        buckets[f"q{quantile}"] = np.divide(
            total, count, out=np.full(len(scores), np.nan), where=count > 0,
        )
    rows = pd.DataFrame(buckets)
    rises = (np.diff(rows.to_numpy(), axis=1) > 0).sum(axis=1)
    return rows.assign(
        observations=eligible.sum(axis=1), rank_ic=rank_ic(scores, returns),
        spread=rows[f"q{quantiles}"] - rows.q1,
        adjacent_rises=np.where(rows.q1.notna(), rises, np.nan),
    )


def hac_mean_se(values: np.ndarray, lags: int) -> float:
    """Bartlett HAC for a mean. NaNs exclude sessions without closing time gaps."""
    normalize_positive_int(lags, parameter_name="lags", error_factory=FactorDiagnosticsError)
    if values.ndim != 1 or np.isinf(values).any():
        raise FactorDiagnosticsError("Expected one session series without infinite values.")
    valid = np.isfinite(values)
    count = int(valid.sum())
    if count < 2:
        return math.nan
    sample = values[valid]
    if sample.min() == sample.max():
        return 0.0
    residual = np.where(valid, values - sample.mean(), 0.0)
    variance = residual @ residual
    for lag in range(1, min(lags + 1, len(values))):
        variance += 2 * (1 - lag / (lags + 1)) * (residual[lag:] @ residual[:-lag])
    return math.sqrt(max(0.0, variance)) / count


def summarize_response(
    daily: pd.DataFrame, mask: np.ndarray, *, quantiles: int, hac_lags: int,
) -> dict[str, float | int]:
    """Aggregate with equal date weights on the original trading-session grid."""
    if mask.shape != (len(daily),) or mask.dtype != bool:
        raise FactorDiagnosticsError("Expected one boolean flag per session.")
    rows = daily.loc[mask]
    ic, spread = rows.rank_ic.dropna(), rows.spread.dropna()
    columns = [f"q{q}" for q in range(1, quantiles + 1)]
    means = rows[columns].mean()
    std = 0.0 if len(ic) > 1 and ic.min() == ic.max() else ic.std(ddof=1)
    return {
        "origins": len(rows), "valid_ic_days": len(ic),
        "mean_rank_ic": ic.mean(), "ic_std": std,
        "ic_ir": ic.mean() / std if std > 0 else math.nan,
        "positive_ic_rate": ic.gt(0).mean(),
        "ic_hac_se": hac_mean_se(daily.rank_ic.where(mask).to_numpy(), hac_lags),
        "group_days": len(spread), **means.to_dict(),
        "spread": spread.mean(), "positive_spread_rate": spread.gt(0).mean(),
        "spread_hac_se": hac_mean_se(daily.spread.where(mask).to_numpy(), hac_lags),
        "adjacent_rises": int((np.diff(means) > 0).sum()) if len(spread) else math.nan,
        "strict_monotone_rate": rows.adjacent_rises.dropna().eq(quantiles - 1).mean(),
    }
