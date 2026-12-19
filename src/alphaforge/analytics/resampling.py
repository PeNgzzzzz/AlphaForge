"""Paired resampling and two-sided inference for means of daily observations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from alphaforge.analytics.performance import AnalyticsError
from alphaforge.common.validation import normalize_positive_int


def _block_totals(daily: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(daily)
    wrapped = np.concatenate((daily, daily[:block - 1]))
    prefix = np.vstack((np.zeros(daily.shape[1]), np.cumsum(wrapped, axis=0)))
    last = (n - 1) % block + 1
    return prefix[block:] - prefix[:n], prefix[last:last + n] - prefix[:n]


def circular_mean_bounds(paths: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Extrema over *all* block choices for a dense history, distinct from a CI."""
    normalize_positive_int(block, parameter_name="block", error_factory=AnalyticsError)
    if paths.ndim != 2 or block > len(paths) or not np.isfinite(paths).all():
        raise AnalyticsError("Exact block support requires an uninterrupted finite sample.")
    full, last = _block_totals(paths, block)
    # With replacement the same extreme block may occupy every full position.
    copies = (len(paths) - 1) // block
    lower = (copies * full.min(axis=0) + last.min(axis=0)) / len(paths)
    upper = (copies * full.max(axis=0) + last.max(axis=0)) / len(paths)
    return lower, upper


def circular_block_means(
    paths: np.ndarray, starts: np.ndarray, block: int,
) -> np.ndarray:
    """Resample aligned columns. Whole NaN rows represent dates outside the subset."""
    normalize_positive_int(block, parameter_name="block", error_factory=AnalyticsError)
    if paths.ndim != 2 or not paths.shape[1] or block > len(paths) or np.isinf(paths).any():
        raise AnalyticsError("Expected a session matrix spanning at least one full block.")
    n = len(paths)
    if (
        starts.ndim != 2 or not len(starts) or starts.shape[1] != math.ceil(n / block)
        or not np.issubdtype(starts.dtype, np.integer) or starts.min() < 0 or starts.max() >= n
    ):
        raise AnalyticsError("Expected valid start indices for exactly one resampled history per row.")
    included = np.isfinite(paths[:, 0])
    if not included.any() or not np.all(np.isfinite(paths) == included[:, None]):
        raise AnalyticsError("All columns must share a nonempty date mask.")

    # Prefix sums let one start select an entire block. Carry the inclusion
    # count with the realized outcomes so gaps stay on the trading calendar.
    daily = np.column_stack((np.where(included[:, None], paths, 0.0), included))
    full, last = _block_totals(daily, block)
    result = np.empty((len(starts), paths.shape[1]))
    for offset in range(0, len(starts), 2048):
        batch = starts[offset:offset + 2048]
        sums = last[batch[:, -1]]
        for start in batch[:, :-1].T:
            sums += full[start]
        counts = sums[:, -1:]
        result[offset:offset + len(batch)] = sums[:, :-1] / np.where(counts > 0, counts, np.nan)
    return result


def permuted_means(contributions: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """Sum C[i, permutation[i]] for every test and persistent slot permutation."""
    if (
        contributions.ndim != 3 or not len(contributions)
        or contributions.shape[1] != contributions.shape[2] or not np.isfinite(contributions).all()
    ):
        raise AnalyticsError("Expected finite square contribution matrices.")
    size = contributions.shape[1]
    if (
        size < 2 or orders.ndim != 2 or not len(orders) or orders.shape[1] != size
        or not np.issubdtype(orders.dtype, np.integer)
        or not np.all(np.sort(orders, axis=1) == np.arange(size))
    ):
        raise AnalyticsError("Each draw must permute every membership slot exactly once.")
    # Keep tests contiguous in memory. Each draw uses one mapping for every
    # date in the matrix, including on both sides of a membership change.
    matrices = np.ascontiguousarray(contributions.transpose(1, 2, 0))
    result = np.zeros((len(orders), len(contributions)))
    for offset in range(0, len(orders), 2048):
        batch = orders[offset:offset + 2048]
        totals = result[offset:offset + len(batch)]
        for matrix, destinations in zip(matrices, batch.T, strict=True):
            totals += matrix[destinations]
    return result


def summarize_draws(
    draws: np.ndarray, observed: np.ndarray, *, center: bool, alpha: float, tie_tolerance: float,
) -> pd.DataFrame:
    """Pointwise draw quantiles and absolute-tail p-values with a plus-one correction."""
    if (
        draws.ndim != 2 or observed.shape != (draws.shape[1],) or not len(observed)
        or not np.isfinite(observed).all() or np.isinf(draws).any()
        or not 0 < alpha < 1 or not np.isfinite(tie_tolerance) or tie_tolerance < 0
    ):
        raise AnalyticsError("Invalid observations, resampling array or tail settings.")
    valid = draws[~np.isnan(draws).all(axis=1)]
    if len(valid) < 2 or np.isnan(valid).any():
        raise AnalyticsError("Need at least two valid draws and a shared mask.")
    lower, upper = np.quantile(valid, [alpha / 2, 1 - alpha / 2], axis=0, method="linear")
    # Bootstrap means mimic sampling around the estimate. Permuted matches
    # already come from a null distribution with expectation zero.
    distance = np.abs(valid - observed if center else valid)
    extreme = (distance >= np.abs(observed) - tie_tolerance).sum(axis=0)
    return pd.DataFrame({
        "valid_draws": len(valid), "empty_draws": len(draws) - len(valid),
        "draw_mean": valid.mean(axis=0), "draw_sd": valid.std(axis=0, ddof=1),
        "low": lower, "high": upper, "exceedances": extreme,
        "p": (1 + extreme) / (1 + len(valid)),
    })


def adjust_pvalues(pvalues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Holm family-wise and Benjamini-Hochberg FDR adjustments in original order."""
    if (
        pvalues.ndim != 1 or not len(pvalues) or not np.isfinite(pvalues).all()
        or (pvalues < 0).any() or (pvalues > 1).any()
    ):
        raise AnalyticsError("Supply the full nonempty family of finite p-values in [0, 1].")
    size = len(pvalues)
    order = np.argsort(pvalues, kind="stable")
    sorted_p = pvalues[order].astype(float)
    holm = np.maximum.accumulate(sorted_p * np.arange(size, 0, -1))
    scaled = sorted_p * size / np.arange(1, size + 1)
    bh = np.minimum.accumulate(scaled[::-1])[::-1]
    original = np.argsort(order)
    return np.minimum(holm[original], 1.0), np.minimum(bh[original], 1.0)
