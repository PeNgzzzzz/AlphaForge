"""Shared random stock panels for separating breadth and historical size mix."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from alphaforge.analytics.momentum_diagnostics import rank_ic
from alphaforge.analytics.performance import AnalyticsError
from alphaforge.analytics.resampling import circular_block_means
from alphaforge.common.validation import normalize_positive_int


def size_strata(
    sizes: pd.DataFrame, *, opening: pd.Index, dow: pd.Index, symbols: pd.Index,
    first_decision: pd.Timestamp, controls: dict,
) -> np.ndarray:
    """Use only a filed, pre-decision ranking. Reserve -1 for DJIA and 0 for unrated."""
    fields = {"symbol", "as_of", "filed", "schedule_position", "size_rank"}
    as_of, filed = pd.Timestamp(controls["size_as_of"]), pd.Timestamp(controls["filed"])
    bins = controls["deciles"]
    expected = np.arange(1, len(opening) + 1)
    if (
        not fields <= set(sizes) or not as_of < filed < first_decision
        or not sizes.as_of.eq(controls["size_as_of"]).all() or not sizes.filed.eq(controls["filed"]).all()
        or not sizes.symbol.is_unique or set(sizes.symbol) != set(opening)
        or not opening.isin(symbols).all() or not dow.isin(opening).all() or not dow.is_unique
        or not np.array_equal(np.sort(sizes.size_rank), expected)
        or not np.array_equal(np.sort(sizes.schedule_position), expected)
    ):
        raise AnalyticsError("Expected a complete, unique size ranking filed before the first decision.")
    ranks = sizes.set_index("symbol").size_rank
    strata = 1 + (ranks - 1) * bins // len(ranks)
    counts = np.bincount(strata.loc[dow].to_numpy(dtype=int), minlength=bins + 1)[1:]
    if not np.array_equal(counts, controls["matched_counts"]):
        raise AnalyticsError("Historical DJIA size mix differs from the protocol.")
    strata.loc[dow] = -1
    return strata.reindex(symbols, fill_value=0).to_numpy(dtype=int)


def priority_keys(symbols: pd.Index, *, draws: int, seed: int) -> np.ndarray:
    """A symbol's random priorities never depend on future additions to the pool."""
    for key, value in [("draws", draws), ("seed", seed)]:
        normalize_positive_int(value, parameter_name=key, error_factory=AnalyticsError)
    if symbols.empty or not symbols.is_unique or not symbols.is_monotonic_increasing:
        raise AnalyticsError("Use a nonempty, sorted list of unique symbols.")
    columns = []
    for symbol in symbols:
        code = int.from_bytes(hashlib.sha256(symbol.encode()).digest(), "big")
        columns.append(np.random.PCG64([seed, 9, code]).random_raw(draws))
    return np.column_stack(columns).astype("<u8")


def sample_panels(
    pool: np.ndarray, strata: np.ndarray, keys: np.ndarray, counts: list[int],
) -> dict[str, np.ndarray]:
    """One selection per draw, in symbol order for the original score tie-break."""
    if (
        pool.ndim != 1 or pool.dtype != bool or strata.shape != pool.shape
        or keys.ndim != 2 or not len(keys) or keys.shape[1] != len(pool)
        or not counts or min(counts) < 0 or sum(counts) == 0
    ):
        raise AnalyticsError("Invalid control pool, strata, priorities or size counts.")

    def pick(mask: np.ndarray, count: int) -> np.ndarray:
        members = np.flatnonzero(mask)
        if len(members) < count:
            raise AnalyticsError("Insufficient eligible securities in a control stratum.")
        order = np.argsort(keys[:, members], axis=1, kind="stable")[:, :count]
        return members[order]

    matched = [
        pick(pool & (strata == group), count)
        for group, count in enumerate(counts, start=1) if count
    ]
    return {
        "random_30": np.sort(pick(pool, sum(counts))),
        "eligible_30": np.sort(pick(pool & (strata > 0), sum(counts))),
        "matched_30": np.sort(np.column_stack(matched)),
    }


def panel_response(scores: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Daily Spearman and gross top-minus-bottom means on each row's own names."""
    if (
        scores.ndim != 2 or returns.shape != scores.shape or scores.shape[1] < 5
        or not np.isfinite(scores).all() or not np.isfinite(returns).all()
    ):
        raise AnalyticsError("Each control requires aligned finite scores and labels.")
    ic = rank_ic(scores, returns)
    if not np.isfinite(ic).all():
        raise AnalyticsError("A control cross-section has undefined rank correlation.")
    order = np.argsort(-scores, axis=1, kind="stable")
    ordered = np.take_along_axis(returns, order, axis=1)
    width = scores.shape[1] // 5
    spread = ordered[:, :width].mean(axis=1) - ordered[:, -width:].mean(axis=1)
    return np.column_stack((ic, spread))


def control_paths(
    pool: np.ndarray, scores: dict[str, np.ndarray], returns: np.ndarray,
    strata: np.ndarray, keys: np.ndarray, counts: list[int],
) -> tuple[dict, pd.DataFrame]:
    """Average by date across draws and by draw across dates. Never pool stock-days."""
    if (
        pool.ndim != 2 or not len(pool) or pool.shape != returns.shape or not scores
        or any(matrix.shape != pool.shape for matrix in scores.values())
    ):
        raise AnalyticsError("Expected aligned date-by-security matrices.")
    daily, totals = {}, {}
    for day, members in enumerate(pool):
        # Reuse the same persistent draws until eligibility actually changes.
        if day == 0 or not np.array_equal(members, pool[day - 1]):
            panels = sample_panels(members, strata, keys, counts)
        for name, chosen in panels.items():
            outcomes = returns[day, chosen]
            for rule, matrix in scores.items():
                response = panel_response(matrix[day, chosen], outcomes)
                key = name, rule
                if day == 0:
                    daily[key] = np.empty((len(pool), 2))
                    totals[key] = np.zeros_like(response)
                daily[key][day] = response.mean(axis=0)
                totals[key] += response
    paths = pd.concat([
        pd.DataFrame(values / len(pool), columns=["rank_ic", "spread"]).assign(
            panel=name, rule=rule, draw=np.arange(len(keys)),
        )
        for (name, rule), values in totals.items()
    ], ignore_index=True)
    return daily, paths


def paired_effects(
    paths: pd.DataFrame, starts: np.ndarray, *, block: int, alpha: float,
) -> pd.DataFrame:
    """Decompose refit minus DJIA, with same-date block intervals conditional on the draws."""
    pairs = {
        "breadth": ("transferred", "random_30"),
        "eligibility": ("random_30", "eligible_30"),
        "size_mix": ("eligible_30", "matched_30"),
        "other_composition": ("matched_30", "djia"),
        "refit": ("sp500", "transferred"),
        "total": ("sp500", "djia"),
    }
    records = []
    for (rule, metric), rows in paths.groupby(["rule", "metric"], sort=False):
        if not rows.decision_date.is_unique or not rows.decision_date.is_monotonic_increasing:
            raise AnalyticsError("Paired comparisons require unique ordered dates.")
        differences = np.column_stack([rows[a] - rows[b] for a, b in pairs.values()])
        if not np.isfinite(differences).all() or not np.allclose(
            differences[:, :-1].sum(axis=1), differences[:, -1], rtol=0, atol=1e-12,
        ):
            raise AnalyticsError("Paired effects must reconcile on every date.")
        draws = circular_block_means(differences, starts, block)
        low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
        for col, (effect, (a, b)) in enumerate(pairs.items()):
            records.append({
                "rule": rule, "metric": metric, "effect": effect, "left": a, "right": b,
                "origins": len(rows), "difference": differences[:, col].mean(),
                "low": low[col], "high": high[col],
            })
    return pd.DataFrame(records)
