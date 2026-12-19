"""Paired spread bounds for a seated missing label and a blocked name of unknown rank."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from alphaforge.analytics.performance import AnalyticsError
from alphaforge.analytics.vacancy_ranks import rank_panel


@dataclass(frozen=True)
class _Contrast:
    known: float
    coefficient: float
    # One pair of incumbent tail cutoffs per draw and lookback.
    cutoffs: tuple[np.ndarray, ...]
    width: int
    present: np.ndarray
    restored: np.ndarray


def _rank(
    panels: dict[str, np.ndarray], scores: np.ndarray, outcomes: np.ndarray, entrant: int, missing: int,
) -> _Contrast:
    """Hold the entrant between the tails and collect signed counts before dividing."""
    small, large = panels["index_small"], panels["index_large"]
    if small.ndim != 2 or small.shape != large.shape or np.isin(large, [entrant, missing]).any():
        raise AnalyticsError("Expected paired panels and two small-cap gaps.")
    latent = np.arange(len(outcomes)) == entrant
    counts = np.zeros(len(outcomes), dtype=np.int64)
    cutoffs = []
    width = small.shape[1] // 5
    for panel, sign in ((small, 1), (large, -1)):
        for signal, side in zip(scores, (-sign, sign), strict=True):
            ranked = rank_panel(panel, signal, latent)
            high = ranked.order[:, :width]
            last = panel.shape[1] - ranked.unknown
            low = np.take_along_axis(ranked.order, last[:, None] - width + np.arange(width), axis=1)
            counts += side * np.bincount(high.ravel(), minlength=len(counts))
            counts -= side * np.bincount(low.ravel(), minlength=len(counts))
            if sign == 1:
                cutoffs.append(np.column_stack((low[:, 0], high[:, -1])))
    members = np.unique(np.concatenate((small, large)))
    observed = members[(members != entrant) & (members != missing)]
    if not np.isfinite(outcomes[observed]).all():
        raise AnalyticsError("Unexpected additional missing endpoint.")
    divisor = len(small) * width
    return _Contrast(
        float(np.sum(outcomes[observed] * counts[observed]) / divisor),
        float(counts[missing] / divisor), tuple(cutoffs), width,
        (small == entrant).any(axis=1), (small == missing).any(axis=1),
    )


def _sweep(
    before: _Contrast, after: _Contrast, path: int, signal: np.ndarray, entrant: int,
    values: np.ndarray, payoff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate every distinct joint tail assignment, including exact ticker ties."""
    # The two matches can have different marginal stocks. Sweep their union
    # so the entrant has the same underlying score in both cells.
    levels = np.unique(np.concatenate([
        signal[cell.cutoffs[path][cell.present]].ravel() for cell in (before, after)
    ]))
    # Even columns are open intervals, odd columns are exact scores.
    points = np.arange(2 * len(levels) + 1)

    def shifts(cell: _Contrast) -> np.ndarray:
        edges = cell.cutoffs[path]
        first_win = 2 * np.searchsorted(levels, signal[edges]) + 1 + (entrant > edges)
        low, high = edges.T
        short = points < first_win[:, :1]
        long = points >= first_win[:, 1:]
        delta = short * (values[low] - payoff)[:, None] + long * (payoff - values[high])[:, None]
        return np.where(cell.present[:, None], delta / cell.width, 0.)

    return shifts(before), shifts(after)


def _limits(shifts: np.ndarray) -> np.ndarray:
    """Allow a different score per draw, then require one score across all draws."""
    shared = shifts.mean(axis=0)
    return np.array([shifts.min(axis=1).mean(), shifts.max(axis=1).mean(), shared.min(), shared.max()])


def paired_bounds(
    panels: dict[str, dict[str, np.ndarray]], rows: pd.DataFrame, *, missing: str, entrant: str,
    claim: float, lower: float, upper: float, same_path: bool,
) -> list[dict]:
    """Recompute all four cells on the shared day with one unknown rank and one known score."""
    if (
        set(panels) != {"observed", "vacancies", "endpoints", "combined"}
        or not rows.index.is_unique or not rows.index.is_monotonic_increasing
        or entrant == missing or not {entrant, missing} <= set(rows.index)
        or not np.isfinite([lower, upper, claim]).all() or lower >= upper
    ):
        raise AnalyticsError("Invalid paired cells, names or return range.")
    new, held = rows.index.get_indexer([entrant, missing])
    scores = rows[["rolling", "sp600"]].to_numpy(dtype=float).T
    outcomes = rows.outcome.to_numpy(dtype=float, copy=True)
    if (
        not np.isnan(scores[:, new]).all() or not np.isfinite(scores[:, held]).all()
        or not np.isnan(outcomes[[new, held]]).all()
        or (same_path and not np.array_equal(scores[0], scores[1], equal_nan=True))
    ):
        raise AnalyticsError("Expected an unknown entrant score and a known incumbent score.")
    cells = {key: _rank(panel, scores, outcomes, new, held) for key, panel in panels.items()}
    original, labels = cells["observed"], cells["endpoints"]
    before, after = cells["vacancies"], cells["combined"]
    if (
        len({len(cell.present) for cell in cells.values()}) != 1
        or original.present.any() or labels.present.any() or original.restored.any() or before.restored.any()
    ):
        raise AnalyticsError("Unpaired draws or a gap leaked into its control cell.")

    records = []
    for scale, payoffs in (("claim", (claim,)), ("free", (lower, upper))):
        extremes = []
        examples = {}
        for label, payoff in product((lower, upper), payoffs):
            # Hypothetical labels live only in this private array. The
            # incumbent keeps its observed score even when it is displaced.
            outcomes[held] = label
            restored = labels.known + labels.coefficient * label
            both = after.known + after.coefficient * label
            cross = (both - restored) - (before.known - original.known)
            bounds = np.repeat(np.array([before.known, both, cross])[:, None], 4, axis=1)
            example = both
            if not same_path and (before.present.any() or after.present.any()):
                for path, sign in enumerate((-1, 1)):
                    left, right = _sweep(before, after, path, scores[path], new, outcomes, payoff)
                    example += sign * right[:, 0 if path == 0 else -1].mean()
                    for i, change in enumerate((left, right, right - left)):
                        bounds[i] += _limits(sign * change)
            if scale == "claim" or payoff == label:
                examples["bottom_to_top_negative" if label == lower else "bottom_to_top_positive"] = example
            extremes.append(bounds)
        # Once placements are fixed every cell and their paired difference
        # are affine in the two payoffs. The box corners suffice.
        low, high = np.min(extremes, axis=0), np.max(extremes, axis=0)
        record = {
            "values": scale, "observed": original.known, "endpoint_known": labels.known,
            "endpoint_coefficient": labels.coefficient, "vacancy_interior": before.known,
            "combined_known": after.known, "combined_coefficient": after.coefficient,
            "entrant_draws": int(after.present.sum()), "incumbent_draws": int(after.restored.sum()),
            "together_draws": int((after.present & after.restored).sum()),
            **examples,
        }
        for i, name in enumerate(("vacancy", "combined", "cross")):
            record.update({
                name + "_low": low[i, 0], name + "_high": high[i, 1],
                name + "_shared_low": low[i, 2], name + "_shared_high": high[i, 3],
            })
        records.append(record)
    return records
