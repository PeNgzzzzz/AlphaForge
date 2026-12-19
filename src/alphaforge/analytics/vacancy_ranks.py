"""Rerank survivors and bound the Q5 minus Q1 spread when some ranks are unknown."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from alphaforge.analytics.performance import AnalyticsError


@dataclass(frozen=True)
class Ranking:
    # Strongest observed score first, then explicitly unidentified names.
    order: np.ndarray
    unknown: np.ndarray

    @property
    def width(self) -> int:
        return self.order.shape[1] // 5


def rank_panel(members: np.ndarray, scores: np.ndarray, unknown: np.ndarray) -> Ranking:
    """Columns use ticker order. Only an explicitly blocked member may lack a score."""
    if (
        members.ndim != 2 or not len(members) or members.shape[1] < 5
        or not np.issubdtype(members.dtype, np.integer)
        or scores.ndim != 1 or unknown.shape != scores.shape or unknown.dtype != bool
        or members.min() < 0 or members.max() >= len(scores)
        or (members[:, 1:] <= members[:, :-1]).any()
    ):
        raise AnalyticsError("Unordered, duplicate or misaligned panel members.")
    missing = unknown[members]
    values = scores[members]
    if np.isinf(values).any() or not np.array_equal(missing, np.isnan(values)):
        raise AnalyticsError("Unexpected missing score or fabricated rank.")
    # NumPy sorts NaNs last. Their positions in this temporary array are
    # never used as ranks. Sorting ties stably preserves ticker order.
    order = np.take_along_axis(members, np.argsort(-values, axis=1, kind="stable"), axis=1)
    return Ranking(order, missing.sum(axis=1))


def rank_changes(before: Ranking, after: Ranking) -> dict[str, int]:
    """Count unavoidable and possible changes for retained names, without assigning scores."""
    old, new = before.order, after.order
    draws, size = old.shape
    if len(new) != draws or before.unknown.any():
        raise AnalyticsError("Need paired draws and a fully observed original ranking.")
    width = new.shape[1]
    # Look up each survivor's original rank in the same draw. A replacement
    # is a membership change and must never count as a reranked incumbent.
    lookup = np.full((draws, max(old.max(), new.max()) + 1), -1, dtype=np.int32)
    lookup[np.arange(draws)[:, None], old] = np.arange(size)
    previous = np.take_along_axis(lookup, new, axis=1)
    first = np.arange(width)[None, :]
    last = first + after.unknown[:, None]
    shared = (previous >= 0) & (last < width)
    retained = int(shared.sum())

    def side(rank: np.ndarray, count: int) -> np.ndarray:
        return np.where(rank < count // 5, 1, np.where(rank >= count - count // 5, -1, 0))

    old_side = side(previous, size)
    highest, lowest = side(first, width), side(last, width)

    def count(mask: np.ndarray) -> int:
        return int((shared & mask).sum())

    return {
        "draws": draws, "before": size, "after": width, "retained": retained,
        "lost": old.size - retained, "gained": new.size - retained, "unknown": int(after.unknown.sum()),
        "rank_forced": count((previous < first) | (previous > last)),
        "rank_possible": count((previous != first) | (previous != last)),
        "tail_forced": count((old_side < lowest) | (old_side > highest)),
        "tail_possible": count((old_side != highest) | (old_side != lowest)),
    }


def _edges(panel: Ranking, outcomes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep both groups full, placing unknowns in the interior for the accounting step."""
    width = panel.width
    known = panel.order.shape[1] - panel.unknown
    if (known < 2 * width).any() or (panel.unknown > width).any():
        raise AnalyticsError("Insufficient known names to bound both tails.")
    high = outcomes[panel.order[:, :width]]
    low = outcomes[np.take_along_axis(panel.order, known[:, None] - width + np.arange(width), axis=1)]
    if not np.isfinite(high).all() or not np.isfinite(low).all():
        raise AnalyticsError("A surviving tail member lacks an observable outcome.")
    spread = high.mean(axis=1) - low.mean(axis=1)
    # t newcomers in a tail displace its t closest names to the cutoff.
    costs = np.pad(high[:, ::-1].cumsum(axis=1), ((0, 0), (1, 0)))
    gains = np.pad(low.cumsum(axis=1), ((0, 0), (1, 0)))
    return spread, costs, gains


def panel_bounds(
    members: np.ndarray, first: Ranking, second: Ranking, outcomes: np.ndarray, unknown: np.ndarray,
    *, same_path: bool, lower: float, upper: float,
) -> dict[str, float]:
    """Bound the second minus first spread with one shared label per name across all draws."""
    if (
        members.shape != first.order.shape or members.shape != second.order.shape
        or not np.array_equal(first.unknown, second.unknown)
        or outcomes.ndim != 1 or outcomes.shape != unknown.shape
        or not np.isfinite([lower, upper]).all() or lower >= upper
        or not np.isfinite(outcomes[members]).all()
        or (same_path and not np.array_equal(first.order, second.order))
    ):
        raise AnalyticsError("Invalid matched spread inputs or inconsistent common path.")
    limits = ["interior", "claim_low", "claim_high", "free_low", "free_high",
              "bottom_to_top_negative", "bottom_to_top_positive"]
    if same_path:
        return dict.fromkeys(limits, 0.)
    base, cost_a, gain_a = _edges(first, outcomes)
    other, cost_b, gain_b = _edges(second, outcomes)
    center = float(np.mean(other - base))
    if not first.unknown.any():
        return dict.fromkeys(limits, center)

    names = np.unique(members[unknown[members]])
    present = np.stack([(members == name).any(axis=1) for name in names], axis=1)
    if not np.array_equal(present.sum(axis=1), first.unknown):
        raise AnalyticsError("Unpaired hypothetical names.")
    rows = np.arange(len(members))
    # Conditional on labels the best/worst placement may differ by draw.
    # This relaxation contains all globally consistent score assignments.
    # Use the SAME labels for both paths and for all matched samples.
    corners = list(product((lower, upper), repeat=len(names)))
    values = np.vstack([outcomes[names], corners])
    min_a = np.zeros((len(values), len(rows)))
    max_a, min_b, max_b = (np.zeros_like(min_a) for _ in range(3))
    for sides in product((-1, 0, 1), repeat=len(names)):
        signed = present * np.array(sides)
        long, short = (signed == 1).sum(axis=1), (signed == -1).sum(axis=1)
        payoff = values @ signed.T
        for cost, gain, low, high in (
            (cost_a, gain_a, min_a, max_a), (cost_b, gain_b, min_b, max_b),
        ):
            change = payoff - cost[rows, long] + gain[rows, short]
            np.minimum(low, change, out=low)
            np.maximum(high, change, out=high)
    # For a given assignment the contrast is affine in the labels. Its
    # extrema over the return box therefore occur at corners.
    lo = center + (min_b - max_a).mean(axis=1) / first.width
    hi = center + (max_b - min_a).mean(axis=1) / first.width
    # Two explicit points inside the free box, with the SAME ordering in
    # every draw. All latent names go from the first path's bottom to
    # the second path's top. This tests sign ambiguity without treating
    # the draw-by-draw outer extrema as achievable historical outcomes.
    count = first.unknown
    displaced = cost_b[rows, count] + gain_a[rows, count]
    examples = [center + np.mean(2 * count * value - displaced) / first.width for value in (lower, upper)]
    return dict(zip(limits, (center, lo[0], hi[0], lo[1:].min(), hi[1:].max(), *examples)))
