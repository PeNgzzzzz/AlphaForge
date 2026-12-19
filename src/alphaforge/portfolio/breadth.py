"""Point-in-time membership slots and paired random controls for top-K targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.common.validation import normalize_positive_int
from alphaforge.portfolio.weights import PortfolioConstructionError


def membership_slots(eligible: pd.DataFrame) -> np.ndarray:
    """Index the current members using only this and earlier decision dates."""
    if (
        eligible.empty or not eligible.index.is_unique or not eligible.index.is_monotonic_increasing
        or not eligible.columns.is_unique or not eligible.columns.is_monotonic_increasing
        or not all(pd.api.types.is_bool_dtype(dtype) for dtype in eligible.dtypes)
        or eligible.isna().any().any()
    ):
        raise PortfolioConstructionError("Expected sorted dates, symbols and boolean eligibility.")
    size = int(eligible.iloc[0].sum())
    if size < 2 or not eligible.sum(axis=1).eq(size).all():
        raise PortfolioConstructionError("Every decision needs the same eligible pool size of at least two.")

    flags = eligible.to_numpy(dtype=bool)
    slots = np.empty((len(eligible), size), dtype=np.intp)
    slots[0] = np.flatnonzero(flags[0])
    for index in range(1, len(slots)):
        # Keep survivors in place. Pair sorted entrants with vacated slots,
        # without consulting a future constituent list or cutting off old holdings.
        previous = slots[index - 1]
        slots[index] = previous
        vacancies = ~flags[index, previous]
        slots[index, vacancies] = np.flatnonzero(flags[index] & ~flags[index - 1])
    return slots


def draw_permutations(*, seed: int, draws: int, events: int, size: int) -> dict[str, np.ndarray]:
    """Use one stream per draw, shared across all breadths, rules and weight schemes."""
    for key, value in [("seed", seed), ("draws", draws), ("events", events), ("size", size)]:
        normalize_positive_int(value, parameter_name=key, error_factory=PortfolioConstructionError)
    if size > np.iinfo(np.uint16).max:
        raise PortfolioConstructionError("Pool too large for the locked permutation format.")
    result = {}
    for stream, (control, rows) in enumerate([("weekly", events), ("persistent", 1)]):
        orders = np.empty((draws, rows, size), dtype="<u2")
        for draw in range(draws):
            priorities = np.random.PCG64([seed, stream, draw]).random_raw((rows, size))
            orders[draw] = np.argsort(priorities, axis=1, kind="stable")
        result[control] = orders
    return result


def random_names(
    slots: np.ndarray, ranked: np.ndarray, permutations: dict[str, np.ndarray], control: str,
) -> np.ndarray:
    """Map each target rank to a symbol column, returning [draw, event, rank]."""
    if control == "weekly":
        indices = permutations["weekly"][:, :, :ranked.shape[1]]
    elif control == "persistent":
        # Translate real names to current slots before permuting. A fixed
        # permutation of rank numbers would repeatedly select the same ranks.
        matches = slots[:, :, None] == ranked[:, None, :]
        if not (matches.sum(axis=1) == 1).all():
            raise PortfolioConstructionError("Ranked target outside the eligible pool.")
        rank_slots = matches.argmax(axis=1)
        indices = permutations["persistent"][:, 0, rank_slots]
    else:
        raise PortfolioConstructionError(f"Unknown random control {control}.")
    return np.take_along_axis(slots[None, :, :], indices, axis=2)
