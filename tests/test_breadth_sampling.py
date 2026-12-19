"""Point-in-time pool changes and reproducible, paired randomization."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaforge.portfolio.breadth import draw_permutations, membership_slots, random_names
from alphaforge.portfolio.weights import PortfolioConstructionError


def _eligibility() -> pd.DataFrame:
    return pd.DataFrame(
        [[True, False, True, True, False], [True, False, True, True, False],
         [False, True, True, False, True], [False, True, False, True, True]],
        index=pd.bdate_range("2023-12-28", periods=4), columns=list("ABCDE"),
    )


def test_current_members_replace_departures_without_moving_survivors() -> None:
    eligible = _eligibility()
    slots = membership_slots(eligible)
    assert slots.tolist() == [[0, 2, 3], [0, 2, 3], [1, 2, 4], [1, 3, 4]]
    np.testing.assert_array_equal(slots[:2], membership_slots(eligible.iloc[:2]))


@pytest.mark.parametrize("bad", ["missing", "varying", "unsorted", "numbers"])
def test_bad_eligibility_cannot_silently_shrink_the_selection(bad: str) -> None:
    eligible = _eligibility()
    if bad == "missing":
        eligible = eligible.astype("boolean")
        eligible.iloc[1, 1] = pd.NA
    elif bad == "varying":
        eligible.iloc[1, 1] = True
    elif bad == "unsorted":
        eligible = eligible.iloc[::-1]
    else:
        eligible = eligible.astype(int)
    with pytest.raises(PortfolioConstructionError):
        membership_slots(eligible)


def test_random_paths_are_nested_and_without_replacement_on_each_decision() -> None:
    slots = membership_slots(_eligibility())
    ranked = slots[:, [2, 0, 1]]
    permutations = draw_permutations(seed=17, draws=12, events=4, size=3)
    prefix = draw_permutations(seed=17, draws=5, events=2, size=3)
    changed = draw_permutations(seed=18, draws=12, events=4, size=3)
    for policy, orders in permutations.items():
        np.testing.assert_array_equal(orders[:5, :2], prefix[policy])
        assert not np.array_equal(orders, changed[policy])
        all_names = random_names(slots, ranked, permutations, policy)
        two = random_names(slots, ranked[:, :2], permutations, policy)
        np.testing.assert_array_equal(two, all_names[:, :, :2])
        for draw in all_names:
            np.testing.assert_array_equal(np.sort(draw), np.sort(slots))
    # A weekly redraw cannot depend on how the signal ranks the stocks.
    for order in [ranked, ranked[:, ::-1]]:
        actual = random_names(slots, order, permutations, "weekly")
        np.testing.assert_array_equal(actual, random_names(slots, slots, permutations, "weekly"))


def test_persistent_permutation_relabels_names_instead_of_selecting_fixed_ranks() -> None:
    slots = np.array([[0, 1, 2, 3]] * 3)
    ranked = np.array([[3, 2], [2, 3], [0, 2]])
    permutations = {"persistent": np.array([[[2, 0, 3, 1]]])}
    mapped = random_names(slots, ranked, permutations, "persistent")[0]
    assert mapped.tolist() == [[1, 3], [3, 1], [2, 3]]
    with pytest.raises(PortfolioConstructionError, match="outside"):
        random_names(slots, ranked + 1, permutations, "persistent")


def test_frozen_order_hashes_are_stable_across_all_draws() -> None:
    lock = json.loads(Path("configs/studies/djia_breadth.lock.json").read_bytes())
    bank = draw_permutations(seed=20261217, draws=2048, events=207, size=30)
    assert {key: hashlib.sha256(v).hexdigest() for key, v in bank.items()} == lock["permutation_sha256"]
