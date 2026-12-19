"""Hand-checkable randomization, bootstrap and multiplicity examples."""

import itertools

import numpy as np
import pytest

from alphaforge.analytics import AnalyticsError
from alphaforge.analytics.resampling import (
    adjust_pvalues, circular_block_means, circular_mean_bounds, permuted_means, summarize_draws,
)


@pytest.mark.parametrize("block", [1, 2, 4, 7])
def test_circular_means_match_explicit_wrapped_and_trimmed_draws(block: int) -> None:
    rng = np.random.default_rng(73)
    paths = rng.normal(size=(7, 3))
    starts = rng.integers(0, 7, size=(2051, (7 + block - 1) // block))
    dates = ((starts[:, :, None] + np.arange(block)) % len(paths)).reshape(len(starts), -1)
    expected = paths[dates[:, :len(paths)]].mean(axis=1)
    np.testing.assert_allclose(circular_block_means(paths, starts, block), expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("block", [2, 3, 6])
def test_block_support_matches_every_possible_resample(block: int) -> None:
    values = np.array([1, -4, 2, 3, -2, -6], dtype=float)
    starts = np.array(list(itertools.product(range(6), repeat=(6 + block - 1) // block)))
    explicit = ((starts[:, :, None] + np.arange(block)) % 6).reshape(len(starts), -1)
    means = values[explicit[:, :6]].mean(axis=1)
    low, high = circular_mean_bounds(np.column_stack((values, -values)), block)
    np.testing.assert_allclose(low, [means.min(), -means.max()])
    np.testing.assert_allclose(high, [means.max(), -means.min()])
    with pytest.raises(AnalyticsError, match="uninterrupted"):
        circular_mean_bounds(np.array([[1.0], [np.nan]]), 2)


def test_sparse_mask_moves_with_blocks_and_empty_draws_are_counted() -> None:
    values = np.array([[1.0, -1.0], [np.nan, np.nan], [np.nan, np.nan], [5.0, -5.0]])
    # Dates [3,0,0,1], [0,1,2,3], [1,2,1,2] retain 3, 2 and 0 observations.
    starts = np.array([[3, 0], [0, 2], [1, 1]])
    means = circular_block_means(values, starts, 2)
    np.testing.assert_allclose(means, [[7/3, -7/3], [3, -3], [np.nan, np.nan]], equal_nan=True)
    stats = summarize_draws(means, np.array([3, -3]), center=True, alpha=0.05, tie_tolerance=0)
    assert stats.empty_draws.eq(1).all() and stats.valid_draws.eq(2).all()
    assert stats.p.eq(1/3).all()


def test_permutation_uses_one_bijection_per_path_across_dates_and_statistics() -> None:
    left = np.array([[1, 0, -1], [0, 1, -1], [1, -1, 0]], dtype=float)
    right = np.array([[4, 2, 8], [-1, -2, 0], [6, 3, 9]], dtype=float)
    orders = np.array(list(itertools.permutations(range(3))))
    matrix = left.T @ right / len(left)
    draws = permuted_means(np.stack([matrix, -2 * matrix]), orders)
    explicit = [(left * right[:, order]).sum(axis=1).mean() for order in orders]
    np.testing.assert_allclose(draws[:, 0], explicit, atol=1e-14, rtol=0)
    np.testing.assert_allclose(draws[:, 1], -2 * np.array(explicit), atol=1e-14, rtol=0)
    np.testing.assert_allclose(draws.mean(axis=0), 0, atol=1e-14, rtol=0)
    assert draws[0, 0] == pytest.approx(matrix.trace())


def test_bootstrap_centers_but_permutation_is_already_a_null_and_both_include_ties() -> None:
    draws = np.array([[-4.0], [-3.0], [-2.0], [-1.0], [0.0], [2.0]])
    settings = {"observed": np.array([-2.0]), "alpha": 0.2, "tie_tolerance": 1e-12}
    boot = summarize_draws(draws, center=True, **settings).iloc[0]
    perm = summarize_draws(draws, center=False, **settings).iloc[0]
    assert boot.exceedances == 3 and boot.p == pytest.approx(4 / 7)
    assert perm.exceedances == 4 and perm.p == pytest.approx(5 / 7)
    assert boot.low == -3.5 and boot.high == 1
    assert boot.draw_sd == pytest.approx(np.std(draws, ddof=1))
    mirror = summarize_draws(-draws, center=True, **{**settings, "observed": np.array([2.0])})
    assert mirror.p.iloc[0] == boot.p
    near = np.array([[2.0 - 1e-14], [0.0]])
    assert summarize_draws(near, center=False, **settings).exceedances.iloc[0] == 1


def test_two_sided_tail_probabilities_never_zero_and_ties_are_conservative() -> None:
    draws = np.zeros((9, 2))
    result = summarize_draws(
        draws, np.array([-1.0, 0.0]), center=False, alpha=0.05, tie_tolerance=0.0,
    )
    assert result.p.tolist() == [0.1, 1.0]
    assert result.exceedances.tolist() == [0, 9]


def test_holm_running_maximum_and_bh_reverse_minimum_restore_original_order() -> None:
    raw = np.array([0.025, 0.01, 0.5, 0.02])
    before = raw.copy()
    holm, bh = adjust_pvalues(raw)
    np.testing.assert_allclose(holm, [0.06, 0.04, 0.5, 0.06])
    np.testing.assert_allclose(bh, [1/30, 1/30, 0.5, 1/30])
    np.testing.assert_array_equal(raw, before)
    for values in adjust_pvalues(np.array([0.9, 0.9, 1.0])):
        np.testing.assert_array_equal(values, [1, 1, 1])
    for values in adjust_pvalues(np.array([0.05])):
        np.testing.assert_array_equal(values, [0.05])


@pytest.mark.parametrize("raw", [[], [np.nan, 0.01], [np.inf], [-0.001], [1.1], [[0.05]]])
def test_invalid_pvalues_cannot_quietly_shrink_a_family(raw: list) -> None:
    with pytest.raises(AnalyticsError, match="family"):
        adjust_pvalues(np.array(raw))


def test_invalid_calendar_mask_draws_and_slot_maps_fail() -> None:
    values = np.ones((3, 2))
    for bad in [np.array([[0, -1]]), np.array([[3, 1]]), np.array([[0, 1, 2]]), np.zeros((1, 2))]:
        with pytest.raises(AnalyticsError):
            circular_block_means(values, bad, 2)
    values[0, 0] = np.nan
    with pytest.raises(AnalyticsError, match="mask"):
        circular_block_means(values, np.array([[1, 2]]), 2)
    with pytest.raises(AnalyticsError, match="slot"):
        permuted_means(np.ones((1, 2, 2)), np.array([[0, 0]]))
    with pytest.raises(AnalyticsError, match="valid draws"):
        summarize_draws(values, np.zeros(2), center=True, alpha=.05, tie_tolerance=0)
