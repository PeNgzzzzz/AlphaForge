"""Compare the cutoff sweep with direct sorting of every score and payoff on small panels."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics.joint_gaps import paired_bounds
from alphaforge.analytics.performance import AnalyticsError


def _example():
    # F is held with a missing return. H can be added with an unknown
    # score. Its ticker falls between G and I at a three-way score tie.
    scores = pd.DataFrame({
        "rolling": [1., 5., 2., 6., 7., 8., 4., np.nan, 4., 9., 0., 3., 4., 1., 2., 3., 2., 5., 4., 8.],
        "sp600": [4., 2., 3., 8., 1., 2., 6., np.nan, 6., 7., 9., 0., 2., 5., 7., 4., 3., 8., 6., 2.],
        "outcome": np.arange(20, dtype=float) / 71 - .1,
    }, index=list("ABCDEFGHIJKLMNOPQRST"))
    scores.loc[["F", "H"], "outcome"] = np.nan
    cells = {}
    for name, small in {
        "observed": ["ABCDE", "BCGIK", "AGIJK"],
        "vacancies": ["ABCDH", "BGHIK", "AGIJK"],
        "endpoints": ["ABCDF", "BFGIK", "AFIJK"],
        "combined": ["ABCFH", "BFGIK", "AFGHI"],
    }.items():
        cells[name] = {
            "index_small": np.array([scores.index.get_indexer(list(letters)) for letters in small]),
            "index_large": np.tile(np.arange(12, 17), (3, 1)),
        }
    return cells, scores


def _direct(cells, frame, *, claim, lower, upper, same_path=False):
    # Assign one explicit score to H for each rule. Sort by score then
    # ticker in every draw, recompute both tails and cross all four cells.
    def panels(rule, returns):
        values = frame[rule].to_numpy(copy=True)
        distinct = np.unique(values[np.isfinite(values)])
        grid = np.sort(np.r_[distinct[0] - 1, distinct, (distinct[:-1] + distinct[1:]) / 2, distinct[-1] + 1])
        result = []
        for score in grid:
            values[7] = score
            spreads = []
            for cell in cells.values():
                legs = []
                for panel in ("index_small", "index_large"):
                    ids = cell[panel]
                    width = ids.shape[1] // 5
                    order = np.lexsort((ids, -values[ids]), axis=1)
                    ordered = returns[np.take_along_axis(ids, order, axis=1)]
                    legs.append(ordered[:, :width].mean(axis=1) - ordered[:, -width:].mean(axis=1))
                spreads.append(legs[0] - legs[1])
            result.append(spreads)
        return np.array(result)

    for scale, payoffs in (("claim", [claim]), ("free", [lower, upper])):
        lows, highs, common, examples = [], [], [], {}
        for held, added in product((lower, upper), payoffs):
            returns = frame.outcome.to_numpy(copy=True)
            returns[[5, 7]] = held, added
            first, second = panels("rolling", returns), panels("sp600", returns)
            if same_path:
                all_scores = second - first
            else:
                all_scores = (second[:, None] - first).reshape(-1, 4, len(first[0, 0]))
            original, seats, labels, joint = all_scores.transpose(1, 0, 2)
            tests = np.stack([seats, joint, joint - seats - labels + original])
            lows.append(tests.min(axis=1).mean(axis=1))
            highs.append(tests.max(axis=1).mean(axis=1))
            common.append(tests.mean(axis=2))
            if scale == "claim" or held == added:
                example = "bottom_to_top_negative" if held == lower else "bottom_to_top_positive"
                examples[example] = joint[-1 if same_path else len(first) * (len(second) - 1)].mean()
        for i, name in enumerate(("vacancy", "combined", "cross")):
            for kind, bound in (("low", np.min(lows, axis=0)[i]), ("high", np.max(highs, axis=0)[i]),
                                ("shared_low", np.min(np.asarray(common)[:, i])),
                                ("shared_high", np.max(np.asarray(common)[:, i]))):
                examples[name + "_" + kind] = bound
        yield scale, examples


@pytest.mark.parametrize("same_path,wider", [(False, False), (True, False), (False, True)])
def test_four_cell_limits_match_brute_force_with_ties_changed_width_and_shared_payoffs(same_path, wider):
    panels, rows = _example()
    if same_path:
        rows["sp600"] = rows["rolling"]
    if wider:
        panels["combined"] = {
            "index_small": np.tile(np.arange(10), (3, 1)), "index_large": np.tile(np.arange(10, 20), (3, 1)),
        }
    original = rows.copy()
    args = dict(claim=.04, lower=-.7, upper=1., same_path=same_path)
    actual = paired_bounds(panels, rows, missing="F", entrant="H", **args)
    for result, (scale, expected) in zip(actual, _direct(panels, rows, **args), strict=True):
        assert result["values"] == scale
        assert {name: result[name] for name in expected} == pytest.approx(expected, abs=2e-15, rel=0)
        if same_path:
            assert not any(expected.values())
    pd.testing.assert_frame_equal(rows, original)


def test_shared_scores_tighten_bounds_and_paired_contrast_cancels_identical_matches():
    panels, rows = _example()
    # H enters only the vacancy cell on draw two and only the combined
    # cell on draw three. Their contributions have opposite signs.
    opts = dict(missing="F", entrant="H", claim=.08, lower=-1., upper=1., same_path=False)
    _, free = paired_bounds(panels, rows, **opts)
    assert free["cross_low"] <= free["cross_shared_low"] <= free["cross_shared_high"] <= free["cross_high"]
    assert free["cross_shared_high"] - free["cross_shared_low"] < free["cross_high"] - free["cross_low"]
    # An incumbent that never reaches the matched panels cannot interact
    # with the entrant, even when the entrant alone spans a wide range.
    panels["endpoints"] = panels["observed"]
    panels["combined"] = panels["vacancies"]
    for row in paired_bounds(panels, rows, **opts):
        assert row["vacancy_low"] < row["vacancy_high"]
        assert row["cross_low"] == row["cross_high"] == 0.


@pytest.mark.parametrize("fault", ["score", "other_gap", "outcome", "unpaired", "leak", "order", "duplicate", "alias"])
def test_paired_bounds_reject_ambiguous_support(fault):
    panels, rows = _example()
    if fault == "score":
        rows.loc["H", "rolling"] = .2
    elif fault == "other_gap":
        rows.loc["A", "outcome"] = np.nan
    elif fault == "outcome":
        rows.loc["F", "outcome"] = 0.
    elif fault == "unpaired":
        panels["combined"] = {name: values[:-1] for name, values in panels["combined"].items()}
    elif fault == "leak":
        panels["observed"] = panels["endpoints"]
    elif fault == "order":
        rows = rows.iloc[::-1]
    elif fault == "duplicate":
        panels["combined"]["index_small"][0, 1] = 0
    with pytest.raises(AnalyticsError):
        paired_bounds(panels, rows, missing="F", entrant="H", claim=.05, lower=-1., upper=1.,
                      same_path=fault == "alias")
