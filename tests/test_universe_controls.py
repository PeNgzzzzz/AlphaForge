"""Persistent samples, matching and paired statistical comparisons."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import universe_controls as controls
from alphaforge.analytics.performance import AnalyticsError


def test_size_is_known_before_the_decision_and_dow_members_are_never_matched():
    opening = pd.Index(list("ABCDEFGHIJ"))
    sizes = pd.DataFrame({
        "symbol": opening, "as_of": "2024-12-31", "filed": "2025-02-27",
        "schedule_position": range(10, 0, -1), "size_rank": range(1, 11),
    })
    options = dict(
        opening=opening, dow=pd.Index(["B", "C", "I"]), symbols=opening.append(pd.Index(["Z"])),
        first_decision=pd.Timestamp("2025-03-04"),
        controls=dict(size_as_of="2024-12-31", filed="2025-02-27", deciles=2, matched_counts=[2, 1]),
    )
    groups = controls.size_strata(sizes.iloc[::-1], **options)
    assert groups.tolist() == [1, -1, -1, 1, 1, 2, 2, 2, -1, 2, 0]
    for bad in [
        sizes.iloc[:-1], sizes.assign(schedule_position=1), sizes.assign(size_rank=3),
        sizes.assign(filed="2025-03-10"), sizes.assign(symbol="X"),
    ]:
        with pytest.raises(AnalyticsError):
            controls.size_strata(bad, **options)
    with pytest.raises(AnalyticsError, match="filed"):
        controls.size_strata(sizes, **{**options, "first_decision": pd.Timestamp("2025-02-27")})
    with pytest.raises(AnalyticsError, match="size mix"):
        controls.size_strata(sizes, **{**options, "dow": pd.Index(["A", "B", "C"])})


def test_priorities_do_not_change_with_future_symbols_or_draw_count():
    keys = controls.priority_keys(pd.Index(["A", "C", "D"]), draws=8, seed=299)
    more = controls.priority_keys(pd.Index(["A", "B", "C", "D"]), draws=12, seed=299)
    np.testing.assert_array_equal(keys, more[:8, [0, 2, 3]])
    assert not np.array_equal(keys[0], keys[1])
    assert keys.dtype == np.dtype("<u8")
    with pytest.raises(AnalyticsError):
        controls.priority_keys(pd.Index(["C", "A"]), draws=8, seed=299)


def test_paired_panels_use_distinct_current_names_without_replacement():
    strata = np.array([-1, 0, 1, 1, 1, 2, 2, 2, 2])
    keys = np.array([range(9), range(8, -1, -1), [0] * 9], dtype=np.uint64)
    pool = np.ones(len(strata), bool)
    pool[3] = False
    picks = controls.sample_panels(pool, strata, keys, [2, 3])
    assert picks["random_30"][0].tolist() == [0, 1, 2, 4, 5]
    assert picks["eligible_30"][1].tolist() == [4, 5, 6, 7, 8]
    assert picks["matched_30"][1].tolist() == [2, 4, 6, 7, 8]
    for name, panel in picks.items():
        assert (np.diff(panel, axis=1) > 0).all() and pool[panel].all()
        np.testing.assert_array_equal(panel[0], panel[2])
        if name != "random_30":
            assert (strata[panel] > 0).all()
    pool[2] = False
    with pytest.raises(AnalyticsError, match="Insufficient"):
        controls.sample_panels(pool, strata, keys, [2, 3])


def test_controls_rerank_within_each_draw_and_keep_the_same_names_until_a_change():
    pool = np.ones((3, 10), bool)
    pool[2, 2] = False
    strata = np.array([-1, 0, 1, 1, 1, 2, 2, 2, 2, 2])
    keys = np.array([range(10), range(9, -1, -1)], dtype=np.uint64)
    score = np.tile([8, 0, 8, 3, 7, 4, 1, 8, 3, 2], (3, 1))
    outcome = np.arange(30).reshape(3, 10) % 8
    daily, draws = controls.control_paths(
        pool, {"fixed": score, "rolling": -score}, outcome, strata, keys, [2, 3],
    )
    assert len(draws) == 12
    for (name, rule), observed in daily.items():
        expected = []
        for draw in range(2):
            path = []
            for i, mask in enumerate(pool):
                pick = controls.sample_panels(mask, strata, keys, [2, 3])[name][draw]
                values = (score if rule == "fixed" else -score)[i, pick]
                labels = outcome[i, pick]
                # Average ranks for IC and ascending symbol for ties in the two tails.
                ic = np.corrcoef(pd.Series(values).rank(), pd.Series(labels).rank())[0, 1]
                order = sorted(range(5), key=lambda j: (-values[j], pick[j]))
                path.append((ic, labels[order[0]] - labels[order[-1]]))
            expected.append(path)
        subset = draws.loc[draws.panel.eq(name) & draws.rule.eq(rule)]
        np.testing.assert_allclose(observed, np.mean(expected, axis=0), atol=1e-14)
        np.testing.assert_allclose(subset[["rank_ic", "spread"]], np.mean(expected, axis=1), atol=1e-14)


def test_unequal_tail_width_and_bad_cohorts():
    scores = np.arange(12)[None, :]
    assert controls.panel_response(scores, scores)[0].tolist() == [1.0, 10.0]
    for invalid in [np.ones_like(scores), scores[:, :-1], np.full_like(scores, np.nan, dtype=float)]:
        with pytest.raises(AnalyticsError):
            controls.panel_response(scores, invalid)


def test_paired_effects_match_explicit_circular_draws_with_a_partial_final_block():
    paths = pd.DataFrame({
        "decision_date": pd.date_range("2025-01-01", periods=3),
        "rule": "rolling", "metric": "spread", "sp500": [7, 2, 8],
        "transferred": [5, 1, 4], "djia": [2, -1, 8], "random_30": [3, 4, 9],
        "eligible_30": [4, 4, 0], "matched_30": [3, 2, 1],
    })
    starts = np.array(list(product(range(3), repeat=2)))
    result = controls.paired_effects(paths, starts, block=2, alpha=.05).set_index("effect")
    assert result.at["size_mix", "difference"] == pytest.approx(2 / 3)
    assert result.at["refit", "difference"] == pytest.approx(7 / 3)
    assert result.drop("total").difference.sum() == pytest.approx(result.at["total", "difference"])
    for row in result.itertuples():
        diff = (paths[row.left] - paths[row.right]).to_numpy()
        simulated = [diff[[a, (a + 1) % 3, b]].mean() for a, b in starts]
        np.testing.assert_allclose([row.low, row.high], np.quantile(simulated, [.025, .975]), atol=1e-14)
    for bad in [paths.iloc[::-1], paths.assign(sp500=np.nan), paths.assign(decision_date=0)]:
        with pytest.raises(AnalyticsError):
            controls.paired_effects(bad, starts, block=2, alpha=.05)
