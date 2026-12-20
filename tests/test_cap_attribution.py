"""Paired daily decomposition on panels with known interactions."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import cap_attribution, cap_controls, resampling
from alphaforge.analytics.performance import AnalyticsError
from alphaforge.cli.momentum_inference import draw_starts

METRICS = ["rank_ic", "spread"]


def _daily():
    # Rows are evaluation pools. Columns are the 500, 400 and 600 paths.
    cells = np.array([[1, 4, 5], [2, 3, 8], [7, 10, 12]]) / 100
    dates = pd.bdate_range("2025-03-04", periods=6)
    rows = []
    for col, rule in enumerate(["rolling", "sp400", "sp600"]):
        for metric, scale in zip(METRICS, [1., -.1], strict=True):
            for day, date in enumerate(dates):
                row = {"rule": rule, "metric": metric, "decision_date": date}
                for i, tier in enumerate(cap_controls.TIERS):
                    value = cells[i, col] * (day - 2) * scale
                    row[f"index_{tier}"] = value
                    row[f"size_{tier}"] = -value
                    row[f"lower_{tier}"] = value / 2
                    row[f"upper_{tier}"] = -value / 2
                rows.append(row)
    return pd.DataFrame(rows)


def test_both_change_orders_and_differential_reselection_are_paired_by_date():
    result = cap_attribution.decompose(_daily(), metrics=METRICS)
    assert len(result["matrix"]) == 18 and len(result["attribution"]) == 6
    daily = result["attribution_daily"]
    assert len(daily) == 36
    row = daily.query("metric == 'rank_ic' and contrast == 'index_small_minus_mid'").iloc[3]
    assert row.common_gap == pytest.approx(.05)
    assert row.smaller_refit == pytest.approx(.05)
    assert row.larger_refit == pytest.approx(.01)
    assert row.reselection == pytest.approx(.04)
    assert row.local_gap == pytest.approx(.09)
    assert row.size_at_larger == pytest.approx(.07)
    assert row.size_at_smaller == pytest.approx(.04)
    assert row.refit_on_larger == pytest.approx(.05)
    assert row.refit_on_smaller == pytest.approx(.02)
    assert row.interaction == pytest.approx(-.03)
    assert row.symmetric_size == pytest.approx(.055)
    assert row.symmetric_reselection == pytest.approx(.035)
    np.testing.assert_allclose(daily.local_gap, daily.reselection + daily.common_gap, atol=1e-15)
    np.testing.assert_allclose(daily.local_gap, daily.refit_on_larger + daily.size_at_smaller, atol=1e-15)
    np.testing.assert_allclose(daily.local_gap, daily.refit_on_smaller + daily.size_at_larger, atol=1e-15)
    anchor = daily.loc[daily.contrast.str.endswith("_large")]
    assert anchor.larger_refit.eq(0).all()
    assert anchor.reselection.equals(anchor.smaller_refit)


def test_daily_means_preserve_small_terms_across_cancelling_differences():
    daily = _daily()
    daily["index_large"] = 0.
    daily["index_small"] = np.tile([1., 2.**-53, 2.**-53, -1., 0., 0.], 6)
    means = cap_attribution.decompose(daily, metrics=METRICS)["attribution"]
    outer = means.loc[means.contrast.eq("index_small_minus_large")]
    assert outer.local_gap.eq(2.**-52 / 6).all()


def test_equal_training_paths_leave_only_the_matched_gap():
    rows = _daily()
    same = pd.concat([rows.loc[rows.rule.eq("rolling")].assign(rule=k) for k in cap_attribution.PATHS.values()])
    effects = cap_attribution.decompose(same, metrics=METRICS)["attribution_daily"]
    assert effects.local_gap.equals(effects.common_gap)
    assert effects[["reselection", "interaction", "symmetric_reselection"]].eq(0).all().all()


@pytest.mark.parametrize("problem", ["missing", "duplicate", "nan", "shifted", "swapped"])
def test_no_date_intersection_or_partial_family(problem):
    rows = _daily()
    if problem == "missing":
        rows = rows.iloc[:-1]
    if problem == "duplicate":
        rows.loc[10, "decision_date"] = rows.decision_date.iloc[9]
    if problem == "nan":
        rows.loc[10, "index_mid"] = np.nan
    if problem == "shifted":
        rows.loc[9, "decision_date"] += pd.Timedelta(21, unit="D")
    if problem == "swapped":
        rows.loc[[14, 15], "decision_date"] = rows.decision_date.iloc[[15, 14]].to_numpy()
    with pytest.raises(AnalyticsError):
        cap_attribution.decompose(rows, metrics=METRICS)


def test_adjustment_pools_both_metrics_every_transport_and_all_local_effects():
    rows = _daily()
    effects = cap_attribution.decompose(rows, metrics=METRICS)["attribution_daily"]
    records, paths = cap_attribution.paired_family(rows, effects, metrics=METRICS)
    assert paths.shape == (6, 54)
    assert not pd.DataFrame(records).duplicated().any()
    starts = draw_starts(6, 2, draws=99, seed=17)
    tests = cap_controls.summarize_pairs(
        records, paths, starts, block=2, inference={"study": {"alpha": .05}, "simulation": {"tie_tolerance": 1e-12}},
    )
    assert tests.rule.value_counts().to_dict() == {
        "sp400": 18, "sp600": 18, "local_gap": 6, "reselection": 6, "interaction": 6,
    }
    row = tests.query("metric == 'rank_ic' and rule == 'reselection' and contrast == 'index_small_minus_mid'").iloc[0]
    series = .04 * (np.arange(6) - 2)
    indices = (starts[:, :, None] + np.arange(2)) % 6
    means = series[indices].mean(axis=(1, 2))
    assert row.difference == pytest.approx(series.mean())
    assert row.first_half == pytest.approx(series[:3].mean())
    assert row.second_half == pytest.approx(series[3:].mean())
    assert row.low == pytest.approx(np.quantile(means, .025))
    assert row.high == pytest.approx(np.quantile(means, .975))
    assert row.exceedances == (np.abs(means - series.mean()) >= abs(series.mean()) - 1e-12).sum()
    holm, bh = resampling.adjust_pvalues(tests.p.to_numpy())
    np.testing.assert_array_equal(tests.holm, holm)
    np.testing.assert_array_equal(tests.bh, bh)
    with pytest.raises(AnalyticsError, match="identical"):
        cap_attribution.paired_family(rows, effects.iloc[1:], metrics=METRICS)
    with pytest.raises(AnalyticsError, match="matched pairs"):
        cap_attribution.paired_family(rows, effects.iloc[6:], metrics=METRICS)
