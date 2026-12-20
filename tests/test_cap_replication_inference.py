"""Independent block histories, original-cohort exposure and formal replication gates."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import cap_replication as replication
from alphaforge.analytics import resampling, universe_controls
from alphaforge.analytics.performance import AnalyticsError

YEARS = [2018, 2019]
INFERENCE = {"simulation": {"draws": 4, "tie_tolerance": 1e-12, "seed": 5}, "study": {"alpha": .05}}
RECORDS = [{"metric": "rank_ic"}, {"metric": "spread"}]


def _paths():
    paths = {
        2018: np.array([[3., -5.], [2., 0.], [1., -3.]]),
        2019: np.array([[1., 2.], [1., 2.], [1., 3.], [5., 1.]]),
    }
    starts = {
        2018: np.array([[0, 2], [1, 0], [2, 2], [0, 0]]),
        2019: np.array([[3, 0], [0, 1], [2, 1], [0, 0]]),
    }
    return paths, starts


def test_equal_year_pairing_wraps_and_truncates_inside_each_year_before_averaging():
    paths, starts = _paths()
    actual = replication.joint_pairs(RECORDS, paths, starts, years=YEARS, block=2, inference=INFERENCE)
    observed = (paths[2018].mean(axis=0) + paths[2019].mean(axis=0)) / 2
    expected = []
    for i in range(4):
        means = []
        for year in YEARS:
            n = len(paths[year])
            positions = [(start + j) % n for start in starts[year][i] for j in (0, 1)]
            means.append(paths[year][positions[:n]].mean(axis=0))
        expected.append(np.mean(means, axis=0))
    means = np.array(expected)
    np.testing.assert_allclose(actual.difference, observed)
    np.testing.assert_allclose(actual.draw_mean, means.mean(axis=0))
    np.testing.assert_allclose(actual.low, np.quantile(means, .025, axis=0))
    np.testing.assert_allclose(actual.first_half, [1.75, -.25])
    tail = ((np.abs(means - observed) >= np.abs(observed) - 1e-12).sum(axis=0) + 1) / 5
    np.testing.assert_array_equal(actual.p, tail)
    np.testing.assert_array_equal(actual.holm, resampling.adjust_pvalues(tail)[0])
    assert actual.origins.eq(7).all()


@pytest.mark.parametrize("case", ["discovery", "same_year", "empty", "nan", "missing_column", "missing_draw"])
def test_incomplete_or_reused_years_cannot_enter_joint_inference(case):
    paths, starts = _paths()
    if case == "discovery":
        paths[2025] = paths[2018]
    if case == "empty":
        paths.pop(2019)
    if case == "nan":
        paths[2018][1, 0] = np.nan
    if case == "missing_column":
        paths[2019] = paths[2019][:, :1]
    if case == "missing_draw":
        starts[2019] = starts[2019][:-1]
    with pytest.raises(AnalyticsError):
        replication.joint_pairs(
            RECORDS, paths, starts, years=[2018, 2018] if case == "same_year" else YEARS,
            block=2, inference=INFERENCE,
        )


def test_original_spread_exposure_matches_four_cells_with_ties_and_uneven_quintiles():
    rows = pd.DataFrame({
        "rolling": [1., 9., 9., 1., 0., 2., 6., 1., 3., 4., 5., 1.],
        "sp600": [3., 1., 1., 1., 0., 4., 5., 1., 3., 4., 7., 2.],
    })
    panels = {
        "index_small": np.array([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]]),
        "index_large": np.array([[6, 7, 8, 9, 10, 11], [0, 7, 8, 9, 10, 11]]),
    }
    weights = replication.focal_weights(panels, rows)
    returns = np.arange(12) / 10.
    assert weights.sum() == 0

    def response(panel, rule):
        sample = panels[panel]
        scores = rows[rule].to_numpy()[sample]
        return universe_controls.panel_response(scores, returns[sample])[:, 1].mean()

    for mark in [-1., 0., 3.]:
        returns[1] = mark
        gap = {rule: response("index_small", rule) - response("index_large", rule) for rule in rows}
        assert weights @ returns == pytest.approx(gap["sp600"] - gap["rolling"])
    bad = {**panels, "index_large": panels["index_large"][:, ::-1]}
    with pytest.raises(AnalyticsError, match="ordered"):
        replication.focal_weights(bad, rows)


def test_known_contribution_and_unknown_coefficient_preserve_original_panel_and_date_weight():
    # All 30 stocks enter their original matched panels. One unclassified entrant cannot enter.
    dates = pd.date_range("2018-04-01", periods=2)
    index = pd.Index([f"S{i:02}" for i in range(30)], name="symbol")
    classification = pd.DataFrame({
        "band": np.repeat([0, 1, 2], 10), "cap_usd": np.arange(30, 0, -1), "industry": "X",
    }, index=index)
    cohort = pd.DataFrame({
        "rolling": np.arange(30), "sp600": np.r_[np.arange(20), np.arange(30, 20, -1)],
        "outcome": np.zeros(30), "tier": classification.band,
    }, index=index)
    cohort.loc["S20", "outcome"] = np.nan
    cohort.loc["S29", "outcome"] = .03
    cohort.loc["SPIN"] = [2, 2, np.nan, 0]
    scored = pd.concat([cohort, cohort.fillna(0)], keys=dates, names=["decision_date"])
    conditional = pd.Series([.99, .02], index=dates)
    summary, exposure = replication.exposure_audit(
        scored, classification, np.arange(60).reshape(2, 30), conditional, lower=-1., upper=1.,
    )
    assert summary["missing"] == 2 and summary["missing_matched"] == summary["nonzero"] == 1
    assert summary["known"] == pytest.approx((-.03 + .02) / 2)
    assert summary["low"] == pytest.approx(-.505) and summary["high"] == pytest.approx(.495)
    assert exposure.set_index("symbol").annual_coefficient.to_dict() == {"S20": .5, "SPIN": 0.}
    assert pd.isna(scored.loc[(dates[0], "S20"), "outcome"])


@pytest.mark.parametrize("defect", ["negative_year", "zero", "annual", "joint", "vacancy", "unpriced", "none"])
def test_positive_joint_estimate_cannot_replace_annual_direction_support_or_coverage(defect):
    target = {"metric": "spread", "contrast": "index_small_minus_large", "direction": 1}
    current = pd.DataFrame({
        "rule": "interaction", "metric": target["metric"], "contrast": target["contrast"],
        "difference": [.01, .02, .015], "holm": [.05, .04, .02], "period": ["2018", "2019", "joint"],
    })
    discovery = current.iloc[:1].copy()
    availability = pd.DataFrame({"year": YEARS, "full_seats": True, "missing_matched": 0})
    if defect in ("negative_year", "zero"):
        current.loc[0, "difference"] = -.01 if defect == "negative_year" else 0.
    if defect in ("annual", "joint"):
        current.loc[1 if defect == "annual" else 2, "holm"] = .051
    if defect == "vacancy":
        availability.loc[0, "full_seats"] = False
    if defect == "unpriced":
        availability.loc[1, "missing_matched"] = 1
    result = replication.replication_status(
        current, discovery, availability, years=YEARS, target=target, alpha=.05,
    ).iloc[0]
    assert result.direction_repeated == (defect not in ("negative_year", "zero"))
    assert result.formal_available == (defect not in ("vacancy", "unpriced"))
    assert result.replicated == (defect == "none")


@pytest.mark.parametrize("defect", [
    "text_flag", "missing_flag", "missing_count", "conflicting_support", "conflicting_seats",
    "missing_p", "negative_p", "missing_estimate", "missing_discovery",
])
def test_incomplete_evidence_cannot_be_counted_as_replication(defect):
    target = {"metric": "spread", "contrast": "index_small_minus_large", "direction": 1}
    current = pd.DataFrame({
        "rule": "interaction", "metric": target["metric"], "contrast": target["contrast"],
        "difference": [.01, .02, .015], "holm": [.05, .04, .02], "period": ["2018", "2019", "joint"],
    }).convert_dtypes()
    discovery = current.iloc[:1].copy()
    support = pd.DataFrame({
        "year": YEARS, "full_seats": True, "missing_matched": 0, "matched_complete": True,
    }).convert_dtypes()
    if defect == "text_flag":
        support["full_seats"] = ["False", "True"]
    elif defect == "missing_flag":
        support.loc[0, "full_seats"] = pd.NA
    elif defect == "missing_count":
        support.loc[1, "missing_matched"] = pd.NA
    elif defect == "conflicting_support":
        support.loc[1, "matched_complete"] = False
    elif defect == "conflicting_seats":
        support["vacant_seat_days"] = [1, 0]
    elif defect == "missing_p":
        current.loc[0, "holm"] = pd.NA
    elif defect == "negative_p":
        current.loc[0, "holm"] = -.01
    elif defect == "missing_estimate":
        current.loc[0, "difference"] = pd.NA
    else:
        discovery.loc[0, "difference"] = pd.NA
    with pytest.raises(AnalyticsError):
        replication.replication_status(current, discovery, support, years=YEARS, target=target, alpha=.05)
