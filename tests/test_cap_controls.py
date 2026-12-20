"""Historical size classification, equal industry support and paired inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import cap_controls as controls
from alphaforge.analytics.performance import AnalyticsError
from alphaforge.analytics.universe_controls import priority_keys


def _facts() -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": list("ABCDEF"), "index_name": ["SP500", "SP400", "SP600"] * 2,
        "industry": "Banks", "as_of": "2024-12-31", "schedule_filed": "2025-02-26",
        "schedule_row": range(1, 7), "fund_shares": [2, 1, 10, 1, 20, 100],
        "fund_value_usd": [16, 10, 50, 5, 20, 100], "cik": range(1, 7),
        "accession": list("abcdef"), "shares_as_of": "2024-11-15",
        "shares_filed": "2024-11-20", "shares_outstanding": 1000,
        "share_multiplier": [1, 1, 1, 1, 20, 1], "status": "rated",
    })


def _classify(frame: pd.DataFrame, rated: int = 6) -> pd.DataFrame:
    return controls.classify_opening(
        frame, _facts().set_index("symbol").index_name, first_decision=pd.Timestamp("2025-03-04"),
        controls={"rated": rated, "as_of": "2024-12-31", "minimum_fact_date": "2024-07-01"},
    )


def test_cap_uses_issuer_shares_and_dollar_price_with_a_deterministic_tie_break():
    result = _classify(_facts().iloc[::-1])
    assert result.cap_usd.to_list() == [8000, 10000, 5000, 5000, 20000, 1000]
    assert result.band.to_list() == [1, 0, 2, 1, 0, 2]


@pytest.mark.parametrize(("column", "value"), [
    ("schedule_filed", "2025-03-04"), ("shares_filed", "2025-01-01"),
    ("shares_as_of", "2024-11-25"), ("shares_as_of", "2023-12-01"),
    ("index_name", "SP600"), ("fund_shares", 0), ("share_multiplier", -1),
    ("shares_outstanding", 0), ("cik", 2), ("industry", " "), ("symbol", "F"),
])
def test_reject_late_ambiguous_or_invalid_facts(column, value):
    facts = _facts()
    facts.loc[0, column] = value
    with pytest.raises(AnalyticsError):
        _classify(facts)


def test_unrated_opening_name_never_receives_a_band():
    facts = _facts()
    fields = ["cik", "accession", "shares_as_of", "shares_filed", "shares_outstanding", "share_multiplier"]
    facts.loc[1, fields] = np.nan
    facts.loc[1, "status"] = "no_single_fact"
    result = _classify(facts, rated=5)
    assert result.at["B", "band"] == -1 and pd.isna(result.at["B", "cap_usd"])


def test_share_observation_and_filing_windows_have_distinct_lower_bounds():
    facts = _facts()
    inputs = {"rated": 6, "as_of": "2024-12-31", "minimum_fact_date": "2024-07-01",
              "minimum_filing_date": "2024-08-01"}
    opening = facts.set_index("symbol").index_name
    first = pd.Timestamp("2025-03-04")
    facts.loc[0, ["shares_as_of", "shares_filed"]] = ["2024-07-01", "2024-07-31"]
    with pytest.raises(AnalyticsError, match="cutoffs"):
        controls.classify_opening(facts, opening, first_decision=first, controls=inputs)
    facts.loc[0, "shares_filed"] = "2024-08-01"
    assert len(controls.classify_opening(facts, opening, first_decision=first, controls=inputs)) == 6


def _panel() -> tuple[np.ndarray, pd.DataFrame]:
    # Three indices and two industries. Rotate bands to break any association
    # between the capitalization sort and index labels.
    table = pd.DataFrame({
        "industry": (["Banks"] * 5 + ["Metals"] * 8) * 3,
        "cap_usd": np.arange(39, 0, -1, dtype=float), "band": np.tile([2, 1, 0], 13),
    }, index=pd.Index([f"T{i:02d}" for i in range(39)]))
    return np.repeat(np.arange(3), 13), table


def test_matching_conserves_every_quota_without_replacement_and_splits_within_industry():
    active, table = _panel()
    keys = priority_keys(table.index, draws=20, seed=17)
    keys[0] = 0  # Verify stable ticker ordering on priority ties.
    active[0] = -1
    table.iloc[-1, 1:] = [np.nan, -1]
    panels, counts = controls.match_panels(active, table, keys)
    assert counts.quota.to_list() == [4, 6]
    for name, selected in panels.items():
        assert (np.diff(selected, axis=1) > 0).all()
        assert not np.isin(selected, [0, 38]).any()
        kind, tier = name.split("_")
        group = controls.TIERS.index(tier)
        assigned = table.band.to_numpy() if kind == "size" else active
        assert (assigned[selected] == group).all()
        if kind in {"equal", "rated"}:
            continue
        for row in counts.itertuples():
            by_group = table.industry.to_numpy()[selected] == row.industry
            expected = row.quota // 2 if kind in {"lower", "upper"} else row.quota
            assert (by_group.sum(axis=1) == expected).all()
    for tier in controls.TIERS:
        lower, upper = panels[f"lower_{tier}"], panels[f"upper_{tier}"]
        np.testing.assert_array_equal(
            np.sort(np.column_stack([lower, upper]), axis=1), panels[f"index_{tier}"],
        )
        for industry in counts.industry:
            def size(names):
                values = table.cap_usd.to_numpy()[names]
                return values[table.industry.to_numpy()[names] == industry].reshape(len(names), -1)
            assert (size(lower).max(axis=1) <= size(upper).min(axis=1)).all()
    assert panels["equal_large"][0].tolist() == list(range(1, 11))


def test_no_common_industry_support_stops_instead_of_substituting_stocks():
    active, table = _panel()
    table["industry"] = [str(i) for i in active]
    with pytest.raises(AnalyticsError, match="Too few"):
        controls.match_panels(active, table, priority_keys(table.index, draws=4, seed=17))


def _contrasts():
    days = pd.date_range("2025-01-01", periods=6)
    rows = {"decision_date": days, "rule": "rolling", "metric": "spread"}
    for i, tier in enumerate(controls.TIERS):
        for name in ["index", "size", "lower", "upper"]:
            # A common, very large time shock cancels only if paired by date.
            rows[f"{name}_{tier}"] = np.arange(6) * 100 + (i if name != "lower" else i + 1)
    starts = np.arange(27, dtype=int).reshape(9, 3) % 6
    protocol = {"study": {"primary_rules": ["rolling"], "metrics": ["spread"], "alpha": .05},
                "simulation": {"tie_tolerance": 1e-12}}
    return pd.DataFrame(rows), starts, protocol


def test_paired_block_test_adjusts_full_family_and_rejects_missing_or_reordered_days():
    daily, starts, protocol = _contrasts()
    result = controls.paired_tests(daily, starts, block=2, inference=protocol)
    assert len(result) == 9
    np.testing.assert_allclose(result["low"], result.difference)
    np.testing.assert_allclose(result.p, .1)
    np.testing.assert_allclose(result.holm, .9)
    assert not controls.assess_stability(result, alpha=.05).stable.any()
    for changed in [daily.iloc[::-1], daily.assign(lower_mid=np.nan), pd.concat([daily, daily.tail(1)])]:
        with pytest.raises(AnalyticsError):
            controls.paired_tests(changed, starts, block=2, inference=protocol)


@pytest.mark.parametrize("direction", [-1, 1])
def test_stability_requires_both_halves_support_and_agreement_inside_each_index(direction):
    daily, starts, protocol = _contrasts()
    tests = controls.paired_tests(daily, starts, block=2, inference=protocol)
    tests["holm"] = .01
    tests[["difference", "first_half", "second_half"]] *= direction
    assert controls.assess_stability(tests, alpha=.05).stable.all()
    for row, key, value in [
        ("within_small", "difference", -direction), ("within_mid", "difference", 0),
        ("size_small_minus_large", "second_half", -direction),
        ("index_small_minus_large", "holm", .051),
    ]:
        changed = tests.copy()
        changed.loc[changed.contrast.eq(row), key] = value
        status = controls.assess_stability(changed, alpha=.05)
        assert not status.stable.any()
        assert bool(status.same_direction_both_halves.item()) == (key != "second_half")
    with pytest.raises(AnalyticsError):
        controls.assess_stability(tests.iloc[1:], alpha=.05)


@pytest.mark.parametrize(("field", "value"), [
    ("holm", pd.NA), ("holm", -0.1), ("first_half", np.inf), ("difference", pd.NA),
])
def test_incomplete_contrasts_cannot_establish_stability(field, value):
    daily, starts, protocol = _contrasts()
    tests = controls.paired_tests(daily, starts, block=2, inference=protocol)
    tests["holm"] = .01
    tests[field] = tests[field].astype("Float64")
    tests.loc[tests.contrast.eq("index_small_minus_large"), field] = value
    with pytest.raises(AnalyticsError):
        controls.assess_stability(tests, alpha=.05)
