"""Small, hand-checkable membership calendars and exhaustive rank comparisons."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import cap_vacancies as seats
from alphaforge.analytics import vacancy_ranks as ranks
from alphaforge.analytics.performance import AnalyticsError


def _sample():
    dates = pd.bdate_range("2018-01-03", periods=5)
    prices = pd.DataFrame(10., index=dates, columns=list("ABC"))
    prices.loc[dates[2], "B"] = np.nan
    prices.loc[dates[:2], "C"] = np.nan
    # B is deleted on day 3. Its last membership flag is still used on day 3.
    events = pd.DataFrame({
        "symbol": list("ABCB"), "index_name": "SP400", "is_member": [True, True, True, False],
        "effective_date": [dates[0] - pd.Timedelta(1, unit="D")] * 3 + [dates[3]],
    })
    eligible = pd.DataFrame(
        [[0, 0, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 1]],
        index=dates, columns=prices.columns, dtype=bool,
    )
    return {
        "quotes": prices, "eligible": eligible, "seats": eligible.copy(), "events": events,
        "settings": {"seats": 2, "priority_prefix": "frozen", "index": "SP400"},
        "origins": dates[2:4], "lookback": 2,
    }


def test_prior_membership_and_missing_quote_restart_history_without_compressing_time():
    grid, blocked, removed = seats.audit_pool(**_sample())
    assert grid.lagged_members.tolist() == [0, 3, 3, 3, 2]
    assert grid.vacancies.tolist() == [0, 0, 1, 1, 0]
    assert grid.unquoted_lagged.tolist() == [0, 1, 1, 0, 0]
    assert grid.short_history.tolist() == [0, 0, 1, 2, 0]
    assert blocked.groupby("date").allocated.sum().tolist() == [1, 1]
    assert blocked.loc[blocked.symbol.eq("B"), "reason"].tolist() == ["unquoted", "interrupted"]
    assert blocked.loc[blocked.symbol.eq("C"), "streak"].tolist() == [1, 2]
    assert blocked.loc[blocked.symbol.eq("C"), "reason"].eq("new_history").all()
    assert blocked.required.eq(3).all() and removed.symbol.tolist() == ["A", "A"]
    assert (blocked.previous_session < blocked.date).all()


@pytest.mark.parametrize("error", ["calendar", "duplicate", "streak", "seat", "price", "roster"])
def test_invalid_membership_or_changed_seats_fail_loudly(error):
    data = _sample()
    if error == "calendar":
        data["origins"] = data["origins"][::-1]
    elif error == "duplicate":
        data["events"] = pd.concat([data["events"], data["events"].iloc[:1]])
    elif error == "streak":
        data["eligible"].iat[3, 1] = True
    elif error == "seat":
        data["seats"].iat[1, 0] = False
    elif error == "price":
        data["quotes"].iat[0, 0] = 0.
    else:
        data["settings"]["seats"] = 3
    with pytest.raises(AnalyticsError):
        seats.audit_pool(**data)


def test_cross_two_pools_and_reapply_priorities_instead_of_counting_every_blocker_as_a_hole():
    pools = {"mid": dict(seats=2, priority_prefix="M"), "small": dict(seats=2, priority_prefix="S")}
    first, second, last = seats.priority(list("ABC"), "M")
    held = pd.DataFrame({"pool": ["mid", "small"], "symbol": [last, "D"]})
    failed = pd.DataFrame({
        "pool": ["mid", "mid", "small"], "symbol": [second, first, "E"],
        "vacancies": 1, "date": pd.Timestamp("2019-01-15"),
    })
    choices = seats.alternatives(held, failed, pools)
    assert len(choices) == 8 and choices[0].added == ()
    assert [item.added for item in choices if item.priority] == [(first, "E")]
    assert sum(item.fill for item in choices) == 2
    assert choices[-1].all_blocked and choices[-1].displaced == (last,)
    assert set(choices[-1].added) == {first, second, "E"}
    assert seats.alternatives(held.iloc[::-1], failed.iloc[::-1], pools) == choices
    with pytest.raises(AnalyticsError, match="Ambiguous"):
        seats.alternatives(held, failed.assign(symbol=[first, first, "E"]), pools)
    with pytest.raises(AnalyticsError, match="holes"):
        seats.alternatives(held, failed.assign(vacancies=2), pools)


def _orders(known, unknown):
    """Slow independent insertion of every missing name into every possible position."""
    if not unknown:
        yield list(known)
        return
    for order in _orders(known, unknown[1:]):
        for i in range(len(order) + 1):
            yield order[:i] + [unknown[0]] + order[i:]


def _tail(order, name):
    width = len(order) // 5
    return (name in order[:width]) - (name in order[-width:])


def test_rank_and_tail_counts_match_exhaustive_insertions_after_removals_and_width_change():
    scores = np.array([.7, .9, .5, .4, .4, .2, .0, -.5, -.9, .8, np.nan, np.nan])
    old = ranks.rank_panel(np.arange(9)[None], scores, np.isnan(scores))
    members = np.array([[0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
    changed = ranks.rank_panel(members, scores, np.isnan(scores))
    assert old.order[0].tolist() == [1, 0, 2, 3, 4, 5, 6, 7, 8]  # ticker breaks the tie
    actual = ranks.rank_changes(old, changed)
    assert (actual["retained"], actual["lost"], actual["gained"], actual["unknown"]) == (8, 1, 3, 2)
    before = old.order[0].tolist()
    orders = list(_orders([9, 0, 2, 3, 4, 5, 6, 7, 8], [10, 11]))
    for label, position in [("rank", list.index), ("tail", _tail)]:
        differences = [
            [position(path, name) != position(before, name) for path in orders]
            for name in set(before) & set(orders[0])
        ]
        assert actual[label + "_forced"] == sum(map(all, differences))
        assert actual[label + "_possible"] == sum(map(any, differences))


def _spread_range(order, values):
    paths = _orders(order[:-1].tolist(), [order[-1]])
    results = [values[path[0]] - values[path[-1]] for path in paths]
    return min(results), max(results)


def test_bounds_share_one_return_between_rules_and_across_draws_even_with_opposing_cutoffs():
    names = np.array([[0, 1, 2, 3, 6], [2, 3, 4, 5, 6], [0, 1, 2, 3, 4]])
    prices = np.array([.62, -.81, .04, -.16, .92, -.74, .33])
    uncertain = np.arange(7) == 6
    first, second = [
        ranks.rank_panel(names, np.array(scores + [np.nan]), uncertain)
        for scores in ([6., 5., 4., 3., 2., 1.], [1., 6., 4., 3., 5., 2.])
    ]
    actual = ranks.panel_bounds(names, first, second, prices, uncertain, same_path=False, lower=-1., upper=1.)
    exact = []
    for label in (.33, -1, 1):
        values = np.append(prices[:-1], label)
        rows = []
        for old, new in zip(first.order, second.order, strict=True):
            if 6 not in old:
                delta = (values[new[0]] - values[new[-1]]) - (values[old[0]] - values[old[-1]])
                rows.append((delta, delta))
            else:
                low_a, high_a = _spread_range(old, values)
                low_b, high_b = _spread_range(new, values)
                rows.append((low_b - high_a, high_b - low_a))
        exact.append(np.mean(rows, axis=0))
    np.testing.assert_allclose([actual["claim_low"], actual["claim_high"]], exact[0])
    assert actual["free_low"] == pytest.approx(min(row[0] for row in exact[1:]))
    assert actual["free_high"] == pytest.approx(max(row[1] for row in exact[1:]))
    for label, field in [(-1., "bottom_to_top_negative"), (1., "bottom_to_top_positive")]:
        # Insert each entrant last in the first ordering and first in the second.
        examples = []
        values = np.append(prices[:-1], label)
        for old, new in zip(first.order, second.order, strict=True):
            if 6 in new:
                new = np.roll(new, 1)
            examples.append((values[new[0]] - values[new[-1]]) - (values[old[0]] - values[old[-1]]))
        assert actual[field] == pytest.approx(np.mean(examples), abs=1e-14)
        assert actual["free_low"] - 1e-14 <= actual[field] <= actual["free_high"] + 1e-14
    identical = ranks.panel_bounds(names, first, first, prices, uncertain, same_path=True, lower=-1., upper=1.)
    assert set(identical.values()) == {0.}
    with pytest.raises(AnalyticsError, match="common path"):
        ranks.panel_bounds(names, first, second, prices, uncertain, same_path=True, lower=-1., upper=1.)


def test_two_unknowns_cannot_each_replace_the_same_tail_member():
    names = np.arange(10)[None]
    scores = np.array([*range(8), np.nan, np.nan])
    returns = np.array([.15, -.07, .38, .20, -.35, .54, .91, -.15, -.03, .18])
    unknown = np.isnan(scores)
    first = ranks.rank_panel(names, scores, unknown)
    second = ranks.rank_panel(names, -scores, unknown)
    limits = ranks.panel_bounds(names, first, second, returns, unknown, same_path=False, lower=-1., upper=1.)

    def extrema(order, labels):
        values = np.concatenate([returns[:8], labels])
        spreads = [values[p[:2]].mean() - values[p[-2:]].mean() for p in _orders(order, [8, 9])]
        return min(spreads), max(spreads)

    for name, candidates in [("claim", [returns[8:]]), ("free", product([-1., 1.], repeat=2))]:
        lows, highs = [], []
        for labels in candidates:
            old, new = [extrema(order, labels) for order in [list(reversed(range(8))), list(range(8))]]
            lows.append(new[0] - old[1])
            highs.append(new[1] - old[0])
        assert limits[name + "_low"] == pytest.approx(min(lows))
        assert limits[name + "_high"] == pytest.approx(max(highs))


def test_missing_incumbent_score_or_delivered_value_is_not_zero():
    members = np.arange(5)[None]
    known = np.zeros(5, dtype=bool)
    scores = np.arange(5, dtype=float)
    with pytest.raises(AnalyticsError, match="fabricated"):
        ranks.rank_panel(members, scores, ~known)
    with pytest.raises(AnalyticsError, match="Unordered"):
        ranks.rank_panel(members[:, ::-1], scores, known)
    scores[-1] = np.nan
    with pytest.raises(AnalyticsError, match="missing score"):
        ranks.rank_panel(members, scores, known)
    ranking = ranks.rank_panel(members, scores, np.isnan(scores))
    with pytest.raises(AnalyticsError, match="matched spread"):
        ranks.panel_bounds(members, ranking, ranking, scores, np.isnan(scores),
                           same_path=False, lower=-1., upper=1.)
