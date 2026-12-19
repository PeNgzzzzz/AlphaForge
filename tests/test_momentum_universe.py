"""Reconstruct membership independently from daily quote rows and entry history."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_universe import decision_universe


DATES = pd.bdate_range("2025-01-03", periods=8)
OPENING = "2025-01-02"
SETTINGS = {"symbols": 8, "index": "TEST", "seats": 5, "opening_members": 6, "priority_prefix": "test:"}


@pytest.fixture
def changes():
    # F leaves while still traded. G has pre-entry prices. H lists on its entry.
    events = pd.DataFrame({
        "symbol": list("ABCDEFFGH"), "index_name": "TEST",
        "effective_date": [pd.Timestamp(OPENING)] * 6 + [DATES[2], DATES[2], DATES[4]],
        "is_member": [True] * 6 + [False, True, True],
    })
    rows = []
    for index, day in enumerate(DATES):
        for symbol in "ABCDEFGH":
            if symbol == "H" and index < 4:
                continue
            member = symbol in "ABCDE" or (symbol == "F" and index <= 2)
            member |= (symbol == "G" and index > 2) or (symbol == "H" and index > 4)
            rows.append((day, symbol, 100 + index, index > 0 and member))
    return pd.DataFrame(rows, columns=["date", "symbol", "close", "is_universe_eligible"]), events


def universe(data, events, **settings):
    return decision_universe(data, events, settings={**SETTINGS, **settings}, opening=OPENING, lookback=2)


def test_lag_one_day_history_and_fixed_seats_are_distinct(changes):
    data, events = changes
    study = universe(data, events)
    assert study.seats.sum(axis=1).tolist() == [0] + [5] * 7
    assert study.eligible.F.tolist() == [False, True, True] + [False] * 5
    assert study.eligible.G.tolist() == [False] * 3 + [True] * 5
    assert study.eligible.H.tolist() == [False] * 6 + [True] * 2
    assert study.coverage.loc[5, "warming_up"] == "H"
    assert study.coverage.members.tolist() == [6] * 4 + [7] * 4
    assert not (study.seats & ~study.eligible).any().any()
    for row in study.coverage.iloc[1:].itertuples():
        omitted = study.eligible.loc[row.date] & ~study.seats.loc[row.date]
        assert row.omitted.split(",") == study.seats.columns[omitted].tolist()


def test_seats_ignore_prices_row_order_and_future_constituents(changes):
    data, events = changes
    baseline = universe(data, events)
    changed = data.assign(close=np.arange(len(data), 0, -1)).sample(frac=1, random_state=37)
    reordered = universe(changed, events.iloc[::-1])
    pd.testing.assert_frame_equal(baseline.seats, reordered.seats)
    # At the earlier cutoff H has no quote or event and cannot change any priority.
    partial = universe(data[data.date < DATES[4]], events[events.symbol != "H"], symbols=7)
    pd.testing.assert_frame_equal(partial.seats, baseline.seats.iloc[:4, :-1])


def test_terminal_quotes_are_not_required_for_membership_and_do_not_enter_as_prices(changes):
    data, events = changes
    interrupted = data.loc[~(data.symbol.eq("F") & data.date.ge(DATES[1]))]
    result = universe(interrupted, events)
    assert result.coverage.unquoted_members.tolist() == [0, 1] + [0] * 6
    assert result.coverage.unquoted_lagged.tolist() == [0, 1, 1] + [0] * 5
    assert not result.eligible.F.any()
    with pytest.raises(WorkflowError, match="Insufficient"):
        universe(interrupted, events, seats=6)


def test_reject_current_membership_unexpected_calendar_and_redundant_event(changes):
    data, events = changes
    leaked = data.copy()
    leaked.loc[leaked.symbol.eq("G") & leaked.date.eq(DATES[2]), "is_universe_eligible"] = True
    with pytest.raises(WorkflowError, match="one-session"):
        universe(leaked, events)
    extra = events.iloc[[0]].assign(effective_date=DATES[1])
    with pytest.raises(WorkflowError, match="redundant"):
        universe(data, pd.concat([events, extra]))
    for bad in [
        events.assign(index_name="WRONG"), pd.concat([events, events.iloc[[0]]]),
        events.assign(effective_date=pd.Timestamp("2025-01-05")),
    ]:
        with pytest.raises(WorkflowError, match="historical"):
            universe(data, bad)
