"""Regression checks for the time boundary and evidence rules of the DJIA holdout."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_holdout import compare_periods, holdout_config


PARENT = {
    "study": {"input_end": "2024-12-31", "values": [5, 10, 20]},
    "data": {}, "benchmark": {"name": "SPY"}, "memberships": {},
    "backtest": {"fill_timing": "next_close"},
}
PROTOCOL = {
    "study": {"next_input_start": "2025-12-08"},
    "period": {
        "previous_benchmark_date": "2025-01-02", "input_start": "2025-01-03",
        "test_start": "2025-03-05", "test_end": "2025-12-05", "input_end": "2025-12-05",
        "sessions": 232,
    },
    "paths": {"memberships": "pool.csv", "benchmark": "spy.csv", "data": "bars.csv"},
}


def test_replacing_the_period_cannot_change_parameters_or_reuse_either_neighbor() -> None:
    original = deepcopy(PARENT)
    actual = holdout_config(PARENT, PROTOCOL)
    assert original == PARENT
    assert actual["study"] == {**original["study"], **PROTOCOL["period"]}
    assert actual["benchmark"] == {"name": "SPY", "path": "spy.csv"}
    assert actual["backtest"] == original["backtest"]
    for changes in [
        {"previous_benchmark_date": "2024-12-31"},  # Even the extra SPY observation must be new.
        {"input_start": "2024-12-30"}, {"input_end": "2025-12-08"}, {"test_end": "2025-12-09"},
        {"values": [1]}, {"train_periods": 10}, {"fixed_reference": 5},
    ]:
        with pytest.raises(WorkflowError):
            holdout_config(PARENT, {**PROTOCOL, "period": {**PROTOCOL["period"], **changes}})
    with pytest.raises(WorkflowError):
        holdout_config(PARENT, {**PROTOCOL, "paths": {**PROTOCOL["paths"], "backtest": "changed"}})


INFERENCE = {
    "family_size": 10, "alpha": .05, "primary_delay": 1, "primary_horizon": 5,
    "primary_rules": ["fixed_20", "rolling"],
}
SETTINGS = {
    "family_size": 8, "common_origins": 12, "secondary_rule": "rolling", "secondary_horizon": 20,
}


@pytest.fixture
def rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    current = pd.DataFrame({
        "rule": ["fixed_20"] * 2 + ["rolling"] * 6,
        "delay": 1, "horizon": [5, 5, 5, 5, 20, 20, 5, 5], "metric": ["rank_ic", "spread"] * 4,
        "sample": ["common"] * 6 + ["weekly"] * 2, "primary": [True] * 4 + [False] * 4,
        "origins": [12] * 6 + [3, 3], "observed": [-.2, -.3, 0., .1, -.1, -.1, -.1, -.1],
        "boot_p": [.01, .02, .3, .4, .002, .003, .001, .8],
        "boot_holm": [.05, .08, .9, .9, .014, .018, .008, .9],
        "perm_p": [.01, .001, .3, .4, .002, .003, .5, .8],
    })
    prior = current.iloc[:6][["rule", "delay", "horizon", "metric"]].assign(
        origins=50, observed=[-.1, -.1, -.1, -.1, 0., .3],
    )
    return current, prior.iloc[::-1]


def test_negative_sign_is_distinct_from_adjusted_support_and_old_values_are_keyed(rows) -> None:
    current, prior = rows
    out = compare_periods(current, prior, SETTINGS, INFERENCE)
    assert out.role.tolist() == ["primary"] * 4 + ["secondary"] * 2
    assert out.origins_prior.eq(50).all() and out.origins.eq(12).all()
    assert out.negative_repeat.tolist() == [True, True, False, False, False, False]
    # A small permutation p-value cannot promote a result. Exactly alpha qualifies.
    assert out.negative_supported.tolist() == [True, False, False, False, False, False]
    # The extra weekly comparison with p=.001 remains in the family when padding to 10.
    assert out.boot_holm_padded.iloc[0] == pytest.approx(7 * .01)
    assert out.perm_holm_padded.iloc[1] == pytest.approx(10 * .001)
    assert "negative_repeat" not in current


def test_comparisons_fail_closed_on_missing_rows_wrong_cohorts_or_changed_roles(rows) -> None:
    current, prior = rows
    for altered, baseline in [
        (current.iloc[:-1], prior),
        (current, pd.concat([prior, prior.iloc[:1]])),
        (current, prior.iloc[:-1]),
        (current, prior.assign(delay=0)),
        (current, prior.assign(observed=np.nan)),
        (current.assign(origins=13), prior),
        (current.assign(primary=[False, False, True, True, True, True, False, False]), prior),
    ]:
        with pytest.raises(WorkflowError):
            compare_periods(altered, baseline, SETTINGS, INFERENCE)
