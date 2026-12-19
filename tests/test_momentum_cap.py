"""Transport only lookbacks, re-rank the t cohort and resample differences by date."""

from dataclasses import replace
import hashlib

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics.universe_controls import panel_response, priority_keys
from alphaforge.cli import momentum_cap
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_diagnostics import MomentumDiagnostics
from alphaforge.cli.momentum_inference import draw_starts


DATES = pd.bdate_range("2025-03-04", periods=6)
SETTINGS = {
    "primary_delay": 1, "primary_horizon": 5, "primary_rules": ["fixed_20", "rolling"],
    "metrics": ["rank_ic", "spread"], "alpha": .05,
}


def _index(tier: int) -> MomentumDiagnostics:
    labels, scores, daily = [], [], []
    selection = [5, 5, 5, 20, 20, 20] if tier == 0 else [20] * 6
    for day, date in enumerate(DATES):
        names = [f"{tier}_{i:02d}" for i in range(15)]
        if day >= 3 and tier != 1:
            names[0] = f"{2 - tier}_00"  # Reciprocal transfer between the outer indices.
        names.sort()
        move = np.arange(15.) * .01
        labels.append(pd.DataFrame({"decision_date": date, "symbol": names, "d1_h5": move}))
        values = {"fixed_5": -move, "fixed_20": move}
        values["rolling"] = values[f"fixed_{selection[day]}"]
        for rule, signal in values.items():
            scores.append(pd.DataFrame({
                "decision_date": date, "symbol": names, "rule": rule, "score": signal,
            }))
            ic, spread = panel_response(signal[None, :], move[None, :])[0]
            daily.append({
                "rule": rule, "decision_date": date, "delay": 1, "horizon": 5,
                "rank_ic": ic, "spread": spread,
            })
    calendar = pd.DataFrame({
        "decision_date": DATES, "test_date": DATES + pd.offsets.BDay(),
        "selected_parameter_value": selection, "common": True, "fold_index": [1, 1, 1, 2, 2, 2],
    })
    empty = pd.DataFrame()
    return MomentumDiagnostics(
        empty, empty, empty, empty, pd.DataFrame(daily), pd.concat(labels, ignore_index=True),
        pd.concat(scores, ignore_index=True), calendar, empty, {},
    )


@pytest.fixture(scope="module")
def sources():
    return {name: _index(i) for i, name in enumerate(momentum_cap.TIERS)}


def test_common_lookback_uses_local_stocks_and_recomputes_ranks_after_a_transfer(sources):
    dates, cohort, core = momentum_cap.aligned_cohorts(sources, settings=SETTINGS)
    assert dates.equals(DATES)
    assert cohort.loc[(DATES[2], "0_00"), "tier"] == 0
    assert cohort.loc[(DATES[3], "0_00"), "tier"] == 2
    assert cohort.loc[(DATES[2], "1_03"), "rolling"] == -.03
    assert cohort.loc[(DATES[3], "1_03"), "rolling"] == .03
    np.testing.assert_equal(core["rolling", "refit_mid"][:, 0], np.ones(6))
    np.testing.assert_equal(core["rolling", "core_mid"][:, 0], [-1, -1, -1, 1, 1, 1])
    np.testing.assert_equal(core["rolling", "core_large"], core["rolling", "refit_large"])


@pytest.mark.parametrize("change", ["duplicate", "missing", "score", "calendar", "overlap", "rule", "daily"])
def test_no_intersection_of_bad_data_or_silent_calendar_repair(sources, change):
    mid = sources["mid"]
    if change == "duplicate":
        mid = replace(mid, scores=pd.concat([mid.scores, mid.scores.iloc[:1]]))
    if change == "missing":
        mid = replace(mid, labels=mid.labels.iloc[1:])
    if change == "score":
        mid = replace(mid, scores=mid.scores.assign(score=np.inf))
    if change == "calendar":
        mid = replace(mid, calendar=mid.calendar.assign(fold_index=1))
    if change == "overlap":
        mid = sources["small"]
    if change == "rule":
        mid = replace(mid, calendar=mid.calendar.assign(selected_parameter_value=5))
    if change == "daily":
        mid = replace(mid, daily=mid.daily.assign(spread=0.))
    with pytest.raises(WorkflowError):
        momentum_cap.aligned_cohorts({**sources, "mid": mid}, settings=SETTINGS)


def _design():
    index = pd.Index([f"{tier}_{i:02d}" for tier in range(3) for i in range(15)], name="symbol")
    table = pd.DataFrame({
        "industry": (["Banks"] * 6 + ["Other"] * 9) * 3,
        "band": np.tile([0, 1, 2], 15), "cap_usd": np.arange(45, 0, -1),
    }, index=index)
    controls = {"draws": 8, "family_size": 36}
    sim = {"block_lengths": [1, 2, 3], "primary_block": 2, "draws": 99, "seed": 17, "tie_tolerance": 1e-12}
    keys = priority_keys(index, draws=controls["draws"], seed=sim["seed"])
    starts = {str(n): draw_starts(len(DATES), n, draws=99, seed=17) for n in sim["block_lengths"]}
    lock = {
        "priorities_sha256": hashlib.sha256(keys.tobytes()).hexdigest(),
        "paired_starts_sha256": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in starts.items()},
    }
    return table, dict(controls=controls, inference={"study": SETTINGS, "simulation": sim}, lock=lock)


def test_paired_comparison_uses_daily_draw_means_and_reconciles_every_path(sources):
    table, settings = _design()
    results = momentum_cap.compare_capitalizations(sources, table, **settings)
    assert len(results["contrasts"]) == 36 and len(results["paired_blocks"]) == 108
    assert results["contrasts"].block.eq(2).all() and len(results["stability"]) == 4
    assert results["industry_counts"].groupby("decision_date").quota.sum().eq(14).all()
    draws, panels = results["control_draws"], results["panels"]
    assert len(draws) == 8 * 2 * 15
    for metric in SETTINGS["metrics"]:
        means = draws.groupby(["rule", "panel"])[metric].mean()
        scaled = panels[panels.metric.eq(metric)].set_index(["rule", "panel"])["mean"]
        np.testing.assert_allclose(means, scaled.loc[means.index], atol=1e-14)
    checks = results["panel_daily"].query("metric == 'rank_ic' and rule == 'rolling'")
    np.testing.assert_equal(checks.index_mid.to_numpy(), [-1, -1, -1, 1, 1, 1])


@pytest.mark.parametrize("input_name", ["priorities", "starts", "family"])
def test_simulation_drift_is_detected(sources, input_name):
    table, settings = _design()
    if input_name == "family":
        settings["controls"]["family_size"] = 35
    elif input_name == "starts":
        settings["lock"]["paired_starts_sha256"]["2"] = "changed"
    else:
        settings["lock"]["priorities_sha256"] = "changed"
    with pytest.raises(WorkflowError):
        momentum_cap.compare_capitalizations(sources, table, **settings)


def test_transport_uses_one_path_per_ranking_and_keeps_prior_draws_identical(sources):
    table, settings = _design()
    previous = momentum_cap.compare_capitalizations(sources, table, **settings)
    current = momentum_cap.compare_capitalizations(
        sources, table, additional_paths={"sp400": "mid", "sp600": "small"}, **settings,
    )
    for name in ("control_draws", "panel_daily", "industry_counts", "paired_blocks", "stability"):
        original, now = previous[name], current[name]
        if "rule" in now:
            now = now.loc[now.rule.isin(SETTINGS["primary_rules"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(original.reset_index(drop=True), now, check_exact=True)
    series = current["panel_daily"]
    # Mid and small both choose 20 throughout. Even transferred outer
    # index constituents must use that same lookback in pooled size panels.
    applied = series.loc[series.rule.isin(["sp400", "sp600"]) & series.metric.eq("rank_ic")]
    for name in ["core_large", "index_small", "size_mid", "size_large", "lower_large"]:
        np.testing.assert_allclose(applied[name], 1.)


@pytest.mark.parametrize("paths", [{"rolling": "small"}, {"sp400": "mid"}, {"sp600": "unknown"}])
def test_fallback_decisions_cannot_be_described_as_local_retraining(sources, paths):
    fallback = replace(sources["mid"], checks={"rolling_source": "SP500"})
    with pytest.raises(WorkflowError, match="complete local refit"):
        momentum_cap.aligned_cohorts({**sources, "mid": fallback}, settings=SETTINGS, additional_paths=paths)
