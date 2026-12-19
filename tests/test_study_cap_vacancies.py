"""Offline checks of calendar alignment, uncertainty bounds and the stress replay."""

import hashlib
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_universe import Universe


@pytest.fixture(scope="module")
def study():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import study_cap_vacancies
        yield study_cap_vacancies


def _matched(runner, *, opening=True, missing=False):
    # The 12th mid cap raises the six-way minimum from 11 to 12.
    names = pd.Index([f"{prefix}{i:02}" for prefix in "ABC" for i in range(12)], name="symbol")
    groups = np.repeat(np.arange(3), 12)
    classification = pd.DataFrame({
        "industry": "Energy", "band": groups, "cap_usd": np.arange(36, 0, -1, dtype=float),
    }, index=names)
    cohort = pd.DataFrame({"tier": groups, "outcome": np.arange(36) / 1000}, index=names).drop("B11")
    if missing:
        cohort.loc["C00", "outcome"] = np.nan
    if not opening:
        classification = classification.drop("B11")
    keys = runner.parent.universe_controls.priority_keys(classification.index, draws=7, seed=15)
    indices = {key: {"seats": 12, "priority_prefix": key} for key in ["sp500", "sp400", "sp600"]}
    blocked = pd.DataFrame({"date": [pd.Timestamp("2019-03-04")], "pool": "sp400", "vacancies": 1, "symbol": "B11"})
    removed = pd.DataFrame({"symbol": ["B04"]})
    return runner.panels.layouts(cohort, blocked, removed, classification, indices, keys)


def test_mid_cap_quota_changes_other_tiers_but_cannot_leak_into_old_quota_accounting(study):
    panels, states, options, counts = _matched(study.replay)
    priority = panels[states["priority"][1]]
    row = options.loc[options.priority].iloc[0]
    assert (row.base_width, row.width, row.changed_quotas) == (10, 12, 1)
    assert (row.index_large_changed, row.index_mid_changed, row.index_small_changed) == (7, 7, 7)
    for key in ("index_small", "index_large"):
        np.testing.assert_array_equal(panels[-1].panels[key], panels[0].panels[key])
    assert priority.quotas.quota.item() == 12
    assert counts.loc[counts.scenario.eq("priority"), "before_size_mid"].item() == 11


def test_unrated_addition_and_incumbent_without_outcome_do_not_expand_matching(study):
    _, _, late, _ = _matched(study.replay, opening=False)
    _, _, missing, _ = _matched(study.replay, missing=True)
    assert late.loc[late.priority, "rated_in"].item() == 0
    assert missing.loc[missing.priority, "rated_in"].item() == 1
    assert late.width.eq(10).all() and missing.width.eq(10).all()


def test_claim_sensitivity_uses_the_trading_calendar_and_never_pads_a_missing_end(study):
    dates = pd.bdate_range("2018-05-03", periods=8)
    prices = pd.DataFrame({"X": [40, 10, 11, 12, 13, 14, 15, 16]}, index=dates)
    blockers = pd.DataFrame({"date": dates[0], "pool": "sp600", "symbol": ["X", "Y", "Z"], "common": True})
    opening = pd.DataFrame({"band": [0, -1]}, index=["X", "Y"])

    def run():
        return study.replay.panels.proxy_returns(blockers, prices, opening, delay=1, horizon=5)

    values = run()
    assert values.symbol.tolist() == ["X"]
    assert values.entry_date.item() == dates[1] and values.end_date.item() == dates[6]
    assert values.proxy_return.item() == .5
    prices.loc[dates[6], "X"] = np.nan
    with pytest.raises(WorkflowError, match="endpoints"):
        run()


def test_fund_holdings_only_overlap_the_next_decision_and_never_replace_a_member(study):
    dates = pd.bdate_range("2019-05-31", periods=3)
    grid = pd.DataFrame({"date": dates, "pool": "sp600", "common": True, "vacancies": [0, 2, 2]})
    reports = pd.DataFrame({"report": ["list"], "filed": [dates[-1]], "url": ["source"]})
    extras = pd.DataFrame({
        "report": "list", "filing_row": [9, 10, 11], "pool": "sp600", "as_of": dates[0],
        "symbol": ["early", "right", "other"], "lagged_decision": dates[1],
        "side": ["fund_only", "fund_only", "parent_only"], "lead_sessions": [1, None, None],
        "category": ["before_change", "contingent_right", "other_fund"], "next_change": [dates[1], pd.NaT, pd.NaT],
    })
    result = study.inputs.fund_check(grid, extras, reports)
    assert result.symbol.tolist() == ["early", "right"] and result.date.eq(dates[1]).all()
    with pytest.raises(WorkflowError, match="next session"):
        study.inputs.fund_check(grid, extras.assign(as_of=dates[1]), reports)


@pytest.mark.parametrize("bounds", [(-.3, .2), (-.55, -.15), (.1, .45), (0., 0.), (-.2, 0.)])
def test_sign_aware_raw_p_floor_and_interval_endpoints_bound_every_small_draw(study, bounds):
    pairs = np.array([[-1., -.8], [-.7, -.4], [-.4, -.2], [.0, .1], [.3, .7], [.8, 1.]])
    limit = study.replay.inference.envelope(pairs, np.array(bounds), .05)
    for path in product(*pairs):
        draws = np.array(path)
        q025, q975 = np.quantile(draws, [.025, .975])
        assert q025 <= limit["max_lower_bp"] / 1e4 + 1e-14
        assert q975 >= limit["min_upper_bp"] / 1e4 - 1e-14
        for mean in np.linspace(*bounds, num=7):
            p = (1 + (np.abs(draws - mean) >= abs(mean) - 1e-14).sum()) / (1 + len(draws))
            assert p >= limit["p_floor"]
    if bounds == (0., 0.):
        assert limit["p_floor"] == 1.
    if bounds == (-.3, .2):
        # Positive means force four tails. Negative means guarantee
        # only one below -0.6 and two strictly above zero.
        assert limit["certain_tails"] == 3


def test_unknown_prices_and_reversed_limits_fail_before_inference(study):
    for pair in ([0., np.nan], [1., -1.]):
        with pytest.raises(WorkflowError, match="ordered"):
            study.replay.inference.envelope(np.array([[0., 1.], pair]), np.array([0., 1.]), .05)


def test_equal_year_bounds_wrap_blocks_inside_each_year_and_share_the_draw_across_cases(study):
    years = [2018, 2019]
    dates = pd.bdate_range("2018-10-01", periods=5).append(pd.bdate_range("2019-04-01", periods=5))
    low = np.array([-7., -4., -3., 2., 8., 0., -1., 2., 5., 1.])
    paths = pd.DataFrame({"decision_date": dates, "any_free_low": low, "any_free_high": low + (low > 0)})
    daily = pd.concat([paths.assign(case=case) for case in ("a", "b")], ignore_index=True)
    simulation = {"seed": 7, "draws": 17, "block_lengths": [3]}
    streams = {}
    for key in [None, *years]:
        seed = [7, 7, 0, 5, 3] + ([] if key is None else [key])
        starts = np.random.default_rng(seed).integers(5, size=(17, 2), dtype=np.uint16)
        streams[key] = starts.astype("<u2")

    def digest(key):
        return {"3": hashlib.sha256(streams[key].tobytes()).hexdigest()}

    plan = SimpleNamespace(
        protocol={"study": {"years": years, "common_dates": 5}},
        inference={"simulation": simulation, "study": {"alpha": .05}},
        annual_starts=digest(None),
        lock={"streams": {str(y): {"joint_starts": digest(y)} for y in years}},
    )

    def sample(year, key):
        # Three sessions plus a truncated two-session block, wrapping within five dates.
        array = paths.loc[dates.year == year, ["any_free_low", "any_free_high"]].to_numpy()
        index = [[a, (a + 1) % 5, (a + 2) % 5, b, (b + 1) % 5] for a, b in streams[key].astype(int)]
        return array[index].mean(axis=1)

    expected = {str(y): sample(y, None) for y in years}
    expected["joint"] = (sample(2018, 2018) + sample(2019, 2019)) / 2
    compute = study.replay.inference.inference
    limits = {"scenarios": ["any"], "values": ["free"]}
    actual = compute(plan, daily, limits)
    assert len(actual) == 6
    for row in actual.itertuples():
        left, right = expected[row.period].T
        assert row.max_lower_bp == pytest.approx(1e4 * np.quantile(right, .025))
        assert row.min_upper_bp == pytest.approx(1e4 * np.quantile(left, .975))
    with pytest.raises(WorkflowError, match="aligned years"):
        compute(plan, daily.iloc[:-1], limits)
    plan.lock["streams"]["2019"]["joint_starts"] = digest(2018)
    with pytest.raises(WorkflowError, match="joint stream"):
        compute(plan, daily, limits)


def test_mask_removes_only_rank_eligibility_on_the_named_session(study):
    dates = pd.bdate_range("2019-01-04", periods=3)
    seats = pd.DataFrame({"A": [False, True, True]}, index=dates)
    quotes = pd.DataFrame({"A": [7., 8., 9.]}, index=dates)
    data = pd.DataFrame({"date": dates, "symbol": "A", "close": quotes.A.to_numpy(),
                         "is_universe_eligible": seats.A.to_numpy()})
    pools = {"sp400": (data, Universe(quotes, seats, seats, pd.DataFrame()))}
    removed = pd.DataFrame({"date": dates[1:2], "pool": "sp400", "symbol": "A"})
    apply = study.replay.stress.mask_seats
    frame, universe = apply(pools, removed, dates[1:])["sp400"]
    assert frame.is_universe_eligible.tolist() == [False, False, True]
    assert data.is_universe_eligible.tolist() == [False, True, True]
    pd.testing.assert_frame_equal(universe.quotes, quotes)
    with pytest.raises(WorkflowError, match="Unexpected"):
        apply(pools, pd.concat([removed, removed]), dates[1:])
    with pytest.raises(WorkflowError, match="unoccupied"):
        apply(pools, removed.assign(date=dates[0]), dates)
    with pytest.raises(WorkflowError, match="input rows"):
        apply({"sp400": (data.assign(symbol="missing"), pools["sp400"][1])}, removed, dates)


def test_refitting_recomputes_the_signal_at_decision_not_at_entry_and_keeps_labels(study):
    dates = pd.bdate_range("2019-01-04", periods=28)
    data = pd.DataFrame({
        "date": dates.repeat(2), "symbol": ["A", "B"] * len(dates), "close": np.repeat(np.arange(1., 29.), 2),
    })
    choices = pd.DataFrame({
        "pool": ["sp500", "sp400", "sp600"], "train_end": dates[20],
        "test_start": dates[21], "test_end": dates[26], "selected_parameter_value": [20, 10, 5],
    })
    scored = pd.DataFrame({
        "decision_date": dates[20], "symbol": ["A", "B"], "tier": [0, 2], "outcome": [np.nan, .1],
        "fixed_20": 20., "rolling": 20., "sp400": 20., "sp600": 20.,
    }).set_index(["decision_date", "symbol"])
    removed = pd.DataFrame({"date": [dates[20]], "symbol": "B", "pool": "sp600"})
    market = SimpleNamespace(history=data, dates=dates)
    fixed, changed = study.replay.stress.challenge(scored, removed, choices, market,
                                                    {"sp500": {}, "sp400": {}, "sp600": {}})
    assert changed.index.equals(fixed.index) and pd.isna(changed.outcome.item())
    assert fixed.sp600.item() == 20. and changed.sp600.item() == pytest.approx(21 / 16 - 1)
    assert changed.sp400.item() == pytest.approx(21 / 11 - 1) and changed["rolling"].item() == 20.


def test_cli_rejects_overwrite_and_protocol_overrides_before_replaying(study, tmp_path, monkeypatch):
    root = tmp_path / "result"
    root.mkdir()
    keep = root / "keep"
    keep.write_text("unchanged")
    monkeypatch.setattr(study.inputs, "inputs", lambda *args: pytest.fail("Unexpected market load"))
    for args in ([str(root)], [str(tmp_path / "new"), "--years", "2025"],
                 [str(tmp_path / "new"), "--lookback", "5"]):
        monkeypatch.setattr(sys, "argv", ["vacancies", "--artifact-dir", *args])
        with pytest.raises(SystemExit):
            study.main()
    assert keep.read_text() == "unchanged"
