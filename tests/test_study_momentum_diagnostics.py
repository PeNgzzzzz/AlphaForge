"""End-to-end checks of the frozen diagnostic runner, independent of the real data files."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.breadth_targets import prepare_breadth
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_diagnostics import MomentumDiagnostics, run_momentum_diagnostics
from alphaforge.cli.momentum_panel import prepare_panel
from alphaforge.cli.pipeline import ExperimentInputs, load_experiment_inputs
from alphaforge.cli.walk_forward import run_walk_forward_with_details
from alphaforge.common.csv_io import read_csv_round_trip

ROOT = Path(__file__).resolve().parents[1]
DATES = pd.bdate_range("2023-11-21", periods=66)
STUDY = {
    "id": "fixture", "members_per_date": 10, "fixed_reference": 20, "parameter_name": "lookback",
    "values": [5, 10, 20], "train_periods": 22, "test_periods": 6,
    "selection_metric": "cumulative_return", "test_start": str(DATES[22].date()),
    "test_end": str(DATES[63].date()),
}
PROTOCOL = {
    "study": {
        "id": "signal_fixture", "parent": "fixture", "horizons": [1, 3, 5, 10, 20],
        "primary_horizon": 5, "quantiles": 5, "max_age": 20, "hac_lags": 20,
    },
    "market": {"window": 20, "high_volatility": 0.20},
}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory, djia_config) -> ExperimentInputs:
    root = tmp_path_factory.mktemp("diagnostics")
    symbols = list("ABCDEFGHIJK")
    index = pd.MultiIndex.from_product([DATES, symbols], names=["date", "symbol"])
    close = np.random.default_rng(74).uniform(80, 150, size=len(index))
    index.to_frame(index=False).assign(
        open=close, high=close, low=close, close=close, volume=1000,
    ).to_csv(root / "prices.csv", index=False)
    pd.DataFrame({
        "symbol": symbols + ["J", "K"], "index_name": "DJIA",
        "effective_date": [DATES[0]] * 11 + [DATES[31]] * 2,
        "is_member": [True] * 10 + [False, False, True],
    }).to_csv(root / "members.csv", index=False)
    pd.DataFrame({
        "date": DATES, "benchmark_return": np.where(np.arange(len(DATES)) < 29, 0.001, -0.025),
    }).to_csv(root / "spy.csv", index=False)
    config = djia_config(
        root / "prices.csv", memberships=root / "members.csv", benchmark=root / "spy.csv",
    )
    return load_experiment_inputs(config)


@pytest.fixture(scope="module")
def result(inputs: ExperimentInputs) -> MomentumDiagnostics:
    before = inputs.dataset.copy(deep=True)
    study = run_momentum_diagnostics(inputs, STUDY, PROTOCOL)
    pd.testing.assert_frame_equal(inputs.dataset, before, check_exact=True)
    return study


def test_unchanged_oos_training_weekly_phase_and_year_boundaries(
    inputs: ExperimentInputs, result: MomentumDiagnostics,
) -> None:
    parent = run_walk_forward_with_details(
        inputs.config, parameter_name="lookback", values=[5, 10, 20], train_periods=22,
        test_periods=6, selection_metric="cumulative_return", include_stability=False,
    )
    pd.testing.assert_frame_equal(
        result.decisions, parent.fold_results[result.decisions.columns], check_exact=True,
    )
    dates = result.calendar
    assert dates.decision_date.tolist() == list(DATES[21:63])
    assert dates.test_date.tolist() == list(DATES[22:64])
    assert dates.year.tolist() == list(DATES[22:64].year)
    assert dates.market_asof.tolist() == list(DATES[20:62])
    assert dates.common.tolist() == [True] * 22 + [False] * 20
    scheduled = DATES[23:64]
    assert dates.loc[dates.weekly, "ledger_date"].tolist() == list(scheduled[scheduled.day_of_week == 0])
    selected = result.scores.query("rule == 'rolling'")
    winners = dates.set_index("decision_date").selected_parameter_value
    assert selected.lookback.eq(selected.decision_date.map(winners)).all()
    assert selected.lookback.nunique() > 1
    for k in STUDY["values"]:
        assert result.scores[result.scores.rule.eq(f"fixed_{k}")].lookback.eq(k).all()


def test_exit_does_not_remove_a_name_from_forward_returns(
    inputs: ExperimentInputs, result: MomentumDiagnostics,
) -> None:
    scores = result.scores.query("rule == 'fixed_20'")
    assert set(scores[scores.decision_date.eq(DATES[31])].symbol) == set("ABCDEFGHIJ")
    assert set(scores[scores.decision_date.eq(DATES[32])].symbol) == set("ABCDEFGHIK")
    assert scores.groupby(["decision_date", "quantile"]).size().eq(2).all()
    close = inputs.dataset.pivot(index="date", columns="symbol", values="close")
    label = result.labels.set_index(["decision_date", "symbol"]).loc[DATES[31], "J"]
    assert label.d0_h5 == pytest.approx(close.J.iloc[36] / close.J.iloc[31] - 1)
    assert label.d1_h5 == pytest.approx(close.J.iloc[37] / close.J.iloc[32] - 1)
    daily = result.daily.query("rule == 'fixed_20' and delay == 1")
    day = daily[daily.decision_date.eq(DATES[31])].set_index("horizon")
    assert day.observations.eq(10).all() and day.loc[1, "persistence_names"] == 9
    assert day.loc[5, "end_date"] == DATES[37] and day.loc[5, "start_date"] == DATES[32]
    # A label can span multiple folds. The ranking still comes from the origin close.
    names = list("ABCDEFGHIJ")
    signal = close.loc[DATES[31], names] / close.loc[DATES[11], names] - 1
    outcome = close.loc[DATES[52], names] / close.loc[DATES[32], names] - 1
    assert day.loc[20, "rank_ic"] == pytest.approx(signal.rank().corr(outcome.rank()))
    assert day.loc[20, "q5"] == pytest.approx(outcome.loc[signal.nlargest(2).index].mean())


def test_all_horizons_ages_and_strata_use_the_locked_samples(result: MomentumDiagnostics) -> None:
    summary, daily = result.summary, result.daily
    assert len(summary) == 4 * 2 * 5 * 3
    assert len(result.labels) == 42 * 10 and len(result.scores) == 42 * 10 * 4
    assert set(summary.horizon) == {1, 3, 5, 10, 20}
    assert daily.end_date.max() == DATES[63] < DATES[-1]
    assert daily.groupby(["rule", "delay", "horizon"]).ngroups == 4 * 29
    assert summary.query("sample == 'common'").origins.eq(22).all()
    weekly = result.calendar.common & result.calendar.weekly
    assert summary.query("sample == 'weekly'").origins.eq(weekly.sum()).all()
    available = summary.query("sample == 'available'")
    assert available.origins.eq(43 - available.horizon - available.delay).all()
    assert result.labels.d1_h20.notna().sum() == 22 * 10
    assert result.labels.d0_h1.notna().all()
    assert len(result.decay) == 4 * 21 and result.decay.origins.eq(22).all()
    assert result.decay.query("delay == 0").rank_persistence.eq(1).all()
    for table, cells in [(result.regimes, 4), (result.yearly, 2)]:
        assert table.delay.eq(1).all() and len(table) == 4 * 5 * cells
        assert table.groupby(["rule", "horizon"]).origins.sum().eq(22).all()
    empty = result.regimes.query("origins == 0")
    assert not empty.empty and empty.mean_rank_ic.isna().all()
    selected = daily.query("horizon == 5 and delay == 1 and rule == 'rolling'")
    subset = selected[selected.decision_date.isin(result.calendar[weekly].decision_date)]
    row = summary.query("sample == 'weekly' and rule == 'rolling' and horizon == 5 and delay == 1").iloc[0]
    assert row.mean_rank_ic == pytest.approx(subset.rank_ic.mean())
    assert row.spread == pytest.approx(subset.spread.mean())


def test_future_bars_change_outcomes_but_not_earlier_ranks_or_states(
    tmp_path: Path, result: MomentumDiagnostics, inputs: ExperimentInputs,
) -> None:
    prices = inputs.market_data.copy()
    future = prices.date.gt(DATES[31]) & prices.symbol.eq("J")
    prices.loc[future, ["open", "high", "low", "close"]] *= 5
    path = tmp_path / "changed.csv"
    prices.to_csv(path, index=False)
    updated = load_experiment_inputs(replace(inputs.config, data=replace(inputs.config.data, path=path)))
    after = run_momentum_diagnostics(updated, STUDY, PROTOCOL)
    for left, right in [(result.scores, after.scores), (result.calendar, after.calendar)]:
        mask = left.decision_date.le(DATES[31])
        pd.testing.assert_frame_equal(left[mask], right[mask], check_exact=True)
    row = result.labels.decision_date.eq(DATES[31]) & result.labels.symbol.eq("J")
    np.testing.assert_allclose(1 + after.labels.d0_h1[row], 5 * (1 + result.labels.d0_h1[row]))


def test_existing_labels_and_incomplete_tail_cannot_affect_diagnostics(
    inputs: ExperimentInputs, result: MomentumDiagnostics,
) -> None:
    changed = inputs.dataset.copy()
    changed["forward_return_1d"] = 0.0
    tail = changed.date.gt(DATES[63])
    changed.loc[tail, ["open", "high", "low", "close"]] *= 10
    after = run_momentum_diagnostics(
        replace(inputs, dataset=changed), STUDY, PROTOCOL, reference=result.checks,
    )
    for table in ["scores", "labels", "daily", "summary", "decay", "yearly", "regimes"]:
        pd.testing.assert_frame_equal(getattr(result, table), getattr(after, table), check_exact=True)


def test_rolling_decay_uses_original_scores_and_lookback_across_folds(
    inputs: ExperimentInputs, result: MomentumDiagnostics,
) -> None:
    dates = result.calendar
    age = 10
    changed = dates.selected_parameter_value.ne(dates.selected_parameter_value.shift(-age))
    origin = dates[dates.common & changed].iloc[0]
    t = DATES.get_loc(origin.decision_date)
    k = origin.selected_parameter_value
    close = inputs.dataset.pivot(index="date", columns="symbol", values="close")
    eligibility = inputs.dataset.pivot(index="date", columns="symbol", values="is_universe_eligible")
    initial = (close.iloc[t] / close.iloc[t - k] - 1)[eligibility.iloc[t]]
    later = (close.iloc[t + age] / close.iloc[t + age - k] - 1)[eligibility.iloc[t + age]]
    same = initial.index.intersection(later.index)
    one_day = close.iloc[t + age + 1] / close.iloc[t + age] - 1
    rows = result.daily.query("rule == 'rolling' and delay == 10 and horizon == 1")
    row = rows[rows.decision_date.eq(origin.decision_date)].iloc[0]
    assert row.rank_ic == pytest.approx(initial.rank().corr(one_day[initial.index].rank()))
    assert row.rank_persistence == pytest.approx(initial[same].rank().corr(later[same].rank()))


def test_study_rejects_drift_before_measuring_outcomes(
    inputs: ExperimentInputs, result: MomentumDiagnostics, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaforge.research import momentum_diagnostics as workflow

    monkeypatch.setattr(workflow, "compute_responses", lambda *_: pytest.fail("Evaluated outcomes too early"))
    for field, message in [("decisions_sha256", "winners"), ("weekly_ranks_sha256", "Weekly ranks")]:
        with pytest.raises(WorkflowError, match=message):
            run_momentum_diagnostics(inputs, STUDY, PROTOCOL, reference={**result.checks, field: "wrong"})
    with pytest.raises(WorkflowError, match="original momentum"):
        run_momentum_diagnostics(inputs, {**STUDY, "id": "renamed"}, PROTOCOL)
    design = prepare_breadth(inputs, STUDY)
    for field, value in [("test_start", DATES[21]), ("test_end", DATES[64])]:
        with pytest.raises(WorkflowError, match="sessions"):
            prepare_panel(inputs, design, {**STUDY, field: str(value.date())}, PROTOCOL)
    bad = inputs.dataset.copy()
    bad.loc[bad.date.eq(DATES[62]) & bad.symbol.eq("B"), "close"] = np.nan
    with pytest.raises(WorkflowError, match="positive"):
        prepare_panel(replace(inputs, dataset=bad), design, STUDY, PROTOCOL)


def test_locked_runner_rejects_protocol_and_parent_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import study_momentum_diagnostics as runner

    protocol, lock, reference = runner._locked_spec()
    assert protocol["study"] == {
        **PROTOCOL["study"], "id": lock["study_id"], "parent": "djia_2021_2024_v1",
    }
    assert protocol["market"] == PROTOCOL["market"]
    assert set(reference["weekly_ranks_sha256"]) == {"fixed", "rolling"}
    changed = tmp_path / "changed"
    changed.write_bytes(runner.PROTOCOL.read_bytes().replace(b"0.20", b"0.21"))
    for target, field, message in [
        (runner, "PROTOCOL", "protocol"), (runner, "GAP", "Gap reference"),
        (runner.original, "LOCK", "original study lock"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(target, field, changed)
            with pytest.raises(WorkflowError, match=message):
                runner._locked_spec()


def test_publication_replays_offline_and_rejects_overwrites_or_new_settings(
    tmp_path: Path, inputs: ExperimentInputs, result: MomentumDiagnostics,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import study_momentum_diagnostics as runner

    out = tmp_path / "artifact"
    monkeypatch.setattr(runner, "_locked_spec", lambda: (PROTOCOL, {}, result.checks))
    monkeypatch.setattr(runner.original, "_frozen_inputs", lambda _: (inputs, STUDY, {}, None))
    argv = ["study_momentum_diagnostics", "--artifact-dir", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--horizons", "1,2,3"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    report = (out / "report.txt").read_text(encoding="utf-8")
    assert report == capsys.readouterr().out
    assert "rank persistence" in report and "5-session Rank IC by prior SPY" in report
    assert (out / "momentum_diagnostics.png").read_bytes().startswith(b"\x89PNG")
    meta = json.loads((out / "metadata.json").read_bytes())
    assert meta["protocol"] == PROTOCOL and meta["reference"] == meta["checks"] == result.checks
    assert meta["research_context"]["experiment_fingerprints"]["data"]["sha256"]
    assert set(meta["additional_tables"]) == {
        "calendar", "decisions", "scores", "labels", "daily", "yearly", "regimes", "decay",
    }
    for name, entry in meta["additional_tables"].items():
        assert len(read_csv_round_trip(out / f"{name}.csv")) == entry["row_count"]
    pd.testing.assert_frame_equal(read_csv_round_trip(out / "results.csv"), result.summary, check_exact=True)
    with pytest.raises(SystemExit, match="2"):
        runner.main()
