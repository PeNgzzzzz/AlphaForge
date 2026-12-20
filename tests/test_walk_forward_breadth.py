"""Offline regression checks for the locked breadth study and its exported evidence."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.breadth_targets import prepare_breadth, ranked_targets
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.pipeline import ExperimentInputs, load_experiment_inputs
from alphaforge.cli.walk_forward import run_walk_forward_with_details
from alphaforge.cli.walk_forward_breadth import BreadthStudy, run_breadth_study
from alphaforge.common.csv_io import read_csv_round_trip

ROOT = Path(__file__).resolve().parents[1]
STUDY = {
    "id": "fixture", "members_per_date": 4, "fixed_reference": 20, "parameter_name": "lookback",
    "values": [5, 10, 20], "train_periods": 22, "test_periods": 6,
    "selection_metric": "cumulative_return", "test_start": "2023-12-27", "test_end": "2024-01-29",
}
SETTINGS = {"holdings": [2, 3, 4], "draws": 8, "seed": 17}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory, djia_config) -> ExperimentInputs:
    root = tmp_path_factory.mktemp("breadth")
    dates = pd.bdate_range("2023-11-27", periods=48)
    index = pd.MultiIndex.from_product([dates, list("ABCDE")], names=["date", "symbol"])
    market = index.to_frame(index=False)
    close = np.random.default_rng(33).integers(80, 150, size=len(index))
    market.assign(open=close, high=close, low=close, close=close, volume=1000).to_csv(
        root / "prices.csv", index=False,
    )
    pd.DataFrame({
        "symbol": list("ABCDEDE"),
        "effective_date": ["2023-11-01"] * 5 + ["2024-01-04"] * 2,
        "index_name": "DJIA", "is_member": [True, True, True, True, False, False, True],
    }).to_csv(root / "members.csv", index=False)
    config = djia_config(root / "prices.csv", memberships=root / "members.csv")
    return load_experiment_inputs(config)


@pytest.fixture(scope="module")
def result(inputs: ExperimentInputs) -> BreadthStudy:
    before = inputs.dataset.copy(deep=True)
    study = run_breadth_study(inputs, STUDY, **SETTINGS)
    pd.testing.assert_frame_equal(inputs.dataset, before, check_exact=True)
    return study


def test_only_original_training_selects_lookbacks_and_partial_tail_is_excluded(
    result: BreadthStudy, inputs: ExperimentInputs,
) -> None:
    baseline = run_walk_forward_with_details(
        inputs.config, parameter_name="lookback", values=[5, 10, 20], train_periods=22,
        test_periods=6, selection_metric="cumulative_return", include_stability=False,
    )
    pd.testing.assert_frame_equal(
        result.decisions, baseline.fold_results[result.decisions.columns], check_exact=True,
    )
    assert result.daily.date.min() == pd.Timestamp(STUDY["test_start"])
    assert result.daily.date.max() == pd.Timestamp(STUDY["test_end"]) < inputs.dataset.date.max()
    assert len(result.draws) == 3 * 2 * 2 * 2 * 8
    assert len(result.daily) == 3 * 2 * 2 * 3 * 24
    assert len(result.yearly) == 2 * len(result.summary)
    assert len(result.checks["engine_daily_sha256"]) == 7
    daily = result.daily.query("holdings==2 and rule=='rolling' and weighting=='score' and draw==-1")
    np.testing.assert_allclose(daily.net_nav, baseline.oos_daily.net_nav, rtol=0, atol=1e-12)
    assert np.allclose(result.summary.gap_to_pool, result.summary.ranking_gap + result.summary.random_gap_to_pool)


def test_schedule_uses_lagged_membership_and_decision_fold_for_every_policy(
    result: BreadthStudy, inputs: ExperimentInputs,
) -> None:
    targets = result.targets
    dates = pd.DatetimeIndex(inputs.dataset.date.unique()).sort_values()
    assert (dates.get_indexer(targets.ledger_date) - dates.get_indexer(targets.decision_date) == 2).all()
    assert targets.ledger_date.dt.day_of_week.eq(0).all()
    full = targets.query("holdings==4")
    assert set(full.loc[full.decision_date.eq("2024-01-04"), "symbol"]) == set("ABCD")
    assert set(full.loc[full.decision_date.eq("2024-01-11"), "symbol"]) == set("ABCE")
    winners = result.decisions.set_index("fold_index").selected_parameter_value
    rolling = targets.query("rule=='rolling'")
    assert rolling.lookback.eq(rolling.decision_fold_index.map(winners)).all()
    assert targets.query("rule=='fixed'").lookback.eq(20).all()
    ledger_folds = result.daily.drop_duplicates("date").set_index("date").fold_index
    assert targets.decision_fold_index.ne(targets.ledger_date.map(ledger_folds)).any()
    assert (targets.target_weight > 0).all() and (targets.target_weight <= 0.6 + 1e-12).all()
    keys = ["holdings", "rule", "weighting", "control", "decision_date"]
    totals = targets.groupby(keys).agg(names=("symbol", "nunique"), exposure=("target_weight", "sum"))
    np.testing.assert_array_equal(totals.names, totals.index.get_level_values("holdings"))
    np.testing.assert_allclose(totals.exposure, 1.0, atol=1e-12, rtol=0)
    weights = targets.pivot(
        index=["holdings", "rule", "weighting", "decision_date", "rank"],
        columns="control", values="target_weight",
    )
    np.testing.assert_array_equal(weights.weekly, weights.momentum)
    np.testing.assert_array_equal(weights.persistent, weights.momentum)
    assert weights.loc[2, "weekly"].max() > 0.5


def test_future_price_change_leaves_earlier_winners_and_ranked_targets_unchanged(
    inputs: ExperimentInputs, tmp_path: Path,
) -> None:
    past = prepare_breadth(inputs, STUDY)
    prices = inputs.market_data.copy()
    cutoff = pd.Timestamp("2024-01-11")
    future = prices.date.gt(cutoff) & prices.symbol.eq("C")
    prices.loc[future, ["open", "high", "low", "close"]] *= 5
    path = tmp_path / "perturbed.csv"
    prices.to_csv(path, index=False)
    config = replace(inputs.config, data=replace(inputs.config.data, path=path))
    changed = prepare_breadth(load_experiment_inputs(config), STUDY)
    mask = past.events.decision_date.le(cutoff)
    pd.testing.assert_frame_equal(past.events[mask], changed.events[mask], check_exact=True)
    for rule in ("fixed", "rolling"):
        before = ranked_targets(past, inputs.config, rule, "score", 2)
        after = ranked_targets(changed, config, rule, "score", 2)
        for first, second in zip(before, after, strict=True):
            np.testing.assert_array_equal(first[mask], second[mask])
        assert not np.array_equal(before[0][~mask], after[0][~mask])


def test_tied_ranks_use_symbol_order_after_filtering_the_current_pool(inputs: ExperimentInputs) -> None:
    design = prepare_breadth(inputs, STUDY)
    panel = design.signals["fixed"].copy()
    panel.loc[panel.rank_score.notna(), "rank_score"] = 0.0
    tied = replace(design, signals={"fixed": panel})
    indices, weights = ranked_targets(tied, inputs.config, "fixed", "score", 2)
    np.testing.assert_array_equal(indices, np.sort(design.slots)[:, :2])
    assert (weights == 0.5).all()


def test_modified_research_rules_fail_before_replay(inputs: ExperimentInputs) -> None:
    config = replace(inputs.config, backtest=replace(inputs.config.backtest, turnover_budget=None))
    with pytest.raises(WorkflowError, match="execution rules"):
        prepare_breadth(replace(inputs, config=config), STUDY)
    with pytest.raises(WorkflowError, match="winners"):
        prepare_breadth(inputs, STUDY, expected_decisions="wrong")
    for widths in ([1, 4], [2, 3], [2, 2, 4], [2, 3.5, 4]):
        with pytest.raises(WorkflowError):
            run_breadth_study(inputs, STUDY, holdings=widths, draws=2, seed=12)


def test_reference_changes_abort_random_or_anchor_replay(
    inputs: ExperimentInputs, result: BreadthStudy,
) -> None:
    reference = {
        **result.checks, "daily_sha256": {**result.checks["engine_daily_sha256"], "fixed_equal": "wrong"},
    }
    with pytest.raises(WorkflowError, match="Random slot order"):
        run_breadth_study(inputs, STUDY, reference=reference, **{**SETTINGS, "seed": 99})
    with pytest.raises(WorkflowError, match="fixed_equal"):
        run_breadth_study(inputs, STUDY, reference=reference, **SETTINGS)


def test_locked_runner_rejects_protocol_reference_and_parent_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import study_breadth as runner

    protocol, lock, reference = runner._locked_spec()
    assert protocol["study"]["holdings"] == [2, 5, 10, 15, 20, 30]
    assert protocol["random"] == {"seed": 20261217, "draws": 2048}
    assert set(reference["daily_sha256"]) == {
        "pool_equal", "fixed_equal", "fixed_score", "rolling_equal", "rolling_score",
    }
    changed = tmp_path / "changed"
    changed.write_bytes(runner.PROTOCOL.read_bytes().replace(b"2048", b"2047"))
    assert hashlib.sha256(changed.read_bytes()).hexdigest() != lock["protocol_sha256"]
    for target, field, message in [
        (runner, "PROTOCOL", "protocol"), (runner, "GAP", "Gap reference"),
        (runner.original, "LOCK", "original study lock"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(target, field, changed)
            with pytest.raises(WorkflowError, match=message):
                runner._locked_spec()


def test_offline_publication_has_all_controls_and_refuses_to_overwrite(
    tmp_path: Path, inputs: ExperimentInputs, result: BreadthStudy,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import study_breadth as runner

    out = tmp_path / "artifact"
    protocol = {
        "study": {"id": "breadth_fixture", "parent": STUDY["id"], "holdings": SETTINGS["holdings"]},
        "random": {"seed": SETTINGS["seed"], "draws": SETTINGS["draws"]},
    }
    reference = {**result.checks, "daily_sha256": result.checks["engine_daily_sha256"]}
    monkeypatch.setattr(runner, "_locked_spec", lambda: (protocol, {}, reference))
    monkeypatch.setattr(runner.original, "_frozen_inputs", lambda _: (inputs, STUDY, {}, None))
    argv = ["study_breadth", "--artifact-dir", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--seed", "23"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    report = (out / "report.txt").read_text(encoding="utf-8")
    assert report == capsys.readouterr().out
    assert "8 draws per control" in report and "Persistent gap" in report
    assert (out / "breadth.png").read_bytes().startswith(b"\x89PNG")
    meta = json.loads((out / "metadata.json").read_bytes())
    assert meta["protocol"] == protocol and meta["checks"] == result.checks
    assert meta["research_context"]["experiment_fingerprints"]["data"]["sha256"]
    assert set(meta["additional_tables"]) == {
        "targets", "decisions", "oos_daily", "momentum", "draws", "yearly",
    }
    for name, entry in meta["additional_tables"].items():
        assert len(read_csv_round_trip(out / f"{name}.csv")) == entry["row_count"]
    pd.testing.assert_frame_equal(read_csv_round_trip(out / "results.csv"), result.summary, check_exact=True)
    with pytest.raises(SystemExit, match="2"):
        runner.main()
