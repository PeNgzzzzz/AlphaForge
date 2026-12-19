"""Regression checks for the frozen decision sequence and the ten portfolio paths."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from alphaforge.analytics.performance import AnalyticsError
from alphaforge.analytics.return_gap import attribute_gap_by_symbol
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.pipeline import ExperimentInputs, load_experiment_inputs
from alphaforge.cli.walk_forward import run_walk_forward_with_details
from alphaforge.cli.walk_forward_baselines import run_walk_forward_baselines
from alphaforge.cli.walk_forward_gap import ReturnGapStudy, run_return_gap_study
from alphaforge.common import load_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip

SETTINGS = dict(
    parameter_name="lookback", values=[1, 2, 3], train_periods=6, test_periods=2,
    selection_metric="cumulative_return",
)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> ExperimentInputs:
    """Uncapped training would change the last winner on this synthetic calendar."""
    prices = pd.DataFrame({
        "date": pd.bdate_range("2023-12-19", periods=17),
        "A": [10, 12, 11, 13, 12, 15, 16, 14, 11, 12, 14, 13, 11, 10, 12, 10, 10],
        "B": [12, 13, 14, 16, 14, 15, 11, 10, 11, 14, 15, 16, 17, 12, 10, 13, 15],
        "C": [18, 15, 16, 14, 13, 12, 14, 12, 13, 14, 12, 15, 12, 11, 10, 13, 14],
        "D": [11, 14, 15, 12, 11, 12, 13, 15, 17, 14, 10, 11, 14, 15, 16, 14, 15],
    }).melt("date", var_name="symbol", value_name="close")
    path = tmp_path_factory.mktemp("gap") / "prices.csv"
    prices.assign(open=prices.close, high=prices.close, low=prices.close, volume=1000).to_csv(
        path, index=False,
    )
    base = load_pipeline_config("configs/stage4_flagship_example.toml")
    config = replace(
        base, data=replace(base.data, path=path), universe=None, benchmark=None,
        backtest=replace(
            base.backtest, fill_timing="next_close", initial_nav=100, rebalance_frequency="daily",
            turnover_budget=0.9, max_turnover=0.6, execution_horizon_periods=2,
        ),
    )
    return load_experiment_inputs(config)


@pytest.fixture(scope="module")
def study(inputs: ExperimentInputs) -> ReturnGapStudy:
    before = inputs.dataset.copy(deep=True)
    result = run_return_gap_study(inputs, **SETTINGS, fixed_reference=3)
    pd.testing.assert_frame_equal(before, inputs.dataset, check_exact=True)
    return result


def _path(ledger: pd.DataFrame, name: str, budget: str) -> pd.DataFrame:
    path = ledger.loc[ledger.portfolio.eq(name) & ledger.budget.eq(budget)]
    return path.drop(columns=["portfolio", "budget"]).reset_index(drop=True)


def test_monthly_anchors_match_original_study_and_its_daily_fees(
    study: ReturnGapStudy, inputs: ExperimentInputs,
) -> None:
    original = run_walk_forward_baselines(inputs.config, inputs=inputs, **SETTINGS)
    assert study.decisions.selected_parameter_value.tolist() == [3, 1, 1, 1, 2]
    assert study.decisions.train_end.lt(study.decisions.test_start).all()
    for name, anchor in [
        ("pool_equal", "equal_weight"), ("fixed_score", "fixed_3"), ("rolling_score", "walk_forward"),
    ]:
        for field in ["oos_daily", "oos_positions", "oos_trades"]:
            actual = _path(getattr(study, field), name, "monthly")
            if field == "oos_daily":
                actual = actual.drop(columns="effective_names")
            baseline = getattr(original, field)
            expected = baseline.loc[baseline.portfolio.eq(anchor)].drop(columns="portfolio")
            pd.testing.assert_frame_equal(actual, expected.reset_index(drop=True), check_exact=True)


def test_removing_monthly_budget_keeps_decisions_daily_cap_and_costs(
    study: ReturnGapStudy, inputs: ExperimentInputs,
) -> None:
    config = inputs.config
    changed = replace(config, backtest=replace(config.backtest, turnover_budget=None))
    refit = run_walk_forward_with_details(changed, **SETTINGS, include_stability=False)
    assert refit.fold_results.selected_parameter_value.tolist() == [3, 1, 1, 1, 1]
    assert len(study.summary) == 10
    for name in ("rolling_equal", "rolling_score"):
        for budget in ("monthly", "off"):
            daily = _path(study.oos_daily, name, budget)
            assert daily.selected_parameter_value.tolist() == [3, 3, 1, 1, 1, 1, 1, 1, 2, 2]
            assert daily.turnover.le(0.6 + 1e-12).all()
            assert daily.transaction_cost.tolist() == pytest.approx(daily.turnover * 0.0005)
            assert daily.turnover.iloc[0] == 0
            assert daily.net_nav.iloc[-1] == pytest.approx(100 * (1 + daily.net_return).prod())
            assert daily.date.iloc[-1] < inputs.dataset.date.max()
            if budget == "monthly":
                assert daily.groupby("turnover_budget_period").turnover.sum().tolist() == pytest.approx(
                    [0.9, 0.9]
                )
            else:
                assert not daily.turnover_budget_applied.any()
                assert daily.turnover.sum() > 1.8
        capped = _path(study.oos_positions, name, "monthly")
        uncapped = _path(study.oos_positions, name, "off")
        pd.testing.assert_frame_equal(
            capped[["date", "symbol", "delayed_target_date", "delayed_target_weight"]],
            uncapped[["date", "symbol", "delayed_target_date", "delayed_target_weight"]],
            check_exact=True,
        )
        assert not capped.ending_weight.equals(uncapped.ending_weight)


def test_sizing_changes_weights_only_on_the_same_ranked_targets(study: ReturnGapStudy) -> None:
    for rule in ("fixed", "rolling"):
        equal = _path(study.oos_positions, f"{rule}_equal", "monthly")
        score = _path(study.oos_positions, f"{rule}_score", "monthly")
        assert equal.delayed_target_weight.gt(0).equals(score.delayed_target_weight.gt(0))
        assert set(equal.delayed_target_weight) == {0.0, 0.5}
        assert not equal.delayed_target_weight.equals(score.delayed_target_weight)
    pool = _path(study.oos_positions, "pool_equal", "monthly")
    assert set(pool.delayed_target_weight) == {0.0, 0.25}
    assert pool.selected_parameter_value.isna().all()
    daily = _path(study.oos_daily, "pool_equal", "monthly")
    assert pd.isna(daily.effective_names.iloc[0])
    assert daily.effective_names.iloc[1] == pytest.approx(4)
    weights = pool.loc[pool.date.eq(daily.date.iloc[-1]), "ending_weight"]
    assert daily.effective_names.iloc[-1] == pytest.approx(weights.sum() ** 2 / (weights**2).sum())


def test_each_symbol_and_each_year_adds_back_to_the_compounded_gap(study: ReturnGapStudy) -> None:
    fields = ["gross_contribution", "cost_contribution", "net_contribution"]
    full = study.effects.query("period == 'full'").set_index("effect")[fields].sort_index()
    by_year = study.effects.query("period != 'full'").groupby("effect")[fields].sum()
    by_symbol = study.symbol_effects.groupby("effect")[fields].sum()
    pd.testing.assert_frame_equal(full, by_year, rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(full, by_symbol, rtol=0, atol=1e-12)
    returns = study.summary.set_index(["portfolio", "budget"]).cumulative_return
    observed = returns["rolling_score", "monthly"] - returns["pool_equal", "monthly"]
    assert full.at["observed_gap", "net_contribution"] == pytest.approx(observed)
    assert full.at["interaction", "net_contribution"] != 0

    ledgers = {
        (name, budget): tuple(_path(frame, name, budget) for frame in (
            study.oos_daily, study.oos_positions, study.oos_trades,
        ))
        for name, budget in returns.index
    }
    changed = study.effects.copy()
    changed.loc[changed.effect.eq("interaction"), "net_contribution"] += 0.01
    with pytest.raises(AnalyticsError, match="Symbol contributions"):
        attribute_gap_by_symbol(ledgers, changed)
    ledgers["rolling_score", "monthly"][2].loc[0, "trade_weight"] += 0.1
    with pytest.raises(AnalyticsError, match="trade_weight"):
        attribute_gap_by_symbol(ledgers, study.effects)


def test_different_winners_or_anchor_ledger_stop_the_study(
    inputs: ExperimentInputs, study: ReturnGapStudy,
) -> None:
    reference = {"decisions_sha256": "wrong", "daily_sha256": study.daily_sha256}
    with pytest.raises(WorkflowError, match="cutoffs or winners"):
        run_return_gap_study(inputs, **SETTINGS, fixed_reference=3, reference=reference)
    reference["decisions_sha256"] = study.decisions_sha256
    reference["daily_sha256"] = {**study.daily_sha256, "fixed_3": "wrong"}
    with pytest.raises(WorkflowError, match="fixed_3 ledger"):
        run_return_gap_study(inputs, **SETTINGS, fixed_reference=3, reference=reference)


def test_missing_counterfactual_or_wrong_portfolio_cannot_pass(inputs: ExperimentInputs) -> None:
    with pytest.raises(WorkflowError, match="training grid"):
        run_return_gap_study(inputs, **SETTINGS, fixed_reference=20)
    config = inputs.config
    yearly = replace(config, backtest=replace(config.backtest, turnover_budget_frequency="annual"))
    with pytest.raises(WorkflowError, match="monthly turnover budget"):
        run_return_gap_study(load_experiment_inputs(yearly), **SETTINGS, fixed_reference=3)
    equal = replace(config, portfolio=replace(config.portfolio, weighting="equal"))
    with pytest.raises(WorkflowError, match="long-only score"):
        run_return_gap_study(load_experiment_inputs(equal), **SETTINGS, fixed_reference=3)


def test_offline_runner_checks_lock_and_writes_reconcilable_tables(
    inputs: ExperimentInputs, study: ReturnGapStudy, monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import study_return_gap as runner

    # Check the repository's actual lock before substituting a tiny local panel.
    reference = json.loads(runner.REFERENCE.read_bytes())
    lock = json.loads(runner.original.LOCK.read_bytes())
    assert reference["study_id"] == lock["study_id"]
    lock_digest = hashlib.sha256(runner.original.LOCK.read_bytes()).hexdigest()
    assert reference["study_lock_sha256"] == lock_digest
    output = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["study_return_gap", "--artifact-dir", str(output)])
    reference_file = tmp_path / "reference.json"
    monkeypatch.setattr(runner, "REFERENCE", reference_file)
    reference_file.write_text(json.dumps({**reference, "study_lock_sha256": "wrong"}))
    with pytest.raises(WorkflowError, match="lock has changed"):
        runner.main()
    assert not output.exists()

    settings = {
        **SETTINGS, "fixed_reference": 3, "id": "fixture",
        "test_start": study.decisions.test_start.iloc[0], "test_end": study.decisions.test_end.iloc[-1],
    }
    reference_file.write_text(json.dumps({
        **reference, "study_id": "fixture", "decisions_sha256": study.decisions_sha256,
        "daily_sha256": study.daily_sha256,
    }))
    monkeypatch.setattr(runner.original, "_frozen_inputs", lambda _: (inputs, settings, {}, None))
    runner.main()
    report = (output / "report.txt").read_text(encoding="utf-8")
    assert report == capsys.readouterr().out
    assert "5 frozen choices" in report and "fixed reference 3 days" in report
    assert (output / "return_gap.png").read_bytes().startswith(b"\x89PNG")
    metadata = json.loads((output / "metadata.json").read_bytes())
    assert metadata["daily_sha256"] == study.daily_sha256
    assert metadata["decisions_sha256"] == study.decisions_sha256
    assert metadata["oos_overrides"]["off"] == {"turnover_budget": None}
    assert metadata["oos_overrides"]["fixed_equal"] == {"weighting": "equal", "lookback": 3}
    assert metadata["research_context"]["experiment_fingerprints"]["data"]["sha256"]
    tables = {p.stem: read_csv_round_trip(p) for p in output.glob("*.csv")}
    assert set(tables) == {
        "results", "effects", "decisions", "symbol_effects", "oos_daily", "oos_positions", "oos_trades",
    }
    assert len(tables["oos_daily"]) == 100
    assert len(tables["oos_positions"]) == 400
    assert len(tables["results"]) == 10
    for name, spec in metadata["additional_tables"].items():
        assert len(tables[name]) == spec["row_count"]
    pd.testing.assert_frame_equal(tables["effects"], study.effects, check_exact=True)
    pd.testing.assert_frame_equal(tables["symbol_effects"], study.symbol_effects, check_exact=True)
    with pytest.raises(SystemExit, match="2"):
        runner.main()
