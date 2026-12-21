"""Boundaries between Python research, training evidence and CLI output."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pandas as pd
import pytest

from alphaforge import research
from alphaforge.common import load_pipeline_config
from alphaforge.research import walk_forward as wf


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "configs/stage4_flagship_example.toml"


def test_numerical_workflows_run_without_cli_charts_or_writers(tmp_path: Path) -> None:
    """Use a fresh interpreter so imports by other tests cannot mask a dependency."""
    program = dedent("""
        from importlib import import_module
        from pathlib import Path
        import sys

        root = Path(sys.argv[1])
        sys.path[:0] = [str(root / "src"), str(root)]
        from alphaforge import research
        from alphaforge.common import load_pipeline_config

        config = load_pipeline_config(root / "configs/stage4_flagship_example.toml")
        inputs = research.load_experiment_inputs(config)
        options = dict(parameter_name="lookback", values=[3, 1, 2], inputs=inputs)
        sweep = research.run_signal_parameter_sweep(config, **options)
        run = research.run_walk_forward_with_details(config, train_periods=5, test_periods=2, **options)
        assert len(sweep) == 3 and len(run.fold_results) == 2 and len(run.oos_daily) == 4
        assert "alphaforge.experiments.artifacts" not in sys.modules
        # Study entry points may import artifact writers for their publication step.
        for path in sorted((root / "scripts").glob("study_*.py")):
            import_module("scripts." + path.stem)
        assert "alphaforge.cli" not in sys.modules
        assert "matplotlib" not in sys.modules
    """)
    subprocess.run(
        [sys.executable, "-I", "-B", "-W", "error", "-c", program, str(ROOT)],
        cwd=tmp_path, check=True,
    )
    assert not list(tmp_path.iterdir())


def test_legacy_imports_share_the_public_implementations() -> None:
    from alphaforge.cli import artifacts, errors, parameter_sweep, pipeline, walk_forward, workflows
    from alphaforge.experiments.artifacts import write_artifact_bundle

    assert errors.WorkflowError is research.WorkflowError
    assert pipeline.ExperimentInputs is research.ExperimentInputs
    assert pipeline.load_experiment_inputs is research.load_experiment_inputs
    assert workflows.run_backtest_from_config is research.run_backtest_from_config
    assert parameter_sweep.run_signal_parameter_sweep is research.run_signal_parameter_sweep
    assert walk_forward.run_walk_forward_with_details is research.run_walk_forward_with_details
    assert workflows.run_walk_forward_parameter_selection is research.run_walk_forward_parameter_selection
    assert artifacts.write_artifact_bundle is write_artifact_bundle


def test_staged_replay_preserves_all_tables_and_training_evidence() -> None:
    config = load_pipeline_config(ROOT / "configs/alpha_vantage_us_equities_example.toml")
    options = dict(
        parameter_name="lookback", values=[5, 10, 20], train_periods=40, test_periods=6,
        inputs=research.load_experiment_inputs(config),
    )
    design = wf.prepare_walk_forward(config, **options)
    selection = wf.select_walk_forward_candidates(config, design, collect_scores=True)
    decisions = deepcopy(selection.fold_rows)
    assert not any("test_cumulative_return" in row for row in decisions)

    # The decision schedule can be inspected without holding or concatenating target panels.
    winners = [
        {key: candidate[key] for key in ("parameter_value", "signal_column")}
        for candidate in selection.selected_candidates
    ]
    calendar = wf.build_decision_calendar(design.folds, winners, design.parameter_name)
    assert calendar.decision_date.tolist() == [design.folds[0]["train_dates"][-1], *calendar.date[:-1]]
    staged = wf.evaluate_selected_path(config, selection, include_stability=True)
    direct = research.run_walk_forward_with_details(config, **options)
    assert selection.fold_rows == decisions
    pd.testing.assert_frame_equal(
        calendar.drop(columns="decision_date"), staged.oos_daily[calendar.columns.drop("decision_date")],
        check_exact=True,
    )
    assert (staged.oos_trades.decision_fold_index < staged.oos_trades.fold_index).sum() == 5
    pd.testing.assert_series_equal(staged.overall_summary, direct.overall_summary, check_exact=True)
    for field in (
        "fold_results", "oos_daily", "oos_positions", "oos_trades", "oos_attribution", "oos_cost_sensitivity",
    ):
        pd.testing.assert_frame_equal(getattr(staged, field), getattr(direct, field), check_exact=True)
    for field in ("candidate_folds", "by_parameter"):
        pd.testing.assert_frame_equal(
            getattr(staged.stability, field), getattr(direct.stability, field), check_exact=True,
        )


@pytest.fixture(scope="module")
def example_design():
    config = load_pipeline_config(EXAMPLE)
    design = wf.prepare_walk_forward(
        config, parameter_name="lookback", values=[3, 1], train_periods=5, test_periods=2,
    )
    return config, design


def test_supplied_paths_stop_at_the_training_cutoff_and_retain_tie_order(example_design) -> None:
    config, design = example_design
    dates = sorted({date for fold in design.folds for date in fold["train_dates"]})
    extra = design.folds[-1]["test_dates"][0]
    flat = pd.DataFrame({"date": [*dates, extra], "net_return": 0.0, "turnover": 0.0})
    late_gain = flat.copy()
    late_gain.loc[late_gain.date == extra, "net_return"] = 0.75
    selection = wf.score_training_paths(config, design, {1: late_gain, 3: flat}, collect_scores=False)
    assert [row["selected_parameter_value"] for row in selection.fold_rows] == [3, 3]
    assert all(row["train_selection_score"] == 0 for row in selection.fold_rows)
    with pytest.raises(research.WorkflowError, match="collect_scores=True"):
        wf.evaluate_selected_path(config, selection, include_stability=True)


def test_supplied_training_evidence_cannot_skip_a_candidate_or_date(example_design) -> None:
    config, design = example_design
    dates = sorted({date for fold in design.folds for date in fold["train_dates"]})
    path = pd.DataFrame({"date": dates, "net_return": 0.0, "turnover": 0.0})
    with pytest.raises(research.WorkflowError, match="every training candidate"):
        wf.score_training_paths(config, design, {3: path}, collect_scores=True)
    with pytest.raises(research.WorkflowError, match="daily backtest fields"):
        wf.score_training_paths(config, design, {3: path, 1: path.drop(columns="turnover")}, collect_scores=True)
    duplicated = path.copy()
    duplicated.loc[0, "date"] = dates[1]
    for invalid in (duplicated, path.iloc[1:]):
        with pytest.raises(research.WorkflowError, match="one row per training date"):
            wf.score_training_paths(config, design, {3: invalid, 1: path}, collect_scores=True)


def test_public_fold_builder_requires_ordered_dates_and_advancing_windows() -> None:
    dates = pd.bdate_range("2024-01-02", periods=5).tolist()
    for invalid in (dates[::-1], [dates[0], *dates]):
        with pytest.raises(research.WorkflowError, match="strictly increasing"):
            wf.build_walk_forward_folds(invalid, train_periods=3, test_periods=2)
    for train, test in ((0, 2), (3, 0), (3, -1)):
        with pytest.raises(research.WorkflowError, match="positive integer"):
            wf.build_walk_forward_folds(dates, train_periods=train, test_periods=test)
