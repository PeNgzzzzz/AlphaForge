"""Tests for CLI run comparison helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.analytics import ParameterSweepError
from alphaforge.cli.comparison import (
    build_compare_artifact_metadata,
    build_compare_runs_report,
    compare_indexed_runs,
    list_indexed_runs,
    rank_compare_runs,
)
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.parameter_sweep import build_sweep_artifact_metadata
from alphaforge.cli.research_metadata import build_research_context_metadata
from alphaforge.common import load_pipeline_config


@pytest.mark.filterwarnings("error")
def test_reload_distinguishes_adjacent_returns_in_sweep_and_run_rankings(tmp_path: Path) -> None:
    low = 0.1
    high = math.nextafter(low, math.inf)
    # If the parser merges these scores, the first candidate and the newer run win.
    rows = [
        _write_sweep_run(
            tmp_path, run_id="newer", created_at="2024-01-03T00:00:00Z",
            cumulative_returns=[low, 0.0], mean_ics=[0.2, 0.1],
        ),
        _write_sweep_run(
            tmp_path, run_id="older", created_at="2024-01-02T00:00:00Z",
            cumulative_returns=[low, high], mean_ics=[0.2, 0.1],
        ),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "runs.csv", index=False)

    ranked = rank_compare_runs(tmp_path, rank_by=["summary_cumulative_return"])
    assert ranked["run_id"].tolist() == ["older", "newer"]
    assert ranked["summary_cumulative_return"].tolist() == [high, low]
    assert ranked["rank_summary_cumulative_return"].tolist() == [1, 2]
    compared = compare_indexed_runs(tmp_path, run_ids=["older", "newer"])
    assert compared["summary_parameter_values"].tolist() == ["2", "1"]
    listed = list_indexed_runs(tmp_path, sort_by="overall_cumulative_return")
    assert listed["run_id"].tolist() == ["older", "newer"]
    assert listed["overall_cumulative_return"].tolist() == [high, low]


@pytest.mark.parametrize(
    "sharpes, mean_ics, winner",
    [
        ([0.7, 1.1], [0.3, 0.1], 2),
        ([0.7, 0.7], [0.1, 0.3], 2),
        ([0.7, 0.7], [0.1, 0.1], 1),
        ([math.nan, -0.2], [0.3, 0.1], 2),
    ],
)
def test_sweep_winner_matches_metadata_regardless_of_csv_order(
    tmp_path: Path, sharpes: list[float], mean_ics: list[float], winner: int,
) -> None:
    row = _write_sweep_run(
        tmp_path, run_id="tie", created_at="2024-01-03T00:00:00Z",
        cumulative_returns=[0.1, 0.1], mean_ics=mean_ics,
    )
    pd.DataFrame([row]).to_csv(tmp_path / "runs.csv", index=False)
    path = tmp_path / "tie" / "results.csv"
    results = pd.read_csv(path).assign(sharpe_ratio=sharpes)
    config_path = str(row["config"])
    metadata = build_sweep_artifact_metadata(
        load_pipeline_config(config_path), config_path=config_path,
        parameter_name="lookback", values=[1, 2], results=results,
    )
    assert metadata["best_candidate"]["parameter_value"] == winner
    for table in (results, results.iloc[::-1]):
        table.to_csv(path, index=False)
        summary = compare_indexed_runs(tmp_path, run_ids=["tie"]).iloc[0]
        assert summary["summary_parameter_values"] == str(winner)
        assert summary["summary_sharpe_ratio"] == sharpes[winner - 1]
        assert summary["summary_mean_ic"] == mean_ics[winner - 1]


def test_cash_only_sweep_round_trips_without_ranking_undefined_scores(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    command = [
        "sweep-signal", "--config", "configs/momentum_example.toml",
        "--parameter", "lookback", "--experiment-root", str(root), "--values",
    ]
    # Both lookbacks exceed the ten-date sample. Returns are zero and IC is undefined.
    assert main([*command, "12", "11"]) == 0
    run = next(root.glob("*/metadata.json")).parent
    best = json.loads((run / "metadata.json").read_text())["best_candidate"]
    assert best["parameter_value"] == 11 and best["cumulative_return"] == 0
    assert best["sharpe_ratio"] is best["mean_ic"] is best["ic_ir"] is None
    assert main(["verify-run", "--run-dir", str(run)]) == 0

    assert main([*command, "1", "2"]) == 0
    assert len(rank_compare_runs(root, rank_by=["summary_cumulative_return"])) == 2
    for metric in ("summary_sharpe_ratio", "summary_mean_ic"):
        with pytest.raises(WorkflowError, match=metric):
            rank_compare_runs(root, rank_by=[metric])
    dest = tmp_path / "compare"
    assert main([
        "compare-runs", "--experiment-root", str(root), "--limit", "2",
        "--artifact-dir", str(dest),
    ]) == 0
    summary = json.loads((dest / "metadata.json").read_text())["comparison_summary"]
    assert summary["best_run_by_cumulative_return"] is not None
    assert summary["best_run_by_mean_ic"] is None


@pytest.mark.parametrize(
    "column, invalid",
    [("cumulative_return", ""), ("sharpe_ratio", "N/A"), ("mean_ic", "inf")],
)
def test_sweep_cannot_rank_a_corrupt_candidate(tmp_path: Path, column: str, invalid: str) -> None:
    root = _write_compare_fixture(tmp_path)
    path = root / "sweep-high-ic" / "results.csv"
    results = pd.read_csv(path, dtype=str)
    results.loc[0, column] = invalid
    results.to_csv(path, index=False)
    with pytest.raises(ParameterSweepError, match=column):
        rank_compare_runs(root, rank_by=["summary_cumulative_return"])


def test_rank_compare_runs_supports_weighted_metrics(tmp_path: Path) -> None:
    """Weighted run comparison should rank runs from bundle-level metrics."""
    experiment_root = _write_compare_fixture(tmp_path)

    ranked = rank_compare_runs(
        experiment_root,
        rank_by=["summary_cumulative_return", "summary_mean_ic"],
        rank_weights={
            "summary_cumulative_return": 0.2,
            "summary_mean_ic": 0.8,
        },
    )

    assert ranked.loc[0, "run_id"] == "sweep-high-ic"
    assert ranked.loc[0, "weighted_rank_score"] == pytest.approx(1.2)
    assert ranked.loc[0, "weight_summary_cumulative_return"] == pytest.approx(0.2)
    assert ranked.loc[0, "weight_summary_mean_ic"] == pytest.approx(0.8)


def test_compare_run_choice_validation_trims_rank_and_sort_keys(
    tmp_path: Path,
) -> None:
    """Compare helper choice validation should normalize supported text inputs."""
    experiment_root = _write_compare_fixture(tmp_path)

    listed = list_indexed_runs(
        experiment_root,
        sort_by=" overall_cumulative_return ",
    )
    ranked = rank_compare_runs(
        experiment_root,
        rank_by=[" summary_mean_ic "],
    )

    assert listed.loc[0, "run_id"] == "sweep-high-return"
    assert ranked.loc[0, "run_id"] == "sweep-high-ic"


def test_build_compare_runs_report_keeps_requested_order(tmp_path: Path) -> None:
    """Compare reports should honor explicit run-id order and include detail sections."""
    experiment_root = _write_compare_fixture(tmp_path)

    report = build_compare_runs_report(
        experiment_root,
        run_ids=["sweep-high-ic", "sweep-high-return"],
        sweep_top_k=1,
    )

    assert "Compared Runs" in report
    assert report.find("sweep-high-ic") < report.find("sweep-high-return")
    assert "Sweep Top Candidates: sweep-high-ic" in report
    assert "Candidates Shown: 1/2" in report


def test_compare_metadata_keeps_best_runs_within_the_same_scope() -> None:
    """An in-sample winner must never compete with a realized OOS strategy."""
    results = pd.DataFrame(
        {
            "run_id": ["run-low-return", "run-high-return", "run-high-ic"],
            "created_at": [
                "2024-01-02T00:00:00Z",
                "2024-01-03T00:00:00Z",
                "2024-01-04T00:00:00Z",
            ],
            "command": ["sweep-signal", "sweep-signal", "walk-forward-signal"],
            "summary_scope": [
                "best_in_sample_candidate",
                "best_in_sample_candidate",
                "overall_out_of_sample",
            ],
            "summary_cumulative_return": [0.05, 0.25, 0.10],
            "summary_sharpe_ratio": [0.6, 1.5, 0.7],
            "summary_mean_ic": [0.02, 0.03, 0.08],
        }
    )

    options = dict(
        experiment_root="artifacts/showcase_runs",
        selection_mode="explicit_run_ids",
        command_name_filter=None,
        parameter_filter=None,
        rank_by=None,
        rank_weight=None,
        sort_by=None,
        ascending=None,
        limit=None,
    )
    metadata = build_compare_artifact_metadata(
        **options, run_ids=results["run_id"].tolist(), results=results,
    )
    summary = metadata["comparison_summary"]
    assert metadata["row_count"] == 3
    assert summary["commands"] == ["sweep-signal", "walk-forward-signal"]
    assert summary["comparability"]["status"] == "mixed_scope"
    assert summary["best_run_by_cumulative_return"] is None
    assert summary["best_run_by_mean_ic"] is None

    legacy = results.iloc[:2]
    summary = build_compare_artifact_metadata(
        **options, run_ids=legacy["run_id"].tolist(), results=legacy,
    )["comparison_summary"]
    assert summary["comparability"]["status"] == "unverified"
    assert summary["best_run_by_cumulative_return"] is None
    assert summary["best_run_by_mean_ic"] is None

    sweeps = legacy.assign(
        data_sha256="a" * 64, code_sha256="b" * 64,
        universe_sha256="c" * 64, environment_sha256="d" * 64,
    )
    summary = build_compare_artifact_metadata(
        **options, run_ids=sweeps["run_id"].tolist(), results=sweeps,
    )["comparison_summary"]
    assert summary["best_run_by_cumulative_return"]["run_id"] == "run-high-return"
    assert summary["best_run_by_mean_ic"]["run_id"] == "run-high-return"


def _write_compare_fixture(tmp_path: Path) -> Path:
    experiment_root = tmp_path / "comparison_runs"
    experiment_root.mkdir()

    run_rows = [
        _write_sweep_run(
            experiment_root,
            run_id="sweep-high-return",
            created_at="2024-01-02T00:00:00Z",
            cumulative_returns=[0.20, 0.10],
            mean_ics=[0.02, 0.01],
        ),
        _write_sweep_run(
            experiment_root,
            run_id="sweep-high-ic",
            created_at="2024-01-03T00:00:00Z",
            cumulative_returns=[0.08, 0.06],
            mean_ics=[0.08, 0.04],
        ),
    ]
    pd.DataFrame(run_rows).to_csv(experiment_root / "runs.csv", index=False)
    return experiment_root


def _write_sweep_run(
    experiment_root: Path,
    *,
    run_id: str,
    created_at: str,
    cumulative_returns: list[float],
    mean_ics: list[float],
) -> dict[str, str | int | float]:
    run_dir = experiment_root / run_id
    run_dir.mkdir()

    results = pd.DataFrame(
        {
            "parameter_name": ["lookback", "lookback"],
            "parameter_value": [1, 2],
            "signal_column": ["momentum_signal_1d", "momentum_signal_2d"],
            "cumulative_return": cumulative_returns,
            "max_drawdown": [-0.05, -0.02],
            "sharpe_ratio": [1.1, 0.7],
            "average_turnover": [0.3, 0.2],
            "hit_rate": [0.6, 0.5],
            "mean_ic": mean_ics,
            "ic_ir": [0.4, 0.2],
            "joint_coverage_ratio": [0.9, 0.8],
        }
    )
    results_path = run_dir / "results.csv"
    results.to_csv(results_path, index=False)

    report_path = run_dir / "report.txt"
    report_path.write_text("report\n", encoding="utf-8")

    metadata_path = run_dir / "metadata.json"
    context = build_research_context_metadata(load_pipeline_config("configs/momentum_example.toml"))
    metadata_path.write_text(
        json.dumps(
            {
                "command": "sweep-signal",
                "research_context": context,
                "config": "configs/momentum_example.toml",
                "parameter": "lookback",
                "values": [1, 2],
                "selection_metric": "cumulative_return",
                "row_count": 2,
                "overall_summary": {
                    "cumulative_return": max(cumulative_returns),
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "run_id": run_id,
        "created_at": created_at,
        "command": "sweep-signal",
        "config": "configs/momentum_example.toml",
        "parameter": "lookback",
        "values": "1,2",
        "selection_metric": "cumulative_return",
        "train_periods": "",
        "test_periods": "",
        "row_count": 2,
        "overall_cumulative_return": max(cumulative_returns),
        "artifact_dir": str(run_dir),
        "results_path": str(results_path),
        "report_path": str(report_path),
        "metadata_path": str(metadata_path),
    }
