"""Tests for CLI artifact writing helpers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.cli.artifacts import (
    load_experiment_registry,
    load_run_index,
    write_indexed_artifact_bundle,
)
from alphaforge.cli.errors import WorkflowError


def test_write_indexed_artifact_bundle_writes_bundle_and_run_index(
    tmp_path: Path,
) -> None:
    """Indexed artifacts should write JSON-safe metadata and a valid runs.csv."""
    experiment_root = tmp_path / "experiment"
    results = pd.DataFrame({"parameter_value": [5], "cumulative_return": [0.12]})
    metadata = {
        "config": "configs/example.toml",
        "parameter": "lookback",
        "values": [5, 10],
        "selection_metric": "mean_ic",
        "row_count": 1,
        "overall_summary": {"cumulative_return": 0.12},
        "timestamp": pd.Timestamp("2024-01-02"),
        "missing": pd.NA,
        "tuple_values": (1, pd.NA),
    }

    paths = write_indexed_artifact_bundle(
        experiment_root,
        command_name="sweep-signal",
        results=results,
        report_text="report body",
        metadata=metadata,
    )

    assert paths["results_path"].exists()
    assert paths["report_path"].read_text(encoding="utf-8") == "report body"
    metadata_json = json.loads(paths["metadata_path"].read_text(encoding="utf-8"))
    assert metadata_json["timestamp"] == "2024-01-02T00:00:00"
    assert metadata_json["missing"] is None
    assert metadata_json["tuple_values"] == [1, None]

    run_index = load_run_index(experiment_root)
    assert len(run_index) == 1
    row = run_index.iloc[0]
    assert row["command"] == "sweep-signal"
    assert row["parameter"] == "lookback"
    assert row["values"] == "5,10"
    assert row["overall_cumulative_return"] == pytest.approx(0.12)
    assert paths["index_path"] == experiment_root / "runs.csv"
    assert paths["registry_path"] == experiment_root / "registry.json"

    registry = load_experiment_registry(experiment_root)
    assert registry["schema_version"] == 1
    assert registry["run_count"] == 1
    assert registry["commands"] == ["sweep-signal"]
    registry_run = registry["runs"][0]
    assert registry_run["run_id"] == row["run_id"]
    assert registry_run["command"] == "sweep-signal"
    assert registry_run["lineage"]["config"] == "configs/example.toml"
    assert registry_run["lineage"]["parameter"] == "lookback"
    assert registry_run["lineage"]["values"] == [5, 10]
    assert registry_run["summary"]["overall_cumulative_return"] == pytest.approx(0.12)
    assert registry_run["summary"]["overall_summary"]["cumulative_return"] == pytest.approx(
        0.12
    )
    assert registry_run["artifacts"]["results_path"].endswith("/results.csv")


@pytest.mark.filterwarnings("error")
def test_write_indexed_artifact_bundle_appends_structured_registry(
    tmp_path: Path,
) -> None:
    """The structured registry should append runs while preserving runs.csv."""
    experiment_root = tmp_path / "experiment"
    results = pd.DataFrame({"fold_index": [0], "test_mean_ic": [0.03]})

    write_indexed_artifact_bundle(
        experiment_root,
        command_name="walk-forward-signal",
        results=results,
        report_text="first",
        metadata={
            "config": "configs/example.toml",
            "parameter": "lookback",
            "values": [1, 2],
            "selection_metric": "mean_ic",
            "train_periods": 20,
            "test_periods": 5,
            "row_count": 1,
            "overall_summary": {"cumulative_return": 0.03, "sharpe_ratio": 0.4},
            "fold_count": 1,
            "selected_parameter_values": [2],
            "selection_distribution": {"2": 1},
            "test_period_start": "2024-01-02",
            "test_period_end": "2024-01-08",
        },
    )
    write_indexed_artifact_bundle(
        experiment_root,
        command_name="sweep-signal",
        results=pd.DataFrame({"parameter_value": [3], "cumulative_return": [0.07]}),
        report_text="second",
        metadata={
            "config": "configs/example.toml",
            "parameter": "lookback",
            "values": [3],
            "row_count": 1,
            "best_candidate": {"parameter_value": 3, "cumulative_return": 0.07},
        },
    )

    run_index = load_run_index(experiment_root)
    registry = load_experiment_registry(experiment_root)

    assert len(run_index) == 2
    assert registry["run_count"] == 2
    assert registry["commands"] == ["sweep-signal", "walk-forward-signal"]
    assert [run["command"] for run in registry["runs"]] == [
        "walk-forward-signal",
        "sweep-signal",
    ]
    assert registry["runs"][0]["lineage"]["train_periods"] == 20
    assert registry["runs"][0]["summary"]["selection_distribution"] == {"2": 1}
    assert registry["runs"][1]["summary"]["best_candidate"]["parameter_value"] == 3


@pytest.mark.filterwarnings("error")
def test_mixed_appends_preserve_existing_cells_and_optional_columns(tmp_path: Path) -> None:
    """A blank cell, a literal NA and a numeric-looking label have different meanings."""
    high = math.nextafter(0.1, math.inf)
    index = tmp_path / "runs.csv"

    def append(config: str, value: float | None) -> str:
        metadata: dict[str, object] = {
            "config": config, "parameter": "lookback", "values": [3], "row_count": 1,
        }
        tables = {}
        command = "sweep-signal"
        if value is not None:
            command = "walk-forward-signal"
            metadata.update(
                train_periods=20, test_periods=5, selection_metric="mean_ic",
                overall_summary={"cumulative_return": value},
            )
            tables["oos_daily"] = pd.DataFrame({"net_return": [value]})
        paths = write_indexed_artifact_bundle(
            tmp_path, command_name=command, results=pd.DataFrame({"value": [3]}),
            report_text="example", metadata=metadata, additional_tables=tables,
        )
        return paths["artifact_dir"].name

    first = append("00017", None)
    with index.open(newline="", encoding="utf-8") as stream:
        original = next(csv.DictReader(stream))
    second = append("NA", high)
    third = append("folder,with,commas", None)
    fourth = append("最后一个", 0.1)
    with index.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0]) == [*original, "oos_daily_path"]
    assert rows[0] == {**original, "oos_daily_path": ""}
    assert [r["overall_cumulative_return"] for r in rows] == ["", repr(high), "", "0.1"]
    assert [r["train_periods"] for r in rows] == ["", "20", "", "20"]
    assert [r["values"] for r in rows] == ["3"] * 4

    frame = load_run_index(tmp_path)
    assert frame["run_id"].tolist() == [first, second, third, fourth]
    assert frame["config"].tolist() == ["00017", "NA", "folder,with,commas", "最后一个"]
    assert frame["values"].tolist() == ["3"] * 4
    assert frame["row_count"].tolist() == [1] * 4
    assert frame["overall_cumulative_return"].dropna().tolist() == [high, 0.1]
    assert frame["oos_daily_path"].isna().tolist() == [True, False, True, False]
    assert frame["train_periods"].dropna().tolist() == [20, 20]
    runs = load_experiment_registry(tmp_path)["runs"]
    assert [r["run_id"] for r in runs] == frame["run_id"].tolist()
    assert [r["summary"]["overall_cumulative_return"] for r in runs] == [None, high, None, 0.1]


def test_load_experiment_registry_rejects_malformed_registry(
    tmp_path: Path,
) -> None:
    """Registry loading should fail loudly on malformed structured metadata."""
    experiment_root = tmp_path / "experiment"
    experiment_root.mkdir()
    (experiment_root / "registry.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_count": 2,
                "runs": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowError, match="does not contain any runs"):
        load_experiment_registry(experiment_root)


@pytest.mark.parametrize("name", ["../outside", "results", "report", "metadata", "registry"])
def test_additional_tables_cannot_escape_or_replace_bundle_files(
    tmp_path: Path, name: str
) -> None:
    with pytest.raises(WorkflowError, match="Invalid additional artifact table name"):
        write_indexed_artifact_bundle(
            tmp_path,
            command_name="walk-forward-signal",
            results=pd.DataFrame({"fold_index": [1]}),
            report_text="report",
            metadata={},
            additional_tables={name: pd.DataFrame()},
        )
    assert not (tmp_path / "runs.csv").exists()
    assert not (tmp_path / "registry.json").exists()
