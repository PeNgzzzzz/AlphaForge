"""Run index listing and comparison helpers for CLI workflows."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from alphaforge.analytics import (
    validate_parameter_sweep_results,
    validate_walk_forward_results,
)
from alphaforge.analytics.walk_forward import format_benchmark_folds
from alphaforge.cli.artifacts import indexed_run_directory, load_run_index, write_artifact_bundle
from alphaforge.cli.charts import write_compare_chart_bundle
from alphaforge.cli.dependency_lock import read_dependency_lock
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.experiment_fingerprints import comparison_fingerprints, differing_entries
from alphaforge.cli.reports import (
    _format_number_or_nan,
    _format_percent_or_nan,
)
from alphaforge.cli.validation import normalize_positive_int
from alphaforge.cli.walk_forward_comparison import (
    WALK_FORWARD_RANKS,
    compare_conditions,
    format_walk_forward_comparison,
    ranking_issues,
    require_comparable,
    walk_forward_metrics,
)
from alphaforge.cli.walk_forward_report import load_walk_forward_report
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.validation import (
    normalize_choice_string as _common_choice_string,
    require_columns as _common_require_columns,
)

__all__ = [
    "build_compare_artifact_metadata",
    "build_compare_runs_report",
    "compare_indexed_runs",
    "format_run_index_table",
    "list_indexed_runs",
    "prepare_run_comparison",
    "rank_compare_runs",
    "write_compare_artifact_bundle",
]


@dataclass(frozen=True)
class RunComparison:
    """One validated snapshot shared by the terminal and artifact writers."""

    results: pd.DataFrame
    report_text: str
    additional_tables: dict[str, pd.DataFrame]
    selection_checks: dict[str, Any] | None = None


@dataclass(frozen=True)
class _Run:
    summary: dict[str, Any]
    results: pd.DataFrame
    stability: pd.DataFrame | None = None
    sensitivity: pd.DataFrame | None = None


def write_compare_artifact_bundle(
    artifact_dir: str | Path,
    *,
    results: pd.DataFrame,
    report_text: str,
    metadata: dict[str, Any],
    additional_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Write one compare-runs artifact bundle plus static multi-run charts."""
    destination = Path(artifact_dir)
    previous = destination / "metadata.json"
    if previous.is_file():
        saved = _load_json_file(previous, description="existing artifact metadata")
        if not isinstance(saved, dict) or saved.get("command") != "compare-runs":
            raise WorkflowError("Choose a separate comparison directory to preserve the source runs.")
    if "artifact_dir" in results and destination.resolve() in {
        Path(path).resolve() for path in results["artifact_dir"]
    }:
        raise WorkflowError("Choose a separate comparison directory to preserve the source runs.")
    for name in ("parameter_stability", "oos_cost_sensitivity"):
        if (destination / f"{name}.csv").exists() and name not in (additional_tables or {}):
            raise WorkflowError(
                f"Choose a separate comparison directory to avoid retaining an outdated {name}.csv."
            )
    chart_bundle = write_compare_chart_bundle(
        results,
        output_dir=destination / "charts",
    )
    enriched_metadata = dict(metadata)
    enriched_metadata["chart_bundle"] = {
        "chart_dir": "charts",
        "manifest_path": str(Path("charts") / "manifest.json"),
        "chart_count": chart_bundle["chart_count"],
        "charts": chart_bundle["charts"],
    }
    artifact_paths = write_artifact_bundle(
        artifact_dir, results=results, report_text=report_text,
        metadata=enriched_metadata, additional_tables=additional_tables,
    )
    artifact_paths["chart_dir"] = chart_bundle["chart_dir"]
    artifact_paths["chart_manifest_path"] = chart_bundle["manifest_path"]
    return artifact_paths


def build_compare_artifact_metadata(
    *,
    experiment_root: str,
    run_ids: list[str],
    selection_mode: str,
    command_name_filter: str | None,
    parameter_filter: str | None,
    rank_by: list[str] | None,
    rank_weight: list[str] | None,
    sort_by: str | None,
    ascending: bool | None,
    limit: int | None,
    results: pd.DataFrame,
) -> dict[str, Any]:
    """Build enriched Stage 4 metadata for a compare-runs artifact bundle."""
    return {
        "command": "compare-runs",
        "experiment_root": experiment_root,
        "run_ids": run_ids,
        "selection_mode": selection_mode,
        "command_name_filter": command_name_filter,
        "parameter_filter": parameter_filter,
        "rank_by": rank_by,
        "rank_weight": rank_weight,
        "sort_by": sort_by,
        "ascending": ascending,
        "limit": limit,
        "row_count": int(len(results)),
        "comparison_summary": _summarize_compare_artifact_results(results),
    }


def list_indexed_runs(
    experiment_root: str | Path,
    *,
    command_name: str | None = None,
    parameter_name: str | None = None,
    sort_by: str = "created_at",
    ascending: bool = False,
    limit: int | None = None,
) -> pd.DataFrame:
    """List indexed runs with optional filtering and sorting."""
    dataset = load_run_index(experiment_root).copy()

    if command_name is not None:
        dataset = dataset.loc[dataset["command"] == command_name].copy()
    if parameter_name is not None:
        dataset = dataset.loc[dataset["parameter"] == parameter_name].copy()
    if dataset.empty:
        raise WorkflowError("No indexed runs match the requested filters.")

    sort_by = _normalize_run_index_sort_key(sort_by)
    if sort_by in {"row_count", "overall_cumulative_return"}:
        dataset[sort_by] = pd.to_numeric(dataset[sort_by], errors="coerce")
    dataset = dataset.sort_values(sort_by, ascending=ascending, kind="mergesort")

    if limit is not None:
        limit = normalize_positive_int(limit, parameter_name="limit")
        dataset = dataset.head(limit)

    if "dependency_lock_sha256" in dataset:
        dataset["artifact_dir"] = [
            str(indexed_run_directory(experiment_root, row)) for _, row in dataset.iterrows()
        ]
    columns = [
        "run_id",
        "created_at",
        "command",
        "parameter",
        "values",
        "selection_metric",
        "row_count",
        "overall_cumulative_return",
        *[key for key in _HASH_COLUMNS if key in dataset],
        "artifact_dir",
    ]
    return dataset.loc[:, columns].reset_index(drop=True)


def rank_compare_runs(
    experiment_root: str | Path,
    *,
    command_name: str | None = None,
    parameter_name: str | None = None,
    rank_by: list[str],
    rank_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Rank filtered runs by one or more enriched comparison metrics."""
    dataset = list_indexed_runs(
        experiment_root, command_name=command_name, parameter_name=parameter_name
    )
    compared = compare_indexed_runs(
        experiment_root,
        run_ids=dataset["run_id"].astype(str).tolist(),
    )
    return _rank_compared_runs(compared, rank_by=rank_by, rank_weights=rank_weights)


def _rank_compared_runs(
    compared: pd.DataFrame, *, rank_by: list[str], rank_weights: dict[str, float] | None,
) -> pd.DataFrame:
    normalized_rank_by = _normalize_compare_rank_by(rank_by)
    normalized_rank_weights = _normalize_compare_rank_weights(
        normalized_rank_by, rank_weights=rank_weights,
    )
    require_comparable(compared, metrics=normalized_rank_by)
    compared = compared.copy()
    rank_columns = []
    for metric in normalized_rank_by:
        compared[metric] = pd.to_numeric(compared[metric], errors="coerce")
        rank_column = f"rank_{metric}"
        compared[rank_column] = compared[metric].rank(
            method="min",
            ascending=False,
            na_option="bottom",
        )
        rank_columns.append(rank_column)

    compared["average_rank"] = compared.loc[:, rank_columns].mean(axis=1)
    sort_columns = ["average_rank", *normalized_rank_by, "created_at"]
    ascending = [True, *([False] * len(normalized_rank_by)), False]
    weight_columns: list[str] = []
    if normalized_rank_weights is not None:
        weighted_score = 0.0
        for metric in normalized_rank_by:
            weight_column = f"weight_{metric}"
            compared[weight_column] = normalized_rank_weights[metric]
            weight_columns.append(weight_column)
            weighted_score += compared[f"rank_{metric}"] * normalized_rank_weights[metric]
        compared["weighted_rank_score"] = weighted_score
        sort_columns = ["weighted_rank_score", *normalized_rank_by, "created_at"]
        ascending = [True, *([False] * len(normalized_rank_by)), False]

    compared = compared.sort_values(
        sort_columns,
        ascending=ascending,
        kind="mergesort",
    ).reset_index(drop=True)

    columns = [
        "run_id",
        "created_at",
        "command",
        "parameter",
        "summary_scope",
        *normalized_rank_by,
        *rank_columns,
        "average_rank",
        *weight_columns,
        "weighted_rank_score" if normalized_rank_weights is not None else None,
        "artifact_dir",
    ]
    return compared.loc[:, [column for column in columns if column is not None]]


def compare_indexed_runs(
    experiment_root: str | Path,
    *,
    run_ids: list[str],
) -> pd.DataFrame:
    """Select specific indexed runs and enrich them with bundle-level summary metrics."""
    runs = _read_runs(experiment_root, run_ids)
    return _summary_table(runs)


def _read_runs(experiment_root: str | Path, run_ids: list[str]) -> list[_Run]:
    subset = _select_indexed_runs_for_comparison(experiment_root, run_ids=run_ids)
    return [_read_run(row, indexed_run_directory(experiment_root, row)) for _, row in subset.iterrows()]


def _summary_table(runs: list[_Run]) -> pd.DataFrame:
    results = pd.DataFrame([run.summary for run in runs])
    if "_code_files" in results:
        # Retain changed paths without copying every source manifest into results.csv.
        changed = differing_entries(results.pop("_code_files").dropna().tolist())
        if changed:
            results["code_changed_files"] = json.dumps(changed)
    conditions = compare_conditions(results)
    if conditions["status"] != "not_applicable":
        results["comparison_status"] = conditions["status"]
        results["comparison_issues"] = ",".join(conditions["reasons"])
    return results


def build_compare_runs_report(
    experiment_root: str | Path,
    *,
    run_ids: list[str],
    sweep_top_k: int = 3,
) -> str:
    """Render a compare-runs report with one summary table plus command-specific details."""
    return prepare_run_comparison(
        experiment_root, run_ids=run_ids, sweep_top_k=sweep_top_k,
    ).report_text


def prepare_run_comparison(
    experiment_root: str | Path,
    *,
    run_ids: list[str],
    sweep_top_k: int = 3,
    rank_by: list[str] | None = None,
    rank_weights: dict[str, float] | None = None,
    sort_by_return: bool = False,
    ascending: bool = False,
    limit: int | None = None,
    strict: bool = False,
) -> RunComparison:
    """Read each bundle once and check performance-based selection before truncation."""
    sweep_top_k = normalize_positive_int(sweep_top_k, parameter_name="sweep_top_k")
    if limit is not None:
        limit = normalize_positive_int(limit, parameter_name="limit")
        if rank_by is None and not sort_by_return:
            run_ids = run_ids[:limit]
    runs = _read_runs(experiment_root, run_ids)
    results = _summary_table(runs)
    if strict:
        require_comparable(results)
    sections = []
    selection_checks = None
    if rank_by is not None or sort_by_return:
        selection_checks = {
            "run_count": len(results),
            "run_ids": results["run_id"].tolist(),
            **compare_conditions(results),
        }
        if rank_by is not None:
            ordered = _rank_compared_runs(results, rank_by=rank_by, rank_weights=rank_weights)
            ordered = ordered.iloc[:limit]
            sections.append(format_run_index_table(ordered, title="Ranked Compare Selection"))
        else:
            require_comparable(results, metrics=["summary_cumulative_return"])
            ordered = results.sort_values(
                "summary_cumulative_return", ascending=ascending, kind="mergesort",
            ).iloc[:limit]
        by_id = {run.summary["run_id"]: run for run in runs}
        runs = [by_id[run_id] for run_id in ordered["run_id"]]
        results = _summary_table(runs)
        if rank_by is not None:
            # Preserve ranks in the full eligible pool rather than recomputing them after --limit.
            for column in ordered.columns.difference(results.columns, sort=False):
                results[column] = ordered[column].to_numpy()

    tables = _comparison_tables(runs)
    headline = [
        "run_id", "command", "parameter", "candidate_values", "selection_metric",
        "summary_scope", "summary_parameter_values", "summary_cumulative_return",
        "summary_sharpe_ratio", "summary_mean_ic",
    ]
    sections.append(format_run_index_table(results[headline], title="Compared Runs"))
    if selection_checks is not None and selection_checks["status"] != "not_applicable":
        sections.append(
            f"Before limit: {selection_checks['run_count']} runs, {selection_checks['status']}."
        )
        if selection_checks["reasons"] and len(runs) < selection_checks["run_count"]:
            sections.extend(
                f"{key} before limit: {reason}" for key, reason in selection_checks["reasons"].items()
            )
    if "comparison_status" in results:
        sections.append(format_walk_forward_comparison(results, tables))
    for run in runs:
        sections.append(_build_compare_run_detail_section(
            run.summary, results=run.results, sweep_top_k=sweep_top_k,
        ))
    return RunComparison(results, "\n\n".join(sections), tables, selection_checks)


def _comparison_tables(runs: list[_Run]) -> dict[str, pd.DataFrame]:
    tables = {}
    for name, field in (("parameter_stability", "stability"), ("oos_cost_sensitivity", "sensitivity")):
        frames = {}
        for run in runs:
            table = getattr(run, field)
            if table is not None:
                frames[run.summary["run_id"]] = table
        if frames:
            combined = pd.concat(frames, names=["run_id", "row"])
            tables[name] = combined.droplevel("row").reset_index()
    return tables


_HASH_COLUMNS = (
    "data_sha256", "code_sha256", "environment_sha256", "universe_sha256", "dependency_lock_sha256",
)


def format_run_index_table(frame: pd.DataFrame, *, title: str) -> str:
    """Format a run index query result as plain text."""
    dataset = frame.copy()
    for key in _HASH_COLUMNS:
        if key in dataset:
            dataset[key] = dataset[key].astype("string").str[:12].fillna("N/A")
    if "row_count" in dataset.columns:
        dataset["row_count"] = pd.to_numeric(dataset["row_count"], errors="coerce").map(
            lambda value: "NaN" if pd.isna(value) else str(int(value))
        )
    if "overall_cumulative_return" in dataset.columns:
        dataset["overall_cumulative_return"] = pd.to_numeric(
            dataset["overall_cumulative_return"],
            errors="coerce",
        ).map(_format_percent_or_nan)
    if "summary_cumulative_return" in dataset.columns:
        dataset["summary_cumulative_return"] = pd.to_numeric(
            dataset["summary_cumulative_return"],
            errors="coerce",
        ).map(_format_percent_or_nan)
    for column in ("summary_sharpe_ratio", "summary_mean_ic"):
        if column in dataset.columns:
            dataset[column] = pd.to_numeric(dataset[column], errors="coerce").map(
                _format_number_or_nan
            )
    numeric_rank_columns = [
        column
        for column in dataset.columns
        if column == "average_rank"
        or column == "weighted_rank_score"
        or column.startswith("rank_")
        or column.startswith("weight_")
    ]
    for column in numeric_rank_columns:
        dataset[column] = pd.to_numeric(dataset[column], errors="coerce").map(
            _format_number_or_nan
        )
    return title + "\n" + dataset.to_string(index=False)


def _summarize_compare_artifact_results(results: pd.DataFrame) -> dict[str, Any]:
    """Summarize the headline outputs from a compare-runs result table."""
    if results.empty:
        return {
            "comparability": compare_conditions(results),
            "commands": [],
            "summary_scopes": [],
            "best_run_by_cumulative_return": None,
            "best_run_by_mean_ic": None,
        }

    conditions = compare_conditions(results)
    summary: dict[str, Any] = {
        "comparability": conditions,
        "commands": sorted(results["command"].dropna().astype(str).unique().tolist())
        if "command" in results.columns
        else [],
        "summary_scopes": (
            sorted(results["summary_scope"].dropna().astype(str).unique().tolist())
            if "summary_scope" in results.columns
            else []
        ),
        "best_run_by_cumulative_return": None,
        "best_run_by_mean_ic": None,
    }

    if conditions["status"] == "single_run":
        return summary
    columns = [
        "run_id", "command", "summary_scope", "summary_cumulative_return",
        "summary_sharpe_ratio", "summary_mean_ic",
    ]
    for field in ("cumulative_return", "mean_ic"):
        metric = f"summary_{field}"
        if metric not in results or ranking_issues(conditions, [metric]):
            continue
        ranked = results.copy()
        ranked[metric] = pd.to_numeric(ranked[metric], errors="coerce")
        best = ranked.dropna(subset=[metric]).sort_values(
            [metric, "created_at"], ascending=False, kind="mergesort"
        ).head(1)
        if not best.empty:
            summary[f"best_run_by_{field}"] = _dataframe_records(best.filter(items=columns))[0]

    return summary


def _select_indexed_runs_for_comparison(
    experiment_root: str | Path,
    *,
    run_ids: list[str],
) -> pd.DataFrame:
    """Load and order the requested run ids for comparison."""
    if not run_ids:
        raise WorkflowError("compare-runs requires at least one run_id.")

    normalized_run_ids = []
    seen: set[str] = set()
    for run_id in run_ids:
        if not isinstance(run_id, str) or not run_id.strip():
            raise WorkflowError("run_id values must be non-empty strings.")
        normalized_run_id = run_id.strip()
        if normalized_run_id in seen:
            raise WorkflowError(
                f"run_id values must be unique; received duplicate {normalized_run_id}."
            )
        normalized_run_ids.append(normalized_run_id)
        seen.add(normalized_run_id)

    dataset = load_run_index(experiment_root).copy()
    subset = dataset.loc[dataset["run_id"].isin(normalized_run_ids)].copy()
    if subset["run_id"].duplicated().any():
        raise WorkflowError("Selected run_id values must be unique in runs.csv.")

    missing_run_ids = [
        run_id for run_id in normalized_run_ids if run_id not in set(subset["run_id"])
    ]
    if missing_run_ids:
        missing_text = ", ".join(missing_run_ids)
        raise WorkflowError(
            f"Requested run_id values were not found in runs.csv: {missing_text}."
        )

    order = {run_id: index for index, run_id in enumerate(normalized_run_ids)}
    subset["run_order"] = subset["run_id"].map(order)
    return subset.sort_values("run_order", kind="mergesort").reset_index(drop=True)


def _normalize_compare_rank_by(rank_by: list[str]) -> list[str]:
    """Validate supported multi-metric compare ranking inputs."""
    if not rank_by:
        raise WorkflowError("rank_by must contain at least one metric.")

    allowed = {
        "summary_cumulative_return",
        "summary_sharpe_ratio",
        "summary_mean_ic",
        *WALK_FORWARD_RANKS,
    }
    normalized: list[str] = []
    seen: set[str] = set()
    for metric in rank_by:
        normalized_metric = _common_choice_string(
            metric,
            parameter_name="rank_by",
            choices=allowed,
            error_factory=WorkflowError,
        )
        if normalized_metric in seen:
            raise WorkflowError(
                "rank_by metrics must be unique; "
                f"received duplicate {normalized_metric}."
            )
        normalized.append(normalized_metric)
        seen.add(normalized_metric)
    return normalized


def _normalize_compare_rank_weights(
    rank_by: list[str],
    *,
    rank_weights: dict[str, float] | None,
) -> dict[str, float] | None:
    """Validate and normalize compare-runs rank weights."""
    if rank_weights is None:
        return None

    rank_by_set = set(rank_by)
    weight_keys = set(rank_weights)
    if weight_keys != rank_by_set:
        missing = sorted(rank_by_set - weight_keys)
        extra = sorted(weight_keys - rank_by_set)
        problems: list[str] = []
        if missing:
            problems.append("missing " + ", ".join(missing))
        if extra:
            problems.append("unexpected " + ", ".join(extra))
        raise WorkflowError(
            "rank_weights must match rank_by exactly: " + "; ".join(problems) + "."
        )

    normalized: dict[str, float] = {}
    total_weight = 0.0
    for metric in rank_by:
        weight = rank_weights[metric]
        if not math.isfinite(weight) or weight <= 0:
            raise WorkflowError("rank_weights values must be positive finite numbers.")
        normalized[metric] = float(weight)
        total_weight += float(weight)

    if not math.isfinite(total_weight) or total_weight <= 0:
        raise WorkflowError("rank_weights values must sum to a positive number.")

    return {
        metric: weight / total_weight
        for metric, weight in normalized.items()
    }


def _read_run(index_row: pd.Series, directory: Path) -> _Run:
    """Check the indexed identity before using any figures from the saved portfolio."""
    path = directory / "metadata.json"
    results_path = directory / "results.csv"
    metadata = _load_json_file(path, description="run metadata")
    if not isinstance(metadata, dict):
        raise WorkflowError(f"Expected a JSON object in {path}.")
    for key in ("run_id", "command", "parameter"):
        if key in metadata and metadata[key] != index_row[key]:
            raise WorkflowError(f"runs.csv disagrees with {path} on {key}.")
    base_row = {
        "run_id": str(index_row["run_id"]),
        "created_at": str(index_row["created_at"]),
        "command": str(index_row["command"]),
        "config": str(index_row["config"]),
        "parameter": str(index_row["parameter"]),
        "candidate_values": _stringify_candidate_values(metadata.get("values")),
        "selection_metric": _stringify_optional_text(metadata.get("selection_metric")),
        "row_count": index_row.get("row_count"),
        "artifact_dir": str(directory),
        **comparison_fingerprints(metadata, index_row),
    }

    lock = read_dependency_lock(directory, metadata)
    if lock is not None:
        base_row["locked_packages"] = json.dumps(lock["packages"], sort_keys=True)
    command_name = str(index_row["command"])
    has_daily = (directory / "oos_daily.csv").exists()
    if command_name == "sweep-signal":
        results = _load_csv_file(results_path, description="run results")
        return _Run({**base_row, **_summarize_sweep_run(results)}, results)
    if command_name != "walk-forward-signal":
        raise WorkflowError(f"Unsupported command in runs.csv: {command_name}")

    if has_daily:
        report = load_walk_forward_report(directory, metadata=metadata)
        results = report.folds
    else:
        # A genuine pre-ledger bundle can be inspected but its exact dates cannot be inferred.
        manifest = metadata.get("additional_tables", {})
        if not isinstance(manifest, dict):
            raise WorkflowError(f"Invalid additional_tables in {path}.")
        if "oos_daily" in manifest or any(
            (directory / name).exists()
            for name in ("candidate_folds.csv", "parameter_stability.csv", "oos_cost_sensitivity.csv")
        ):
            raise WorkflowError(f"Missing oos_daily.csv for {base_row['run_id']}.")
        report = None
        results = validate_walk_forward_results(_load_csv_file(results_path, description="run results"))
    summary = {
        **base_row,
        **_summarize_walk_forward_run(results, metadata=metadata),
        **walk_forward_metrics(results, metadata, report),
    }
    return _Run(
        summary, results,
        stability=report.stability.by_parameter if report and report.stability else None,
        sensitivity=report.cost_sensitivity if report else None,
    )


def _build_compare_run_detail_section(
    index_row: dict[str, Any],
    *,
    results: pd.DataFrame,
    sweep_top_k: int,
) -> str:
    """Build one command-specific detail section for compare-runs."""
    run_id = str(index_row["run_id"])
    parameter = str(index_row["parameter"])
    command_name = str(index_row["command"])

    if command_name == "sweep-signal":
        return _format_sweep_top_candidates_section(
            run_id=run_id,
            parameter=parameter,
            results=results,
            top_k=sweep_top_k,
        )
    if command_name == "walk-forward-signal":
        return _format_walk_forward_folds_section(
            run_id=run_id,
            parameter=parameter,
            results=results,
        )

    raise WorkflowError(f"Unsupported command in runs.csv: {command_name}")


def _summarize_sweep_run(results: pd.DataFrame) -> dict[str, Any]:
    """Summarize one sweep run from its results table."""
    required_columns = [
        "parameter_value",
        "cumulative_return",
        "sharpe_ratio",
        "mean_ic",
    ]
    _ensure_required_columns(results, required_columns, description="sweep results")

    dataset = results.copy()
    for column in required_columns:
        dataset[column] = pd.to_numeric(dataset[column], errors="coerce")
    best_index = dataset["cumulative_return"].idxmax()
    best_row = dataset.loc[best_index]
    return {
        "summary_parameter_values": _format_compact_numeric(best_row["parameter_value"]),
        "summary_scope": "best_in_sample_candidate",
        "summary_cumulative_return": best_row["cumulative_return"],
        "summary_sharpe_ratio": best_row["sharpe_ratio"],
        "summary_mean_ic": best_row["mean_ic"],
    }


def _summarize_walk_forward_run(
    results: pd.DataFrame,
    *,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Summarize one walk-forward run from its results table and metadata."""
    required_columns = [
        "selected_parameter_value",
        "test_mean_ic",
    ]
    _ensure_required_columns(results, required_columns, description="walk-forward results")

    dataset = results.copy()
    dataset["selected_parameter_value"] = pd.to_numeric(
        dataset["selected_parameter_value"],
        errors="coerce",
    )
    dataset["test_mean_ic"] = pd.to_numeric(dataset["test_mean_ic"], errors="coerce")

    overall_summary = metadata.get("overall_summary")
    if not isinstance(overall_summary, dict):
        raise WorkflowError("walk-forward metadata.json is missing overall_summary.")

    summary_parameter_values = ",".join(
        _format_compact_numeric(value)
        for value in sorted(dataset["selected_parameter_value"].dropna().unique())
    )
    return {
        "summary_parameter_values": summary_parameter_values,
        "summary_scope": "overall_out_of_sample",
        "summary_cumulative_return": overall_summary.get("cumulative_return"),
        "summary_sharpe_ratio": overall_summary.get("sharpe_ratio"),
        "summary_mean_ic": dataset["test_mean_ic"].mean(),
    }


def _format_sweep_top_candidates_section(
    *,
    run_id: str,
    parameter: str,
    results: pd.DataFrame,
    top_k: int,
) -> str:
    """Format the top-k in-sample sweep candidates for one compared run."""
    dataset = validate_parameter_sweep_results(results)
    top_candidates = (
        dataset.sort_values(
            ["cumulative_return", "sharpe_ratio", "mean_ic", "parameter_value"],
            ascending=[False, False, False, True],
            kind="mergesort",
        )
        .head(top_k)
        .reset_index(drop=True)
    )
    formatted = top_candidates.loc[
        :,
        [
            "parameter_value",
            "cumulative_return",
            "max_drawdown",
            "sharpe_ratio",
            "mean_ic",
            "joint_coverage_ratio",
        ],
    ].copy()
    formatted["parameter_value"] = formatted["parameter_value"].map(
        _format_compact_numeric
    )
    for column in ("cumulative_return", "max_drawdown", "joint_coverage_ratio"):
        formatted[column] = formatted[column].map(_format_percent_or_nan)
    for column in ("sharpe_ratio", "mean_ic"):
        formatted[column] = formatted[column].map(_format_number_or_nan)

    return "\n".join(
        [
            f"Sweep Top Candidates: {run_id}",
            f"Parameter: {parameter}",
            f"Candidates Shown: {len(formatted)}/{len(dataset)}",
            formatted.to_string(index=False),
        ]
    )


def _format_walk_forward_folds_section(
    *,
    run_id: str,
    parameter: str,
    results: pd.DataFrame,
) -> str:
    """Format fold-level walk-forward diagnostics for one compared run."""
    dataset = validate_walk_forward_results(results)
    formatted = dataset.loc[
        :,
        [
            "fold_index",
            "selected_parameter_value",
            "train_start",
            "train_end",
            "test_start",
            "test_end",
            "train_selection_score",
            "test_cumulative_return",
            "test_sharpe_ratio",
            "test_mean_ic",
            "test_joint_coverage_ratio",
        ],
    ].copy()
    formatted["fold_index"] = formatted["fold_index"].map(_format_compact_numeric)
    formatted["selected_parameter_value"] = formatted["selected_parameter_value"].map(
        _format_compact_numeric
    )

    selection_metric = str(dataset.loc[0, "selection_metric"])
    if selection_metric == "cumulative_return":
        formatted["train_selection_score"] = formatted["train_selection_score"].map(
            _format_percent_or_nan
        )
    else:
        formatted["train_selection_score"] = formatted["train_selection_score"].map(
            _format_number_or_nan
        )

    for column in ("test_cumulative_return", "test_joint_coverage_ratio"):
        formatted[column] = formatted[column].map(_format_percent_or_nan)
    for column in ("test_sharpe_ratio", "test_mean_ic"):
        formatted[column] = formatted[column].map(_format_number_or_nan)
    if "test_total_turnover" in dataset:
        formatted["test_total_turnover"] = dataset["test_total_turnover"].map(
            _format_number_or_nan
        )
    if "test_transaction_cost" in dataset:
        formatted["test_transaction_cost"] = dataset["test_transaction_cost"].map(
            _format_percent_or_nan
        )
    formatted = formatted.assign(**format_benchmark_folds(dataset))

    return "\n".join(
        [
            f"Walk-Forward Folds: {run_id}",
            f"Parameter: {parameter}",
            f"Selection Metric: {selection_metric}",
            formatted.to_string(index=False),
        ]
    )


def _load_json_file(path: Path, *, description: str) -> dict[str, Any]:
    """Load one JSON document from disk."""
    if not path.exists() or not path.is_file():
        raise WorkflowError(f"{description} file does not exist: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkflowError(f"Failed to read {description} file: {path}") from exc


def _load_csv_file(path: Path, *, description: str) -> pd.DataFrame:
    """Load one CSV document from disk."""
    if not path.exists() or not path.is_file():
        raise WorkflowError(f"{description} file does not exist: {path}")
    try:
        dataset = read_csv_round_trip(path)
    except (OSError, pd.errors.ParserError) as exc:
        raise WorkflowError(f"Failed to read {description} file: {path}") from exc
    if dataset.empty:
        raise WorkflowError(f"{description} file does not contain any rows: {path}")
    return dataset


def _ensure_required_columns(
    frame: pd.DataFrame,
    required_columns: list[str],
    *,
    description: str,
) -> None:
    """Ensure a CSV-backed comparison frame has the required columns."""
    _common_require_columns(
        frame.columns,
        required_columns,
        source=description,
        error_factory=WorkflowError,
        verb="are",
    )


def _stringify_candidate_values(values: Any) -> str:
    """Render candidate parameter values into a compact string."""
    if isinstance(values, list):
        return ",".join(str(value) for value in values)
    if pd.isna(values):
        return ""
    return str(values)


def _stringify_optional_text(value: Any) -> str:
    """Render optional textual values while preserving missing entries as empty strings."""
    if pd.isna(value):
        return ""
    return str(value)


def _normalize_run_index_sort_key(sort_by: str) -> str:
    """Validate supported run index sort keys."""
    return _common_choice_string(
        sort_by,
        parameter_name="sort_by",
        choices={
            "created_at",
            "command",
            "parameter",
            "row_count",
            "overall_cumulative_return",
        },
        error_factory=WorkflowError,
    )


def _format_compact_numeric(value: float) -> str:
    """Render numeric parameter values without unnecessary decimals."""
    if pd.isna(value):
        return "NaN"
    return str(int(value))


def _dataframe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a small DataFrame into JSON-safe record dictionaries."""
    records: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        records.append({str(key): _scalar_or_none(value) for key, value in row.items()})
    return records


def _scalar_or_none(value: Any) -> Any:
    """Convert pandas/numpy scalars into JSON-safe Python values."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            return value
    return value
