"""Local artifact writers and experiment indexes."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
from shutil import copyfile
from typing import Any, Callable, Mapping

import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.fingerprints import fingerprint_index_fields
from alphaforge.common.csv_io import read_csv_round_trip

__all__ = [
    "write_dataframe",
    "write_text",
    "write_json",
    "parse_artifact_json",
    "write_artifact_bundle",
    "write_indexed_artifact_bundle",
    "with_run_identity",
    "publish_imported_run",
    "load_experiment_registry",
    "load_run_index",
    "indexed_run_directory",
]

_EXPERIMENT_REGISTRY_SCHEMA_VERSION = 1


def write_dataframe(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to CSV, creating parent directories as needed."""
    output_path = Path(path)
    if output_path.exists() and output_path.is_dir():
        raise WorkflowError(
            f"Output path must be a file path, not an existing directory: {output_path}"
        )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_path, index=False)
    except OSError as exc:
        raise WorkflowError(f"Failed to write CSV output to {output_path}: {exc}") from exc
    return output_path


def write_text(text: str, path: str | Path) -> Path:
    """Write plain text to disk, creating parent directories as needed."""
    output_path = Path(path)
    if output_path.exists() and output_path.is_dir():
        raise WorkflowError(
            f"Output path must be a file path, not an existing directory: {output_path}"
        )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise WorkflowError(f"Failed to write text output to {output_path}: {exc}") from exc
    return output_path


def parse_artifact_json(data: str | bytes) -> Any:
    """Reject ambiguous keys and nonstandard numeric literals in archived evidence."""
    def unique_fields(fields: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed = dict(fields)
        if len(parsed) != len(fields):
            raise WorkflowError("Duplicate fields in experiment JSON.")
        return parsed

    def invalid_number(value: str) -> None:
        raise WorkflowError(f"Invalid numeric literal in experiment JSON: {value}.")

    return json.loads(data, object_pairs_hook=unique_fields, parse_constant=invalid_number)


def write_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write JSON to disk, creating parent directories as needed."""
    output_path = Path(path)
    if output_path.exists() and output_path.is_dir():
        raise WorkflowError(
            f"Output path must be a file path, not an existing directory: {output_path}"
        )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                _make_json_safe(data),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise WorkflowError(f"Failed to write JSON output to {output_path}: {exc}") from exc
    return output_path


def write_artifact_bundle(
    artifact_dir: str | Path,
    *,
    results: pd.DataFrame,
    report_text: str,
    metadata: dict[str, Any],
    additional_tables: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Path]:
    """Write a small reproducible artifact bundle for a CLI experiment run."""
    tables = additional_tables or {}
    for name in tables:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in {
            "results", "report", "metadata", "index", "registry"
        }:
            raise WorkflowError(f"Invalid additional artifact table name: {name!r}.")

    bundle_dir = Path(artifact_dir)
    if bundle_dir.exists() and not bundle_dir.is_dir():
        raise WorkflowError(
            f"Artifact path must be a directory path, not an existing file: {bundle_dir}"
        )

    try:
        bundle_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkflowError(f"Failed to create artifact directory {bundle_dir}: {exc}") from exc

    paths = {
        "artifact_dir": bundle_dir,
        "results_path": write_dataframe(results, bundle_dir / "results.csv"),
        "report_path": write_text(report_text, bundle_dir / "report.txt"),
    }
    if tables:
        manifest = {}
        for name, table in tables.items():
            path = write_dataframe(table, bundle_dir / f"{name}.csv")
            paths[f"{name}_path"] = path
            manifest[name] = {"path": path.name, "row_count": len(table)}
        metadata = {**metadata, "additional_tables": manifest}
    paths["metadata_path"] = write_json(metadata, bundle_dir / "metadata.json")
    return paths


def with_run_identity(command_name: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Assign an identity before rendering reports so it survives a move between roots."""
    return {
        **metadata,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": _build_run_id(command_name=command_name, metadata=metadata),
    }


def write_indexed_artifact_bundle(
    experiment_root: str | Path,
    *,
    command_name: str,
    results: pd.DataFrame,
    report_text: str,
    metadata: dict[str, Any],
    additional_tables: Mapping[str, pd.DataFrame] | None = None,
    bundle_writer: Callable[..., dict[str, Path]] = write_artifact_bundle,
) -> dict[str, Path]:
    """Write an artifact bundle under an experiment root and append a run index."""
    root_dir = Path(experiment_root)
    if root_dir.exists() and not root_dir.is_dir():
        raise WorkflowError(
            f"Experiment root must be a directory path, not an existing file: {root_dir}"
        )

    try:
        root_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkflowError(f"Failed to create experiment root {root_dir}: {exc}") from exc

    enriched_metadata = with_run_identity(command_name, metadata)
    bundle_dir = root_dir / enriched_metadata["run_id"]
    enriched_metadata["artifact_dir"] = str(bundle_dir)
    versions = fingerprint_index_fields(enriched_metadata)

    # Publish the index only after the command's full bundle has been written.
    artifact_paths = bundle_writer(
        bundle_dir,
        results=results,
        report_text=report_text,
        metadata=enriched_metadata,
        additional_tables=additional_tables,
    )
    _record_run(root_dir, root_dir, command_name, enriched_metadata, artifact_paths, versions)
    return artifact_paths


def _record_run(
    root: Path, index_dir: Path, command_name: str, metadata: dict[str, Any],
    artifact_paths: dict[str, Path], versions: dict[str, Any],
) -> None:
    """Build the same index entries for fresh and imported experiments."""
    _append_run_index(
        index_dir / "runs.csv",
        _build_run_index_row(
            command_name=command_name,
            metadata=metadata,
            artifact_paths=artifact_paths,
            versions=versions,
        ),
    )
    _append_experiment_registry(
        index_dir / "registry.json",
        _build_experiment_registry_run(
            command_name=command_name,
            metadata=metadata,
            artifact_paths=artifact_paths,
            experiment_root=root,
            versions=versions,
        ),
    )
    artifact_paths["index_path"] = root / "runs.csv"
    artifact_paths["registry_path"] = root / "registry.json"


def publish_imported_run(
    stage: Path, root: Path, metadata: dict[str, Any], paths: dict[str, Path],
) -> dict[str, Path]:
    """Prepare both indexes beside the staged run, rolling back ordinary publication errors."""
    target = paths["artifact_dir"]
    if target.exists() or target.is_symlink():
        raise WorkflowError(f"Experiment destination already exists: {target}.")
    index = root / "runs.csv"
    registry = root / "registry.json"
    if index.is_symlink() or registry.is_symlink() or index.exists() != registry.exists():
        raise WorkflowError("Import requires a consistent runs.csv and registry.json pair.")
    work = stage.parent
    previous = work / "previous.csv"
    if index.exists():
        ids = load_run_index(root)["run_id"].tolist()
        records = load_experiment_registry(root)["runs"]
        if len(ids) != len(records) or set(ids) != {record["run_id"] for record in records}:
            raise WorkflowError("runs.csv and registry.json disagree on experiment identities.")
        if metadata["run_id"] in ids:
            raise WorkflowError(f"Experiment root already contains run_id {metadata['run_id']}.")
        copyfile(index, previous)
        copyfile(index, work / index.name)
        copyfile(registry, work / registry.name)

    metadata = {**metadata, "artifact_dir": str(target)}
    write_json(metadata, stage / "metadata.json")
    _record_run(root, work, metadata["command"], metadata, paths, fingerprint_index_fields(metadata))
    stage.rename(target)
    index_published = False
    try:
        (work / index.name).replace(index)
        index_published = True
        (work / registry.name).replace(registry)
    except OSError:
        target.rename(stage)
        if index_published:
            if previous.exists():
                previous.replace(index)
            else:
                index.unlink()
        raise
    return paths


def load_experiment_registry(experiment_root: str | Path) -> dict[str, Any]:
    """Load and validate the structured experiment registry JSON."""
    root_dir = Path(experiment_root)
    if not root_dir.exists():
        raise WorkflowError(f"Experiment root does not exist: {root_dir}")
    if not root_dir.is_dir():
        raise WorkflowError(f"Experiment root must be a directory: {root_dir}")

    registry_path = root_dir / "registry.json"
    if not registry_path.exists():
        raise WorkflowError(
            f"Experiment root does not contain registry.json: {registry_path}"
        )
    if not registry_path.is_file():
        raise WorkflowError(f"Experiment registry path must be a file: {registry_path}")

    registry = _load_experiment_registry_file(registry_path)
    _validate_experiment_registry(registry, path=registry_path)
    return registry


def load_run_index(experiment_root: str | Path) -> pd.DataFrame:
    """Load and validate a lightweight experiment run index."""
    root_dir = Path(experiment_root)
    if not root_dir.exists():
        raise WorkflowError(f"Experiment root does not exist: {root_dir}")
    if not root_dir.is_dir():
        raise WorkflowError(f"Experiment root must be a directory: {root_dir}")

    index_path = root_dir / "runs.csv"
    if not index_path.exists():
        raise WorkflowError(f"Experiment root does not contain runs.csv: {index_path}")
    if not index_path.is_file():
        raise WorkflowError(f"Run index path must be a file: {index_path}")

    dataset = read_csv_round_trip(
        index_path,
        dtype={"run_id": str, "config": str, "values": str, "git_commit": str},
        keep_default_na=False,
        na_values=[""],
    )
    required_columns = [
        "run_id",
        "created_at",
        "command",
        "config",
        "parameter",
        "values",
        "row_count",
        "overall_cumulative_return",
        "artifact_dir",
        "results_path",
        "report_path",
        "metadata_path",
    ]
    missing_columns = [column for column in required_columns if column not in dataset.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise WorkflowError(f"runs.csv is missing required columns: {missing_text}.")
    if dataset.empty:
        raise WorkflowError(f"runs.csv does not contain any experiment runs: {index_path}")

    return dataset


def indexed_run_directory(experiment_root: str | Path, row: pd.Series) -> Path:
    """Check recorded paths as a group, then resolve against the current experiment root."""
    root = Path(experiment_root)
    run_id = str(row["run_id"])
    directory = root / run_id
    indexed = PurePosixPath(str(row["artifact_dir"]).replace("\\", "/"))
    if (
        indexed.name != run_id or directory.name != run_id or run_id in (".", "..")
        or directory.is_symlink() or directory.resolve().parent != root.resolve()
    ):
        raise WorkflowError(f"Mixed bundle paths in runs.csv for run_id {run_id}.")
    for key, relative in (
        ("metadata_path", "metadata.json"), ("results_path", "results.csv"),
        ("dependency_lock_path", "requirements.lock"), ("snapshot_dir", "inputs"),
        ("source_snapshot_dir", "source/alphaforge"),
    ):
        if key not in ("metadata_path", "results_path") and pd.isna(row.get(key)):
            continue
        if PurePosixPath(str(row[key]).replace("\\", "/")) != indexed / relative:
            raise WorkflowError(f"Mixed bundle paths in runs.csv for run_id {run_id} on {key}.")
    return directory


def _make_json_safe(value: Any) -> Any:
    """Recursively convert pandas/NaN-containing values into JSON-safe objects."""
    if isinstance(value, dict):
        return {str(key): _make_json_safe(nested_value) for key, nested_value in value.items()}
    if isinstance(value, list):
        return [_make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_make_json_safe(item) for item in value]
    return _scalar_or_none(value)


def _build_run_id(*, command_name: str, metadata: dict[str, Any]) -> str:
    """Build a timestamped run identifier suitable for directory names."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parameter = str(metadata.get("parameter", "run"))
    slug = _slugify(f"{command_name}-{parameter}")
    return f"{timestamp}-{slug}"


def _build_run_index_row(
    *,
    command_name: str,
    metadata: dict[str, Any],
    artifact_paths: dict[str, Path],
    versions: dict[str, Any],
) -> dict[str, Any]:
    """Build one flattened row for the experiment run index."""
    overall_summary = metadata.get("overall_summary")
    overall_cumulative_return = None
    if isinstance(overall_summary, dict):
        overall_cumulative_return = overall_summary.get("cumulative_return")

    values = metadata.get("values")
    values_text = ""
    if isinstance(values, list):
        values_text = ",".join(str(value) for value in values)

    return {
        "run_id": metadata.get("run_id", ""),
        "created_at": metadata.get("created_at", ""),
        "command": command_name,
        "config": metadata.get("config", ""),
        "parameter": metadata.get("parameter", ""),
        "values": values_text,
        "selection_metric": metadata.get("selection_metric", ""),
        "train_periods": metadata.get("train_periods", ""),
        "test_periods": metadata.get("test_periods", ""),
        "row_count": metadata.get("row_count", ""),
        "overall_cumulative_return": overall_cumulative_return,
        **versions,
        **{key: str(path) for key, path in artifact_paths.items()},
    }


def _build_experiment_registry_run(
    *,
    command_name: str,
    metadata: dict[str, Any],
    artifact_paths: dict[str, Path],
    experiment_root: Path,
    versions: dict[str, Any],
) -> dict[str, Any]:
    """Build one structured registry record for an experiment run."""
    overall_summary = metadata.get("overall_summary")
    overall_cumulative_return = None
    if isinstance(overall_summary, dict):
        overall_cumulative_return = overall_summary.get("cumulative_return")

    summary: dict[str, Any] = {
        "row_count": metadata.get("row_count"),
        "overall_cumulative_return": overall_cumulative_return,
    }
    for key in (
        "overall_summary",
        "best_candidate",
        "fold_count",
        "selected_parameter_values",
        "selection_distribution",
        "test_period_start",
        "test_period_end",
    ):
        if key in metadata:
            summary[key] = metadata[key]

    return _make_json_safe(
        {
            "run_id": metadata.get("run_id", ""),
            "created_at": metadata.get("created_at", ""),
            "command": command_name,
            "lineage": {
                **versions,
                "config": metadata.get("config", ""),
                "parameter": metadata.get("parameter", ""),
                "values": _normalize_registry_values(metadata.get("values")),
                "selection_metric": metadata.get("selection_metric", ""),
                "train_periods": metadata.get("train_periods"),
                "test_periods": metadata.get("test_periods"),
            },
            "summary": summary,
            "artifacts": {
                key: _path_relative_to_root(path, root=experiment_root)
                for key, path in artifact_paths.items()
            },
        }
    )


def _append_run_index(path: Path, row: dict[str, Any]) -> Path:
    """Append one row to an experiment run index CSV."""
    if path.exists() and path.is_dir():
        raise WorkflowError(f"Run index path must be a file path, not a directory: {path}")

    updated = pd.DataFrame([row], dtype=object)
    if path.exists():
        # Preserve old cells verbatim. A blank sweep field may hold a number or path later.
        existing = pd.read_csv(path, dtype=object, keep_default_na=False)
        updated = pd.concat([existing, updated], ignore_index=True, sort=False)
    return write_dataframe(updated, path)


def _append_experiment_registry(path: Path, run_record: dict[str, Any]) -> Path:
    """Append one run record to the structured experiment registry JSON."""
    if path.exists() and path.is_dir():
        raise WorkflowError(
            f"Experiment registry path must be a file path, not a directory: {path}"
        )

    if path.exists():
        registry = _load_experiment_registry_file(path)
        _validate_experiment_registry(registry, path=path)
    else:
        registry = {
            "schema_version": _EXPERIMENT_REGISTRY_SCHEMA_VERSION,
            "registry_type": "alphaforge_experiment_registry",
            "created_at": run_record["created_at"],
            "updated_at": run_record["created_at"],
            "run_count": 0,
            "commands": [],
            "runs": [],
        }

    runs = registry["runs"]
    existing_run_ids = {str(run["run_id"]) for run in runs}
    run_id = str(run_record["run_id"])
    if run_id in existing_run_ids:
        raise WorkflowError(f"Experiment registry already contains run_id {run_id}.")

    runs.append(run_record)
    registry["run_count"] = len(runs)
    registry["commands"] = sorted({str(run["command"]) for run in runs})
    registry["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    write_json(registry, path)
    return path


def _load_experiment_registry_file(path: Path) -> dict[str, Any]:
    """Load an experiment registry JSON file from disk."""
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkflowError(f"Failed to read experiment registry: {path}") from exc

    if not isinstance(registry, dict):
        raise WorkflowError(f"Experiment registry must be a JSON object: {path}")
    return registry


def _validate_experiment_registry(registry: dict[str, Any], *, path: Path) -> None:
    """Validate the small structured experiment registry schema."""
    if registry.get("schema_version") != _EXPERIMENT_REGISTRY_SCHEMA_VERSION:
        raise WorkflowError(
            "Experiment registry has unsupported schema_version: "
            f"{registry.get('schema_version')!r}."
        )

    runs = registry.get("runs")
    if not isinstance(runs, list):
        raise WorkflowError(f"Experiment registry runs must be a list: {path}")
    if not runs:
        raise WorkflowError(f"Experiment registry does not contain any runs: {path}")

    run_count = registry.get("run_count")
    if run_count != len(runs):
        raise WorkflowError(
            "Experiment registry run_count does not match runs length: "
            f"{run_count!r} != {len(runs)}."
        )

    seen_run_ids: set[str] = set()
    for index, run in enumerate(runs):
        if not isinstance(run, dict):
            raise WorkflowError(
                f"Experiment registry run at position {index} must be an object."
            )
        for key in ("run_id", "created_at", "command", "lineage", "summary", "artifacts"):
            if key not in run:
                raise WorkflowError(
                    f"Experiment registry run at position {index} is missing {key}."
                )
        run_id = run["run_id"]
        if not isinstance(run_id, str) or not run_id.strip():
            raise WorkflowError(
                f"Experiment registry run at position {index} has an invalid run_id."
            )
        if run_id in seen_run_ids:
            raise WorkflowError(
                f"Experiment registry contains duplicate run_id {run_id}."
            )
        seen_run_ids.add(run_id)


def _normalize_registry_values(value: Any) -> list[Any]:
    """Normalize candidate values into a JSON-friendly registry list."""
    if isinstance(value, list):
        return [_scalar_or_none(item) for item in value]
    if isinstance(value, tuple):
        return [_scalar_or_none(item) for item in value]
    if value is None:
        return []
    if pd.isna(value):
        return []
    return [_scalar_or_none(value)]


def _path_relative_to_root(path: Path, *, root: Path) -> str:
    """Render artifact paths relative to the experiment root when possible."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _slugify(value: str) -> str:
    """Convert free-form text into a conservative filesystem slug."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-").lower()
    return slug or "run"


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
