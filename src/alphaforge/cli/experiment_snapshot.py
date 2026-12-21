"""Opt-in experiment archives and validation of their run-relative input paths."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any, Callable, Collection, Mapping

import pandas as pd

from alphaforge.cli.source_snapshot import source_manifest, write_source_snapshot
from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.artifacts import (
    with_run_identity, write_artifact_bundle, write_indexed_artifact_bundle,
)
from alphaforge.experiments.dependency_lock import LOCK_FILE, lock_bytes
from alphaforge.experiments.fingerprints import check_input_copy
from alphaforge.research.pipeline import ExperimentInputs

BundleWriter = Callable[..., dict[str, Path]]


def check_archive_destination(directory: Path, *, archive: bool) -> None:
    """Do not mix an archived run with a later execution in the same directory."""
    try:
        if not archive:
            if (directory / LOCK_FILE).exists():
                raise WorkflowError("Choose a separate output directory to preserve the archived run.")
            return
        occupied = directory.exists() and (not directory.is_dir() or any(directory.iterdir()))
        if directory.is_symlink() or occupied:
            raise WorkflowError("Choose a new or empty directory for the experiment archive.")
    except OSError as exc:
        raise WorkflowError(f"Cannot inspect experiment output {directory}: {exc}") from exc


def active_configuration(
    settings: dict[str, Any], roles: Collection[str],
) -> dict[str, Any]:
    """Omit configured reference files that the experiment never opened."""
    return {
        key: value for key, value in settings.items()
        if not isinstance(value, dict) or "path" not in value or key in roles
    }


def _archive_metadata(
    metadata: dict[str, Any], inputs: ExperimentInputs, *, snapshot_inputs: bool,
) -> dict[str, Any]:
    context = metadata["research_context"]
    if context["experiment_fingerprints"] != inputs.fingerprints:
        raise WorkflowError("The archive must use the same inputs as the experiment.")
    enriched = {**metadata, "dependency_lock": inputs.dependency_lock}
    if not snapshot_inputs:
        return enriched

    data = inputs.fingerprints["data"]
    configuration = active_configuration(context["workflow_configuration"], data["sources"])
    files = {}
    for role in data["sources"]:
        suffix = getattr(inputs.config, role).path.suffix.lower()
        files[role] = f"inputs/{role}{suffix}"
        configuration[role] = {**configuration[role], "path": files[role]}
    enriched["config"] = Path(metadata["config"]).name
    enriched["research_context"] = {**context, "workflow_configuration": configuration}
    enriched["input_snapshot"] = {
        "schema_version": 1, "data_sha256": data["sha256"], "files": files,
    }
    return enriched


def _write_archive(
    artifact_dir: str | Path, *, inputs: ExperimentInputs, writer: BundleWriter,
    metadata: dict[str, Any], **options: Any,
) -> dict[str, Path]:
    """Stage the whole run beside its destination before an index can refer to it."""
    target = Path(artifact_dir)
    check_archive_destination(target, archive=True)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".alphaforge-") as temp:
            stage = Path(temp)
            lock = metadata["dependency_lock"]
            (stage / LOCK_FILE).write_bytes(lock_bytes(lock["packages"]))
            if "input_snapshot" in metadata:
                (stage / "inputs").mkdir()
                for role, relative in metadata["input_snapshot"]["files"].items():
                    copyfile(getattr(inputs.config, role).path, stage / relative)
                    check_input_copy(stage / relative, inputs.fingerprints["data"]["sources"][role])

            if "source_snapshot" in metadata:
                source_dir = write_source_snapshot(stage, metadata)
            paths = writer(stage, metadata=metadata, **options)
            paths["dependency_lock_path"] = stage / LOCK_FILE
            if "input_snapshot" in metadata:
                paths["snapshot_dir"] = stage / "inputs"
            if "source_snapshot" in metadata:
                paths["source_snapshot_dir"] = source_dir
            published = {key: target / path.relative_to(stage) for key, path in paths.items()}
            stage.rename(target)
            return published
    except OSError as exc:
        raise WorkflowError(f"Failed to archive experiment in {target}: {exc}") from exc


def write_experiment_bundle(
    artifact_dir: str | Path | None, *, experiment_root: str | Path | None,
    inputs: ExperimentInputs, snapshot_inputs: bool, results: pd.DataFrame,
    report_text: str, metadata: dict[str, Any],
    snapshot_source: bool = False,
    additional_tables: Mapping[str, pd.DataFrame] | None = None,
    bundle_writer: BundleWriter = write_artifact_bundle,
) -> dict[str, Path]:
    """Use the same archive policy for both sweep and walk-forward writers."""
    if (artifact_dir is None) == (experiment_root is None):
        raise WorkflowError("Choose one of --artifact-dir or --experiment-root.")
    if artifact_dir is not None and inputs.dependency_lock is None:
        check_archive_destination(Path(artifact_dir), archive=False)
    if inputs.dependency_lock is not None:
        metadata = _archive_metadata(
            metadata, inputs, snapshot_inputs=snapshot_inputs or snapshot_source,
        )
        if snapshot_source:
            metadata["source_snapshot"] = source_manifest(inputs.fingerprints["code"])
            if experiment_root is None:
                metadata = with_run_identity(metadata["command"], metadata)
        bundle_writer = partial(_write_archive, inputs=inputs, writer=bundle_writer)
    elif snapshot_inputs or snapshot_source:
        raise WorkflowError("Input snapshots require a dependency lock captured with the inputs.")

    options = {
        "results": results, "metadata": metadata, "report_text": report_text,
        "additional_tables": additional_tables,
    }
    if experiment_root is not None:
        return write_indexed_artifact_bundle(
            experiment_root, command_name=metadata["command"], bundle_writer=bundle_writer, **options,
        )
    return bundle_writer(artifact_dir, **options)


def snapshot_context(directory: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Resolve only verified local copies. Never fall back to the original workstation."""
    context = metadata.get("research_context", {})
    if "input_snapshot" not in metadata:
        if "dependency_lock" in metadata and (directory / "inputs").exists():
            raise WorkflowError("Unexpected inputs directory without input_snapshot in metadata.json.")
        return context
    snapshot = metadata["input_snapshot"]
    data = (context.get("experiment_fingerprints") or {}).get("data")
    settings = context.get("workflow_configuration")
    if (
        not isinstance(snapshot, dict) or type(snapshot.get("schema_version")) is not int
        or snapshot["schema_version"] != 1 or not data or not isinstance(settings, dict)
        or snapshot.get("data_sha256") != data["sha256"]
        or not isinstance(snapshot.get("files"), dict)
        or snapshot["files"].keys() != data["sources"].keys()
    ):
        raise WorkflowError("Invalid or incomplete input_snapshot in metadata.json.")
    files = snapshot["files"]
    configured = {
        key for key, value in settings.items() if isinstance(value, dict) and "path" in value
    }
    if files.keys() != configured or (directory / "inputs").is_symlink():
        raise WorkflowError("Unsafe input snapshot directory or inconsistent configuration paths.")
    resolved = dict(settings)
    for role, relative in files.items():
        if (
            not re.fullmatch(r"[a-z][a-z_]*", role)
            or relative not in (f"inputs/{role}.csv", f"inputs/{role}.parquet")
            or settings[role]["path"] != relative
        ):
            raise WorkflowError(f"Invalid input snapshot path for {role}.")
        path = directory / relative
        check_input_copy(path, data["sources"][role])
        resolved[role] = {**settings[role], "path": str(path.resolve())}
    return {**context, "workflow_configuration": resolved}
