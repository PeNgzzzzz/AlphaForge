"""Export and restore one complete, independently replayable research experiment."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

from alphaforge.cli.bundle_archive import read_bundle_zip, write_bundle_zip
from alphaforge.cli.experiment_snapshot import check_archive_destination, snapshot_context
from alphaforge.cli.source_snapshot import SOURCE_DIR, check_source_snapshot
from alphaforge.cli.verification_tables import WALK_FORWARD_TABLES
from alphaforge.cli.verify_run import load_saved_run, verify_run
from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.artifacts import parse_artifact_json, publish_imported_run
from alphaforge.experiments.dependency_lock import LOCK_FILE, read_dependency_lock
from alphaforge.research.metadata import restore_config_snapshot
from alphaforge.research.pipeline import active_input_roles


def _check_identity(saved: dict[str, Any]) -> None:
    """An archived identifier can become a directory name. Accept only generated run IDs."""
    if "source_snapshot" not in saved:
        raise WorkflowError("A complete bundle requires a run captured with --snapshot-source.")
    command = saved["command"]
    parameter = saved["parameter"]
    run_id = saved.get("run_id")
    created = saved.get("created_at")
    config = saved.get("config")
    suffix = f"-{command}-{parameter.replace('_', '-')}"
    if (
        parameter not in ("lookback", "short_window", "long_window")
        or not isinstance(run_id, str) or not isinstance(created, str)
        or not re.fullmatch(r"[0-9]{8}T[0-9]{12}Z" + re.escape(suffix), run_id)
        or not isinstance(config, str) or not config or config in (".", "..")
        or any(c in config for c in ("/", "\\", "\0"))
        or type(saved.get("row_count")) is not int or saved["row_count"] < 1
        or not saved["values"] or any(type(v) is not int or v < 1 for v in saved["values"])
        or len(set(saved["values"])) != len(saved["values"])
    ):
        raise WorkflowError("Invalid experiment run_id, configuration or candidate metadata.")
    datetime.strptime(created, "%Y-%m-%dT%H:%M:%SZ")


def _report_paths(saved: dict[str, Any]) -> dict[str, str]:
    """Only known outputs are portable. Never archive arbitrary files next to a run."""
    paths = {
        "metadata_path": "metadata.json", "report_path": "report.txt",
        "results_path": "results.csv", "dependency_lock_path": LOCK_FILE,
    }
    tables = saved.get("additional_tables", {})
    if saved["command"] == "sweep-signal":
        if (
            tables or not isinstance(saved.get("top_candidates"), list)
            or "best_candidate" not in saved or saved["row_count"] != len(saved["values"])
        ):
            raise WorkflowError("Invalid sweep bundle metadata.")
        return paths

    report = saved.get("walk_forward")
    charts = saved.get("chart_bundle")
    if (
        not isinstance(report, dict) or report.get("run_id") != saved["run_id"]
        or saved.get("selection_metric") not in ("cumulative_return", "sharpe_ratio", "mean_ic")
        or any(type(saved.get(k)) is not int or saved[k] < 1 for k in ("train_periods", "test_periods"))
        or saved.get("fold_count") != saved["row_count"]
        or not isinstance(report.get("cost_shocks_bps"), dict)
        or any(report.get(k) != saved[k] for k in (
            "parameter", "selection_metric", "train_periods", "test_periods", "fold_count",
        ))
        or not isinstance(saved.get("overall_summary"), dict)
        or not isinstance(tables, dict) or set(tables) != set(WALK_FORWARD_TABLES)
        or not isinstance(charts, dict) or charts.get("chart_dir") != "charts"
        or charts.get("manifest_path") != "charts/manifest.json"
        or saved.get("html_report_path") != "index.html"
    ):
        raise WorkflowError("Invalid or incomplete walk-forward bundle metadata.")
    for name in WALK_FORWARD_TABLES:
        entry = tables[name]
        if (
            not isinstance(entry, dict) or entry.get("path") != f"{name}.csv"
            or type(entry.get("row_count")) is not int or entry["row_count"] < 0
        ):
            raise WorkflowError(f"Invalid walk-forward bundle table: {name}.")
        paths[f"{name}_path"] = f"{name}.csv"
    return {**paths, "chart_manifest_path": "charts/manifest.json", "html_path": "index.html"}


def _inventory(directory: Path, saved: dict[str, Any]) -> tuple[set[str], dict[str, Path]]:
    """Bind every portable path to the original evidence, independently of the outer ZIP."""
    _check_identity(saved)
    paths = _report_paths(saved)
    read_dependency_lock(directory, saved)
    check_source_snapshot(directory, saved)
    context = snapshot_context(directory, saved)
    config = restore_config_snapshot(context["workflow_configuration"])
    inputs = saved["input_snapshot"]["files"]
    if set(active_input_roles(config)) != set(inputs):
        raise WorkflowError("Input snapshot does not cover the configured experiment.")
    code = context["experiment_fingerprints"]["code"]
    files = set(paths.values()) | set(inputs.values()) | {f"{SOURCE_DIR}/{p}" for p in code["files"]}
    paths.update(snapshot_dir="inputs", source_snapshot_dir=SOURCE_DIR)
    if "chart_manifest_path" in paths:
        files.add("charts/walk_forward_oos.png")
        paths["chart_dir"] = "charts"
    for relative in sorted(files):
        path = directory / relative
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise WorkflowError(f"Missing or unsafe experiment bundle file: {relative}.")
    if "chart_manifest_path" in paths:
        chart_manifest = directory / paths["chart_manifest_path"]
        manifest = parse_artifact_json(chart_manifest.read_text(encoding="utf-8"))
        charts = saved["chart_bundle"].get("charts")
        if (
            not isinstance(manifest, dict) or manifest.get("charts") != charts
            or not isinstance(charts, list) or len(charts) != 1 or not isinstance(charts[0], dict)
            or charts[0].get("path") != "walk_forward_oos.png"
            or charts[0].get("filename") != "walk_forward_oos.png"
        ):
            raise WorkflowError("Inconsistent walk-forward chart manifest.")
    return files, {key: directory / relative for key, relative in paths.items()}


def export_run(
    *, output: str | Path, run_dir: str | Path | None = None,
    experiment_root: str | Path | None = None, run_id: str | None = None,
) -> Path:
    """Export saved bytes only. Never substitute the current source tree or original inputs."""
    destination = Path(output)
    try:
        directory, saved, _ = load_saved_run(run_dir, experiment_root, run_id)
        if destination.resolve().is_relative_to(directory.resolve()):
            raise WorkflowError("Choose a ZIP output outside the source run.")
        files, _ = _inventory(directory, saved)
        entries: dict[str, Path | bytes] = {name: directory / name for name in files}
        # A root's absolute output location has no meaning on the receiving machine.
        saved.pop("artifact_dir", None)
        payload = json.dumps(saved, allow_nan=False, indent=2, sort_keys=True) + "\n"
        entries["metadata.json"] = payload.encode("utf-8")
        versions = saved["research_context"]["experiment_fingerprints"]
        hashes = {LOCK_FILE: saved["dependency_lock"]["sha256"]}
        for role, name in saved["input_snapshot"]["files"].items():
            hashes[name] = versions["data"]["sources"][role]["sha256"]
        for name, sha in versions["code"]["files"].items():
            hashes[f"{SOURCE_DIR}/{name}"] = sha
        write_bundle_zip(destination, entries, expected_hashes=hashes)
    except WorkflowError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise WorkflowError(f"Cannot export experiment bundle {destination}: {exc}") from exc
    return destination


def _verify_import(stage: Path) -> None:
    """Identify the failing checks while the candidate run is still private."""
    result = verify_run(run_dir=stage)
    if result["status"] == "verified":
        return
    checks = {
        **result["fingerprints"], "dependency_lock": result["dependency_lock"],
        "summary": result["summary"], **result["tables"],
    }
    failures = [name for name, check in checks.items() if check["status"] != "matched"]
    if result["configuration"] != "matched":
        failures.append("configuration")
    raise WorkflowError(
        f"Installed-code verification failed ({result['status']}, "
        f"results: {result['results_status']}). Check {', '.join(failures)}. No run imported."
    )


def import_run(
    *, input_path: str | Path, artifact_dir: str | Path | None = None,
    experiment_root: str | Path | None = None, verify: bool = False,
) -> dict[str, Path]:
    """Validate in staging. Optional replay always uses installed code, never the ZIP's sources."""
    if (experiment_root is None) == (artifact_dir is None):
        raise WorkflowError("Choose one of --artifact-dir or --experiment-root.")
    archive = Path(input_path)
    destination = Path(artifact_dir) if artifact_dir is not None else None
    parent = destination.parent if destination is not None else Path(experiment_root)
    try:
        if not archive.is_file():
            raise WorkflowError(f"Experiment bundle does not exist: {archive}.")
        if destination is not None:
            check_archive_destination(destination, archive=True)
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=parent, prefix=".alphaforge-import-") as temp:
            stage = Path(temp) / "run"
            entries = read_bundle_zip(archive, stage)
            _, saved, _ = load_saved_run(stage, None, None)
            expected, paths = _inventory(stage, saved)
            if entries != expected or "artifact_dir" in saved:
                raise WorkflowError("Unexpected files or non-portable metadata in experiment bundle.")
            if verify:
                _verify_import(stage)
            target = destination if destination is not None else parent / saved["run_id"]
            published = {key: target / path.relative_to(stage) for key, path in paths.items()}
            published["artifact_dir"] = target
            if destination is not None:
                stage.rename(target)
                return published
            return publish_imported_run(stage, parent, saved, published)
    except WorkflowError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise WorkflowError(f"Cannot import experiment bundle {archive}: {exc}") from exc
