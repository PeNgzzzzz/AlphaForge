"""Replay a saved experiment without publishing another run."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd

from alphaforge.cli.experiment_snapshot import active_configuration, snapshot_context
from alphaforge.cli.parameter_sweep import build_sweep_artifact_metadata
from alphaforge.cli.source_snapshot import check_source_snapshot
from alphaforge.cli.verification_tables import ATOL, RTOL, compare_summaries, compare_table
from alphaforge.cli.walk_forward import build_walk_forward_artifact_metadata_from_config
from alphaforge.cli.walk_forward_report import build_walk_forward_report, saved_cost_shocks
from alphaforge.common import AlphaForgeConfig, ConfigError, load_pipeline_config
from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.artifacts import (
    indexed_run_directory, load_run_index, parse_artifact_json, write_dataframe, write_json, write_text,
)
from alphaforge.experiments.dependency_lock import compare_dependency_lock, read_dependency_lock
from alphaforge.experiments.fingerprints import differing_entries, fingerprint_index_fields
from alphaforge.research import (
    ExperimentInputs,
    load_experiment_inputs,
    run_signal_parameter_sweep,
    run_walk_forward_with_details,
)
from alphaforge.research.metadata import build_config_snapshot, restore_config_snapshot
from alphaforge.research.pipeline import active_input_roles


def load_saved_run(
    run_dir: str | Path | None, experiment_root: str | Path | None, run_id: str | None,
) -> tuple[Path, dict[str, Any], pd.Series | None]:
    """Resolve one replayable experiment and cross-check its optional index entry."""
    row = None
    if run_dir is not None:
        if experiment_root is not None or run_id is not None:
            raise WorkflowError("Use --run-dir alone or --experiment-root with --run-id.")
        directory = Path(run_dir)
    else:
        if experiment_root is None or not run_id:
            raise WorkflowError("Specify --run-dir or both --experiment-root and --run-id.")
        root = Path(experiment_root)
        try:
            index = load_run_index(root)
        except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise WorkflowError(f"Cannot read {root / 'runs.csv'}: {exc}") from exc
        selected = index.loc[index["run_id"] == run_id]
        if len(selected) != 1:
            raise WorkflowError(f"Expected exactly one indexed run for {run_id}.")
        row = selected.iloc[0]
        directory = indexed_run_directory(root, row)
    path = directory / "metadata.json"
    if path.is_symlink() or not path.is_file():
        raise WorkflowError(f"Failed to read missing or unsafe {path}.")
    try:
        saved = parse_artifact_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise WorkflowError(f"Failed to read {path}: {exc}") from exc
    if not isinstance(saved, dict) or saved.get("command") not in (
        "sweep-signal", "walk-forward-signal",
    ):
        raise WorkflowError("Replay supports sweep-signal and walk-forward-signal artifacts.")
    if not isinstance(saved.get("parameter"), str) or not isinstance(saved.get("values"), list):
        raise WorkflowError("Saved experiment needs a parameter and a list of candidate values.")
    if row is not None:
        for key in ("command", "parameter", "train_periods", "test_periods", "selection_metric"):
            if key in row and key in saved and saved[key] != row[key]:
                raise WorkflowError(f"runs.csv disagrees with {path} on {key}.")
        if saved.get("run_id") != run_id or str(row["values"]) != ",".join(map(str, saved["values"])):
            raise WorkflowError(f"runs.csv disagrees with {path} on run_id or candidate values.")
    fingerprint_index_fields(saved, index_row=row)
    return directory, saved, row


def _load_config(
    context: dict[str, Any], config_path: str | Path | None, *, archived: bool,
) -> tuple[AlphaForgeConfig, str]:
    snapshot = context.get("workflow_configuration")
    if snapshot is None:
        if config_path is None:
            raise WorkflowError("Missing workflow_configuration. Supply --config for a legacy replay.")
        return load_pipeline_config(config_path), "unverified"
    if not isinstance(snapshot, dict):
        raise WorkflowError("Invalid workflow_configuration in metadata.json.")
    if config_path is not None:
        config = load_pipeline_config(config_path)
    else:
        try:
            config = restore_config_snapshot(snapshot)
        except ConfigError as exc:
            raise WorkflowError(
                f"Cannot restore saved configuration: {exc} Use --config if input files moved."
            ) from exc

    # File locations are replaceable. All recorded non-path settings must round-trip.
    actual = build_config_snapshot(config)
    if archived:
        actual = active_configuration(actual, active_input_roles(config))
    incomplete = False
    for section in sorted(snapshot.keys() | actual.keys()):
        old = snapshot.get(section)
        new = actual.get(section)
        if old == new:
            continue
        if not isinstance(old, dict) or not isinstance(new, dict):
            raise WorkflowError(f"Configuration differs from saved settings in [{section}].")
        for key, value in old.items():
            if key != "path" and (key not in new or value != new[key]):
                raise WorkflowError(f"Configuration differs from saved settings on {section}.{key}.")
        incomplete |= bool(new.keys() - old.keys())
    return config, "unverified" if incomplete else "matched"


def _replay(
    saved: dict[str, Any], inputs: ExperimentInputs,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Repeat parameter selection and execution from inputs, never from saved winners or trades."""
    config = inputs.config
    options = {"parameter_name": saved["parameter"], "values": saved["values"], "inputs": inputs}
    path = saved.get("config", "")
    if saved["command"] == "sweep-signal":
        results = run_signal_parameter_sweep(config, **options)
        metadata = build_sweep_artifact_metadata(config, config_path=path, results=results, **options)
        return metadata, {"results": results}

    options.update(
        train_periods=saved.get("train_periods"), test_periods=saved.get("test_periods"),
        selection_metric=saved.get("selection_metric"),
    )
    run = run_walk_forward_with_details(config, include_stability=True, **options)
    metadata = build_walk_forward_artifact_metadata_from_config(
        config, config_path=path, fold_results=run.fold_results,
        overall_summary=run.overall_summary, **options,
    )
    if "run_id" in saved:
        metadata["run_id"] = saved["run_id"]
    report = build_walk_forward_report(
        run.oos_daily, run.fold_results, metadata,
        positions=run.oos_positions, trades=run.oos_trades,
        candidate_folds=run.stability.candidate_folds,
        cost_shocks=saved_cost_shocks(saved, run.oos_daily),
    )
    metadata["walk_forward"] = report.summary
    tables = {
        "results": run.fold_results, "oos_daily": run.oos_daily,
        "oos_positions": run.oos_positions, "oos_trades": run.oos_trades,
        "candidate_folds": report.stability.candidate_folds,
        "parameter_stability": report.stability.by_parameter,
        "oos_attribution": report.attribution,
        "oos_cost_sensitivity": report.cost_sensitivity,
    }
    return metadata, tables


def _compare_versions(saved: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    for name, manifest in (
        ("data", "sources"), ("code", "files"), ("environment", "versions"), ("universe", None),
    ):
        original = saved.get(name, {})
        before = original.get("sha256")
        after = current[name]["sha256"]
        status = "unverified" if before is None else ("matched" if before == after else "mismatch")
        check = {"status": status, "saved": before, "current": after}
        if status == "mismatch":
            if manifest:
                check["changed"] = differing_entries([original[manifest], current[name][manifest]])
            else:
                check["changed"] = [
                    key for key in ("rules", "membership_sha256")
                    if original[key] != current[name][key]
                ]
        if name == "environment":
            check["saved_versions"] = original.get("versions")
            check["current_versions"] = current[name]["versions"]
        checks[name] = check
    return checks


def _check_tables(
    directory: Path, metadata: dict[str, Any], tables: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    manifest = metadata.get("additional_tables", {})
    if not isinstance(manifest, dict):
        raise WorkflowError("Invalid additional_tables in saved metadata.")
    checks = {}
    for name, frame in tables.items():
        path = directory / f"{name}.csv"
        entry = manifest.get(name, {})
        if (
            not isinstance(entry, dict) or entry.get("path", path.name) != path.name
            or type(entry.get("row_count", 0)) is not int or entry.get("row_count", 0) < 0
        ):
            raise WorkflowError(f"Invalid saved table reference for {name}.")
        if not path.is_file():
            # Missing evidence from an early export differs from losing a declared file.
            status = "mismatch" if name == "results" or name in manifest else "unverified"
            checks[name] = {
                "status": status, "reason": f"Missing {path.name}", "replayed_rows": len(frame),
            }
            continue
        checks[name] = compare_table(
            path, frame, command=metadata["command"], declared_rows=entry.get("row_count"),
        )
    return checks


def _status(statuses: list[str]) -> str:
    if "mismatch" in statuses:
        return "mismatch"
    return "unverified" if "unverified" in statuses else "matched"


_REPLAY_SCRIPT = """
import json, sys
from pathlib import Path
package = Path(sys.argv[1])
sys.path.insert(0, str(package.parent))
from alphaforge.cli.verify_run import verify_run
if Path(verify_run.__code__.co_filename).resolve() != package / "cli/verify_run.py":
    raise SystemExit("Python did not load the archived verifier.")
try:
    report = verify_run(**json.load(sys.stdin))
except ValueError as exc:
    raise SystemExit(str(exc))
print(json.dumps(report, allow_nan=False))
"""


def _replay_from_source(package: Path, **options: Any) -> dict[str, Any]:
    """Run trusted code in a fresh interpreter. Isolated mode is not a security sandbox."""
    try:
        process = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _REPLAY_SCRIPT, str(package.resolve())],
            input=json.dumps(options, default=str), capture_output=True, text=True,
        )
        if process.returncode:
            detail = process.stderr.strip().splitlines()
            reason = detail[-1] if detail else f"exit code {process.returncode}"
            raise WorkflowError(f"Snapshot source replay failed: {reason}")
        result = json.loads(process.stdout)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise WorkflowError(f"Cannot run the snapshot verifier: {exc}") from exc
    if not isinstance(result, dict) or result.get("code_source") != "snapshot":
        raise WorkflowError("The verifier did not use the archived package.")
    return result


def verify_run(
    *,
    run_dir: str | Path | None = None,
    experiment_root: str | Path | None = None,
    run_id: str | None = None,
    config_path: str | Path | None = None,
    artifact_dir: str | Path | None = None,
    use_snapshot_source: bool = False,
) -> dict[str, Any]:
    """Rerun a stored command and report output equality independently of input identity."""
    directory, saved, index_row = load_saved_run(run_dir, experiment_root, run_id)
    destination = Path(artifact_dir) if artifact_dir is not None else None
    if destination is not None:
        if destination.resolve().is_relative_to(directory.resolve()):
            raise WorkflowError("Choose a verification directory outside the source run.")
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise WorkflowError("Choose a new or empty verification directory.")

    lock = read_dependency_lock(directory, saved)
    context = snapshot_context(directory, saved)
    package = check_source_snapshot(directory, saved)
    if use_snapshot_source:
        if package is None:
            raise WorkflowError("No source snapshot. Capture a run with --snapshot-source first.")
        return _replay_from_source(
            package, run_dir=run_dir, experiment_root=experiment_root, run_id=run_id,
            config_path=config_path, artifact_dir=artifact_dir,
        )
    lock_check = compare_dependency_lock(lock) if lock is not None else None
    source = "config" if config_path is not None else (
        "snapshot" if "input_snapshot" in saved else "saved_paths"
    )
    config, config_status = _load_config(context, config_path, archived="input_snapshot" in saved)
    try:
        inputs = load_experiment_inputs(config)
    except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise WorkflowError(f"Cannot read replay inputs: {exc}") from exc
    versions = _compare_versions(context.get("experiment_fingerprints") or {}, inputs.fingerprints)
    if source == "snapshot" and versions["data"]["status"] != "matched":
        raise WorkflowError("Input snapshot no longer matches the archived data fingerprint.")
    metadata, tables = _replay(saved, inputs)
    checks = _check_tables(directory, saved, tables)
    summary = compare_summaries(saved, metadata, index_row=index_row)
    results_status = _status([summary["status"], *(check["status"] for check in checks.values())])
    statuses = [config_status, results_status, *(item["status"] for item in versions.values())]
    if lock_check is not None:
        statuses.append(lock_check["status"])
    status = _status(statuses)
    result = {
        "command": "verify-run", "run_id": saved.get("run_id"), "source": str(directory),
        "source_command": saved["command"], "input_source": source,
        "code_source": (
            "snapshot" if package and Path(__file__).resolve().parents[1] == package.resolve()
            else "installed"
        ),
        "parameters": {
            key: metadata[key] for key in (
                "parameter", "values", "train_periods", "test_periods", "selection_metric",
            ) if key in metadata
        },
        "status": "verified" if status == "matched" else status,
        "configuration": config_status, "fingerprints": versions, "results_status": results_status,
        "rtol": RTOL, "atol": ATOL, "summary": summary, "tables": checks,
    }
    if "input_snapshot" in saved:
        result["input_snapshot"] = {"status": "matched", "files": saved["input_snapshot"]["files"]}
    if package is not None:
        result["source_snapshot"] = {"status": "matched", **saved["source_snapshot"]}
    if lock_check is not None:
        result["dependency_lock"] = lock_check
    if "overall_summary" in metadata:
        result["parameters"]["cost_shocks_bps"] = metadata["walk_forward"]["cost_shocks_bps"]
        original = saved.get("overall_summary")
        result["cumulative_return"] = {
            "saved": original.get("cumulative_return") if isinstance(original, dict) else None,
            "replayed": metadata["overall_summary"]["cumulative_return"],
        }
    if destination is not None:
        for name, frame in tables.items():
            write_dataframe(frame, destination / "replay" / f"{name}.csv")
        write_text(format_verification_report(result), destination / "report.txt")
        write_json(result, destination / "verification.json")
    return result


def format_verification_report(result: dict[str, Any]) -> str:
    """Keep component failures visible when a drifted installation reproduces the same output."""
    lines = [
        f"Verification: {result['status']}",
        f"Source: {result['source_command']}  {result['source']}",
        f"Configuration: {result['configuration']}",
        f"Input source: {result['input_source']}",
        f"Code source: {result['code_source']}",
    ]
    if "input_snapshot" in result:
        lines.append(f"Input snapshot: matched  ({len(result['input_snapshot']['files'])} files)")
    if "source_snapshot" in result:
        lines.append(f"Source snapshot: matched  ({result['source_snapshot']['file_count']} files)")
    if "dependency_lock" in result:
        lock = result["dependency_lock"]
        lines.append(f"Dependency lock: {lock['status']}  ({lock['package_count']} packages)")
        for name, versions in lock["changed"].items():
            current = versions["current"] or "not installed"
            lines.append(f"    {name}: saved={versions['saved']}  current={current}")
    for name, check in result["fingerprints"].items():
        changed = check.get("changed", [])
        details = ", ".join(changed[:5])
        if len(changed) > 5:
            details += f" (+{len(changed) - 5} more)"
        lines.append(f"  {name}: {check['status']}  {details}".rstrip())
        if name == "environment":
            for key in changed:
                before = check["saved_versions"].get(key, "N/A")
                after = check["current_versions"].get(key, "N/A")
                lines.append(f"    {key}: saved={before}  current={after}")
    lines.append(f"Results: {result['results_status']}  (rtol={RTOL:g}, atol={ATOL:g})")
    if "cumulative_return" in result:
        returns = result["cumulative_return"]
        lines.append(
            f"  OOS cumulative return: saved={returns['saved']}  replayed={returns['replayed']}"
        )
    summary = result["summary"]
    fields = summary["different_fields"] + summary["missing_fields"]
    lines.append(f"  Summary: {summary['status']}  {', '.join(fields)}".rstrip())
    for name, check in result["tables"].items():
        rows = f"saved={check.get('saved_rows', 'N/A')}  replayed={check['replayed_rows']}"
        lines.append(f"  {name}.csv: {check['status']}  {rows}")
        if "reason" in check:
            lines.append(f"    {check['reason']}")
            for field in ("missing_keys", "extra_keys", "missing_columns", "extra_columns"):
                if check.get(field):
                    lines.append(f"    {field}: {', '.join(check[field])}")
        if check.get("different_cells"):
            fields = ", ".join(check["columns"])
            lines.append(f"    {check['different_cells']} differing cells in {fields}")
        for example in check.get("examples", []):
            lines.append(
                f"    {example['key']} {example['column']}  "
                f"saved={example['saved']}  replayed={example['replayed']}"
            )
    if result["source_command"] == "sweep-signal":
        lines.append("Sweep verification covers candidates only. No position or trade ledgers.")
    return "\n".join(lines)
