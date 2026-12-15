"""Capture and check the package tree identified by a run's code fingerprint."""

from __future__ import annotations

from pathlib import Path
import re
from shutil import copyfile
from typing import Any

from alphaforge.cli import experiment_fingerprints as fingerprints
from alphaforge.cli.errors import WorkflowError

SOURCE_DIR = "source/alphaforge"


def source_manifest(code: dict[str, Any]) -> dict[str, Any]:
    """Reference the existing per-file hashes, without a second mutable list of sources."""
    files = code["files"]
    if not {"__init__.py", "cli/__init__.py", "cli/verify_run.py"}.issubset(files):
        raise WorkflowError("Source snapshot requires the AlphaForge package and replay code.")
    for name in files:
        if (
            not re.fullmatch(r"(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", name)
            or "__pycache__" in name.split("/")
        ):
            raise WorkflowError(f"Unsafe source snapshot path: {name!r}.")
    if len({name.lower() for name in files}) != len(files):
        raise WorkflowError("Source snapshot contains case-insensitive filename collisions.")
    return {
        "schema_version": 1, "path": SOURCE_DIR, "code_sha256": code["sha256"],
        "file_count": len(files),
    }


def write_source_snapshot(directory: Path, metadata: dict[str, Any]) -> Path:
    """Copy only measured Python files and check the staged bytes before publication."""
    code = metadata["research_context"]["experiment_fingerprints"]["code"]
    package = fingerprints.PACKAGE_ROOT
    # pathlib skips linked subdirectories, even though Python can import through them.
    if any(path.is_symlink() and path.is_dir() for path in package.rglob("*")):
        raise WorkflowError("Cannot archive a package with linked source directories.")
    if fingerprints.source_hashes(package) != code["files"]:
        raise WorkflowError("Package sources changed during the experiment. Retry with stable files.")
    for relative in code["files"]:
        target = directory / SOURCE_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(package / relative, target)
    check_source_snapshot(directory, metadata)
    return directory / SOURCE_DIR


def check_source_snapshot(directory: Path, metadata: dict[str, Any]) -> Path | None:
    """Require the exact package tree. Never import it while checking its contents."""
    root = directory / "source"
    if "source_snapshot" not in metadata:
        if root.exists() or root.is_symlink():
            raise WorkflowError("Unexpected source directory without source_snapshot in metadata.json.")
        return None

    snapshot = metadata["source_snapshot"]
    saved = metadata.get("research_context", {}).get("experiment_fingerprints") or {}
    if (
        not isinstance(snapshot, dict) or type(snapshot.get("schema_version")) is not int
        or type(snapshot.get("file_count")) is not int or "code" not in saved
        or "input_snapshot" not in metadata or "dependency_lock" not in metadata
        or snapshot != source_manifest(saved["code"])
    ):
        raise WorkflowError("Invalid or incomplete source_snapshot in metadata.json.")

    package = directory / SOURCE_DIR
    files = saved["code"]["files"]
    expected = {package / name for name in files}
    folders = {parent for path in expected for parent in path.parents if parent.is_relative_to(root)}
    try:
        if root.is_symlink() or not root.is_dir():
            raise WorkflowError("Missing or unsafe source snapshot directory.")
        # Even an untracked .pyc or sibling module could change what Python imports.
        for path in root.rglob("*"):
            if path.is_symlink() or not (
                (path in folders and path.is_dir()) or (path in expected and path.is_file())
            ):
                raise WorkflowError(f"Unexpected or unsafe source snapshot entry: {path}.")
        actual = fingerprints.source_hashes(package)
        changed = fingerprints.differing_entries([files, actual])
        if changed:
            raise WorkflowError(f"Source snapshot differs from the code fingerprint: {changed[0]}.")
    except OSError as exc:
        raise WorkflowError(f"Cannot validate source snapshot {root}: {exc}") from exc
    return package
