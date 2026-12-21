"""Exact pip pins for the active runtime dependencies of one experiment."""

from __future__ import annotations

import hashlib
from importlib import metadata as package_metadata
from pathlib import Path
import re
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.fingerprints import CORE_DEPENDENCIES


LOCK_FILE = "requirements.lock"


def _core_versions(environment: dict[str, str]) -> dict[str, str]:
    names = (*CORE_DEPENDENCIES, "tomli") if "tomli" in environment else CORE_DEPENDENCIES
    return {name: environment[name] for name in names}


def runtime_packages(environment: dict[str, str]) -> dict[str, str]:
    """Follow installed Requires-Dist edges for this interpreter, without resolving new releases."""
    core = _core_versions(environment)
    pending = [Requirement(name) for name in (*core, "packaging")]
    visited = set()
    packages = {}
    while pending:
        requirement = pending.pop()
        name = canonicalize_name(requirement.name)
        if requirement.url or name == "alphaforge":
            raise WorkflowError(f"Cannot lock a direct reference or project source for {name}.")
        try:
            if name not in packages:
                packages[name] = package_metadata.version(name)
            version = packages[name]
            if not requirement.specifier.contains(Version(version), prereleases=True):
                raise WorkflowError(f"Installed {name}=={version} violates {requirement.specifier}.")
            # A second parent can request extras not seen on the first path to this package.
            for extra in sorted({"", *requirement.extras}):
                if (name, extra) in visited:
                    continue
                visited.add((name, extra))
                for entry in package_metadata.requires(name) or ():
                    child = Requirement(entry)
                    if child.marker is None or child.marker.evaluate({"extra": extra}):
                        pending.append(child)
        except package_metadata.PackageNotFoundError as exc:
            raise WorkflowError(f"Cannot lock missing runtime package {name}.") from exc
        except (InvalidRequirement, InvalidVersion) as exc:
            raise WorkflowError(f"Invalid installed dependency metadata for {name}.") from exc
    if any(packages[name] != version for name, version in core.items()):
        raise WorkflowError("Runtime versions changed while capturing the dependency lock.")
    return dict(sorted(packages.items()))


def lock_bytes(packages: dict[str, str]) -> bytes:
    """Accept only canonical package names and literal versions, never pip options or URLs."""
    lines = []
    for name, version in sorted(packages.items()):
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or not isinstance(version, str):
            raise WorkflowError("Invalid dependency lock entry.")
        try:
            valid = str(Version(version)) == version
        except InvalidVersion:
            valid = False
        if not valid:
            raise WorkflowError(f"Invalid dependency lock version for {name}.")
        lines.append(f"{name}=={version}\n")
    return "".join(lines).encode("ascii")


def build_dependency_lock(environment: dict[str, str]) -> dict[str, Any]:
    """Record the exact bytes expected beside the experiment metadata."""
    packages = runtime_packages(environment)
    return {
        "schema_version": 1, "path": LOCK_FILE, "packages": packages,
        "sha256": hashlib.sha256(lock_bytes(packages)).hexdigest(),
    }


def read_dependency_lock(directory: Path, metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Validate the saved lock offline, independently of what is installed today."""
    path = directory / LOCK_FILE
    lock = metadata.get("dependency_lock")
    if "dependency_lock" not in metadata:
        if "input_snapshot" in metadata or path.exists() or path.is_symlink():
            raise WorkflowError("Missing dependency_lock in metadata.json.")
        return None
    if (
        not isinstance(lock, dict) or type(lock.get("schema_version")) is not int
        or lock["schema_version"] != 1 or lock.get("path") != LOCK_FILE
        or not isinstance(lock.get("packages"), dict)
    ):
        raise WorkflowError("Invalid dependency_lock in metadata.json.")
    versions = metadata.get("research_context", {}).get("experiment_fingerprints") or {}
    environment = versions.get("environment", {}).get("versions")
    packages = lock["packages"]
    if (
        not environment or "packaging" not in packages
        or any(packages.get(k) != v for k, v in _core_versions(environment).items())
    ):
        raise WorkflowError("Dependency lock conflicts with the saved environment.")
    expected = lock_bytes(packages)
    if hashlib.sha256(expected).hexdigest() != lock.get("sha256"):
        raise WorkflowError("Dependency lock SHA-256 disagrees with the saved package versions.")
    try:
        if (
            path.is_symlink() or not path.is_file()
            or path.stat().st_size != len(expected) or path.read_bytes() != expected
        ):
            raise WorkflowError(f"Missing or modified {LOCK_FILE} in {directory}.")
    except OSError as exc:
        raise WorkflowError(f"Cannot read {path}: {exc}") from exc
    return lock


def compare_dependency_lock(lock: dict[str, Any]) -> dict[str, Any]:
    """Check pinned packages only. An unrelated local installation is immaterial."""
    changed = {}
    for name, saved in lock["packages"].items():
        try:
            current = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            current = None
        if saved != current:
            changed[name] = {"saved": saved, "current": current}
    return {
        "status": "mismatch" if changed else "matched", "sha256": lock["sha256"],
        "package_count": len(lock["packages"]), "changed": changed,
    }
