"""Content identities for a run's inputs, Python sources, runtime and eligible universe."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from importlib import metadata as package_metadata
import json
from pathlib import Path
import platform
import re
import subprocess
from typing import Any, Iterable

import pandas as pd

from alphaforge import __version__
from alphaforge.common.errors import WorkflowError
from alphaforge.common import AlphaForgeConfig

SCHEMA_VERSION = 2
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
# Keep the v2 environment comparable with runs saved before optional dependency locks.
CORE_DEPENDENCIES = ("numpy", "pandas", "pyarrow", "matplotlib")
_RUNTIME_FIELDS = ("python", "implementation", "system", "machine", *CORE_DEPENDENCIES)


def digest(value: Any) -> str:
    """Hash an ordered sequence or a key-sorted mapping without path or formatting noise."""
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise WorkflowError("Cannot fingerprint invalid or non-finite values.") from exc
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def table_digest(frame: pd.DataFrame) -> str:
    """Hash a frozen study table using its original row order and CSV date format."""
    csv = frame.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def _file_digest(path: Path) -> str:
    checksum = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
    except OSError as exc:
        raise WorkflowError(f"Cannot fingerprint {path}: {exc}") from exc
    return checksum.hexdigest()


def check_input_copy(path: Path, source: dict[str, Any]) -> None:
    """Never treat a missing, redirected or modified archive file as the observed input."""
    try:
        if path.is_symlink() or not path.is_file():
            raise WorkflowError(f"Missing or unsafe input snapshot file: {path}")
        if path.stat().st_size != source["size_bytes"] or _file_digest(path) != source["sha256"]:
            raise WorkflowError(f"Input snapshot differs from the original fingerprint: {path}")
    except OSError as exc:
        raise WorkflowError(f"Cannot validate input snapshot {path}: {exc}") from exc


def _stamp(path: Path) -> tuple[int, ...]:
    """Only used to detect changes while reading. These values never enter the identity."""
    try:
        info = path.stat()
    except OSError as exc:
        raise WorkflowError(f"Cannot inspect experiment input {path}: {exc}") from exc
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def input_roles(config: AlphaForgeConfig, references: Iterable[str]) -> list[str]:
    """Include inputs used only in price adjustment or performance reporting."""
    roles = ["data", *references]
    if config.data.price_adjustment != "raw":
        roles.append("corporate_actions")
    if config.benchmark is not None:
        roles.append("benchmark")
    return roles


def input_stamps(config: AlphaForgeConfig, references: Iterable[str]) -> dict[str, tuple[int, ...]]:
    """Observe the exact loader plan before any data is read."""
    stamps = {}
    for role in input_roles(config, references):
        section = getattr(config, role)
        if section is None:
            raise WorkflowError(f"The config does not include a [{role}] section.")
        stamps[role] = _stamp(section.path)
    return stamps


def _data_version(config: AlphaForgeConfig, stamps: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    sources = {}
    for role, before in stamps.items():
        section = getattr(config, role)
        # Column mapping and price adjustment affect the interpretation of the bytes.
        # A display name, a filesystem location and a rolling window do not.
        options = {
            key: value for key, value in asdict(section).items()
            if key.endswith("_column") or key == "price_adjustment"
        }
        sources[role] = {
            "sha256": _file_digest(section.path),
            "size_bytes": before[2],
            "options": options,
        }
        if before != _stamp(section.path):
            raise WorkflowError(
                f"Experiment input {role} changed while loading. Retry with stable files."
            )
    return {"sha256": digest(sources), "sources": sources}


def _git_revision(package: Path) -> tuple[str | None, bool | None]:
    """Git is optional. Never use an enclosing checkout when running from an installed wheel."""
    root = package.parent.parent
    if package != root / "src" / "alphaforge" or not (root / ".git").exists():
        return None, None

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "--verify", "HEAD")
        changes = git(
            "status", "--porcelain", "--untracked-files=all", "--", ":(glob)src/alphaforge/**/*.py"
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None, None
    return commit, bool(changes)


def source_hashes(package: Path) -> dict[str, str]:
    """Use the same inventory and byte digests for live code and archived Python sources."""
    files = {}
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        if "__pycache__" in relative.parts or path.is_dir():
            continue
        if path.is_symlink() or not path.is_file():
            raise WorkflowError(f"Cannot fingerprint missing or non-regular source file {path}.")
        files[relative.as_posix()] = _file_digest(path)
    if not files:
        raise WorkflowError("Cannot fingerprint AlphaForge without Python source files.")
    return files


def code_version() -> dict[str, Any]:
    """Identify the package's working files even with local edits or no Git checkout."""
    files = source_hashes(PACKAGE_ROOT)
    commit, dirty = _git_revision(PACKAGE_ROOT)
    return {
        "sha256": digest(files),
        "files": files,
        "package_version": __version__,
        "git_commit": commit,
        "git_dirty": dirty,
    }


def environment_version() -> dict[str, Any]:
    """Record the interpreter and core packages without hostnames or local paths."""
    versions = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
    }
    for name in CORE_DEPENDENCIES:
        try:
            versions[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError as exc:
            raise WorkflowError(f"Cannot determine installed version of {name}.") from exc
    if not all(versions.values()):
        raise WorkflowError("Cannot determine the Python runtime or platform.")
    return {"sha256": digest(versions), "versions": versions}


def _universe_rules(config: AlphaForgeConfig) -> dict[str, Any]:
    if config.universe is None:
        return {}
    rules = asdict(config.universe)
    rules["required_membership_indexes"] = sorted(rules["required_membership_indexes"])
    for measure in ("average_volume", "average_dollar_volume"):
        window = f"{measure}_window"
        if rules[f"min_{measure}"] is None:
            rules.pop(window)
        elif rules[window] is None:
            rules[window] = config.dataset.average_volume_window
    return rules


def universe_version(config: AlphaForgeConfig, dataset: pd.DataFrame) -> dict[str, Any]:
    """Count eligibility before signal warm-up, portfolio construction or execution."""
    eligible = dataset[["date", "symbol"]]
    if "is_universe_eligible" in dataset:
        eligible = eligible.loc[dataset["is_universe_eligible"].fillna(False).astype(bool)]
    # Preserve even dates with zero eligible names. Row order in the panel is irrelevant.
    groups = eligible.groupby("date", sort=False)["symbol"].agg(sorted)
    dates = dataset["date"].drop_duplicates().sort_values()
    members = hashlib.sha256()
    for date in dates:
        record = [date.date().isoformat(), groups.get(date, [])]
        members.update(json.dumps(record, separators=(",", ":")).encode("utf-8") + b"\n")
    details = {
        "rules": _universe_rules(config),
        "membership_sha256": members.hexdigest(),
        "date_count": len(dates),
        "eligible_rows": len(eligible),
        "eligible_symbols": int(eligible["symbol"].nunique()),
    }
    return {"sha256": digest(details), **details}


def experiment_fingerprints(
    config: AlphaForgeConfig, dataset: pd.DataFrame, stamps: dict[str, tuple[int, ...]],
) -> dict[str, Any]:
    """Capture identities alongside the dataset, before evaluating any candidate."""
    return {
        "schema_version": SCHEMA_VERSION,
        "data": _data_version(config, stamps),
        "code": code_version(),
        "environment": environment_version(),
        "universe": universe_version(config, dataset),
    }


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validated_fingerprints(metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Validate the saved manifests offline. Never reconstruct an old run from today's inputs."""
    context = metadata.get("research_context", metadata)
    if not isinstance(context, dict):
        raise WorkflowError("Invalid experiment research_context.")
    saved = context.get("experiment_fingerprints")
    if saved is None:
        return None
    if (
        not isinstance(saved, dict)
        or type(saved.get("schema_version")) is not int
        or saved["schema_version"] not in (1, SCHEMA_VERSION)
    ):
        raise WorkflowError("Unsupported experiment fingerprint schema_version.")
    for name in ("data", "code", "universe"):
        section = saved.get(name)
        if not isinstance(section, dict) or not _is_sha256(section.get("sha256")):
            raise WorkflowError(f"Invalid {name} fingerprint in metadata.json.")
    if saved["schema_version"] == 1:
        if "environment" in saved:
            raise WorkflowError("Unexpected environment fingerprint in schema version 1.")
    else:
        environment = saved.get("environment")
        versions = environment.get("versions") if isinstance(environment, dict) else None
        if (
            not isinstance(versions, dict)
            or not set(_RUNTIME_FIELDS).issubset(versions)
            or not all(isinstance(v, str) and v.strip() for v in versions.values())
            or environment.get("sha256") != digest(versions)
        ):
            raise WorkflowError("Invalid experiment environment fingerprint or version manifest.")
    sources = saved["data"].get("sources")
    files = saved["code"].get("files")
    universe = saved["universe"]
    if not isinstance(sources, dict) or "data" not in sources or not all(
        isinstance(entry, dict) and _is_sha256(entry.get("sha256"))
        and isinstance(entry.get("options"), dict)
        and type(entry.get("size_bytes")) is int and entry["size_bytes"] >= 0
        for entry in sources.values()
    ):
        raise WorkflowError("Invalid experiment data source manifest.")
    if not isinstance(files, dict) or not files or not all(_is_sha256(v) for v in files.values()):
        raise WorkflowError("Invalid experiment code file manifest.")
    commit = saved["code"].get("git_commit")
    dirty = saved["code"].get("git_dirty")
    if commit is not None and (
        not isinstance(commit, str) or not re.fullmatch("[0-9a-f]{40}([0-9a-f]{24})?", commit)
    ):
        raise WorkflowError("Invalid git_commit in experiment metadata.")
    if dirty is not None and not isinstance(dirty, bool):
        raise WorkflowError("Invalid git_dirty in experiment metadata.")
    if (
        not _is_sha256(universe.get("membership_sha256"))
        or not isinstance(universe.get("rules"), dict)
        or not all(type(universe.get(k)) is int and universe[k] >= 0
                   for k in ("eligible_rows", "eligible_symbols", "date_count"))
    ):
        raise WorkflowError("Invalid experiment universe manifest.")
    details = {key: value for key, value in universe.items() if key != "sha256"}
    for name, payload in (("data", sources), ("code", files), ("universe", details)):
        if saved[name]["sha256"] != digest(payload):
            raise WorkflowError(f"Saved {name} fingerprint disagrees with its manifest.")
    return saved


def fingerprint_index_fields(
    metadata: dict[str, Any], *, index_row: pd.Series | None = None,
) -> dict[str, Any]:
    """Project compact identifiers and check any recorded index entries against the manifest."""
    if index_row is not None:
        for key, entry in (
            ("dependency_lock_path", "dependency_lock"), ("snapshot_dir", "input_snapshot"),
            ("dependency_lock_sha256", "dependency_lock"),
            ("source_snapshot_dir", "source_snapshot"),
        ):
            if pd.notna(index_row.get(key)) != (entry in metadata):
                raise WorkflowError(f"runs.csv disagrees with metadata.json on {key}.")
    saved = _validated_fingerprints(metadata)
    if saved is None:
        return {}
    fields = {
        "fingerprint_schema_version": saved["schema_version"],
        "data_sha256": saved["data"]["sha256"],
        "code_sha256": saved["code"]["sha256"],
        "environment_sha256": saved.get("environment", {}).get("sha256"),
        "universe_sha256": saved["universe"]["sha256"],
        "git_commit": saved["code"].get("git_commit"),
        "git_dirty": saved["code"].get("git_dirty"),
    }
    if "dependency_lock" in metadata:
        lock = metadata["dependency_lock"]
        if not isinstance(lock, dict) or not _is_sha256(lock.get("sha256")):
            raise WorkflowError("Invalid dependency_lock SHA-256 in metadata.json.")
        fields["dependency_lock_sha256"] = lock["sha256"]
    if index_row is not None:
        for column, expected in fields.items():
            recorded = index_row.get(column)
            if pd.notna(recorded) and recorded != expected:
                raise WorkflowError(
                    f"runs.csv disagrees with metadata.json on {column} for {index_row['run_id']}."
                )
    return fields


def comparison_fingerprints(metadata: dict[str, Any], index_row: pd.Series) -> dict[str, Any]:
    """Keep full hashes in CSV, including separate rule and daily membership identities."""
    fields = fingerprint_index_fields(metadata, index_row=index_row)
    if not fields:
        return {
            "fingerprint_status": "unavailable",
            "data_sha256": None,
            "code_sha256": None,
            "environment_sha256": None,
            "universe_sha256": None,
        }
    saved = metadata.get("research_context", metadata)["experiment_fingerprints"]
    universe = saved["universe"]
    return {
        "fingerprint_status": "available" if "environment" in saved else "partial",
        **fields,
        "environment_versions": (
            json.dumps(saved["environment"]["versions"], sort_keys=True)
            if "environment" in saved else None
        ),
        "data_sources": json.dumps(saved["data"]["sources"], sort_keys=True),
        "code_file_count": len(saved["code"]["files"]),
        "_code_files": saved["code"]["files"],
        "package_version": saved["code"].get("package_version"),
        "universe_rules_sha256": digest(universe["rules"]),
        "universe_membership_sha256": universe["membership_sha256"],
        "universe_date_count": universe["date_count"],
        "universe_eligible_rows": universe["eligible_rows"],
        "universe_eligible_symbols": universe["eligible_symbols"],
    }


def differing_entries(manifests: list[dict[str, Any]]) -> list[str]:
    """Include added and removed entries as well as modified ones."""
    if len(manifests) < 2:
        return []
    names = set().union(*manifests)
    return sorted(
        name for name in names
        if any(item.get(name) != manifests[0].get(name) for item in manifests[1:])
    )
