"""Deterministic ZIP transport for one AlphaForge run. No interpreter or package installation."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
from zlib import error as ZlibError

from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError

_MAX_FILES = 4096
_MAX_BYTES = 4 * 1024**3
_MAX_JSON = 8 * 1024**2
_FORMAT = "alphaforge.run"
_MANIFEST = "manifest.json"


def _check_names(names: list[str]) -> None:
    """Keep path semantics identical on Windows, macOS and Linux before writing any files."""
    if len(names) > _MAX_FILES or len({name.lower() for name in names}) != len(names):
        raise WorkflowError("Too many or duplicate experiment bundle entries.")
    for name in names:
        if len(name) > 240 or not name.startswith("run/"):
            raise WorkflowError(f"Unsafe experiment bundle path: {name!r}.")
        for part in name.split("/"):
            if (
                not re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)?", part)
                or re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", part.split(".")[0], re.I)
            ):
                raise WorkflowError(f"Unsafe experiment bundle path: {name!r}.")


def _check_size(name: str, size: int, total: int) -> None:
    if total > _MAX_BYTES or (name.endswith(".json") and size > _MAX_JSON):
        raise WorkflowError(f"Experiment bundle size limit exceeded at {name}.")


def _transfer(source: BinaryIO, target: BinaryIO, name: str, total: int) -> dict[str, Any]:
    checksum = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        size += len(chunk)
        _check_size(name, size, total + size)
        target.write(chunk)
        checksum.update(chunk)
    return {"size_bytes": size, "sha256": checksum.hexdigest()}


def _member(name: str, size: int) -> ZipInfo:
    # Fixed timestamps and modes keep local file metadata out of the ZIP.
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    info.file_size = size
    return info


def write_bundle_zip(
    output: Path, files: dict[str, Path | bytes], *, expected_hashes: dict[str, str],
) -> None:
    """Stream files into a new archive, publishing the completed ZIP without overwriting."""
    _check_names([f"run/{name}" for name in files])
    if output.exists() or output.is_symlink():
        raise WorkflowError(f"Experiment bundle output already exists: {output}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".alphaforge-export-") as temp:
        staged = Path(temp) / "bundle.zip"
        entries = {}
        total = 0
        with ZipFile(staged, "x") as archive:
            for name, item in sorted(files.items()):
                size = len(item) if isinstance(item, bytes) else item.stat().st_size
                _check_size(name, size, total + size)
                info = _member(f"run/{name}", size)
                with BytesIO(item) if isinstance(item, bytes) else item.open("rb") as source:
                    with archive.open(info, "w") as target:
                        entry = _transfer(source, target, name, total)
                # Hash the bytes actually compressed, even if the run passed preflight.
                if entry["size_bytes"] != size or (
                    name in expected_hashes and entry["sha256"] != expected_hashes[name]
                ):
                    raise WorkflowError(f"File changed during export: {name}.")
                entries[name] = entry
                total += size
            manifest = {"format": _FORMAT, "schema_version": 1, "files": entries}
            payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
            _check_size(_MANIFEST, len(payload), total + len(payload))
            archive.writestr(_member(_MANIFEST, len(payload)), payload)
        output.hardlink_to(staged)


def _read_manifest(archive: ZipFile) -> dict[str, Any]:
    members = archive.infolist()
    names = [info.filename for info in members]
    if names.count(_MANIFEST) != 1:
        raise WorkflowError("Expected exactly one manifest.json in the experiment bundle.")
    names.remove(_MANIFEST)
    _check_names(names)
    total = 0
    for info in members:
        if (
            info.orig_filename != info.filename or info.flag_bits & 1
            or info.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
            or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)
            or info.external_attr & 0x10
        ):
            raise WorkflowError(f"Unsafe or unsupported ZIP entry: {info.filename}.")
        total += info.file_size
        _check_size(info.filename, info.file_size, total)

    manifest = parse_artifact_json(archive.read(_MANIFEST))
    if (
        not isinstance(manifest, dict) or manifest.get("format") != _FORMAT
        or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
        or not isinstance(manifest.get("files"), dict)
    ):
        raise WorkflowError("Invalid or unsupported experiment bundle manifest.")
    files = manifest["files"]
    if not files or {f"run/{name}" for name in files} != set(names):
        raise WorkflowError("Experiment bundle files disagree with manifest.json.")
    for name, entry in files.items():
        if (
            not isinstance(entry, dict) or type(entry.get("size_bytes")) is not int
            or entry["size_bytes"] != archive.getinfo(f"run/{name}").file_size
            or not isinstance(entry.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
        ):
            raise WorkflowError(f"Invalid bundle checksum or size for {name}.")
    return files


def read_bundle_zip(path: Path, stage: Path) -> set[str]:
    """Extract regular files exclusively into private staging and hash the actual bytes."""
    try:
        with ZipFile(path) as archive:
            files = _read_manifest(archive)
            total = 0
            for name, expected in files.items():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(f"run/{name}") as source, target.open("xb") as output:
                    actual = _transfer(source, output, name, total)
                if actual != expected:
                    raise WorkflowError(f"Experiment bundle checksum mismatch for {name}.")
                total += actual["size_bytes"]
            return set(files)
    except WorkflowError:
        raise
    except (BadZipFile, EOFError, OSError, RuntimeError, ValueError, ZlibError) as exc:
        raise WorkflowError(f"Cannot read experiment bundle {path}: {exc}") from exc
