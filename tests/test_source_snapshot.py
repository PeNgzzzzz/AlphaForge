"""Source capture, read-only checks and explicit replay under the saved package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest

from alphaforge.cli import source_snapshot
from alphaforge.experiments import fingerprints
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.run_bundle import export_run, import_run
from alphaforge.cli.verify_run import verify_run


SWEEP = [
    "sweep-signal", "--config", "configs/momentum_example.toml",
    "--parameter", "lookback", "--values", "1", "2",
]


def _capture(directory: Path) -> None:
    assert main([*SWEEP, "--snapshot-source", "--artifact-dir", str(directory)]) == 0


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    directory = tmp_path_factory.mktemp("source-run")
    _capture(directory)
    return directory


def test_source_snapshot_covers_only_fingerprinted_package_files(saved):
    metadata = json.loads((saved / "metadata.json").read_text())
    package = saved / "source/alphaforge"
    code = metadata["research_context"]["experiment_fingerprints"]["code"]
    actual = {
        path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in package.rglob("*") if path.is_file()
    }
    assert actual == code["files"] == fingerprints.source_hashes(fingerprints.PACKAGE_ROOT)
    assert metadata["source_snapshot"] == {
        "schema_version": 1, "path": "source/alphaforge",
        "file_count": len(actual), "code_sha256": code["sha256"],
    }
    assert (saved / "inputs/data.csv").is_file()
    assert (saved / "requirements.lock").is_file()
    assert verify_run(run_dir=saved)["code_source"] == "installed"


def test_source_execution_is_explicit_and_uses_saved_files_after_installation_changes(
    tmp_path, monkeypatch, capsys,
):
    # The test package is local and trusted. Its marker makes any implicit import observable.
    original = fingerprints.PACKAGE_ROOT
    package = shutil.copytree(original, tmp_path / "package", ignore=shutil.ignore_patterns("*.pyc"))
    marker = tmp_path / "imported.txt"
    with (package / "__init__.py").open("a") as stream:
        stream.write(f"\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('archived')\n")
    (package / "local_edit.py").write_text("# included in this version\n")
    (package / "private.txt").write_text("never archive this")
    monkeypatch.setattr(fingerprints, "PACKAGE_ROOT", package)
    source = tmp_path / "source"
    _capture(source)
    monkeypatch.setattr(fingerprints, "PACKAGE_ROOT", original)
    package.rename(tmp_path / "gone")

    archive = export_run(run_dir=source, output=tmp_path / "source.zip")
    restored = tmp_path / "归档 run"
    import_run(input_path=archive, artifact_dir=restored)
    assert not (restored / "source/alphaforge/private.txt").exists()
    report = verify_run(run_dir=restored)
    assert report["status"] == "mismatch" and report["results_status"] == "matched"
    assert report["source_snapshot"]["status"] == "matched"
    assert report["fingerprints"]["code"]["changed"] == ["__init__.py", "local_edit.py"]
    with pytest.raises(WorkflowError, match="verification failed.*Check code"):
        import_run(input_path=archive, experiment_root=tmp_path / "runs", verify=True)
    assert not marker.exists() and not list((tmp_path / "runs").iterdir())

    check = tmp_path / "check"
    assert main([
        "verify-run", "--run-dir", str(restored), "--use-snapshot-source",
        "--artifact-dir", str(check),
    ]) == 0
    replayed = json.loads((check / "verification.json").read_text())
    assert replayed["status"] == "verified" and replayed["code_source"] == "snapshot"
    assert replayed["fingerprints"]["code"]["status"] == "matched"
    assert "Code source: snapshot" in capsys.readouterr().out
    assert marker.read_text() == "archived"
    assert not list(restored.rglob("*.pyc"))
    assert (check / "replay/results.csv").read_bytes() == (restored / "results.csv").read_bytes()


@pytest.mark.parametrize("change", [
    "byte", "missing", "symlink", "parent_link", "extra_module", "bytecode", "missing_manifest",
    "bad_count", "bad_path", "bad_hash", "traversal", "collision",
])
def test_invalid_source_never_reaches_replay_or_export(saved, tmp_path, monkeypatch, change):
    run = shutil.copytree(saved, tmp_path / "run")
    path = run / "metadata.json"
    metadata = json.loads(path.read_text())
    declaration = metadata["source_snapshot"]
    package = run / declaration["path"]
    file = package / "__init__.py"
    if change == "byte":
        file.write_text("# changed")
    elif change == "missing":
        file.unlink()
    elif change in ("symlink", "parent_link"):
        target = file if change == "symlink" else package
        moved = target.rename(tmp_path / "elsewhere")
        target.symlink_to(moved, target_is_directory=moved.is_dir())
    elif change == "extra_module":
        (run / "source/pandas.py").write_text("")
    elif change == "bytecode":
        (package / "old.pyc").write_bytes(b"cached")
    elif change == "missing_manifest":
        del metadata["source_snapshot"]
    elif change == "bad_count":
        declaration["file_count"] += 1
    elif change == "bad_path":
        declaration["path"] = "../elsewhere"
    elif change == "bad_hash":
        declaration["code_sha256"] = "0" * 64
    else:
        code = metadata["research_context"]["experiment_fingerprints"]["code"]
        name = "../escape.py" if change == "traversal" else "__INIT__.py"
        code["files"][name] = code["files"]["__init__.py"]
        code["sha256"] = declaration["code_sha256"] = fingerprints.digest(code["files"])
        declaration["file_count"] += 1
    path.write_text(json.dumps(metadata))

    def fail(*args, **kwargs):
        pytest.fail("Corrupt snapshots must fail before replay")

    monkeypatch.setattr("alphaforge.cli.verify_run._replay_from_source", fail)
    monkeypatch.setattr("alphaforge.cli.verify_run.load_experiment_inputs", fail)
    for use_snapshot in (False, True):
        with pytest.raises(WorkflowError, match="(?i)source"):
            verify_run(run_dir=run, use_snapshot_source=use_snapshot)
    output = tmp_path / "bad.zip"
    with pytest.raises(WorkflowError, match="(?i)source"):
        export_run(run_dir=run, output=output)
    assert not output.exists()


def test_capture_rejects_linked_subpackages_even_if_the_fingerprint_skips_them(
    tmp_path, monkeypatch, capsys,
):
    package = shutil.copytree(
        fingerprints.PACKAGE_ROOT, tmp_path / "package", ignore=shutil.ignore_patterns("__pycache__"),
    )
    moved = (package / "analytics").rename(tmp_path / "linked")
    (package / "analytics").symlink_to(moved, target_is_directory=True)
    monkeypatch.setattr(fingerprints, "PACKAGE_ROOT", package)
    target = tmp_path / "run"
    assert main([*SWEEP, "--snapshot-source", "--artifact-dir", str(target)]) == 1
    assert "linked source directories" in capsys.readouterr().err
    assert not target.exists()


def test_copy_time_change_cannot_publish_a_mixed_source_tree(tmp_path, monkeypatch):
    original = source_snapshot.copyfile

    def change(source, target):
        original(source, target)
        if source.name == "verify_run.py":
            target.write_text("# changed while copying")

    monkeypatch.setattr(source_snapshot, "copyfile", change)
    root = tmp_path / "runs"
    assert main([*SWEEP, "--snapshot-source", "--experiment-root", str(root)]) == 1
    assert not list(root.iterdir())


def test_no_implicit_source_backfill_for_historical_runs(tmp_path, capsys):
    run = tmp_path / "older"
    assert main([*SWEEP, "--snapshot-inputs", "--artifact-dir", str(run)]) == 0
    assert not (run / "source").exists()
    assert verify_run(run_dir=run)["status"] == "verified"
    assert main(["verify-run", "--run-dir", str(run), "--use-snapshot-source"]) == 1
    archive = tmp_path / "bad.zip"
    assert main(["export-run", "--run-dir", str(run), "--output", str(archive)]) == 1
    assert capsys.readouterr().err.count("--snapshot-source") == 2
    assert not archive.exists()
