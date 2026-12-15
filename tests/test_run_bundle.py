"""Round trips between machines, ZIP integrity and failure-safe experiment registration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import stat
from zipfile import ZipFile, ZipInfo

import pandas as pd
import pytest

from alphaforge.cli import bundle_archive
from alphaforge.cli.artifacts import load_experiment_registry, load_run_index
from alphaforge.cli.comparison import list_indexed_runs, prepare_run_comparison
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.run_bundle import export_run, import_run
from alphaforge.cli.verify_run import verify_run


SWEEP = [
    "sweep-signal", "--config", "configs/momentum_example.toml", "--parameter", "lookback",
    "--values", "1", "2", "3", "--snapshot-source",
]
WALK = [
    "walk-forward-signal", "--parameter", "lookback", "--values", "1", "2", "3",
    "--train-periods", "4", "--test-periods", "3", "--cost-shocks-bps", "2", "3", "252",
    "--snapshot-source",
]


def _hashes(directory):
    return {
        p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*") if p.is_file()
    }


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def walk(tmp_path_factory):
    parent = tmp_path_factory.mktemp("portable")
    local = parent / "research"
    local.mkdir()
    market = "example_strategies_ohlcv.csv"
    pd.read_csv(Path("data/raw") / market).to_parquet(local / "market.parquet", index=False)
    benchmark = "example_benchmark_returns.csv"
    shutil.copyfile(Path("data/raw") / benchmark, local / benchmark)
    config = local / "pipeline.toml"
    config.write_text(
        Path("configs/stage4_flagship_example.toml").read_text()
        .replace(f"../data/raw/{market}", "market.parquet")
        .replace(f"../data/raw/{benchmark}", benchmark)
    )
    source = parent / "source"
    assert main([*WALK, "--config", str(config), "--artifact-dir", str(source)]) == 0
    local.rename(parent / "offline")
    return source


@pytest.fixture(scope="module")
def archive(walk):
    return export_run(run_dir=walk, output=walk.parent / "walk-forward.zip")


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    root = tmp_path_factory.mktemp("indexed-source")
    assert main([*SWEEP, "--experiment-root", str(root)]) == 0
    return root / load_run_index(root).iloc[0].run_id


def test_export_uses_an_exact_inventory_and_a_deterministic_manifest(walk, archive, tmp_path):
    source = shutil.copytree(walk, tmp_path / "copied")
    (source / ".env").write_text("unrelated")
    (source / "inputs/other.csv").write_text("private")
    (source / "charts/unrelated.txt").write_text("extra")
    (source / "scratch").symlink_to(tmp_path / "missing")
    before = _hashes(source)
    other = tmp_path / "other.zip"
    assert main(["export-run", "--run-dir", str(source), "--output", str(other)]) == 0
    assert before == _hashes(source)
    assert other.read_bytes() == archive.read_bytes()

    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["schema_version"] == 1 and manifest["format"] == "alphaforge.run"
        assert manifest["files"].keys() == _hashes(walk).keys()
        assert set(bundle.namelist()) == {"manifest.json", *(f"run/{p}" for p in manifest["files"])}
        for name, check in manifest["files"].items():
            data = bundle.read(f"run/{name}")
            assert check == {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
            assert data == (walk / name).read_bytes()
        assert "inputs/market.parquet" not in manifest["files"]
        assert "inputs/data.parquet" in manifest["files"]
        assert str(walk.parent).encode() not in bundle.read("run/metadata.json")


def test_walk_forward_can_move_from_standalone_to_indexed_and_back(
    walk, archive, tmp_path, monkeypatch, capsys,
):
    root = tmp_path / "initial root"
    meta = _read(walk / "metadata.json")
    run_id = meta["run_id"]
    assert meta["walk_forward"]["run_id"] == run_id
    monkeypatch.chdir(tmp_path)
    assert main(["import-run", "--input", str(archive), "--experiment-root", str(root),
                 "--verify"]) == 0
    entry = load_experiment_registry(root)["runs"][0]
    assert entry["run_id"] == run_id and entry["created_at"] == meta["created_at"]
    assert entry["artifacts"]["source_snapshot_dir"] == f"{run_id}/source/alphaforge"
    assert entry["artifacts"]["html_path"] == f"{run_id}/index.html"
    assert entry["artifacts"]["oos_trades_path"] == f"{run_id}/oos_trades.csv"
    assert all((root / rel).exists() for rel in entry["artifacts"].values())
    row = load_run_index(root).iloc[0]
    assert row.code_sha256 == meta["source_snapshot"]["code_sha256"]
    assert Path(row.source_snapshot_dir) == root / run_id / "source/alphaforge"
    assert _read(root / run_id / "metadata.json")["artifact_dir"] == str(root / run_id)

    moved = root.rename(tmp_path / "迁移后的实验")
    original = _hashes(moved)
    check = tmp_path / "verified"
    args = ["--experiment-root", str(moved), "--run-id", run_id]
    assert main(["verify-run", *args, "--use-snapshot-source", "--artifact-dir", str(check)]) == 0
    report = _read(check / "verification.json")
    assert report["status"] == "verified" and report["code_source"] == "snapshot"
    assert report["input_source"] == "snapshot" and report["configuration"] == "matched"
    assert report["parameters"]["cost_shocks_bps"]["annual_borrow_bps"] == 252
    assert report["cumulative_return"]["saved"] == report["cumulative_return"]["replayed"]
    assert report["tables"]["oos_positions"]["saved_rows"] == 24
    assert report["tables"]["oos_trades"]["saved_rows"] == 5
    assert len(report["tables"]) == 8
    assert _hashes(check / "replay") == {
        name: sha for name, sha in _hashes(walk).items() if name.endswith(".csv") and "/" not in name
    }

    second = tmp_path / "again.zip"
    assert main(["export-run", *args, "--output", str(second)]) == 0
    assert second.read_bytes() == archive.read_bytes()
    standalone = tmp_path / "standalone"
    assert main(["import-run", "--input", str(second), "--artifact-dir", str(standalone)]) == 0
    assert _hashes(standalone) == _hashes(walk) and _hashes(moved) == original
    assert "Verification: verified (installed code)" in capsys.readouterr().out


def test_indexed_sweep_import_supports_listing_comparison_and_duplicate_rejection(
    indexed, tmp_path,
):
    original = _hashes(indexed.parent)
    archive = export_run(
        experiment_root=indexed.parent, run_id=indexed.name, output=tmp_path / "sweep.zip",
    )
    with ZipFile(archive) as bundle:
        metadata = bundle.read("run/metadata.json")
        assert str(indexed.parent).encode() not in metadata
        assert "artifact_dir" not in json.loads(metadata)
    root = tmp_path / "destination"
    assert main([*SWEEP, "--experiment-root", str(root)]) == 0
    paths = import_run(input_path=archive, experiment_root=root)
    assert paths["artifact_dir"].name == indexed.name
    assert _hashes(indexed.parent) == original
    assert verify_run(experiment_root=root, run_id=indexed.name)["status"] == "verified"
    ids = list_indexed_runs(root).run_id.tolist()
    assert len(ids) == 2 and indexed.name in ids
    compared = prepare_run_comparison(root, run_ids=ids, strict=True)
    assert compared.results.comparison_status.eq("comparable").all()
    before = _hashes(root)
    with pytest.raises(WorkflowError, match="already exists"):
        import_run(input_path=archive, experiment_root=root)
    assert _hashes(root) == before
    (root / indexed.name).rename(tmp_path / "offline")
    with pytest.raises(WorkflowError, match="already contains"):
        import_run(input_path=archive, experiment_root=root)
    assert not (root / indexed.name).exists()


def _rewrite(archive, output, *, changes=None, remove=(), update_manifest=False):
    """Rebuild ZIP CRCs, optionally rebuilding outer hashes to exercise the inner evidence."""
    with ZipFile(archive) as source:
        entries = {key: source.read(key) for key in source.namelist() if key not in remove}
    entries.update(changes or {})
    if update_manifest:
        manifest = json.loads(entries["manifest.json"])
        manifest["files"] = {
            name.removeprefix("run/"): {
                "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            }
            for name, data in entries.items() if name != "manifest.json"
        }
        entries["manifest.json"] = json.dumps(manifest).encode()
    with ZipFile(output, "w") as dest:
        for key, data in entries.items():
            dest.writestr(key, data)
    return output


@pytest.mark.parametrize("member, message", [
    ("inputs/benchmark.csv", "Input snapshot"),
    ("source/alphaforge/__init__.py", "Source snapshot"),
    ("requirements.lock", "requirements.lock"),
    ("charts/manifest.json", "chart manifest"),
    ("other.csv", "Unexpected files"),
])
def test_recomputed_outer_checksum_cannot_replace_inner_evidence(
    archive, tmp_path, member, message,
):
    edited = _rewrite(
        archive, tmp_path / "edited.zip", changes={f"run/{member}": b"{}"}, update_manifest=True,
    )
    root = tmp_path / "runs"
    with pytest.raises(WorkflowError, match=message):
        import_run(input_path=edited, experiment_root=root)
    assert not list(root.iterdir())


@pytest.mark.parametrize("member", [
    "oos_trades.csv", "parameter_stability.csv", "results.csv", "index.html",
    "charts/walk_forward_oos.png", "report.txt",
])
def test_missing_outputs_cannot_be_hidden_by_deleting_manifest_entries(archive, tmp_path, member):
    edited = _rewrite(
        archive, tmp_path / "edited.zip", remove=[f"run/{member}"], update_manifest=True,
    )
    destination = tmp_path / "target"
    with pytest.raises(WorkflowError, match="Missing or unsafe"):
        import_run(input_path=edited, artifact_dir=destination)
    assert not destination.exists()


@pytest.mark.parametrize("change", ["run_id", "config", "input_path", "table_path", "artifact_dir"])
def test_metadata_cannot_redirect_outside_the_bundle(archive, tmp_path, change):
    with ZipFile(archive) as source:
        meta = json.loads(source.read("run/metadata.json"))
    if change == "input_path":
        meta["research_context"]["workflow_configuration"]["data"]["path"] = "../external.csv"
    elif change == "table_path":
        meta["additional_tables"]["oos_daily"]["path"] = "../external.csv"
    else:
        meta[change] = "../external"
    edited = _rewrite(
        archive, tmp_path / "edited.zip",
        changes={"run/metadata.json": json.dumps(meta).encode()}, update_manifest=True,
    )
    root = tmp_path / "runs"
    assert main(["import-run", "--input", str(edited), "--experiment-root", str(root)]) == 1
    assert not list(root.iterdir()) and not (tmp_path / "external").exists()


@pytest.mark.parametrize("extra, error", [
    (b'"command": "sweep-signal",', "Duplicate fields"),
    (b'"extra": NaN,', "Invalid numeric literal"),
])
def test_archive_rejects_ambiguous_metadata_even_when_checksum_matches(
    archive, tmp_path, extra, error,
):
    with ZipFile(archive) as bundle:
        metadata = bundle.read("run/metadata.json")
    edited = _rewrite(
        archive, tmp_path / "edited.zip",
        changes={"run/metadata.json": b"{" + extra + metadata[1:]}, update_manifest=True,
    )
    with pytest.raises(WorkflowError, match=error):
        import_run(input_path=edited, artifact_dir=tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_verified_import_replays_results_even_after_valid_repackaging(
    archive, tmp_path, capsys,
):
    with ZipFile(archive) as source:
        original = source.read("run/oos_daily.csv")
    edited = _rewrite(
        archive, tmp_path / "edited.zip", changes={"run/oos_daily.csv": original.splitlines()[0]},
        update_manifest=True,
    )
    target = tmp_path / "restored"
    args = ["import-run", "--input", str(edited), "--artifact-dir", str(target)]
    assert main([*args, "--verify"]) == 1
    error = capsys.readouterr().err
    assert "results: mismatch" in error and "oos_daily" in error
    assert not target.exists()
    # A receipt for transported bytes cannot certify the producer's original calculation.
    assert main(args) == 0
    report = verify_run(run_dir=target, use_snapshot_source=True)
    assert report["status"] == "mismatch" and report["tables"]["oos_daily"]["status"] == "mismatch"


@pytest.mark.parametrize("change, expected", [
    ("zip", "Cannot read"), ("checksum", "checksum mismatch"), ("short", "checksum or size"),
    ("missing", "disagree"), ("duplicate_json", "Duplicate fields"),
    ("version", "unsupported"), ("missing_manifest", "exactly one manifest"),
    ("invalid_json", "Cannot read"), ("file_limit", "Too many"), ("size_limit", "size limit"),
])
def test_bad_transport_fails_without_publishing(archive, tmp_path, monkeypatch, change, expected):
    with ZipFile(archive) as source:
        original = source.read("run/oos_trades.csv")
    edited = tmp_path / "edited.zip"
    if change == "zip":
        edited.write_bytes(b"not a zip")
    elif change in ("checksum", "short"):
        data = original[:-1] + b"!" if change == "checksum" else original[:-1]
        _rewrite(archive, edited, changes={"run/oos_trades.csv": data})
    elif change in ("missing", "missing_manifest"):
        member = "manifest.json" if change == "missing_manifest" else "run/oos_trades.csv"
        _rewrite(archive, edited, remove=[member])
    elif change in ("file_limit", "size_limit"):
        monkeypatch.setattr(bundle_archive, "_MAX_FILES" if change == "file_limit" else "_MAX_BYTES", 5)
        edited = archive
    else:
        data = {
            "duplicate_json": b'{"files": {}, "files": {}}',
            "version": b'{"format":"alphaforge.run","schema_version":2,"files":{}}',
            "invalid_json": b"{",
        }[change]
        _rewrite(archive, edited, changes={"manifest.json": data})
    with pytest.raises(WorkflowError, match=expected):
        import_run(input_path=edited, artifact_dir=tmp_path / "target")
    assert not (tmp_path / "target").exists() and not list(tmp_path.glob(".alphaforge-*"))


@pytest.mark.parametrize("name", [
    "../escape", "run/../escape", "run//nested.py", "run/./test.py", "run/C:/file",
    "run/back\\slash", "/absolute", "run/CON.py", "run/other/", "run/Metadata.json",
    "symlink", "fifo", "duplicate",
])
def test_rejects_unsafe_or_ambiguous_zip_members_before_extraction(tmp_path, name):
    archive = tmp_path / "invalid.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("manifest.json", "{}")
        bundle.writestr("run/metadata.json", "{}")
        if name in ("symlink", "fifo"):
            info = ZipInfo("run/other")
            kind = stat.S_IFLNK if name == "symlink" else stat.S_IFIFO
            info.external_attr = (kind | 0o644) << 16
            bundle.writestr(info, "../escape")
        elif name == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                bundle.writestr("run/metadata.json", "{}")
        else:
            bundle.writestr(name, "bad")
    with pytest.raises(WorkflowError, match="Unsafe|duplicate"):
        import_run(input_path=archive, artifact_dir=tmp_path / "target")
    assert set(tmp_path.iterdir()) == {archive}


@pytest.mark.parametrize("existing", [False, True])
def test_registry_publication_failure_rolls_back_run_and_index(
    existing, indexed, archive, tmp_path, monkeypatch,
):
    root = tmp_path / "root"
    if existing:
        shutil.copytree(indexed.parent, root)
    before = _hashes(root)
    replace = Path.replace

    def deny_registry(path, target):
        if target == root / "registry.json":
            raise OSError("simulated registry write failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", deny_registry)
    with pytest.raises(WorkflowError, match="simulated registry"):
        import_run(input_path=archive, experiment_root=root)
    assert _hashes(root) == before
    assert not list(root.glob(".alphaforge-*"))


@pytest.mark.parametrize("problem", ["missing", "id", "symlink"])
def test_inconsistent_destination_indexes_are_left_intact(indexed, archive, tmp_path, problem):
    root = shutil.copytree(indexed.parent, tmp_path / "root")
    path = root / "registry.json"
    if problem == "missing":
        path.unlink()
    elif problem == "id":
        registry = _read(path)
        registry["runs"][0]["run_id"] = "different"
        path.write_text(json.dumps(registry))
    else:
        moved = path.rename(tmp_path / "other")
        path.symlink_to(moved)
    before = _hashes(root)
    with pytest.raises(WorkflowError, match="registry.json"):
        import_run(input_path=archive, experiment_root=root)
    assert _hashes(root) == before and not list(root.glob(".alphaforge-*"))


def test_indexed_export_checks_source_path_and_does_not_trust_another_run(indexed, tmp_path):
    root = shutil.copytree(indexed.parent, tmp_path / "root")
    row = load_run_index(root)
    for path in (str(root / "other/source/alphaforge"), ""):
        row.assign(source_snapshot_dir=path).to_csv(root / "runs.csv", index=False)
        with pytest.raises(WorkflowError, match="source_snapshot_dir"):
            export_run(experiment_root=root, run_id=indexed.name, output=tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()


def test_no_overwrites_or_writing_into_source_and_no_export_of_linked_results(
    walk, archive, tmp_path,
):
    source = shutil.copytree(walk, tmp_path / "copy")
    target = tmp_path / "existing.zip"
    target.write_bytes(b"existing")
    before = _hashes(source)
    with pytest.raises(WorkflowError, match="already exists"):
        export_run(run_dir=source, output=target)
    with pytest.raises(WorkflowError, match="outside"):
        export_run(run_dir=source, output=source / "nested/archive.zip")
    with pytest.raises(WorkflowError, match="new or empty"):
        import_run(input_path=archive, artifact_dir=source)
    assert target.read_bytes() == b"existing" and _hashes(source) == before
    path = source / "results.csv"
    moved = path.rename(tmp_path / "external")
    path.symlink_to(moved)
    with pytest.raises(WorkflowError, match="unsafe"):
        export_run(run_dir=source, output=tmp_path / "bad.zip")
    assert not (tmp_path / "bad.zip").exists()


def test_failed_zip_write_leaves_no_partial_output(walk, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("simulated ZIP write failure")

    monkeypatch.setattr(bundle_archive, "_transfer", fail)
    with pytest.raises(WorkflowError, match="simulated ZIP"):
        export_run(run_dir=walk, output=tmp_path / "incomplete.zip")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("member", [
    "inputs/data.parquet", "source/alphaforge/__init__.py", "requirements.lock",
])
def test_same_size_change_during_export_cannot_publish_an_invalid_zip(
    walk, tmp_path, monkeypatch, member,
):
    source = shutil.copytree(walk, tmp_path / "source")
    transfer = bundle_archive._transfer

    def change(stream, target, name, total):
        if name == member:
            # Simulate a change after inventory validation but before compression.
            with (source / name).open("r+b") as file:
                changed = file.read(1)[0] ^ 1
                file.seek(0)
                file.write(bytes([changed]))
        return transfer(stream, target, name, total)

    monkeypatch.setattr(bundle_archive, "_transfer", change)
    output = tmp_path / "changed.zip"
    with pytest.raises(WorkflowError, match="changed during export"):
        export_run(run_dir=source, output=output)
    assert not output.exists() and not list(tmp_path.glob(".alphaforge-*"))
