"""Portable experiment bundles, integrity checks and historical replay."""

from __future__ import annotations

import hashlib
from importlib import import_module
import json
from pathlib import Path
import shutil

import pandas as pd
import pytest

from alphaforge.cli import experiment_snapshot
from alphaforge.experiments import dependency_lock
from alphaforge.cli.comparison import list_indexed_runs, prepare_run_comparison
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.verify_run import verify_run


STAGE4 = Path("configs/stage4_flagship_example.toml")
MARKET = Path("data/raw/example_strategies_ohlcv.csv")
BENCHMARK = Path("data/raw/example_benchmark_returns.csv")
SWEEP = ["sweep-signal", "--parameter", "lookback", "--values", "1", "2", "3"]
WALK = [
    "walk-forward-signal", "--parameter", "lookback", "--values", "1", "2", "3",
    "--train-periods", "4", "--test-periods", "3", "--cost-shocks-bps", "2", "3", "252",
]


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _files(root: Path) -> dict:
    return {
        p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file()
    }


def _local_config(source: Path, *, parquet: bool = False) -> Path:
    source.mkdir()
    (source / "index").mkdir()
    (source / "index/prices.csv").write_bytes(BENCHMARK.read_bytes())
    if parquet:
        pd.read_csv(MARKET).to_parquet(source / "prices.parquet", index=False)
    else:
        (source / "prices.csv").write_bytes(MARKET.read_bytes())
    # An inactive input may be private and must not be copied or needed for replay.
    (source / "unused.csv").write_bytes(b"unused reference")
    config = STAGE4.read_text().replace(
        "../data/raw/example_strategies_ohlcv.csv", "prices.parquet" if parquet else "prices.csv"
    ).replace("../data/raw/example_benchmark_returns.csv", "index/prices.csv")
    path = source / "pipeline.toml"
    path.write_text(config + '\n[fundamentals]\npath = "unused.csv"\n')
    return path


@pytest.fixture(scope="module")
def archived_sweep(tmp_path_factory):
    parent = tmp_path_factory.mktemp("archive")
    config = _local_config(parent / "source")
    target = parent / "sweep"
    assert main([
        *SWEEP, "--config", str(config), "--snapshot-inputs", "--artifact-dir", str(target),
    ]) == 0
    return target


def test_snapshot_binds_active_inputs_by_role_and_never_uses_stale_originals(archived_sweep, tmp_path):
    run = shutil.copytree(archived_sweep, tmp_path / "moved")
    meta = _read(run / "metadata.json")
    files = {"data": "inputs/data.csv", "benchmark": "inputs/benchmark.csv"}
    data = meta["research_context"]["experiment_fingerprints"]["data"]
    assert meta["input_snapshot"]["files"] == files
    assert meta["input_snapshot"]["data_sha256"] == data["sha256"]
    assert set((run / "inputs").iterdir()) == {run / path for path in files.values()}
    assert (run / files["data"]).read_bytes() == MARKET.read_bytes()
    assert (run / files["benchmark"]).read_bytes() == BENCHMARK.read_bytes()
    assert str(archived_sweep.parent) not in json.dumps(meta)
    assert "unused.csv" not in json.dumps(meta)
    before = _files(run)
    result = verify_run(run_dir=run)
    assert result["status"] == "verified" and result["input_source"] == "snapshot"
    assert result["input_snapshot"] == {"status": "matched", "files": files}
    assert result["dependency_lock"]["status"] == "matched"
    assert _files(run) == before


def test_walk_forward_replays_parquet_after_moving_experiment_root(tmp_path, capsys):
    config = _local_config(tmp_path / "local", parquet=True)
    root = tmp_path / "runs"
    assert main([
        *WALK, "--config", str(config), "--snapshot-inputs", "--experiment-root", str(root),
    ]) == 0
    entry = _read(root / "registry.json")["runs"][0]
    run_id = entry["run_id"]
    lock_bytes = (root / run_id / "requirements.lock").read_bytes()
    assert entry["artifacts"]["snapshot_dir"] == f"{run_id}/inputs"
    assert entry["artifacts"]["dependency_lock_path"] == f"{run_id}/requirements.lock"
    assert entry["lineage"]["dependency_lock_sha256"] == hashlib.sha256(lock_bytes).hexdigest()
    assert (root / run_id / "inputs/data.parquet").read_bytes() == (
        config.parent / "prices.parquet"
    ).read_bytes()
    config.parent.rename(tmp_path / "offline")
    moved = root.rename(tmp_path / "新位置")
    before = _files(moved)
    output = tmp_path / "replayed"
    assert main([
        "verify-run", "--experiment-root", str(moved), "--run-id", run_id,
        "--artifact-dir", str(output),
    ]) == 0
    report = _read(output / "verification.json")
    assert report["status"] == "verified" and report["input_source"] == "snapshot"
    assert len(report["tables"]) == 8 and report["tables"]["oos_trades"]["saved_rows"] == 5
    assert report["parameters"]["cost_shocks_bps"]["annual_borrow_bps"] == 252
    assert _files(output / "replay") == {
        Path(p.name): hashlib.sha256(p.read_bytes()).hexdigest() for p in (moved / run_id).glob("*.csv")
    }
    assert _files(moved) == before
    printed = capsys.readouterr().out
    assert "Input source: snapshot" in printed and "Dependency lock: matched" in printed


def test_explicit_config_keeps_snapshot_intact_and_reports_new_input_bytes(archived_sweep, tmp_path):
    config = _local_config(tmp_path / "external")
    prices = config.parent / "prices.csv"
    prices.write_bytes(prices.read_bytes().replace(b"30000000", b"30000001", 1))
    before = _files(archived_sweep)
    report = verify_run(run_dir=archived_sweep, config_path=config)
    assert report["status"] == "mismatch" and report["results_status"] == "matched"
    assert report["input_source"] == "config" and report["input_snapshot"]["status"] == "matched"
    assert report["fingerprints"]["data"]["changed"] == ["data"]
    assert _files(archived_sweep) == before
    config.write_text(config.read_text().replace("commission_bps = 2.0", "commission_bps = 7.0"))
    with pytest.raises(WorkflowError, match="commission_bps"):
        verify_run(run_dir=archived_sweep, config_path=config)


def test_pillow_upgrade_preserves_snapshot_results_and_original_lock(tmp_path, monkeypatch):
    """Model the historical pins in metadata without installing an affected release."""
    run = tmp_path / "archived"
    config = _local_config(tmp_path / "source")
    installed = dependency_lock.package_metadata.version
    pillow_version = "12.2.0"
    monkeypatch.setattr(
        dependency_lock.package_metadata, "version",
        lambda name: pillow_version if name == "pillow" else installed(name),
    )
    assert main([
        *SWEEP, "--config", str(config), "--snapshot-inputs", "--artifact-dir", str(run),
    ]) == 0
    before = _files(run)
    pillow_version = "13.0.0"
    output = tmp_path / "verification"
    assert main(["verify-run", "--run-dir", str(run), "--artifact-dir", str(output)]) == 1
    report = _read(output / "verification.json")
    assert report["status"] == "mismatch"
    assert report["dependency_lock"]["changed"] == {
        "pillow": {"saved": "12.2.0", "current": "13.0.0"}
    }
    assert all(check["status"] == "matched" for check in report["fingerprints"].values())
    assert report["results_status"] == "matched"
    assert (output / "replay/results.csv").read_bytes() == (run / "results.csv").read_bytes()
    assert _files(run) == before


def test_only_lock_preserves_original_path_behavior_and_detects_transitive_drift(tmp_path, monkeypatch):
    run = tmp_path / "sweep"
    config = _local_config(tmp_path / "external")
    assert main([
        *SWEEP, "--config", str(config), "--lock-dependencies", "--artifact-dir", str(run),
    ]) == 0
    assert (run / "requirements.lock").is_file() and not (run / "inputs").exists()
    assert "input_snapshot" not in _read(run / "metadata.json")
    original_version = dependency_lock.package_metadata.version
    monkeypatch.setattr(
        dependency_lock.package_metadata, "version",
        lambda name: "100.0" if name == "pillow" else original_version(name),
    )
    output = tmp_path / "report"
    assert main(["verify-run", "--run-dir", str(run), "--artifact-dir", str(output)]) == 1
    report = _read(output / "verification.json")
    assert report["input_source"] == "saved_paths"
    assert report["status"] == "mismatch" and report["results_status"] == "matched"
    assert report["fingerprints"]["environment"]["status"] == "matched"
    assert report["dependency_lock"]["changed"]["pillow"]["current"] == "100.0"
    assert "pillow: saved=" in (output / "report.txt").read_text()
    (config.parent / "prices.csv").unlink()
    with pytest.raises(WorkflowError, match="--config"):
        verify_run(run_dir=run)


@pytest.mark.parametrize("change, expected", [
    ("market_bytes", "differs from the original fingerprint"),
    ("missing_benchmark", "Missing or unsafe"),
    ("market_link", "Missing or unsafe"),
    ("directory_link", "Unsafe input snapshot"),
    ("missing_role", "incomplete input_snapshot"),
    ("configuration_path", "snapshot path"),
    ("traversal", "snapshot path"),
    ("snapshot_digest", "incomplete input_snapshot"),
    ("lock_link", "modified requirements.lock"),
    ("missing_lock", "modified requirements.lock"),
    ("extra_pin", "modified requirements.lock"),
    ("lock_digest", "lock SHA-256"),
    ("declaration", "Missing dependency_lock"),
    ("missing_snapshot", "without input_snapshot"),
])
def test_corrupt_archive_stops_before_replay_even_with_valid_originals(
    archived_sweep, tmp_path, monkeypatch, capsys, change, expected,
):
    run = shutil.copytree(archived_sweep, tmp_path / "run")
    path = run / "metadata.json"
    meta = _read(path)
    files = meta["input_snapshot"]["files"]
    settings = meta["research_context"]["workflow_configuration"]
    market = run / files["data"]
    lock = run / "requirements.lock"
    if change == "market_bytes":
        market.write_bytes(market.read_bytes().replace(b"30000000", b"30000001", 1))
    elif change == "missing_benchmark":
        (run / files["benchmark"]).unlink()
    elif change in ("market_link", "directory_link", "lock_link"):
        target = {"market_link": market, "directory_link": run / "inputs", "lock_link": lock}[change]
        moved = target.rename(tmp_path / "outside")
        target.symlink_to(moved, target_is_directory=moved.is_dir())
    elif change == "missing_role":
        del files["benchmark"]
    elif change == "configuration_path":
        settings["data"]["path"] = str(MARKET.resolve())
    elif change == "traversal":
        files["data"] = settings["data"]["path"] = "../prices.csv"
    elif change == "snapshot_digest":
        meta["input_snapshot"]["data_sha256"] = "0" * 64
    elif change == "missing_lock":
        lock.unlink()
    elif change == "extra_pin":
        with lock.open("a") as stream:
            stream.write("unrelated==1.0\n")
    elif change == "lock_digest":
        meta["dependency_lock"]["sha256"] = "0" * 64
    elif change == "missing_snapshot":
        del meta["input_snapshot"]
    else:
        del meta["dependency_lock"]
    path.write_text(json.dumps(meta))

    def unexpected_load(*args, **kwargs):
        pytest.fail("A damaged archive cannot be replayed from an alternate input")

    monkeypatch.setattr("alphaforge.cli.verify_run.load_experiment_inputs", unexpected_load)
    destination = tmp_path / "verification"
    assert main([
        "verify-run", "--run-dir", str(run), "--config", str(STAGE4),
        "--artifact-dir", str(destination),
    ]) == 1
    assert expected in capsys.readouterr().err
    assert not destination.exists()


@pytest.mark.parametrize("option", ["--lock-dependencies", "--snapshot-inputs", "--snapshot-source"])
def test_archiving_needs_directory_output_and_preserves_existing_files(tmp_path, capsys, option):
    args = [*SWEEP, "--config", str(STAGE4), option]
    assert main(args) == 1
    output = tmp_path / "out.csv"
    assert main([*args, "--output", str(output)]) == 1
    assert "requires --artifact-dir or --experiment-root" in capsys.readouterr().err
    assert not output.exists()
    output.write_text("prior result")
    assert main([*args, "--artifact-dir", str(tmp_path)]) == 1
    assert "new or empty" in capsys.readouterr().err
    assert output.read_text() == "prior result"


def test_plain_export_cannot_silently_replace_archived_results(archived_sweep, tmp_path):
    run = shutil.copytree(archived_sweep, tmp_path / "run")
    before = _files(run)
    assert main([*SWEEP, "--config", str(STAGE4), "--artifact-dir", str(run)]) == 1
    assert _files(run) == before


def test_change_after_evaluation_leaves_prior_index_and_registry_intact(tmp_path, monkeypatch, capsys):
    config = _local_config(tmp_path / "inputs")
    root = tmp_path / "runs"
    args = [*SWEEP, "--config", str(config), "--snapshot-inputs", "--experiment-root", str(root)]
    assert main(args) == 0
    before = _files(root)
    original_copy = experiment_snapshot.copyfile

    def replace_market(source, dest):
        if source.name == "prices.csv" and source.parent == config.parent:
            source.write_bytes(source.read_bytes().replace(b"30000000", b"30000001", 1))
        return original_copy(source, dest)

    monkeypatch.setattr(experiment_snapshot, "copyfile", replace_market)
    assert main(args) == 1
    assert "original fingerprint" in capsys.readouterr().err
    assert _files(root) == before
    assert not list(root.glob(".alphaforge-*"))


def test_failed_bundle_writer_leaves_no_private_inputs_or_index(tmp_path, monkeypatch):
    def failing_writer(stage, **kwargs):
        assert (stage / "inputs/data.csv").exists()
        assert (stage / "requirements.lock").exists()
        raise OSError("simulated disk failure")

    cli = import_module("alphaforge.cli.main")
    monkeypatch.setattr(cli, "write_walk_forward_artifact_bundle", failing_writer)
    root = tmp_path / "runs"
    assert main([
        *WALK, "--config", str(STAGE4), "--snapshot-inputs", "--experiment-root", str(root),
    ]) == 1
    assert not list(root.iterdir())


@pytest.fixture(scope="module")
def indexed_sweeps(tmp_path_factory):
    root = tmp_path_factory.mktemp("indexed")
    args = [*SWEEP, "--config", str(STAGE4), "--experiment-root", str(root)]
    for options in ([], ["--snapshot-inputs"], ["--lock-dependencies"]):
        assert main([*args, *options]) == 0
    return root


def test_moved_index_supports_offline_lock_comparison_and_keeps_unlocked_history(
    indexed_sweeps, tmp_path, monkeypatch,
):
    moved = shutil.copytree(indexed_sweeps, tmp_path / "moved")
    index = pd.read_csv(moved / "runs.csv")
    original, full, pinned = index.run_id
    assert pd.isna(index.dependency_lock_sha256.iloc[0])
    assert "dependency_lock" not in _read(moved / original / "metadata.json")
    assert not (moved / original / "inputs").exists()
    assert not (moved / original / "requirements.lock").exists()
    assert verify_run(experiment_root=moved, run_id=original)["status"] == "verified"
    assert verify_run(experiment_root=moved, run_id=full)["status"] == "verified"

    def fail(*args, **kwargs):
        pytest.fail("Offline comparisons must use saved locks, not today's installation")

    monkeypatch.setattr(dependency_lock.package_metadata, "version", fail)
    listed = list_indexed_runs(moved)
    assert set(listed.artifact_dir) == {str(moved / name) for name in index.run_id}
    checked = prepare_run_comparison(moved, run_ids=[full, pinned], strict=True)
    assert checked.results.comparison_status.eq("comparable").all()
    assert checked.results.dependency_lock_sha256.nunique() == 1
    assert index.dependency_lock_sha256.iloc[1][:12] in checked.report_text
    mixed = prepare_run_comparison(moved, run_ids=[full, original])
    assert mixed.results.comparison_status.eq("unverified").all()
    assert "Missing dependency locks" in mixed.report_text
    with pytest.raises(WorkflowError, match="environment"):
        prepare_run_comparison(
            moved, run_ids=[full, original], rank_by=["summary_cumulative_return"], limit=1,
        )
    (moved / full / "requirements.lock").write_text("")
    with pytest.raises(WorkflowError, match="requirements.lock"):
        prepare_run_comparison(moved, run_ids=[full, pinned])


def test_transitive_pin_difference_blocks_strict_comparison(tmp_path, monkeypatch):
    args = [
        *SWEEP, "--config", str(STAGE4), "--experiment-root", str(tmp_path), "--lock-dependencies",
    ]
    assert main(args) == 0
    version = dependency_lock.package_metadata.version
    monkeypatch.setattr(
        dependency_lock.package_metadata, "version",
        lambda name: "99.99" if name == "pillow" else version(name),
    )
    assert main(args) == 0
    ids = list_indexed_runs(tmp_path).run_id.tolist()
    pair = prepare_run_comparison(tmp_path, run_ids=ids)
    assert pair.results.environment_sha256.nunique() == 1
    assert pair.results.dependency_lock_sha256.nunique() == 2
    assert pair.results.comparison_status.eq("not_comparable").all()
    assert pair.results.comparison_issues.eq("environment").all()
    assert "Different runtime components: pillow" in pair.report_text
    with pytest.raises(WorkflowError, match="pillow"):
        prepare_run_comparison(tmp_path, run_ids=ids, strict=True)


@pytest.mark.parametrize("field", ["snapshot_dir", "dependency_lock_path", "dependency_lock_sha256"])
def test_archive_index_cannot_redirect_files_or_change_lock_digest(indexed_sweeps, tmp_path, field):
    root = shutil.copytree(indexed_sweeps, tmp_path / "runs")
    index = pd.read_csv(root / "runs.csv")
    run_id = index.run_id.iloc[1]
    index.loc[1, field] = "0" * 64 if field.endswith("sha256") else "other/" + field
    index.to_csv(root / "runs.csv", index=False)
    with pytest.raises(WorkflowError, match=field):
        verify_run(experiment_root=root, run_id=run_id)
    with pytest.raises(WorkflowError, match=field):
        prepare_run_comparison(root, run_ids=[run_id])


def test_index_can_move_between_path_conventions(indexed_sweeps, tmp_path):
    moved = shutil.copytree(indexed_sweeps, tmp_path / "relocated")
    index = pd.read_csv(moved / "runs.csv")
    run_id = index.run_id.iloc[1]
    keys = ("artifact_dir", "metadata_path", "results_path", "dependency_lock_path", "snapshot_dir")
    for key in keys:
        value = index.at[1, key]
        index.at[1, key] = value.replace(str(indexed_sweeps), "C:/old/machine").replace("/", "\\")
    index.to_csv(moved / "runs.csv", index=False)
    assert verify_run(experiment_root=moved, run_id=run_id)["status"] == "verified"
    comparison = prepare_run_comparison(moved, run_ids=[run_id])
    assert comparison.results.artifact_dir.item() == str(moved / run_id)
