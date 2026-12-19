"""Contract tests for the installed-CLI checks shared by producer and receiver CI jobs."""

from __future__ import annotations

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

import pytest


# Keep CI tooling outside the distributed package and its research code fingerprint.
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/ci_experiment_replay.py"
spec = spec_from_file_location("ci_experiment_replay", SCRIPT)
replay = module_from_spec(spec)
spec.loader.exec_module(replay)


def test_matrix_scenarios_and_real_package_changes_agree_with_the_checker():
    github = SCRIPT.parents[1] / ".github"
    workflow = (github / "workflows/ci.yml").read_text()
    matrix = workflow.split("  replay-experiments:")[1].split("    runs-on:")[0]
    rows = matrix.split("- scenario: ")[1:]
    scenarios = {row.splitlines()[0]: row for row in rows}
    assert set(scenarios) == set(replay.CASES)
    assert 'python: "3.13"' in scenarios["python"]
    assert "runner: macos-" in scenarios["platform"]
    assert "runner: ubuntu-" in scenarios["baseline"]
    pins = (github / "replay-requirements.txt").read_text()
    for name, versions in replay.DEPENDENCY_CHANGES.items():
        assert f"{name}=={versions['saved']}" in pins.splitlines()
        assert f"change: {name}=={versions['current']}" in scenarios[name]
        assert versions["saved"] != versions["current"]
    assert matrix.count("change: ") == len(replay.DEPENDENCY_CHANGES)


def test_reference_pins_must_cover_the_whole_runtime_lock_exactly(tmp_path):
    reference = tmp_path / "reference.txt"
    reference.write_text("# reference\nsix==1.17.0\n\nnumpy==2.4.4\n")
    lock = tmp_path / "requirements.lock"
    expected = "numpy==2.4.4\nsix==1.17.0\n"
    lock.write_text(expected)
    replay._check_reference_lock(lock, reference)
    for changed in (
        expected + "surprise==1.0\n",
        expected.replace("six==1.17.0\n", ""),
        expected.replace("2.4.4", "2.4.3"),
    ):
        lock.write_text(changed)
        with pytest.raises(replay.ReplayError, match="runtime pins"):
            replay._check_reference_lock(lock, reference)


def test_downloaded_artifact_preserves_the_two_bundles_without_using_its_filename(tmp_path):
    artifact = tmp_path / "artifact"
    payloads = {"walk-forward.zip": b"walk-forward\x00", "sweep.zip": b"sweep\xff"}
    with ZipFile(artifact, "w") as archive:
        for name, data in payloads.items():
            archive.writestr(name, data)
    target = tmp_path / "incoming"
    replay._unpack_artifact(artifact, target)
    assert {p.name: p.read_bytes() for p in target.iterdir()} == payloads


@pytest.mark.parametrize("extra", [None, "sweep.zip", "../outside.zip", "other.zip"])
def test_reject_incomplete_duplicate_or_extra_members_before_writing(tmp_path, extra):
    artifact = tmp_path / "artifact.zip"
    with ZipFile(artifact, "w") as archive:
        archive.writestr("sweep.zip", b"sweep")
        if extra is not None:
            archive.writestr("walk-forward.zip", b"walk-forward")
            if extra == "sweep.zip":
                with pytest.warns(UserWarning, match="Duplicate name"):
                    archive.writestr(extra, b"duplicate")
            else:
                archive.writestr(extra, b"unexpected")
    target = tmp_path / "incoming"
    with pytest.raises(replay.ReplayError, match="artifact members"):
        replay._unpack_artifact(artifact, target)
    assert not target.exists()
    assert not (tmp_path / "outside.zip").exists()


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay-ci")
    out = root / "outgoing"
    replay.export_bundles(out)
    assert sorted(p.name for p in out.iterdir()) == ["sweep.zip", "walk-forward.zip"]
    receiver = root / "receiver"
    incoming = shutil.copytree(out, receiver / "incoming")
    out.rename(root / "offline")
    reports = receiver / "reports"
    replay.replay_bundles(incoming, reports, "baseline")
    assert sorted(p.name for p in receiver.iterdir()) == ["incoming", "reports"]
    return {
        (p.parent.parent.name, p.parent.name): json.loads(p.read_text())
        for p in reports.glob("*/*/verification.json")
    }


@pytest.mark.parametrize("name, table_count", [("sweep", 1), ("walk-forward", 8)])
def test_installed_cli_detects_source_drift_and_recovers_with_the_original_package(
    evidence, name, table_count,
):
    installed = evidence[name, "installed"]
    newer = evidence[name, "changed-code"]
    archived = evidence[name, "snapshot"]
    assert installed["run_id"] == newer["run_id"] == archived["run_id"]
    assert installed["status"] == archived["status"] == "verified"
    assert newer["status"] == "mismatch" and newer["results_status"] == "matched"
    assert newer["fingerprints"]["code"]["changed"] == ["__init__.py"]
    assert newer["code_source"] == "installed" and archived["code_source"] == "snapshot"
    assert len(archived["tables"]) == table_count
    assert archived["tables"] == installed["tables"] == newer["tables"]


@pytest.fixture
def report(evidence):
    return deepcopy(evidence["walk-forward", "installed"])


def _check(report, case="baseline"):
    replay.check_report(
        report, name="walk-forward", run_id=report["run_id"], case=case, code_source="installed",
    )


@pytest.mark.parametrize("field, wrong", [
    (("rtol",), 1e-6),
    (("atol",), 1e-9),
    (("status",), "unverified"),
    (("configuration",), "unverified"),
    (("input_source",), "saved_paths"),
    (("code_source",), "snapshot"),
    (("input_snapshot", "status"), "mismatch"),
    (("input_snapshot", "files"), {"data": "inputs/data.csv"}),
    (("source_snapshot", "code_sha256"), "0" * 64),
    (("summary", "status"), "mismatch"),
    (("results_status",), "mismatch"),
    (("fingerprints", "universe", "status"), "unverified"),
    (("fingerprints", "data", "current"), "0" * 64),
    (("fingerprints", "code", "changed"), ["unexpected.py"]),
    (("tables", "oos_positions", "replayed_rows"), 23),
    (("tables", "oos_trades", "different_cells"), 1),
    (("tables", "oos_daily", "status"), "mismatch"),
    (("tables", "results", "saved_rows"), 0),
])
def test_verified_heading_does_not_hide_missing_evidence_or_wrong_results(report, field, wrong):
    target = report
    for key in field[:-1]:
        target = target[key]
    target[field[-1]] = wrong
    with pytest.raises(replay.ReplayError):
        _check(report)


def test_replay_cannot_pass_with_a_missing_ledger_or_another_runs_id(report):
    with pytest.raises(replay.ReplayError, match="run ID"):
        replay.check_report(
            report, name="walk-forward", run_id="different", case="baseline", code_source="installed",
        )
    del report["tables"]["oos_trades"]
    with pytest.raises(replay.ReplayError, match="table inventory"):
        _check(report)


def _change_environment(report, **versions):
    report["status"] = "mismatch"
    env = report["fingerprints"]["environment"]
    env.update(status="mismatch", current="1" * 64, changed=sorted(versions))
    env["current_versions"].update(versions)
    return env


@pytest.mark.parametrize("name, original, changed", [
    ("six", "1.17.0", "1.16.0"), ("numpy", "2.4.4", "2.4.3"),
])
def test_dependency_drift_must_name_exactly_the_expected_package_and_versions(
    report, name, original, changed,
):
    change = {name: {"saved": original, "current": changed}}
    report["status"] = "mismatch"
    report["dependency_lock"].update(status="mismatch", changed=change)
    if name == "numpy":
        env = _change_environment(report, numpy=changed)
        env["saved_versions"]["numpy"] = original
    _check(report, name)
    change[name]["current"] = None
    with pytest.raises(replay.ReplayError, match="dependency changes"):
        _check(report, name)
    change[name]["current"] = changed
    change["pillow"] = {"saved": "1.0", "current": "2.0"}
    with pytest.raises(replay.ReplayError, match="dependency changes"):
        _check(report, name)
    del change["pillow"]
    report["tables"]["oos_trades"]["different_cells"] = 1
    with pytest.raises(replay.ReplayError, match="oos_trades"):
        _check(report, name)


@pytest.mark.parametrize("case", ["python", "platform", "numpy", "six", "source"])
def test_negative_controls_must_detect_a_difference(report, case):
    with pytest.raises(replay.ReplayError, match="status"):
        _check(report, case)


def test_python_drift_requires_a_real_minor_change_and_no_other_differences(report, monkeypatch):
    monkeypatch.setattr(replay.platform, "python_version", lambda: "3.13.2")
    env = _change_environment(report, python="3.13.2")
    env["saved_versions"]["python"] = "3.14.4"
    _check(report, "python")
    env["current_versions"]["pandas"] = "0.0"
    with pytest.raises(replay.ReplayError, match="runtime versions"):
        _check(report, "python")
    env["saved_versions"]["python"] = "3.13.1"
    with pytest.raises(replay.ReplayError, match="minor version"):
        _check(report, "python")


@pytest.mark.parametrize("machine", ["x86_64", "arm64"])
def test_system_change_allows_only_the_observed_architecture_difference(report, monkeypatch, machine):
    monkeypatch.setattr(replay.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(replay.platform, "machine", lambda: machine)
    env = _change_environment(report, system="Darwin")
    env["saved_versions"].update(system="Linux", machine="x86_64")
    env["current_versions"]["machine"] = machine
    if machine == "arm64":
        env["changed"].append("machine")
    _check(report, "platform")
    env["saved_versions"]["system"] = "Darwin"
    with pytest.raises(replay.ReplayError, match="operating system"):
        _check(report, "platform")


@pytest.mark.parametrize("exit_code, message", [
    (0, "exited 0"), (1, "Missing verification"), (2, "exited 2"),
])
def test_scenario_needs_the_expected_exit_code_and_a_fresh_report(
    tmp_path, monkeypatch, exit_code, message,
):
    def broken_command(args, **kwargs):
        return subprocess.CompletedProcess(args, exit_code, stdout="", stderr="")

    monkeypatch.setattr(replay.subprocess, "run", broken_command)
    with pytest.raises(replay.ReplayError, match=message):
        replay._verify(tmp_path / "moved", "sweep", "run", "six", tmp_path / "results")


def test_do_not_overwrite_bundles_or_consume_previous_verification_files(tmp_path):
    prior = tmp_path / "verification.json"
    prior.write_text("previous report")
    with pytest.raises(replay.ReplayError, match="new or empty"):
        replay.export_bundles(tmp_path)
    with pytest.raises(FileExistsError):
        replay.replay_bundles(tmp_path / "incoming", tmp_path, "baseline")
    assert prior.read_text() == "previous report"
