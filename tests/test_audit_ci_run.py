"""Offline acceptance of downloaded PR evidence, independent of the Actions service."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import audit_ci_run

        yield audit_ci_run


@pytest.fixture
def run():
    return {
        "name": "CI", "id": 42, "event": "pull_request", "path": ".github/workflows/ci.yml",
        "run_attempt": 2, "head_sha": "a" * 40, "status": "completed", "conclusion": "success",
    }


@pytest.fixture
def jobs(run, audit):
    return [
        {
            "name": name, "run_id": run["id"], "head_sha": run["head_sha"],
            "run_attempt": 2, "status": "completed", "conclusion": "success",
            "steps": [
                {"name": "Install dependencies", "conclusion": "success"},
                {"name": "Run the full suite with warnings as errors", "conclusion": "success"},
            ],
        }
        for name in sorted(audit.JOBS)
    ]


def test_complete_attempt_needs_all_eight_tests_and_five_receivers(audit, run, jobs):
    assert len(audit.TESTS) == 8
    assert set(audit.RECEIVERS) == set(audit.replay.CASES)
    assert len(jobs) == 15
    audit.check_jobs(run, jobs, 42, run["head_sha"])
    with pytest.raises(audit.replay.ReplayError, match="head_sha"):
        audit.check_jobs(run, jobs, 42, "b" * 40)
    with pytest.raises(audit.replay.ReplayError, match="job inventory"):
        audit.check_jobs(run, jobs[:-1], 42, run["head_sha"])
    # A duplicate floating job can hide a missing pinned job even with 15 successes.
    pinned = next(job for job in jobs if "pandas==2.3.3" in job["name"])
    pinned["name"] = "Test (Python 3.13, pandas)"
    with pytest.raises(audit.replay.ReplayError, match="job inventory"):
        audit.check_jobs(run, jobs, 42, run["head_sha"])


@pytest.mark.parametrize("field, value", [
    ("run_attempt", 1), ("head_sha", "b" * 40), ("run_id", 43),
    ("conclusion", "cancelled"), ("conclusion", "failure"), ("status", "queued"),
])
def test_green_aggregate_cannot_hide_an_incomplete_or_unrelated_job(audit, run, jobs, field, value):
    next(job for job in jobs if "macos" in job["name"])[field] = value
    with pytest.raises(audit.replay.ReplayError):
        audit.check_jobs(run, jobs, 42, run["head_sha"])


def test_skipping_the_suite_inside_a_green_job_fails(audit, run, jobs):
    next(job for job in jobs if job["name"] in audit.TESTS)["steps"][1]["conclusion"] = "skipped"
    with pytest.raises(audit.replay.ReplayError, match="full suite"):
        audit.check_jobs(run, jobs, 42, run["head_sha"])


@pytest.fixture
def artifacts(tmp_path, run):
    names = ["experiment-bundles", "replay-baseline", "replay-platform", "replay-python",
             "replay-numpy", "replay-six"]
    items = []
    for index, name in enumerate(names, 1):
        data = name.encode()
        (tmp_path / f"{index}.zip").write_bytes(data)
        items.append({
            "name": name + "-2", "id": index, "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "workflow_run": {"id": run["id"], "head_sha": run["head_sha"]},
        })
    return items


def test_only_the_selected_attempt_can_supply_a_receiver(audit, run, artifacts, tmp_path):
    older = dict(artifacts[-1], name="replay-six-1", id=99)
    assert len(audit.checked_artifacts(tmp_path, run, artifacts + [older])) == 6
    for other in (older, artifacts[0]):
        with pytest.raises(audit.replay.ReplayError, match="inventory"):
            audit.checked_artifacts(tmp_path, run, artifacts[:-1] + [other])


def test_digest_and_producer_identity_are_checked_before_reading_reports(
    audit, run, artifacts, tmp_path,
):
    artifacts[0]["workflow_run"]["id"] = 41
    with pytest.raises(audit.replay.ReplayError, match="artifact run ID"):
        audit.checked_artifacts(tmp_path, run, artifacts)
    artifacts[0]["workflow_run"]["id"] = 42
    (tmp_path / "3.zip").write_bytes(b"another archive")
    with pytest.raises(audit.replay.ReplayError, match="digest"):
        audit.checked_artifacts(tmp_path, run, artifacts)


def test_missing_changed_code_control_cannot_pass_as_baseline(audit):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for experiment in ("sweep", "walk-forward"):
            for mode in ("installed", "snapshot"):
                for name in ("verification.json", "report.txt"):
                    archive.writestr(f"{experiment}/{mode}/{name}", b"")
    with pytest.raises(audit.replay.ReplayError, match="baseline reports"):
        audit.check_reports(data.getvalue(), "baseline", {})


def test_receiver_requires_the_same_producer_and_expected_platform(audit):
    versions = {"system": "Linux", "machine": "x86_64", "python": "3.14.10"}
    saved = {key: {"sha256": key} for key in ("code", "environment", "universe", "data")}
    saved["environment"]["versions"] = versions
    metadata = {
        "research_context": {"experiment_fingerprints": saved},
        "dependency_lock": {"sha256": "original"},
    }
    report = {
        "fingerprints": {key: {"saved": key} for key in saved},
        "dependency_lock": {"sha256": "original"},
    }
    current = dict(versions, system="Darwin", machine="arm64")
    report["fingerprints"]["environment"].update(saved_versions=versions, current_versions=current)
    audit.check_receiver(report, metadata, "platform")
    with pytest.raises(audit.replay.ReplayError, match="receiver Python"):
        audit.check_receiver(report, metadata, "python")
    current["system"] = "Linux"
    with pytest.raises(audit.replay.ReplayError, match="macOS host"):
        audit.check_receiver(report, metadata, "platform")
    report["fingerprints"]["code"]["saved"] = "unrelated"
    with pytest.raises(audit.replay.ReplayError, match="producer code"):
        audit.check_receiver(report, metadata, "baseline")
