"""Audit a saved GitHub Actions PR run without executing any archived code."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

if __package__:
    from . import ci_experiment_replay as replay
else:
    import ci_experiment_replay as replay


TESTS = {
    *(f"Test (Python 3.{minor}, pandas)" for minor in range(10, 15)),
    *(f"Test (Python 3.13, pandas=={version})" for version in ("2.3.3", "3.0.2", "3.1.2")),
}
RECEIVERS = {
    "baseline": "baseline, ubuntu-24.04",
    "python": "python, ubuntu-24.04, 3.13",
    "platform": "platform, macos-15",
    "numpy": "numpy, ubuntu-24.04, numpy==2.4.3",
    "six": "six, ubuntu-24.04, six==1.16.0",
}
JOBS = TESTS | {"export-experiments", "required-checks"} | {
    f"replay-experiments ({receiver})" for receiver in RECEIVERS.values()
}


def check_jobs(run: dict, jobs: list[dict], run_id: int, head: str) -> None:
    """A green aggregate alone cannot detect a removed matrix entry or stale attempt."""
    replay._expect("workflow", run["path"], ".github/workflows/ci.yml")
    replay._expect("event", run["event"], "pull_request")
    replay._expect("run ID", run["id"], run_id)
    replay._expect("job inventory", sorted(job["name"] for job in jobs), sorted(JOBS))
    for record in [run, *jobs]:
        for field, expected in (
            ("head_sha", head), ("run_attempt", run["run_attempt"]),
            ("status", "completed"), ("conclusion", "success"),
        ):
            replay._expect(f"{record['name']} {field}", record[field], expected)
    for job in jobs:
        replay._expect("job run ID", job["run_id"], run_id)
        if job["name"] in TESTS:
            steps = {step["name"]: step["conclusion"] for step in job["steps"]}
            for step in ("Install dependencies", "Run the full suite with warnings as errors"):
                replay._expect(f"{job['name']} {step}", steps.get(step), "success")


def checked_artifacts(directory: Path, run: dict, artifacts: list[dict]) -> dict[str, bytes]:
    """Bind each raw ZIP to its API digest, workflow run, head and attempt."""
    suffix = f"-{run['run_attempt']}"
    current = [item for item in artifacts if item["name"].endswith(suffix)]
    names = ["experiment-bundles", *(f"replay-{case}" for case in replay.CASES)]
    replay._expect(
        "artifact inventory", sorted(item["name"] for item in current),
        sorted(name + suffix for name in names),
    )
    archives = {}
    for item in current:
        origin = item["workflow_run"]
        replay._expect("artifact run ID", origin["id"], run["id"])
        replay._expect("artifact head", origin["head_sha"], run["head_sha"])
        name = item["name"].removesuffix(suffix)
        data = (directory / f"{int(item['id'])}.zip").read_bytes()
        replay._expect(f"{name} digest", "sha256:" + hashlib.sha256(data).hexdigest(), item["digest"])
        archives[name] = data
    return archives


def read_bundles(data: bytes) -> dict[str, dict]:
    metadata = {}
    with ZipFile(BytesIO(data)) as outer:
        replay._expect(
            "bundle inventory", sorted(outer.namelist()),
            sorted(f"{name}.zip" for name in replay.EXPERIMENTS),
        )
        for name in replay.EXPERIMENTS:
            with ZipFile(BytesIO(outer.read(f"{name}.zip"))) as bundle:
                metadata[name] = json.loads(bundle.read("run/metadata.json"))
    return metadata


def check_receiver(report: dict, metadata: dict, case: str) -> None:
    """Compare against the producer and the hosted target, independent of this machine."""
    saved = metadata["research_context"]["experiment_fingerprints"]
    for key in ("code", "data", "universe", "environment"):
        replay._expect(f"producer {key}", report["fingerprints"][key]["saved"], saved[key]["sha256"])
    replay._expect(
        "producer lock", report["dependency_lock"]["sha256"], metadata["dependency_lock"]["sha256"],
    )
    environment = report["fingerprints"]["environment"]
    before = environment["saved_versions"]
    after = environment["current_versions"]
    replay._expect("producer versions", before, saved["environment"]["versions"])
    replay._expect("producer host", (before["system"], before["machine"]), ("Linux", "x86_64"))
    replay._expect("producer Python", before["python"].split(".")[:2], ["3", "14"])
    if case == "platform":
        replay._expect("macOS host", (after["system"], after["machine"]), ("Darwin", "arm64"))
    if case == "python":
        replay._expect("receiver Python", after["python"].split(".")[:2], ["3", "13"])


def check_reports(data: bytes, scenario: str, metadata: dict[str, dict]) -> list[dict]:
    modes = ["installed", "snapshot"]
    if scenario == "baseline":
        modes.append("changed-code")
    expected = [
        f"{name}/{mode}/{file}" for name in replay.EXPERIMENTS for mode in modes
        for file in ("verification.json", "report.txt")
    ]
    reports = []
    with ZipFile(BytesIO(data)) as archive:
        replay._expect(f"{scenario} reports", sorted(archive.namelist()), sorted(expected))
        for name in replay.EXPERIMENTS:
            for mode in modes:
                prefix = f"{name}/{mode}/"
                report = json.loads(archive.read(prefix + "verification.json"))
                case = "source" if mode == "changed-code" else scenario
                replay.check_evidence(
                    report, name=name, run_id=metadata[name]["run_id"], case=case,
                    code_source="snapshot" if mode == "snapshot" else "installed",
                )
                check_receiver(report, metadata[name], case)
                heading = archive.read(prefix + "report.txt").decode().splitlines()[:1]
                replay._expect(f"{prefix}text", heading, [f"Verification: {report['status']}"])
                reports.append(report)
    return reports


def audit(directory: Path, run_id: int, head: str) -> dict[str, Any]:
    run = json.loads((directory / "run.json").read_bytes())
    jobs = json.loads((directory / "jobs.json").read_bytes())["jobs"]
    check_jobs(run, jobs, run_id, head)
    artifacts = json.loads((directory / "artifacts.json").read_bytes())["artifacts"]
    archives = checked_artifacts(directory, run, artifacts)
    metadata = read_bundles(archives["experiment-bundles"])
    reports = [
        report for case in replay.CASES
        for report in check_reports(archives[f"replay-{case}"], case, metadata)
    ]
    return {
        "run_id": run_id, "head_sha": head, "attempt": run["run_attempt"],
        "jobs": len(jobs), "artifacts": len(archives), "reports": len(reports),
        "status": dict(Counter(report["status"] for report in reports)),
        "results_status": dict(Counter(report["results_status"] for report in reports)),
        "matched_tables": sum(len(report["tables"]) for report in reports),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--head", required=True, help="Full PR head commit SHA")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.run_id, args.head), indent=2))
