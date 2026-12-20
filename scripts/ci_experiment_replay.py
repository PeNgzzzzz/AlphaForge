"""Export synthetic experiments and check the installed CLI against trusted local bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENTS = {
    "sweep": ["sweep-signal", "--config", PROJECT / "configs/momentum_example.toml"],
    "walk-forward": [
        "walk-forward-signal", "--config", PROJECT / "configs/stage4_flagship_example.toml",
        "--train-periods", "4", "--test-periods", "3", "--cost-shocks-bps", "2", "3", "252",
    ],
}
# Fix the evidence expected from the two small synthetic fixtures independently of the verifier.
ROWS = {
    "sweep": {"results": 3},
    "walk-forward": {
        "results": 2, "oos_daily": 6, "oos_positions": 24, "oos_trades": 5,
        "candidate_folds": 6, "parameter_stability": 3,
        "oos_attribution": 8, "oos_cost_sensitivity": 8,
    },
}
DEPENDENCY_CHANGES = {
    "numpy": {"saved": "2.4.4", "current": "2.4.3"},
    "six": {"saved": "1.17.0", "current": "1.16.0"},
}
CASES = ("baseline", "python", "platform", *DEPENDENCY_CHANGES)


class ReplayError(RuntimeError):
    """An unexpected result should fail CI, including an unexpected successful verification."""


def _expect(field: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ReplayError(f"{field}: expected {expected!r}, got {actual!r}")


def _cli(
    cwd: Path, *args: str | Path, expected_exit: int = 0, package_dir: Path | None = None,
) -> None:
    """Use this interpreter's installation from a clean working directory."""
    entry = "from alphaforge.cli import main; raise SystemExit(main())"
    prefix = []
    if package_dir is not None:
        entry = "import sys; sys.path.insert(0, sys.argv.pop(1)); " + entry
        prefix = [str(package_dir)]
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", entry, *prefix, *map(str, args)],
        cwd=cwd, text=True, capture_output=True,
    )
    if result.returncode != expected_exit:
        raise ReplayError(
            f"{args[0]} exited {result.returncode}, expected {expected_exit}.\n"
            f"{result.stdout}{result.stderr}"
        )
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")


def _check_reference_lock(lock: Path, reference: Path) -> None:
    """Two fresh installs can agree by accident when a transitive pin is missing."""
    pins = [line.partition("#")[0].strip() for line in reference.read_text().splitlines()]
    expected = sorted(pin for pin in pins if pin)
    _expect("runtime pins", lock.read_text(encoding="ascii").splitlines(), expected)


def export_bundles(bundles: Path, *, reference: Path | None = None) -> None:
    """Publish just the two ZIPs. The producer's run directories disappear on exit."""
    bundles.mkdir(parents=True, exist_ok=True)
    if any(bundles.iterdir()):
        raise ReplayError("Choose a new or empty bundle directory.")
    with TemporaryDirectory(dir=bundles.parent) as temp:
        work = Path(temp)
        for name, options in EXPERIMENTS.items():
            run = work / name
            _cli(
                work, *options, "--parameter", "lookback", "--values", "1", "2", "3",
                "--snapshot-source", "--artifact-dir", run,
            )
            if reference is not None:
                _check_reference_lock(run / "requirements.lock", reference)
            _cli(work, "export-run", "--run-dir", run, "--output", bundles / f"{name}.zip")
            print(f"Exported {name}.zip from Python {platform.python_version()}", flush=True)


def _environment_changes(case: str, check: dict[str, Any]) -> list[str]:
    saved, current = check["saved_versions"], check["current_versions"]
    if case == "python":
        if saved["python"].split(".")[:2] == current["python"].split(".")[:2]:
            raise ReplayError("Expected a different Python minor version.")
        return ["python"]
    if case == "platform":
        if saved["system"] == current["system"]:
            raise ReplayError("Expected a different operating system.")
        return [key for key in ("machine", "system") if saved[key] != current[key]]
    if case == "numpy":
        _expect("saved NumPy", saved["numpy"], DEPENDENCY_CHANGES["numpy"]["saved"])
        _expect("current NumPy", current["numpy"], DEPENDENCY_CHANGES["numpy"]["current"])
        return ["numpy"]
    return []


def check_report(
    report: dict[str, Any], *, name: str, run_id: str, case: str, code_source: str,
) -> None:
    """Verify the live receiver before applying the portable report checks."""
    current = report["fingerprints"]["environment"]["current_versions"]
    if case == "python":
        _expect("current Python", current["python"], platform.python_version())
    if case == "platform":
        _expect("current system", current["system"], platform.system())
        _expect("current machine", current["machine"], platform.machine())
    check_evidence(report, name=name, run_id=run_id, case=case, code_source=code_source)


def check_evidence(
    report: dict[str, Any], *, name: str, run_id: str, case: str, code_source: str,
) -> None:
    """Require exactly the expected drift and an independent match of every result table."""
    _expect("command", report["command"], "verify-run")
    _expect("rtol", report["rtol"], 1e-9)
    _expect("atol", report["atol"], 1e-12)
    _expect("run ID", report["run_id"], run_id)
    _expect("experiment", report["source_command"], EXPERIMENTS[name][0])
    _expect("status", report["status"], "verified" if case == "baseline" else "mismatch")
    _expect("code source", report["code_source"], code_source)
    _expect("input source", report["input_source"], "snapshot")
    for key in ("configuration", "results_status"):
        _expect(key, report[key], "matched")
    for key in ("input_snapshot", "source_snapshot", "summary"):
        _expect(key, report[key]["status"], "matched")
    roles = {"data", "benchmark"} if name == "walk-forward" else {"data"}
    _expect("input roles", set(report["input_snapshot"]["files"]), roles)

    versions = report["fingerprints"]
    _expect("archived code", report["source_snapshot"]["code_sha256"], versions["code"]["saved"])
    changes = {
        "data": [], "universe": [], "code": ["__init__.py"] if case == "source" else [],
        "environment": _environment_changes(case, versions["environment"]),
    }
    for key, fields in changes.items():
        check = versions[key]
        _expect(key, check["status"], "mismatch" if fields else "matched")
        _expect(f"{key} changes", sorted(check.get("changed", [])), fields)
        _expect(f"{key} digest equality", check["saved"] == check["current"], not fields)
    environment = versions["environment"]
    before, after = environment["saved_versions"], environment["current_versions"]
    _expect("runtime components", set(before), set(after))
    actual_changes = sorted(key for key in before if before[key] != after[key])
    _expect("runtime versions", actual_changes, changes["environment"])
    lock = report["dependency_lock"]
    changed = {case: DEPENDENCY_CHANGES[case]} if case in DEPENDENCY_CHANGES else {}
    _expect("dependency lock", lock["status"], "mismatch" if changed else "matched")
    _expect("dependency changes", lock["changed"], changed)

    _expect("table inventory", set(report["tables"]), set(ROWS[name]))
    for table, rows in ROWS[name].items():
        check = report["tables"][table]
        _expect(table, check["status"], "matched")
        _expect(f"{table} saved rows", check["saved_rows"], rows)
        _expect(f"{table} replayed rows", check["replayed_rows"], rows)
        _expect(f"{table} differences", check["different_cells"], 0)


def _verify(
    root: Path, name: str, run_id: str, case: str, output: Path,
    *, snapshot: bool = False, package_dir: Path | None = None,
) -> None:
    source = "snapshot" if snapshot else "installed"
    destination = output / name / ("changed-code" if case == "source" else source)
    _cli(
        root.parent, "verify-run", "--experiment-root", root.name, "--run-id", run_id,
        "--artifact-dir", destination, *(["--use-snapshot-source"] if snapshot else []),
        expected_exit=0 if case == "baseline" else 1, package_dir=package_dir,
    )
    # Exit 1 also covers invalid archives and runtime errors. Those produce no valid report.
    path = destination / "verification.json"
    if not path.is_file():
        raise ReplayError(f"Missing verification report for {name} ({case}, {source}).")
    report = json.loads(path.read_text(encoding="utf-8"))
    check_report(report, name=name, run_id=run_id, case=case, code_source=source)
    print(f"{name} {case} {source}: {report['status']}, matched tables={len(ROWS[name])}", flush=True)


def _changed_package(work: Path) -> Path:
    """Simulate a later checkout without changing the installation or the archived sources."""
    import alphaforge

    parent = work / "later"
    package = shutil.copytree(
        Path(alphaforge.__file__).parent, parent / "alphaforge",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    with (package / "__init__.py").open("a", encoding="utf-8") as stream:
        stream.write("\n# CI control for a later source revision.\n")
    return parent


def _manifest(path: Path) -> dict[str, Any]:
    with ZipFile(path) as archive:
        return json.loads(archive.read("manifest.json"))


def _unpack_artifact(artifact: Path, destination: Path) -> None:
    """Accept exactly the two original bundles from the digest-checked Actions ZIP."""
    expected = sorted(f"{name}.zip" for name in EXPERIMENTS)
    with ZipFile(artifact) as archive:
        _expect("artifact members", sorted(archive.namelist()), expected)
        destination.mkdir()
        for name in expected:
            archive.extract(name, destination)


def replay_bundles(bundles: Path, output: Path, case: str) -> None:
    """Import, move the index, replay, then compare the re-exported payload hashes."""
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        if bundles.is_file():
            _unpack_artifact(bundles, work / "bundles")
            bundles = work / "bundles"
        root = work / "imported"
        ids = {}
        for name in EXPERIMENTS:
            archive = bundles / f"{name}.zip"
            _cli(
                work, "import-run", "--input", archive, "--experiment-root", root,
                *(["--verify"] if case == "baseline" else []),
            )
            with ZipFile(archive) as bundle:
                ids[name] = json.loads(bundle.read("run/metadata.json"))["run_id"]
        root = root.rename(work / "moved")
        later = _changed_package(work) if case == "baseline" else None
        for name, run_id in ids.items():
            _verify(root, name, run_id, case, output)
            if later is not None:
                _verify(root, name, run_id, "source", output, package_dir=later)
            # Use only the snapshot just validated against the installed package.
            _verify(root, name, run_id, case, output, snapshot=True, package_dir=later)
            new_zip = work / f"{name}.zip"
            _cli(
                work, "export-run", "--experiment-root", root, "--run-id", run_id,
                "--output", new_zip,
            )
            if _manifest(new_zip) != _manifest(bundles / new_zip.name):
                raise ReplayError(f"{name} payload changed on re-export.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    producer = commands.add_parser("export")
    consumer = commands.add_parser("replay", help="Execute only snapshots from a trusted source.")
    producer.add_argument("--bundles", type=Path, required=True)
    consumer.add_argument(
        "--bundles", type=Path, required=True, help="Local bundle directory or raw Actions ZIP.",
    )
    consumer.add_argument("--case", choices=CASES, required=True)
    consumer.add_argument("--output", type=Path, required=True, help="New report directory.")
    args = parser.parse_args()
    if args.command == "export":
        export_bundles(args.bundles.resolve(), reference=PROJECT / ".github/replay-requirements.txt")
    else:
        replay_bundles(args.bundles.resolve(), args.output.resolve(), args.case)


if __name__ == "__main__":
    main()
