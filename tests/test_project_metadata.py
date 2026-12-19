"""Tests for project runtime and CI metadata."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from textwrap import dedent

from packaging.requirements import Requirement
from packaging.version import Version
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"


def _test_job() -> str:
    return WORKFLOW.read_text().split("  test:\n", 1)[1].split("  export-experiments:", 1)[0]


def test_project_requires_python_310_plus_and_modern_dependencies() -> None:
    """Package metadata should reflect the supported runtime floor."""
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
    project = pyproject["project"]

    assert project["requires-python"] == ">=3.10"
    assert "matplotlib>=3.10.9" in project["dependencies"]
    assert "numpy>=2.2.6" in project["dependencies"]
    assert "packaging>=23.2" in project["dependencies"]
    assert "pandas>=2.3.3" in project["dependencies"]
    assert "pyarrow>=24.0.0" in project["dependencies"]
    assert "tomli>=2.4.1; python_version < '3.11'" in project["dependencies"]
    assert project["optional-dependencies"]["dev"] == ["pytest>=9,<10"]


def test_ci_matrix_covers_supported_python_versions() -> None:
    """Keep the floating dependency jobs on every supported Python minor."""
    base = _test_job().split("        include:", 1)[0]
    assert 'pandas: ["pandas"]' in base
    assert sorted(re.findall(r'- "(3\.\d+)"', base)) == ["3.10", "3.11", "3.12", "3.13", "3.14"]


def test_ci_pins_pandas_versions_on_one_python() -> None:
    """The minimum, replay reference and new default parser must stay covered."""
    job = _test_job()
    include = job.split("        include:", 1)[1].split("    steps:", 1)[0]
    pairs = re.findall(r'- python-version: "([^"]+)"\s+pandas: "([^"]+)"', include)
    assert sorted(pairs) == [
        ("3.13", "pandas==2.3.3"),
        ("3.13", "pandas==3.0.2"),
        ("3.13", "pandas==3.1.2"),
    ]
    assert "exclude:" not in job and "continue-on-error" not in job
    assert "fail-fast: false" in job
    assert "python-version: ${{ matrix.python-version }}" in job
    assert "PANDAS_SPEC: ${{ matrix.pandas }}" in job
    assert "python -m pip install --upgrade -e '.[dev]' \"$PANDAS_SPEC\"" in job
    assert "python -m pip check" in job
    assert "replay-requirements.txt" not in job


def test_ci_full_suite_fails_on_warnings(tmp_path: Path) -> None:
    """Exercise the workflow command with the project's real pytest configuration."""
    commands = re.findall(r"^\s*run: (python -m pytest .+)$", _test_job(), re.MULTILINE)
    assert len(commands) == 1
    command = shlex.split(commands[0])
    assert command == ["python", "-m", "pytest", "-q", "-W", "error"]

    (tmp_path / "pyproject.toml").write_bytes((PROJECT_ROOT / "pyproject.toml").read_bytes())
    tests = tmp_path / "tests"
    tests.mkdir()
    categories = ["FutureWarning", "DeprecationWarning", "RuntimeWarning"]
    for category in categories:
        (tests / f"test_{category}.py").write_text(
            "import warnings\n\ndef test_probe():\n"
            f"    warnings.warn('CI probe', {category})\n"
        )
    completed = subprocess.run(
        [sys.executable, *command[1:]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTEST_ADDOPTS": "",
            "PYTHONWARNINGS": "",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
    )
    assert completed.returncode == pytest.ExitCode.TESTS_FAILED, completed.stdout + completed.stderr
    for category in categories:
        assert f"{category}: CI probe" in completed.stdout


def test_ci_exposes_stable_required_check() -> None:
    """Branch protection should depend on one stable aggregate check."""
    workflow_text = WORKFLOW.read_text().split("  required-checks:")[1]

    assert "name: required-checks" in workflow_text
    for job in ("test", "export-experiments", "replay-experiments"):
        assert f"      - {job}\n" in workflow_text
    assert "if: ${{ always() }}" in workflow_text


@pytest.mark.parametrize("job", ["test", "export-experiments", "replay-experiments"])
@pytest.mark.parametrize("outcome", ["success", "failure", "skipped", "cancelled"])
def test_required_check_only_passes_when_every_prerequisite_succeeds(job, outcome):
    """Run the actual shell gate with the same fixed result strings Actions would supply."""
    gate = WORKFLOW.read_text().split("  required-checks:")[1]
    script = dedent(gate.split("run: |\n", 1)[1])
    for prerequisite in ("test", "export-experiments", "replay-experiments"):
        result = outcome if prerequisite == job else "success"
        script = script.replace("${{ needs." + prerequisite + ".result }}", result)
    completed = subprocess.run(["bash", "-ec", script], capture_output=True, text=True)
    assert completed.returncode == (0 if outcome == "success" else 1), completed.stderr


def test_replay_jobs_share_only_this_runs_artifact_and_omit_original_inputs():
    workflow = WORKFLOW.read_text()
    producer = workflow.split("  export-experiments:")[1].split("  replay-experiments:")[0]
    consumer = workflow.split("  replay-experiments:")[1].split("  required-checks:")[0]
    assert "contents: read" in workflow and "pull_request_target:" not in workflow
    assert "ci_experiment_replay.py export" in producer and "/bundles/*.zip" in producer
    assert "artifact: ${{ steps.publish.outputs.artifact-id }}" in producer
    assert "needs: export-experiments" in consumer
    assert "artifact-ids: ${{ needs.export-experiments.outputs.artifact }}" in consumer
    assert "digest-mismatch: error" in consumer
    assert "skip-decompress: true" in consumer
    assert '--bundles "$RUNNER_TEMP"/incoming/*' in consumer
    assert "test ! -e configs" in consumer and "test ! -e data" in consumer
    assert "ci_experiment_replay.py replay" in consumer
    assert "verification.json" in consumer and "report.txt" in consumer
    assert "continue-on-error" not in consumer
    for job in (producer, consumer):
        assert "persist-credentials: false" in job
        assert "-r .github/replay-requirements.txt" in job
        assert "python -m venv" in job


def test_replay_pillow_pin_includes_security_fixes() -> None:
    """Matching producer and receiver locks alone cannot catch a shared downgrade."""
    reference = PROJECT_ROOT / ".github" / "replay-requirements.txt"
    lines = (line.partition("#")[0].strip() for line in reference.read_text().splitlines())
    pins = [Requirement(line) for line in lines if line]
    (pillow,) = [pin for pin in pins if pin.name.lower() == "pillow"]
    assert pillow.marker is None and not pillow.extras and pillow.url is None
    (spec,) = pillow.specifier
    assert spec.operator == "=="
    version = Version(spec.version)
    assert not version.is_prerelease
    assert version >= Version("13.0.0")


def test_local_python_version_targets_314() -> None:
    """Local version-manager metadata should target the newest CI runtime."""
    assert (PROJECT_ROOT / ".python-version").read_text().strip() == "3.14"
