"""Tests for project runtime and CI metadata."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tomllib

from packaging.requirements import Requirement
from packaging.version import Version
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"


def test_project_and_local_python_target_314() -> None:
    """Keep the package floor aligned with the interpreter selected for development."""
    project = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())["project"]
    runtime = (PROJECT_ROOT / ".python-version").read_text().strip()
    assert runtime == "3.14"
    assert project["requires-python"] == f">={runtime}"
    assert "tomli" not in {Requirement(dep).name.lower() for dep in project["dependencies"]}
    assert "matplotlib>=3.10.9" in project["dependencies"]
    assert "numpy>=2.2.6" in project["dependencies"]
    assert "packaging>=23.2" in project["dependencies"]
    assert "pandas>=2.3.3" in project["dependencies"]
    assert "pyarrow>=24.0.0" in project["dependencies"]
    assert project["optional-dependencies"]["dev"] == ["pytest>=9,<10"]


def test_pull_requests_run_one_required_check() -> None:
    """Keep the branch protection name and use the project's single reference runtime."""
    workflow = WORKFLOW.read_text()
    assert "pull_request:" in workflow and "push:" not in workflow
    assert "contents: read" in workflow and "persist-credentials: false" in workflow
    jobs = workflow.split("jobs:\n", 1)[1]
    assert re.findall(r"^  ([\w-]+):", jobs, re.MULTILINE) == ["required-checks"]
    assert "matrix:" not in jobs and "continue-on-error" not in jobs
    assert "python-version-file: .python-version" in jobs
    assert "-r .github/replay-requirements.txt" in jobs
    assert "python -m pip check" in jobs


def test_ci_full_suite_fails_on_warnings(tmp_path: Path) -> None:
    """Exercise the workflow command with the project's real pytest configuration."""
    commands = re.findall(r"^\s*run: (python -m pytest .+)$", WORKFLOW.read_text(), re.MULTILINE)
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
