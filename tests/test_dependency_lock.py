"""An experiment lock records only the active, installable runtime pins."""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaforge.experiments import dependency_lock as locks
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.experiment_fingerprints import CORE_DEPENDENCIES, environment_version


@pytest.fixture
def packages(monkeypatch):
    installed = {name: "1.0" for name in (*CORE_DEPENDENCIES, "packaging", "tomli")}
    requirements = {}
    reads = []

    def version(name):
        reads.append(name)
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(locks, "package_metadata", SimpleNamespace(
        version=version, requires=requirements.get,
        PackageNotFoundError=metadata.PackageNotFoundError,
    ))
    return installed, requirements, reads


def _environment() -> dict[str, str]:
    return {name: "1.0" for name in CORE_DEPENDENCIES}


def _metadata(lock):
    return {
        "dependency_lock": lock,
        "research_context": {
            "experiment_fingerprints": {"environment": {"versions": _environment()}},
        },
    }


def test_lock_follows_active_markers_extras_and_cycles_in_stable_order(packages):
    installed, requirements, reads = packages
    installed.update({"a-package": "2.1", "extra-feature": "3.0", "pytest": "9.0"})
    requirements.update({
        "matplotlib": ["A_Package[plot]>=2.0", 'omitted; python_version < "3"'],
        "pandas": ["a.package", 'pytest; extra == "dev"'],
        "a-package": ['Extra.Feature; extra == "plot"', "numpy"],
        "extra-feature": ["a-package[plot]"],
    })
    first = locks.build_dependency_lock(_environment())
    assert set(first["packages"]) == set(installed) - {"pytest", "tomli"}
    assert "omitted" not in reads and "pytest" not in reads
    assert reads.count("a-package") == 1
    expected = "".join(f"{k}=={v}\n" for k, v in sorted(first["packages"].items())).encode()
    assert locks.lock_bytes(first["packages"]) == expected
    assert first["sha256"] == hashlib.sha256(expected).hexdigest()
    requirements["pandas"].reverse()
    assert locks.build_dependency_lock(_environment()) == first
    assert "tomli" in locks.runtime_packages({**_environment(), "tomli": "1.0"})


@pytest.mark.parametrize("requirement, message", [
    ("not-installed", "missing runtime package"),
    ("pandas>=2", "violates"),
    ("bad requirement!", "Invalid installed"),
    ("local @ file:///private/local.whl", "direct reference"),
])
def test_lock_rejects_incomplete_or_nonportable_dependencies(packages, requirement, message):
    _, requirements, _ = packages
    requirements["numpy"] = [requirement]
    with pytest.raises(WorkflowError, match=message) as error:
        locks.build_dependency_lock(_environment())
    assert "local.whl" not in str(error.value)


def test_version_drift_during_capture_is_not_published(packages):
    installed, _, _ = packages
    installed["numpy"] = "1.1"
    with pytest.raises(WorkflowError, match="changed"):
        locks.build_dependency_lock(_environment())


@pytest.mark.parametrize("name,version", [
    ("-r", "1.0"), ("package\nother", "1"), ("pandas", "2.0\n--extra-index-url example"),
    ("numpy", "*"), ("package", None),
])
def test_lock_text_never_accepts_options_or_version_ranges(name, version):
    with pytest.raises(WorkflowError, match="dependency lock"):
        locks.lock_bytes({name: version})


def test_saved_lock_validates_offline_and_names_changed_and_missing_pins(packages, tmp_path):
    installed, dependencies, reads = packages
    dependencies["matplotlib"] = ["helper"]
    installed["helper"] = "4.2.1"
    lock = locks.build_dependency_lock(_environment())
    (tmp_path / "requirements.lock").write_bytes(locks.lock_bytes(lock["packages"]))
    reads.clear()
    del installed["helper"]
    installed.update({"packaging": "1.1", "unrelated": "9"})
    saved = locks.read_dependency_lock(tmp_path, _metadata(lock))
    assert not reads
    diff = locks.compare_dependency_lock(saved)
    assert diff["status"] == "mismatch"
    assert diff["changed"] == {
        "helper": {"saved": "4.2.1", "current": None},
        "packaging": {"saved": "1.0", "current": "1.1"},
    }
    assert "unrelated" not in reads


def test_unexpected_lock_size_is_rejected_before_reading_contents(packages, tmp_path, monkeypatch):
    lock = locks.build_dependency_lock(_environment())
    path = tmp_path / "requirements.lock"
    path.write_bytes(locks.lock_bytes(lock["packages"]) + b"\n")

    def unexpected_read(path):
        pytest.fail(f"Should not read the oversized lock at {path}")

    monkeypatch.setattr(Path, "read_bytes", unexpected_read)
    with pytest.raises(WorkflowError, match="modified requirements.lock"):
        locks.read_dependency_lock(tmp_path, _metadata(lock))


def test_lock_cannot_disagree_with_original_environment_even_if_rehashed(packages, tmp_path):
    lock = locks.build_dependency_lock(_environment())
    lock["packages"]["numpy"] = "1.1"
    payload = locks.lock_bytes(lock["packages"])
    lock["sha256"] = hashlib.sha256(payload).hexdigest()
    (tmp_path / "requirements.lock").write_bytes(payload)
    with pytest.raises(WorkflowError, match="conflicts"):
        locks.read_dependency_lock(tmp_path, _metadata(lock))


def test_installed_project_lock_has_no_checkout_or_development_packages():
    versions = environment_version()["versions"]
    pins = locks.runtime_packages(versions)
    assert {"packaging", "python-dateutil", *CORE_DEPENDENCIES} <= pins.keys()
    assert not ({"alphaforge", "pytest", "pip", "wheel"} & pins.keys())
    assert all(pins[name] == metadata.version(name) for name in pins)
    assert str(Path.cwd()).encode() not in locks.lock_bytes(pins)
