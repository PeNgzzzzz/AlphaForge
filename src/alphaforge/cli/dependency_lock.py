"""Compatibility imports for alphaforge.experiments.dependency_lock."""

from alphaforge.experiments.dependency_lock import (
    LOCK_FILE,
    runtime_packages,
    lock_bytes,
    build_dependency_lock,
    read_dependency_lock,
    compare_dependency_lock,
)

__all__ = [
    "LOCK_FILE", "runtime_packages", "lock_bytes", "build_dependency_lock",
    "read_dependency_lock", "compare_dependency_lock",
]
