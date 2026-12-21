"""Shared exception types for AlphaForge."""

from __future__ import annotations

__all__ = ["AlphaForgeError", "WorkflowError"]


class AlphaForgeError(ValueError):
    """Base class for AlphaForge validation and workflow errors."""


class WorkflowError(AlphaForgeError):
    """Raised when a research workflow cannot run with the given settings or data."""
