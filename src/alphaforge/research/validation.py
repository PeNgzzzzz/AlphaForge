"""Shared validation helpers for research workflows."""

from __future__ import annotations

import pandas as pd

from alphaforge.common import AlphaForgeConfig, WorkflowError
from alphaforge.common.validation import normalize_positive_int as _common_positive_int

__all__ = ["normalize_positive_int", "validate_diagnostics_column"]


def normalize_positive_int(value: int, *, parameter_name: str) -> int:
    """Validate positive integer workflow parameters."""
    return _common_positive_int(
        value,
        parameter_name=parameter_name,
        error_factory=WorkflowError,
    )


def validate_diagnostics_column(
    dataset: pd.DataFrame,
    config: AlphaForgeConfig,
) -> None:
    """Ensure the configured diagnostics label exists in the built dataset."""
    forward_return_column = config.diagnostics.forward_return_column
    if forward_return_column not in dataset.columns:
        raise WorkflowError(
            "The configured diagnostics.forward_return_column is not present in the built dataset: "
            f"{forward_return_column}."
        )
