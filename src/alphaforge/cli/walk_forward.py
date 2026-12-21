"""Walk-forward command metadata and compatibility imports for Python callers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from alphaforge.common import AlphaForgeConfig
from alphaforge.research.metadata import build_artifact_research_context, scalar_or_none, series_to_metadata_dict
from alphaforge.research.pipeline import ExperimentInputs
from alphaforge.research.training import (
    build_walk_forward_folds,
    evaluate_walk_forward_slice,
    extract_unique_dates,
    extract_walk_forward_selection_score,
    normalize_walk_forward_selection_metric,
    select_augmented_dates,
)
from alphaforge.research.walk_forward import (
    WalkForwardResult,
    run_walk_forward_parameter_selection,
    run_walk_forward_with_details,
)

__all__ = [
    "WalkForwardResult",
    "build_walk_forward_artifact_metadata",
    "build_walk_forward_artifact_metadata_from_config",
    "build_walk_forward_folds",
    "evaluate_walk_forward_slice",
    "extract_unique_dates",
    "extract_walk_forward_selection_score",
    "normalize_walk_forward_selection_metric",
    "run_walk_forward_parameter_selection",
    "run_walk_forward_with_details",
    "select_augmented_dates",
]


def build_walk_forward_artifact_metadata(
    *,
    config_path: str,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str,
    fold_results: pd.DataFrame,
    overall_summary: pd.Series,
    research_context: dict[str, Any],
) -> dict[str, Any]:
    """Build enriched metadata for a walk-forward artifact bundle."""
    selected_values = pd.Series(dtype=float)
    if "selected_parameter_value" in fold_results.columns:
        selected_values = pd.to_numeric(
            fold_results["selected_parameter_value"],
            errors="coerce",
        ).dropna()

    selection_distribution: dict[str, int] = {}
    if not selected_values.empty:
        value_counts = selected_values.value_counts(sort=False).sort_index()
        selection_distribution = {
            _format_compact_numeric(float(value)): int(count)
            for value, count in value_counts.items()
        }

    return {
        "command": "walk-forward-signal",
        "config": config_path,
        "parameter": parameter_name,
        "values": values,
        "train_periods": train_periods,
        "test_periods": test_periods,
        "selection_metric": selection_metric,
        "row_count": int(len(fold_results)),
        "overall_summary": series_to_metadata_dict(overall_summary),
        "research_context": research_context,
        "fold_count": int(len(fold_results)),
        "selected_parameter_values": [
            scalar_or_none(value)
            for value in sorted(selected_values.unique().tolist())
        ],
        "selection_distribution": selection_distribution,
        "test_period_start": (
            str(fold_results["test_start"].min())
            if "test_start" in fold_results.columns and not fold_results.empty
            else None
        ),
        "test_period_end": (
            str(fold_results["test_end"].max())
            if "test_end" in fold_results.columns and not fold_results.empty
            else None
        ),
    }


def build_walk_forward_artifact_metadata_from_config(
    config: AlphaForgeConfig,
    *,
    config_path: str,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str,
    fold_results: pd.DataFrame,
    overall_summary: pd.Series,
    inputs: ExperimentInputs | None = None,
) -> dict[str, Any]:
    """Build enriched Stage 4 metadata for a walk-forward artifact bundle."""
    return build_walk_forward_artifact_metadata(
        config_path=config_path,
        parameter_name=parameter_name,
        values=values,
        train_periods=train_periods,
        test_periods=test_periods,
        selection_metric=selection_metric,
        fold_results=fold_results,
        overall_summary=overall_summary,
        research_context=build_artifact_research_context(config, inputs=inputs),
    )


def _format_compact_numeric(value: float) -> str:
    """Render numeric parameter values without unnecessary decimals."""
    if pd.isna(value):
        return "NaN"
    return str(int(value))
