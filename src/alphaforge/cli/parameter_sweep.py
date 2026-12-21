"""Metadata for sweep commands and compatibility imports for Python callers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from alphaforge.common import AlphaForgeConfig
from alphaforge.research.metadata import build_artifact_research_context, dataframe_records
from alphaforge.research.parameter_sweep import (
    normalize_sweep_values,
    rank_sweep_candidates,
    replace_signal_parameter,
    run_signal_parameter_sweep,
)
from alphaforge.research.pipeline import ExperimentInputs


def build_sweep_artifact_metadata(
    config: AlphaForgeConfig,
    *,
    config_path: str,
    parameter_name: str,
    values: list[int],
    results: pd.DataFrame,
    inputs: ExperimentInputs | None = None,
) -> dict[str, Any]:
    """Build enriched Stage 4 metadata for a sweep artifact bundle."""
    ranked_results = rank_sweep_candidates(results)

    return {
        "command": "sweep-signal",
        "config": config_path,
        "parameter": parameter_name,
        "values": values,
        "row_count": int(len(results)),
        "research_context": build_artifact_research_context(config, inputs=inputs),
        "best_candidate": (
            dataframe_records(ranked_results.head(1))[0]
            if not ranked_results.empty
            else None
        ),
        "top_candidates": dataframe_records(ranked_results.head(3)),
    }


__all__ = [
    "build_sweep_artifact_metadata",
    "normalize_sweep_values",
    "replace_signal_parameter",
    "run_signal_parameter_sweep",
]
