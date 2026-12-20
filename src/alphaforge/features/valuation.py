"""Valuation-style features derived from PIT fundamentals and close prices."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alphaforge.common.validation import (
    normalize_unique_non_empty_string_sequence as _common_string_sequence,
)
from alphaforge.data import validate_ohlcv
from alphaforge.data.adjusted_prices import as_traded_columns
from alphaforge.features.fundamentals_join import fundamental_column_name


def attach_fundamental_price_ratios(
    frame: pd.DataFrame,
    *,
    metrics: Sequence[str],
) -> pd.DataFrame:
    """Attach conservative fundamental-to-price valuation ratios.

    Each output divides ``fundamental_<metric>`` by the as-traded close and is named
    ``valuation_<metric>_to_price``. The function assumes the referenced
    fundamental columns were already attached with point-in-time-safe
    availability semantics.

    Timing convention:
    - each feature row is anchored at the close of ``date``
    - the numerator uses the latest PIT-available fundamental metric
    - the denominator is the as-traded close, in the numerator's per-share units
    """
    dataset = validate_ohlcv(frame, source="valuation feature input").copy()
    close_column, _ = as_traded_columns(dataset)
    selected_metrics = _normalize_valuation_metrics(metrics)
    output_columns = {
        metric_name: _valuation_column_name(metric_name)
        for metric_name in selected_metrics
    }
    if len(set(output_columns.values())) != len(output_columns):
        raise ValueError(
            "valuation_metrics contains metric names that normalize to the same "
            "valuation output column."
        )

    conflicting_columns = [
        column_name
        for column_name in output_columns.values()
        if column_name in dataset.columns
    ]
    if conflicting_columns:
        conflict_text = ", ".join(conflicting_columns)
        raise ValueError(
            "research dataset already contains valuation output columns: "
            f"{conflict_text}."
        )

    missing_columns = [
        fundamental_column_name(metric_name)
        for metric_name in selected_metrics
        if fundamental_column_name(metric_name) not in dataset.columns
    ]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(
            "valuation feature input is missing required fundamental columns: "
            f"{missing_text}."
        )

    for metric_name, output_column in output_columns.items():
        fundamental_column = fundamental_column_name(metric_name)
        values = pd.to_numeric(dataset[fundamental_column], errors="coerce")
        invalid_values = dataset[fundamental_column].notna() & values.isna()
        if invalid_values.any():
            raise ValueError(
                "valuation feature input contains invalid numeric values in "
                f"{fundamental_column!r}."
            )
        dataset[output_column] = values.div(dataset[close_column])
        dataset[output_column] = dataset[output_column].mask(
            ~np.isfinite(dataset[output_column])
        )

    return dataset


def _normalize_valuation_metrics(metrics: Sequence[str]) -> tuple[str, ...]:
    """Validate valuation metric selection."""
    normalized_metrics = _common_string_sequence(
        metrics,
        parameter_name="valuation_metrics",
        allow_scalar=True,
        item_error_message="valuation_metrics must contain only non-empty strings.",
        duplicate_error_message=(
            "valuation_metrics must not contain duplicate metric names."
        ),
    )
    if not normalized_metrics:
        raise ValueError("valuation_metrics must contain at least one metric name.")
    return normalized_metrics


def _valuation_column_name(metric_name: str) -> str:
    """Build the valuation output column name for one metric."""
    fundamental_column = fundamental_column_name(metric_name)
    normalized_metric = fundamental_column.removeprefix("fundamental_")
    return f"valuation_{normalized_metric}_to_price"
