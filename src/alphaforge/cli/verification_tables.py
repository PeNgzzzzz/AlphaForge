"""Keyed comparison of saved CSVs and fresh experiment results."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphaforge.cli.errors import WorkflowError

RTOL = 1e-9
ATOL = 1e-12
_SAMPLE_LIMIT = 5

_TABLE_KEYS = {
    "oos_daily": ["date"],
    "oos_positions": ["date", "symbol"],
    "oos_trades": ["date", "symbol"],
    "candidate_folds": ["fold_index", "parameter_value"],
    "parameter_stability": ["parameter_value"],
    "oos_attribution": ["fold_index", "symbol"],
    "oos_cost_sensitivity": ["scenario"],
}
WALK_FORWARD_TABLES = tuple(_TABLE_KEYS)


def _text(column: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(column):
        column = column.dt.strftime("%Y-%m-%d")
    return column.astype("string").fillna("")


def _indexed(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    normalized = {}
    for key in keys:
        if key in ("fold_index", "parameter_value"):
            # Older exports use 1.0 for integer fold and parameter identifiers.
            normalized[key] = pd.to_numeric(frame[key], errors="coerce")
        else:
            normalized[key] = _text(frame[key])
    return frame.assign(**normalized).set_index(keys)


def _matches(saved: pd.Series, replayed: pd.Series) -> np.ndarray:
    """Allow blank cells only for undefined metrics. Text such as 'NaN' is not a blank."""
    if pd.api.types.is_bool_dtype(replayed) or not pd.api.types.is_numeric_dtype(replayed):
        return saved.eq(_text(replayed)).fillna(False).to_numpy(dtype=bool)
    original = pd.to_numeric(saved, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    current = replayed.to_numpy(dtype=float, na_value=np.nan)
    missing = saved.eq("").to_numpy(dtype=bool) & np.isnan(current)
    if pd.api.types.is_integer_dtype(replayed) or replayed.name in (
        "selected_parameter_value", "decision_parameter_value", "decision_fold_index",
        "train_rank", "test_active_observations",
    ):
        equal = original == current
    else:
        equal = np.isclose(original, current, atol=ATOL, rtol=RTOL)
    return missing | (np.isfinite(original) & np.isfinite(current) & equal)


def compare_table(
    path: Path, replayed: pd.DataFrame, *, command: str, declared_rows: int | None = None,
) -> dict[str, Any]:
    """Check column sets, unique keys and every field. Return bounded diagnostic examples."""
    keys = (
        ["parameter_value" if command == "sweep-signal" else "fold_index"]
        if path.stem == "results" else _TABLE_KEYS[path.stem]
    )
    report = {"keys": keys, "replayed_rows": len(replayed)}
    try:
        # Keep leading zeros, NA-like symbols, blank dates and invalid numbers distinguishable.
        saved = pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
    except (ValueError, OSError) as exc:
        return {**report, "status": "mismatch", "reason": f"Unreadable {path.name}: {exc}"}
    report["saved_rows"] = len(saved)
    issues = []
    if not isinstance(saved.index, pd.RangeIndex) or set(saved.columns) != set(replayed.columns):
        report["missing_columns"] = sorted(set(replayed.columns) - set(saved.columns))
        report["extra_columns"] = sorted(set(saved.columns) - set(replayed.columns))
        issues.append("CSV schema differs")
        if not isinstance(saved.index, pd.RangeIndex) or set(keys) - set(saved.columns):
            return {**report, "status": "mismatch", "reason": issues[0]}
    saved = _indexed(saved, keys)
    replayed = _indexed(replayed, keys)
    if not replayed.index.is_unique:
        raise WorkflowError(f"Replay produced duplicate keys for {path.name}.")
    if not saved.index.is_unique:
        duplicate = saved.index[saved.index.duplicated()][0]
        return {**report, "status": "mismatch", "reason": f"Duplicate key {duplicate}"}
    missing = replayed.index.difference(saved.index, sort=False)
    extra = saved.index.difference(replayed.index, sort=False)
    if len(missing) or len(extra):
        issues.append("Row keys differ")
        report["missing_keys"] = [str(k) for k in missing[:_SAMPLE_LIMIT]]
        report["extra_keys"] = [str(k) for k in extra[:_SAMPLE_LIMIT]]
        replayed = replayed.loc[replayed.index.intersection(saved.index, sort=False)]
    if declared_rows is not None and declared_rows != len(saved):
        issues.append("Row count disagrees with metadata")
    if issues:
        report["reason"] = ". ".join(issues)
    # Missing columns in older exports must not hide changes in the returns they did save.
    saved = saved.reindex(replayed.index)
    counts = {}
    examples = []
    for name in replayed.columns.intersection(saved.columns, sort=False):
        changed = np.flatnonzero(~_matches(saved[name], replayed[name]))
        if not len(changed):
            continue
        counts[name] = len(changed)
        for i in changed[:_SAMPLE_LIMIT - len(examples)]:
            index = replayed.index[i]
            parts = index if isinstance(index, tuple) else (index,)
            examples.append({
                "key": dict(zip(keys, map(str, parts))), "column": name,
                "saved": str(saved[name].iloc[i]), "replayed": str(replayed[name].iloc[i]),
            })
    return {
        **report, "status": "mismatch" if counts or issues else "matched",
        "different_cells": sum(counts.values()), "columns": counts, "examples": examples,
    }


def _same_value(saved: Any, replayed: Any) -> bool:
    """Match JSON summaries, including undefined statistics and nested winner lists."""
    if isinstance(replayed, dict):
        return isinstance(saved, dict) and saved.keys() == replayed.keys() and all(
            _same_value(saved[key], value) for key, value in replayed.items()
        )
    if isinstance(replayed, list):
        return isinstance(saved, list) and len(saved) == len(replayed) and all(
            _same_value(left, right) for left, right in zip(saved, replayed)
        )
    if isinstance(replayed, float):
        return (
            isinstance(saved, (int, float, np.integer, np.floating))
            and not isinstance(saved, bool)
            and math.isfinite(saved)
            and math.isclose(saved, replayed, rel_tol=RTOL, abs_tol=ATOL)
        )
    return type(saved) is type(replayed) and saved == replayed


def compare_summaries(
    saved: dict[str, Any], replayed: dict[str, Any], *, index_row: pd.Series | None = None,
) -> dict[str, Any]:
    """Compare performance and selection metadata separately from the underlying CSVs."""
    changed = []
    missing = []
    if index_row is not None:
        if index_row["row_count"] != replayed["row_count"]:
            changed.append("runs.csv.row_count")
        if "overall_summary" in replayed:
            recorded = index_row["overall_cumulative_return"]
            if pd.isna(recorded):
                missing.append("runs.csv.overall_cumulative_return")
            elif not _same_value(recorded, replayed["overall_summary"]["cumulative_return"]):
                changed.append("runs.csv.overall_cumulative_return")
    for key in (
        "row_count", "best_candidate", "top_candidates", "fold_count", "selection_distribution",
        "selected_parameter_values", "test_period_start", "test_period_end",
        "overall_summary", "walk_forward",
    ):
        if key not in replayed:
            continue
        if key not in saved:
            missing.append(key)
        elif key in ("overall_summary", "walk_forward") and isinstance(saved[key], dict):
            for field, value in replayed[key].items():
                if field not in saved[key]:
                    missing.append(f"{key}.{field}")
                elif not _same_value(saved[key][field], value):
                    changed.append(f"{key}.{field}")
        elif not _same_value(saved[key], replayed[key]):
            changed.append(key)
    return {
        "status": "mismatch" if changed else ("unverified" if missing else "matched"),
        "different_fields": changed, "missing_fields": missing,
    }
