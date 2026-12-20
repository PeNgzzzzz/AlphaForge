"""Separate evaluation-pool differences from changes in the chosen lookback."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_controls
from alphaforge.analytics.performance import AnalyticsError

# The parent 'rolling' column always transports the S&P 500 selections.
PATHS = {"large": "rolling", "mid": "sp400", "small": "sp600"}
EFFECTS = ("local_gap", "reselection", "interaction")


def _effects(cells: dict, smaller: str, larger: str) -> dict[str, np.ndarray]:
    """Change one axis at a time. Evaluate both possible orders."""
    small_local = cells[smaller, smaller]
    large_local = cells[larger, larger]
    common = cells[smaller, "large"] - cells[larger, "large"]
    local = small_local - large_local
    smaller_refit = small_local - cells[smaller, "large"]
    larger_refit = large_local - cells[larger, "large"]
    reselection = smaller_refit - larger_refit

    size_at_larger = cells[smaller, larger] - large_local
    size_at_smaller = small_local - cells[larger, smaller]
    refit_on_smaller = small_local - cells[smaller, larger]
    refit_on_larger = cells[larger, smaller] - large_local
    symmetric_size = (size_at_larger + size_at_smaller) / 2
    symmetric_refit = (refit_on_larger + refit_on_smaller) / 2
    interaction = size_at_smaller - size_at_larger
    for lhs, rhs in (
        (local, common + reselection), (local, symmetric_size + symmetric_refit),
        (interaction, refit_on_smaller - refit_on_larger),
    ):
        if not np.allclose(lhs, rhs, atol=1e-12, rtol=0):
            raise AnalyticsError("Inconsistent daily size and reselection effects.")
    return {
        "common_gap": common, "local_gap": local, "smaller_refit": smaller_refit,
        "larger_refit": larger_refit, "reselection": reselection,
        "size_at_larger": size_at_larger, "size_at_smaller": size_at_smaller,
        "refit_on_smaller": refit_on_smaller, "refit_on_larger": refit_on_larger,
        "symmetric_size": symmetric_size, "symmetric_reselection": symmetric_refit,
        "interaction": interaction,
    }


def _ordered_mean(values: np.ndarray) -> float:
    """Sum in date order with Kahan compensation as in the original grouped means."""
    # pandas versions can differ in how groupby reductions are partitioned.
    total = correction = 0.
    for value in values:
        adjusted = value - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    return total / len(values)


def decompose(daily: pd.DataFrame, *, metrics: list[str]) -> dict[str, pd.DataFrame]:
    """Cross each of three matched panels with all three independent training paths."""
    dates = pd.Index(daily.decision_date.unique())
    if (
        len(dates) < 2 or dates.hasnans or not dates.is_monotonic_increasing
        or len(daily) != len(dates) * len(metrics) * len(PATHS)
    ):
        raise AnalyticsError("Expected complete ordered matched panels for three paths.")
    matrix, parts, means = [], [], []
    for metric in metrics:
        cells = {}
        for training, rule in PATHS.items():
            rows = daily.loc[daily.rule.eq(rule) & daily.metric.eq(metric)]
            if not pd.Index(rows.decision_date).equals(dates):
                raise AnalyticsError("Each cell must cover the same dates exactly once.")
            for panel in cap_controls.TIERS:
                values = rows[f"index_{panel}"].to_numpy()
                if not np.isfinite(values).all():
                    raise AnalyticsError("Missing or nonfinite matched response.")
                cells[panel, training] = values
                matrix.append({
                    "metric": metric, "panel": panel, "training": training,
                    "origins": len(dates), "mean": values.mean(),
                })
        for contrast, (left, right) in cap_controls.contrasts().items():
            if not contrast.startswith("index_"):
                continue
            values = _effects(cells, left.removeprefix("index_"), right.removeprefix("index_"))
            parts.append(pd.DataFrame({
                "decision_date": dates, "metric": metric, "contrast": contrast, **values,
            }))
            means.append({
                "metric": metric, "contrast": contrast,
                **{name: _ordered_mean(series) for name, series in values.items()}, "origins": len(dates),
            })
    return {
        "matrix": pd.DataFrame(matrix), "attribution_daily": pd.concat(parts, ignore_index=True),
        "attribution": pd.DataFrame(means),
    }


def paired_family(
    daily: pd.DataFrame, effects: pd.DataFrame, *, metrics: list[str],
) -> tuple[list[dict], np.ndarray]:
    """Pool transported size tests and matched attribution tests before adjustment."""
    rules = [PATHS["mid"], PATHS["small"]]
    selected = daily.loc[daily.rule.isin(rules)]
    records, paths = cap_controls.contrast_paths(
        selected, study={"metrics": metrics, "primary_rules": rules},
    )
    dates = pd.Index(selected.decision_date.unique())
    columns = [paths]
    expected = {(metric, key) for metric in metrics for key in cap_controls.contrasts() if key.startswith("index_")}
    if set(zip(effects.metric, effects.contrast)) != expected:
        raise AnalyticsError("Expected all matched pairs once for each metric.")
    for (metric, contrast), rows in effects.groupby(["metric", "contrast"], sort=False):
        if not pd.Index(rows.decision_date).equals(dates):
            raise AnalyticsError("Attribution and size tests must use identical decision dates.")
        columns.append(rows[list(EFFECTS)].to_numpy())
        records.extend({"metric": metric, "contrast": contrast, "rule": name} for name in EFFECTS)
    return records, np.column_stack(columns)
