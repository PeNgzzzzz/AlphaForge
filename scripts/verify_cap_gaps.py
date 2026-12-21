"""Bound joint inference over the locked return range without filling missing outcomes."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_replication, resampling
from alphaforge.common.errors import WorkflowError

if TYPE_CHECKING:
    from scripts.study_cap_replication import Plan


def daily_limits(
    daily: pd.Series, gaps: pd.DataFrame, lower: float, upper: float,
) -> np.ndarray:
    """Reinstate the original matched ranks, then take extrema by coefficient sign."""
    if (
        daily.empty or not daily.index.is_unique or not daily.index.is_monotonic_increasing
        or not np.isfinite(daily).all() or not np.isfinite([lower, upper]).all() or lower > upper
        or gaps.symbol.isna().any() or gaps.duplicated(["decision_date", "symbol"]).any()
        or not gaps.decision_date.isin(daily.index).all()
        or not np.isfinite(gaps[["annual_coefficient", "known_daily", "conditional_daily"]]).all().all()
    ):
        raise WorkflowError("Invalid dates or missing-return exposures.")
    limits = np.repeat(daily.to_numpy(dtype=float)[:, None], 2, axis=1)
    for day, rows in gaps.groupby("decision_date"):
        if rows.known_daily.nunique() != 1 or not np.allclose(
            rows.conditional_daily, daily.at[day], rtol=0, atol=1e-14,
        ):
            raise WorkflowError("Mismatched conditional or fixed-rank day.")
        # Reported coefficients are weights in the annual mean, not in the day's spread.
        possibilities = np.outer(rows.annual_coefficient * len(daily), [lower, upper])
        limits[daily.index.get_loc(day)] = rows.known_daily.iloc[0] + np.sort(possibilities, axis=1).sum(axis=0)
    return limits


def envelope(draws: np.ndarray, mean: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """Return the largest lower endpoint, smallest upper endpoint and a conservative p floor."""
    if (
        draws.ndim != 2 or draws.shape[1] != 2 or len(draws) < 2 or mean.shape != (2,)
        or not np.isfinite(draws).all() or not np.isfinite(mean).all() or not 0 < alpha < 1
        or (draws[:, 0] > draws[:, 1]).any() or mean[0] > mean[1]
    ):
        raise WorkflowError("Invalid paired bootstrap limits.")
    left, right = draws.T
    # For any draw b and estimate m, |b-m| > |m| if b < min(0,2m) or b > max(0,2m).
    # Count only draws guaranteed to be extreme for every feasible pair, omitting ties.
    certain = (right < min(0., 2 * mean[0])) | (left > max(0., 2 * mean[1]))
    floor = (1 + np.count_nonzero(certain)) / (1 + len(draws))
    return np.quantile(right, alpha / 2), np.quantile(left, 1 - alpha / 2), floor


def joint_limits(
    plan: Plan, daily: pd.DataFrame, gaps: pd.DataFrame, sensitivity: pd.DataFrame,
) -> pd.DataFrame:
    """Use the same independent annual streams and equal-year average as the replay."""
    study = plan.protocol["study"]
    simulation = plan.inference["simulation"]
    alpha = plan.inference["study"]["alpha"]
    span = study["common_dates"]
    joint = sensitivity.loc[sensitivity.period.eq("joint")].set_index("case")[["low", "high"]]
    if (
        joint.empty or not joint.index.is_unique or set(joint.index) != set(daily.case)
        or not set(gaps.case) <= set(joint.index) or not gaps.year.eq(gaps.decision_date.dt.year).all()
        or not gaps.year.isin(study["years"]).all() or not daily.year.isin(study["years"]).all()
    ):
        raise WorkflowError("Unpaired experiment cases in missing-return check.")
    streams = {}
    for block in simulation["block_lengths"]:
        for year in study["years"]:
            starts = cap_replication.joint_starts(span, block, year, simulation)
            expected = plan.lock["streams"][str(year)]["joint_starts"][str(block)]
            if hashlib.sha256(starts.tobytes()).hexdigest() != expected:
                raise WorkflowError("Joint stream differs from the lock.")
            streams[block, year] = starts

    results = []
    for case, rows in daily.groupby("case", sort=False):
        limits = {}
        for year in study["years"]:
            series = rows.loc[rows.year.eq(year)].set_index("decision_date").interaction
            missing = gaps.loc[gaps.case.eq(case) & gaps.year.eq(year)]
            if len(series) != span or not (series.index.year == year).all():
                raise WorkflowError("Unexpected ranking calendar for joint limits.")
            limits[year] = daily_limits(
                series, missing, plan.support["sensitivity_lower"], plan.support["sensitivity_upper"],
            )
        mean = np.mean([values.mean(axis=0) for values in limits.values()], axis=0)
        if not np.allclose(mean, joint.loc[case], rtol=0, atol=1e-14):
            raise WorkflowError("Reconstructed missing-return limits disagree with the replay.")
        for block in simulation["block_lengths"]:
            draws = np.zeros((simulation["draws"], 2))
            for year, values in limits.items():
                # Sample a nonnegative width so draws missing the affected date have
                # identical endpoints even after floating-point prefix subtraction.
                paths = np.column_stack((values[:, 0], values[:, 1] - values[:, 0]))
                draws += resampling.circular_block_means(paths, streams[block, year], block)
            draws[:, 1] += draws[:, 0]
            low, high, floor = envelope(draws / len(limits), mean, alpha)
            results.append((case, block, low * 1e4, high * 1e4, floor))
    return pd.DataFrame(results, columns=["case", "block", "max_lower_bp", "min_upper_bp", "p_floor"])
