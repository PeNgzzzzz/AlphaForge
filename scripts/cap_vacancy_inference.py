"""Bounds on the original annual and equal-year estimands under roster uncertainty."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_replication, resampling
from alphaforge.common.errors import WorkflowError
from alphaforge.research import momentum_cap


def daily_ledger(
    anchor: pd.DataFrame, coverage: pd.DataFrame, options: pd.DataFrame,
    effects: pd.DataFrame, limits: dict,
) -> pd.DataFrame:
    """Use one observation per decision. Never overweight days with multiple holes."""
    wide = coverage.loc[coverage.common].pivot(index="date", columns="pool", values="vacancies")
    if (
        not wide.index.equals(pd.Index(anchor.decision_date)) or wide.isna().any().any()
        or not wide.sp500.eq(0).all() or not anchor.decision_date.is_unique
        or not np.isfinite(anchor.interaction).all()
    ):
        raise WorkflowError("Incomplete decision calendar or unexpected large-cap vacancy.")
    daily = anchor.set_index("decision_date")[["fold_index", "interaction"]].copy()
    daily["mid"], daily["small"] = wide.sp400, wide.sp600
    daily["vacancies"] = daily.mid + daily.small
    daily["group"] = np.select(
        [daily.mid.gt(0) & daily.small.gt(0), daily.mid.gt(0), daily.small.gt(0)],
        ["both", "mid", "small"], default="complete",
    )
    affected = daily.index[daily.vacancies.gt(0)]
    joined = options.merge(effects, on=["date", "layout"], how="left", validate="many_to_one")
    original = effects.loc[effects.layout.eq(0)].set_index("date").interior
    if (
        not original.index.equals(affected) or not np.allclose(
            original, daily.loc[affected, "interaction"], atol=1e-14, rtol=0,
        ) or joined.interior.isna().any() or joined.duplicated(["date", "option"]).any()
    ):
        raise WorkflowError("Ambiguous roster options or inconsistent original daily spread.")

    def change(series: pd.Series) -> pd.Series:
        if not series.index.sort_values().equals(affected) or not np.isfinite(series).all():
            raise WorkflowError("Missing or duplicated date in the vacancy comparison.")
        return (series - original).reindex(daily.index, fill_value=0.)

    at_old = change(effects.loc[effects.layout.eq(-1)].set_index("date").interior)
    at_new = change(joined.loc[joined.priority].set_index("date").interior)
    daily["membership_delta"] = at_old
    daily["quota_delta"] = at_new - at_old
    daily["priority_interior"] = daily.interaction + at_new
    daily["extra"] = daily.interaction + change(joined.loc[joined.extra].set_index("date").interior)
    priority = joined.loc[joined.priority].set_index("date")
    for field in ("bottom_to_top_negative", "bottom_to_top_positive"):
        daily[field] = daily.interaction + change(priority[field])
    for scenario in limits["scenarios"]:
        mask = ~joined.extra if scenario == "any" else joined[scenario]
        grouped = joined.loc[mask].groupby("date")
        for value in limits["values"]:
            name = scenario + "_" + value
            low = daily.interaction + change(grouped[value + "_low"].min())
            high = daily.interaction + change(grouped[value + "_high"].max())
            target = daily.interaction if scenario == "any" else daily.priority_interior
            if (low > high).any() or (scenario != "all" and ((target < low) | (target > high)).any()):
                raise WorkflowError("Roster bounds exclude a known feasible path.")
            daily[name + "_low"], daily[name + "_high"] = low, high
    for field in ("bottom_to_top_negative", "bottom_to_top_positive"):
        if not daily[field].between(daily.priority_free_low - 1e-14, daily.priority_free_high + 1e-14).all():
            raise WorkflowError("A shared ordering lies outside the free return bounds.")
    return daily.reset_index()


def envelope(draws: np.ndarray, mean: np.ndarray, alpha: float) -> dict[str, float]:
    """Bound interval endpoints and count guaranteed tails, separately for each possible sign."""
    if (
        draws.ndim != 2 or draws.shape[1] != 2 or len(draws) < 2 or mean.shape != (2,)
        or not np.isfinite(draws).all() or not np.isfinite(mean).all() or not 0 < alpha < 1
        or (draws[:, 0] > draws[:, 1]).any() or mean[0] > mean[1]
    ):
        raise WorkflowError("Expected finite, ordered paired resampling bounds.")
    left, right = draws.T
    # For m > 0, b < 0 or b > 2m is extreme. For m < 0 reverse both.
    # m has ONE sign across all draws. Count only strict inequalities
    # guaranteed under that sign, then take the smaller feasible count.
    tails = [len(draws)]  # m = 0 includes every draw.
    if mean[1] > 0:
        tails.append(np.count_nonzero((right < 0) | (left > 2 * mean[1])))
    if mean[0] < 0:
        tails.append(np.count_nonzero((left > 0) | (right < 2 * mean[0])))
    return {
        "low_bp": mean[0] * 1e4, "high_bp": mean[1] * 1e4,
        "max_lower_bp": np.quantile(right, alpha / 2) * 1e4,
        "min_upper_bp": np.quantile(left, 1 - alpha / 2) * 1e4,
        "certain_tails": min(tails), "p_floor": (1 + min(tails)) / (1 + len(draws)),
    }


def _sample(paths: np.ndarray, starts: np.ndarray, block: int) -> np.ndarray:
    # Sample nonnegative widths, so a draw missing every affected date
    # has identical endpoints even after floating-point prefix subtraction.
    shifted = paths.copy()
    shifted[:, 1::2] -= paths[:, ::2]
    if not np.isfinite(paths).all() or (shifted[:, 1::2] < 0).any():
        raise WorkflowError("Missing or reversed daily limits.")
    draws = resampling.circular_block_means(shifted, starts, block)
    draws[:, 1::2] += draws[:, ::2]
    return draws


def inference(plan, daily: pd.DataFrame, limits: dict) -> pd.DataFrame:
    """Keep the parent annual streams and independent yearly starts in each joint draw."""
    study, sim = plan.protocol["study"], plan.inference["simulation"]
    span, years = study["common_dates"], study["years"]
    alpha = plan.inference["study"]["alpha"]
    tests = [(s, value) for s in limits["scenarios"] for value in limits["values"]]
    fields = [f"{s}_{value}_{end}" for s, value in tests for end in ("low", "high")]
    dates = daily.decision_date.drop_duplicates()
    if (
        daily.empty or not dates.is_monotonic_increasing or not dates.dt.year.unique().tolist() == years
        or not dates.dt.year.value_counts().eq(span).all() or daily.case.isna().any()
        or any(not np.array_equal(rows.decision_date, dates) for _, rows in daily.groupby("case"))
    ):
        raise WorkflowError("Expected complete aligned years for the vacancy bounds.")
    records = []
    for block in sim["block_lengths"]:
        annual = momentum_cap.paired_starts(span, block, sim, {"paired_starts_sha256": plan.annual_starts})
        streams = {}
        for year in years:
            starts = cap_replication.joint_starts(span, block, year, sim)
            if hashlib.sha256(starts.tobytes()).hexdigest() != plan.lock["streams"][str(year)]["joint_starts"][str(block)]:
                raise WorkflowError("Changed joint stream in vacancy analysis.")
            streams[year] = starts
        for case, frame in daily.groupby("case", sort=False):
            joint = np.zeros((sim["draws"], len(fields)))
            means = []
            for period in [*years, "joint"]:
                if period == "joint":
                    mean, draws = np.mean(means, axis=0), joint / len(years)
                else:
                    paths = frame.loc[frame.decision_date.dt.year.eq(period), fields].to_numpy()
                    mean, draws = paths.mean(axis=0), _sample(paths, annual, block)
                    joint += _sample(paths, streams[period], block)
                    means.append(mean)
                for i, (scenario, value) in enumerate(tests):
                    pair = slice(2 * i, 2 * i + 2)
                    records.append({
                        "case": case, "period": str(period), "block": block, "scenario": scenario,
                        "values": value, **envelope(draws[:, pair], mean[pair], alpha),
                    })
    return pd.DataFrame(records)


def contributions(daily: pd.DataFrame) -> pd.DataFrame:
    """Partition all dates at their original weights, including simultaneous shortages."""
    records = []
    for (case, year), rows in daily.groupby(["case", daily.decision_date.dt.year], sort=False):
        for name, group in rows.groupby("group", sort=True):
            records.append({
                "case": case, "year": year, "group": name, "dates": len(group),
                "mid": group.mid.sum(), "small": group.small.sum(),
                "mean_bp": group.interaction.mean() * 1e4,
                "annual_bp": group.interaction.sum() * 1e4 / len(rows),
            })
    result = pd.DataFrame(records)
    result["joint_bp"] = result.annual_bp / result.year.nunique()
    return result
