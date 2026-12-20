"""Independent-year inference and endpoint exposure for the frozen size interaction."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_controls, resampling
from alphaforge.analytics.performance import AnalyticsError


def joint_starts(span: int, block: int, year: int, simulation: dict) -> np.ndarray:
    """Independent yearly starts with all test columns paired within a draw."""
    generator = np.random.Generator(np.random.PCG64([simulation["seed"], 7, 0, span, block, year]))
    shape = (simulation["draws"], math.ceil(span / block))
    return generator.integers(span, size=shape, dtype=np.uint16).astype("<u2")


def joint_pairs(
    records: list[dict], paths: dict[int, np.ndarray], starts: dict[int, np.ndarray], *,
    years: list[int], block: int, inference: dict,
) -> pd.DataFrame:
    """Average annual effects and draw means. Never splice the end of a year to another."""
    if (
        len(years) < 2 or len(years) != len(set(years)) or set(years) != set(paths)
        or set(paths) != set(starts) or not records or pd.DataFrame(records).duplicated().any()
    ):
        raise AnalyticsError("Expected distinct years and unique paired tests.")
    means, halves, draws = [], [], None
    study, sim = inference["study"], inference["simulation"]
    for year in years:
        values = paths[year]
        if (
            values.ndim != 2 or values.shape[1] != len(records) or len(values) < 2
            or not np.isfinite(values).all() or len(starts[year]) != sim["draws"]
        ):
            raise AnalyticsError("Incomplete joint family or unpaired draws.")
        means.append(values.mean(axis=0))
        halves.append([part.mean(axis=0) for part in np.array_split(values, 2)])
        sample = resampling.circular_block_means(values, starts[year], block)
        if draws is None:
            draws = sample
        else:
            draws += sample
    observed = np.mean(means, axis=0)
    first, second = np.mean(halves, axis=0)
    stats = resampling.summarize_draws(
        draws / len(years), observed, center=True, alpha=study["alpha"], tie_tolerance=sim["tie_tolerance"],
    )
    stats["holm"], stats["bh"] = resampling.adjust_pvalues(stats.p.to_numpy())
    return pd.DataFrame(records).assign(
        block=block, origins=sum(map(len, paths.values())), difference=observed,
        first_half=first, second_half=second,
    ).join(stats)


def focal_weights(panels: dict[str, np.ndarray], rows: pd.DataFrame) -> np.ndarray:
    """Collect exact integer counts in the four ranked cells before dividing by breadth."""
    small, large = panels["index_small"], panels["index_large"]
    if small.shape != large.shape or small.ndim != 2 or not len(small) or small.shape[1] < 5:
        raise AnalyticsError("Focal spread needs equally wide matched panels.")
    width = small.shape[1] // 5
    counts = np.zeros(len(rows), dtype=np.int64)
    for chosen, side in ((small, 1), (large, -1)):
        if (
            chosen.min() < 0 or chosen.max() >= len(rows)
            or (chosen[:, 1:] <= chosen[:, :-1]).any()
        ):
            raise AnalyticsError("Matched names must be unique and ordered by ticker.")
        for rule, direction in (("sp600", side), ("rolling", -side)):
            scores = rows[rule].to_numpy()[chosen]
            if not np.isfinite(scores).all():
                raise AnalyticsError("Missing score before endpoint matching.")
            order = np.argsort(-scores, axis=1, kind="stable")
            stocks = np.take_along_axis(chosen, order, axis=1)
            counts += direction * np.bincount(stocks[:, :width].ravel(), minlength=len(rows))
            counts -= direction * np.bincount(stocks[:, -width:].ravel(), minlength=len(rows))
    return counts / (width * len(small))


def exposure_audit(
    scored: pd.DataFrame, classification: pd.DataFrame, priorities: np.ndarray,
    conditional: pd.Series, *, lower: float, upper: float,
) -> tuple[dict, pd.DataFrame]:
    """Reconstruct original matched ranks on affected dates, retaining unknown coefficients."""
    dates = pd.Index(scored.index.get_level_values("decision_date").unique())
    if (
        not dates.equals(conditional.index) or dates.empty or not scored.index.is_unique
        or not np.isfinite(conditional).all() or not np.isfinite([lower, upper]).all() or lower >= upper
    ):
        raise AnalyticsError("Endpoint audit requires aligned dates and finite sensitivity limits.")
    missing = scored.loc[scored.outcome.isna()].reset_index()
    known = conditional.copy()
    records = []
    for date, group in missing.groupby("decision_date"):
        original = scored.loc[date].reindex(classification.index)
        active = original.tier.fillna(-1).to_numpy(dtype=int)
        panels, _ = cap_controls.match_panels(active, classification, priorities)
        weights = focal_weights(panels, original)
        observed = original.outcome.notna().to_numpy()
        known.loc[date] = weights[observed] @ original.outcome.to_numpy()[observed]
        for item in group.itertuples():
            position = classification.index.get_indexer([item.symbol])[0]
            matched = sum(
                np.count_nonzero(chosen == position)
                for name, chosen in panels.items() if name.startswith(("index_", "size_"))
            )
            records.append({
                "decision_date": date, "symbol": item.symbol, "matched_slots": matched,
                "annual_coefficient": weights[position] / len(dates) if position >= 0 else 0.,
                "known_daily": known.loc[date], "conditional_daily": conditional.loc[date],
            })
    fields = ["decision_date", "symbol", "matched_slots", "annual_coefficient", "known_daily", "conditional_daily"]
    audit = pd.DataFrame(records, columns=fields)
    coefficients = audit.annual_coefficient.to_numpy(dtype=float)
    limits = np.outer([lower, upper], coefficients)
    return {
        "missing": len(audit), "missing_matched": int(audit.matched_slots.gt(0).sum()),
        "nonzero": np.count_nonzero(coefficients), "conditional": conditional.mean(),
        "known": known.mean(), "low": known.mean() + limits.min(axis=0).sum(),
        "high": known.mean() + limits.max(axis=0).sum(),
    }, audit


def _complete_support(support: pd.DataFrame) -> bool:
    """Fail on ambiguous evidence before reducing the yearly coverage flags."""
    flags = ["full_seats"]
    if "matched_complete" in support:
        flags.append("matched_complete")
    counts = ["missing_matched"]
    if "vacant_seat_days" in support:
        counts.append("vacant_seat_days")
    if (
        not {*flags, *counts} <= set(support)
        or any(not pd.api.types.is_bool_dtype(support[name]) for name in flags)
        or any(not pd.api.types.is_integer_dtype(support[name]) for name in counts)
        or support[flags + counts].isna().any().any()
        or support[counts].lt(0).any().any()
    ):
        raise AnalyticsError("Expected complete boolean coverage and nonnegative missing counts.")
    matched = support.missing_matched.eq(0)
    if "matched_complete" in support and not support.matched_complete.eq(matched).all():
        raise AnalyticsError("Matched coverage disagrees with missing counts.")
    if "vacant_seat_days" in support and not support.full_seats.eq(support.vacant_seat_days.eq(0)).all():
        raise AnalyticsError("Seat coverage disagrees with vacancy counts.")
    return bool(support.full_seats.all() and matched.all())


def replication_status(
    contrasts: pd.DataFrame, discovery: pd.DataFrame, support: pd.DataFrame, *,
    years: list[int], target: dict, alpha: float,
) -> pd.DataFrame:
    """Compare directions to discovery, keeping the support gate separate from significance."""
    fields = ["metric", "contrast"]
    prior = discovery.loc[discovery.rule.eq("interaction")].set_index(fields)
    periods = [str(y) for y in years]
    required = [*periods, "joint"]
    tests = contrasts.loc[contrasts.rule.eq("interaction")]
    if (
        set(tests.period) != set(required) or set(support.year) != set(years)
        or not support.year.is_unique or not prior.index.is_unique
        or tests.duplicated(["period", *fields]).any()
    ):
        raise AnalyticsError("Expected each prespecified interaction in each period.")
    available = _complete_support(support)
    for sample in (prior, tests):
        cap_controls.validate_contrasts(sample, alpha=alpha)
    results = []
    for (metric, contrast), row in prior.iterrows():
        current = tests.loc[tests.metric.eq(metric) & tests.contrast.eq(contrast)].set_index("period")
        focal = metric == target["metric"] and contrast == target["contrast"]
        direction = int(np.sign(row.difference))
        if (
            set(current.index) != set(required) or not direction or (focal and direction != target["direction"])
        ):
            raise AnalyticsError("Incomplete interaction or changed discovery direction.")
        repeated = bool((direction * current.loc[periods, "difference"] > 0).all())
        passes = bool(current.holm.le(alpha).all())
        results.append({
            "metric": metric, "contrast": contrast, "focal": focal, "discovery": row.difference,
            "discovery_holm": row.holm, "direction_repeated": repeated, "all_holm_pass": passes,
            "formal_available": available, "replicated": available and repeated and passes,
        })
    if sum(row["focal"] for row in results) != 1 or len(tests) != len(prior) * len(required):
        raise AnalyticsError("Unexpected or missing focal interaction.")
    return pd.DataFrame(results)
