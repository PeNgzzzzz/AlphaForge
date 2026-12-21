"""Diagnostic-only outcomes for the frozen walk-forward decision calendar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.analytics.momentum_diagnostics import daily_response, rank_ic, summarize_response
from alphaforge.common.errors import WorkflowError
from alphaforge.research.breadth_targets import prepare_breadth
from alphaforge.research.momentum_panel import MomentumPanel, prepare_panel, scores_at_age
from alphaforge.research.pipeline import ExperimentInputs


@dataclass(frozen=True)
class MomentumDiagnostics:
    summary: pd.DataFrame
    decay: pd.DataFrame
    regimes: pd.DataFrame
    yearly: pd.DataFrame
    daily: pd.DataFrame
    labels: pd.DataFrame
    scores: pd.DataFrame
    calendar: pd.DataFrame
    decisions: pd.DataFrame
    checks: dict


def compute_responses(panel: MomentumPanel, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct outcomes only after ranking. Never recut a cohort using future membership."""
    close = panel.close.to_numpy()
    dates = panel.close.index
    origin, name = np.nonzero(np.isfinite(panel.scores["rolling"]))
    labels = pd.DataFrame({"decision_date": dates[origin], "symbol": panel.close.columns[name]})
    pairs = {(d, h) for d in (0, 1) for h in settings["horizons"]}
    pairs.update((age, 1) for age in range(settings["max_age"] + 1))
    daily = []
    for delay, horizon in sorted(pairs):
        # Price row zero is the training close just before the first test session.
        end = delay + horizon
        returns = close[end:] / close[delay:-horizon] - 1
        count = len(returns)
        available = origin < count
        column = np.full(len(origin), np.nan)
        column[available] = returns[origin[available], name[available]]
        labels[f"d{delay}_h{horizon}"] = column
        for rule, scores in panel.scores.items():
            initial = scores[:count]
            response = daily_response(
                initial, panel.groups[rule][:count], returns, settings["quantiles"],
            )
            if horizon == 1:
                later = scores_at_age(panel.fixed, panel.lookbacks[rule], delay)
                response["persistence_names"] = (np.isfinite(initial) & np.isfinite(later)).sum(axis=1)
                response["rank_persistence"] = rank_ic(initial, later)
            daily.append(response.assign(
                rule=rule, delay=delay, horizon=horizon, decision_date=dates[:count],
                start_date=dates[delay:-horizon], end_date=dates[end:],
            ))
    return pd.concat(daily, ignore_index=True), labels


def summarize_responses(
    daily: pd.DataFrame, calendar: pd.DataFrame, settings: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retain every predeclared horizon and market cell, including empty strata."""
    summary, decay, regimes, yearly = [], [], [], []
    keys = ["rule", "delay", "horizon"]
    for key, rows in daily.groupby(keys, sort=False):
        _, delay, horizon = key
        dates = calendar.iloc[:len(rows)]
        if not np.array_equal(rows.decision_date, dates.decision_date):
            raise WorkflowError("Response dates must follow the original session grid.")
        common = dates.common.to_numpy()

        def aggregate(mask: np.ndarray) -> dict:
            return {
                **dict(zip(keys, key, strict=True)),
                **summarize_response(
                    rows, mask, quantiles=settings["quantiles"], hac_lags=settings["hac_lags"],
                ),
            }

        matched = aggregate(common)
        if horizon == 1:
            persistence = rows.loc[common, "rank_persistence"].dropna()
            decay.append({
                **matched, "rank_persistence": persistence.mean(),
                "persistence_days": len(persistence),
                "mean_common_names": rows.loc[common, "persistence_names"].mean(),
            })
        if delay > 1:
            continue
        summary.extend([
            {"sample": "common", **matched},
            {"sample": "available", **aggregate(np.ones(len(rows), dtype=bool))},
            {"sample": "weekly", **aggregate(common & dates.weekly.to_numpy())},
        ])
        if delay == 1:
            for year in calendar.year.unique():
                yearly.append({"year": year, **aggregate(common & dates.year.eq(year).to_numpy())})
            for trend in ("up", "down"):
                for volatility in ("low", "high"):
                    state = dates.trend.eq(trend) & dates.volatility.eq(volatility)
                    regimes.append({
                        "trend": trend, "volatility": volatility,
                        **aggregate(common & state.to_numpy()),
                    })
    return pd.DataFrame(summary), pd.DataFrame(decay), pd.DataFrame(regimes), pd.DataFrame(yearly)


def run_momentum_diagnostics(
    inputs: ExperimentInputs, study: dict, protocol: dict, *, reference: dict | None = None,
) -> MomentumDiagnostics:
    """Reuse the original training, then measure scores independently of portfolio sizing."""
    settings = protocol["study"]
    if (
        settings["parent"] != study["id"] or study["parameter_name"] != "lookback"
        or inputs.config.signal is None or inputs.config.signal.name != "momentum"
        or study["fixed_reference"] not in study["values"]
    ):
        raise WorkflowError("Expected the original momentum study and fixed reference.")
    design = prepare_breadth(
        inputs, study, expected_decisions=reference["decisions_sha256"] if reference is not None else None,
    )
    panel = prepare_panel(inputs, design, study, protocol)
    if reference is not None and panel.weekly_ranks_sha256 != reference["weekly_ranks_sha256"]:
        raise WorkflowError("Weekly ranks differ from the frozen breadth study.")
    daily, labels = compute_responses(panel, settings)
    summary, decay, regimes, yearly = summarize_responses(daily, panel.calendar, settings)
    return MomentumDiagnostics(
        summary, decay, regimes, yearly, daily, labels, panel.rankings, panel.calendar,
        design.decisions, {
            "decisions_sha256": design.decisions_sha256,
            "weekly_ranks_sha256": panel.weekly_ranks_sha256,
        },
    )
