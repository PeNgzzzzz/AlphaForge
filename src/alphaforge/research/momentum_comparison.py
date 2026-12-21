"""Pair cross-universe outcomes without changing the training or inference family."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from alphaforge.analytics import universe_controls as controls
from alphaforge.common.errors import WorkflowError
from alphaforge.research.momentum_diagnostics import MomentumDiagnostics
from alphaforge.research.momentum_holdout import compare_periods
from alphaforge.research.momentum_inference import draw_starts
from alphaforge.research.momentum_panel import scores_at_age
from alphaforge.research.momentum_universe import Universe, label_levels


def compare_universes(
    results: pd.DataFrame, prior: MomentumDiagnostics, parent: dict, inference: dict,
) -> pd.DataFrame:
    """Pair all matched next-close rows after correcting the entire S&P family."""
    earlier = prior.summary
    matched = earlier.loc[earlier["sample"].eq("common") & earlier.delay.eq(inference["primary_delay"])]
    dow = matched.rename(columns={"mean_rank_ic": "rank_ic"}).melt(
        id_vars=["rule", "delay", "horizon"], value_vars=inference["metrics"],
        var_name="metric", value_name="observed",
    )
    paired = compare_periods(results, dow, parent, inference)
    return paired.rename(columns={"observed_prior": "djia", "observed": "sp500"})


def exit_exposure(source: MomentumDiagnostics, universe: Universe, claims: pd.DataFrame) -> pd.DataFrame:
    """Count label endpoints with acquisition claims for each horizon and acquired name."""
    rows = source.daily.loc[source.daily.rule.eq(source.daily.rule.iloc[0])]
    acquired = sorted(claims.symbol.unique())
    cohort = universe.seats.loc[rows.decision_date, acquired].to_numpy()
    keys = ["delay", "horizon"]
    records = []
    for field in ("start", "end"):
        missing = universe.quotes.loc[rows[f"{field}_date"], acquired].isna().to_numpy()
        used = pd.DataFrame(missing & cohort, columns=acquired)
        used[keys] = rows[keys].to_numpy()
        used["common"] = rows.decision_date.isin(source.calendar.loc[source.calendar.common, "decision_date"]).to_numpy()
        counts = used.groupby([*keys, "common"])[acquired].sum().reset_index()
        records.append(counts.melt(id_vars=[*keys, "common"], var_name="symbol", value_name=field))
    return records[0].merge(records[1], on=[*keys, "common", "symbol"], validate="one_to_one")


def _path(
    source: MomentumDiagnostics, rule: str, settings: dict, dates: pd.DatetimeIndex,
) -> np.ndarray:
    rows = source.daily
    keep = (
        rows.rule.eq(rule) & rows.delay.eq(settings["primary_delay"])
        & rows.horizon.eq(settings["primary_horizon"])
    )
    return rows.loc[keep].set_index("decision_date").loc[dates, settings["metrics"]].to_numpy()


def _response(scores: np.ndarray, returns: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Keep all eligible names in each diagnostic, even when the daily counts vary."""
    result = np.empty((len(members), 2))
    # Batch dates by count only. The actual symbol mask can change daily.
    counts = members.sum(axis=1)
    for width in np.unique(counts):
        days = counts == width
        local = members[days]
        result[days] = controls.panel_response(
            scores[days][local].reshape(days.sum(), width),
            returns[days][local].reshape(days.sum(), width),
        )
    return result


def _path_summary(daily: pd.DataFrame, draws: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (rule, metric), rows in daily.groupby(["rule", "metric"], sort=False):
        for name in rows.columns.drop(["decision_date", "rule", "metric"]):
            values = rows[name].dropna()
            if values.empty or (name != "quoted_starts" and len(values) != len(rows)):
                raise WorkflowError("Missing observations in a cross-universe comparison.")
            record = {
                "rule": rule, "metric": metric, "panel": name,
                "origins": len(values), "mean": values.mean(),
            }
            paths = draws.loc[draws.rule.eq(rule) & draws.panel.eq(name), metric]
            if len(paths):
                if not np.isclose(paths.mean(), values.mean(), rtol=0, atol=1e-12):
                    raise WorkflowError("Random path means do not recover the daily averages.")
                record["q05"], record["q50"], record["q95"] = paths.quantile([.05, .50, .95])
                record["negative_fraction"] = paths.lt(0).mean()
                record["at_or_below_djia"] = paths.le(rows.djia.mean()).mean()
            records.append(record)
    return pd.DataFrame(records)


def compare_panels(
    universe: Universe, source: MomentumDiagnostics, prior: MomentumDiagnostics, *,
    claims: pd.DataFrame, strata: np.ndarray, protocol: dict, inference: dict, priority_hash: str,
) -> dict[str, pd.DataFrame]:
    """Use the DJIA winner path until the last step of the paired decomposition."""
    settings, simulation = inference["study"], inference["simulation"]
    controls_plan = protocol["controls"]
    delay, horizon = settings["primary_delay"], settings["primary_horizon"]
    calendar = source.calendar
    dates = pd.DatetimeIndex(calendar.loc[calendar.common, "decision_date"])
    if not calendar[["decision_date", "common"]].equals(prior.calendar[["decision_date", "common"]]):
        raise WorkflowError("Both panels must use the same decision dates.")
    seats = universe.seats.loc[dates].to_numpy()
    eligible = universe.eligible.loc[dates].to_numpy()
    if not seats[:, strata < 0].all() or (strata < 0).sum() != sum(controls_plan["matched_counts"]):
        raise WorkflowError("The locked parent names must be in the core comparison.")
    keys = controls.priority_keys(
        universe.quotes.columns, draws=controls_plan["draws"], seed=simulation["seed"],
    )
    if hashlib.sha256(keys.tobytes()).hexdigest() != priority_hash:
        raise WorkflowError("Control priorities differ from the frozen reference.")

    def outcomes(field: str) -> np.ndarray:
        levels = label_levels(universe.quotes, claims, field)
        return (levels.shift(-delay - horizon) / levels.shift(-delay) - 1).loc[dates].to_numpy()

    base, upper = outcomes("base"), outcomes("upper")
    quoted = universe.quotes.shift(-delay).loc[dates].notna().to_numpy()
    complete = (quoted | ~seats).all(axis=1)
    # Recompute quote-only signals for the wider pool. Validate the primary
    # paths against the original implementation before accepting sensitivities.
    fixed = {
        k: universe.quotes.pct_change(periods=k, fill_method=None).loc[dates].to_numpy()
        for k in sorted(source.scores.lookback.unique())
    }

    def scores(rule: str, path: pd.DataFrame) -> np.ndarray:
        if rule == "rolling":
            return scores_at_age(fixed, path.loc[path.common, "selected_parameter_value"].to_numpy(), 0)
        return fixed[int(rule.removeprefix("fixed_"))]

    transferred = {rule: scores(rule, prior.calendar) for rule in settings["primary_rules"]}
    daily, draws = controls.control_paths(seats, transferred, base, strata, keys, controls_plan["matched_counts"])
    parts = []
    for rule, matrix in transferred.items():
        refit = scores(rule, calendar)
        main = _path(source, rule, settings, dates)
        dow = _path(prior, rule, settings, dates)
        for original, check in [
            (main, _response(refit, base, seats)),
            (dow, _response(matrix, base, seats & (strata < 0))),
        ]:
            if not np.allclose(original, check, rtol=0, atol=1e-12):
                raise WorkflowError("Common prices and lookbacks must reproduce both primary paths.")
        transfer = _response(matrix, base, seats)
        # Preserve exact zero effects on dates with the same lookback. The
        # two implementations otherwise sum quintiles in different orders.
        same = ((matrix == refit) | ~seats).all(axis=1)
        transfer[same] = main[same]
        panels = {
            "djia": dow,
            **{name: values for (name, key), values in daily.items() if key == rule},
            "transferred": transfer, "sp500": main,
            "all_eligible": _response(refit, base, eligible),
            "ex_djia": _response(refit, base, seats & (strata >= 0)),
            "upper_claim": _response(refit, upper, seats),
            "quoted_starts": np.where(complete[:, None], main, np.nan),
        }
        for col, metric in enumerate(settings["metrics"]):
            parts.append(pd.DataFrame({
                "decision_date": dates, "rule": rule, "metric": metric,
                **{key: values[:, col] for key, values in panels.items()},
            }))
    paths = pd.concat(parts, ignore_index=True)
    block = simulation["primary_block"]
    starts = draw_starts(len(dates), block, draws=simulation["draws"], seed=simulation["seed"])
    return {
        "panel_daily": paths, "panels": _path_summary(paths, draws), "control_draws": draws,
        "effects": controls.paired_effects(paths, starts, block=block, alpha=settings["alpha"]),
        "exit_exposure": exit_exposure(source, universe, claims),
    }
