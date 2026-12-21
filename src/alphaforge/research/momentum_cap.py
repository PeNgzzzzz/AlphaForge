"""Compare three synchronized historical index panels on the frozen primary endpoints."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_controls, universe_controls
from alphaforge.common.errors import WorkflowError
from alphaforge.research.momentum_diagnostics import MomentumDiagnostics
from alphaforge.research.momentum_inference import draw_starts
from alphaforge.research.momentum_panel import scores_at_age

TIERS = cap_controls.TIERS


def aligned_cohorts(
    sources: dict[str, MomentumDiagnostics], *, settings: dict,
    additional_paths: dict[str, str] | None = None,
) -> tuple[pd.DatetimeIndex, pd.DataFrame, dict[str, np.ndarray]]:
    """Use a single historical lookback for every stock in each transported ranking."""
    reference = sources["large"].calendar
    dates = pd.DatetimeIndex(reference.loc[reference.common, "decision_date"])
    if dates.empty or not dates.is_unique or not dates.is_monotonic_increasing:
        raise WorkflowError("Expected unique chronological common decisions.")
    winners = reference.loc[reference.common, "selected_parameter_value"].to_numpy()
    transported = {}
    for name, origin in (additional_paths or {}).items():
        if name in settings["primary_rules"] or origin not in TIERS or sources[origin].checks.get("rolling_source"):
            raise WorkflowError("A training path needs a distinct name and a complete local refit.")
        calendar = sources[origin].calendar
        transported[name] = calendar.loc[calendar.common, "selected_parameter_value"].to_numpy()
    delay, horizon = settings["primary_delay"], settings["primary_horizon"]
    label = f"d{delay}_h{horizon}"
    keys = ["decision_date", "symbol"]
    periods = ["decision_date", "test_date", "fold_index", "common"]
    combined, core = [], {}
    for tier_id, tier in enumerate(TIERS):
        source = sources[tier]
        if not reference[periods].equals(source.calendar[periods]):
            raise WorkflowError("The three indices must share the same decisions and folds.")
        signals = source.scores.loc[source.scores.decision_date.isin(dates)]
        labels = source.labels.loc[source.labels.decision_date.isin(dates)]
        if signals.duplicated([*keys, "rule"]).any() or labels.duplicated(keys).any():
            raise WorkflowError("Duplicate cohort row.")
        scores = signals.pivot(index=keys, columns="rule", values="score").sort_index()
        targets = labels.set_index(keys)[label].sort_index()
        sizes = targets.groupby(level="decision_date").size()
        if (
            not targets.index.equals(scores.index) or not sizes.index.equals(dates)
            or sizes.nunique() != 1 or not np.isfinite(scores).all().all()
            or not np.isfinite(targets).all()
        ):
            raise WorkflowError("Every decision needs a complete scored and labeled cohort.")
        shape = (len(dates), int(sizes.iloc[0]))
        returns = targets.to_numpy().reshape(shape)
        fixed = {int(rule[6:]): scores[rule].to_numpy().reshape(shape)
                 for rule in scores if rule.startswith("fixed_")}
        local_path = source.calendar.loc[source.calendar.common, "selected_parameter_value"].to_numpy()
        if not np.array_equal(scores_at_age(fixed, local_path, 0).ravel(), scores["rolling"].to_numpy()):
            raise WorkflowError("Rolling scores differ from the historical lookback choices.")
        table = pd.DataFrame({"tier": tier_id, "outcome": targets})
        for rule in settings["primary_rules"]:
            local = scores[rule].to_numpy().reshape(shape)
            transferred = scores_at_age(fixed, winners, 0) if rule == "rolling" else local
            table[rule] = transferred.ravel()
            daily = source.daily
            main = daily.loc[
                daily.rule.eq(rule) & daily.delay.eq(delay) & daily.horizon.eq(horizon)
            ].set_index("decision_date").loc[dates, settings["metrics"]].to_numpy()
            if not np.allclose(universe_controls.panel_response(local, returns), main, atol=1e-12, rtol=0):
                raise WorkflowError("Reconstructed primary response differs from the frozen panel.")
            if not source.checks.get("rolling_source"):
                core[rule, f"refit_{tier}"] = main
            elif not np.array_equal(local, transferred):
                raise WorkflowError("The transferred path differs from the S&P 500 choices.")
            core[rule, f"core_{tier}"] = universe_controls.panel_response(transferred, returns)
        for name, choices in transported.items():
            applied = scores_at_age(fixed, choices, 0)
            table[name] = applied.ravel()
            core[name, f"core_{tier}"] = universe_controls.panel_response(applied, returns)
        combined.append(table)
    cohort = pd.concat(combined)
    if not cohort.index.is_unique:
        raise WorkflowError("Overlapping index membership on the same decision date.")
    return dates, cohort, core


def sample_panels(
    dates: pd.DatetimeIndex, cohort: pd.DataFrame, classification: pd.DataFrame,
    priorities: np.ndarray, rules: list[str],
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    index = pd.MultiIndex.from_product([dates, classification.index], names=cohort.index.names)
    rated = cohort.reindex(index)
    shape = (len(dates), len(classification))
    active = rated.tier.fillna(-1).to_numpy(dtype=int).reshape(shape)
    labels = rated.outcome.to_numpy().reshape(shape)
    signals = {rule: rated[rule].to_numpy().reshape(shape) for rule in rules}
    daily, totals, counts = {}, {}, []
    for day, date in enumerate(dates):
        if day == 0 or not np.array_equal(active[day], active[day - 1]):
            panels, quotas = cap_controls.match_panels(active[day], classification, priorities)
        counts.append(quotas.assign(decision_date=date))
        # Different training pools often choose the same lookback. Reuse
        # responses only for identical daily vectors on the aligned grid.
        representative = {}
        for rule, values in signals.items():
            representative[rule] = next((
                other for other in representative
                if np.array_equal(values[day], signals[other][day], equal_nan=True)
            ), rule)
        for name, selected in panels.items():
            returns = labels[day, selected]
            cache = {}
            for rule, values in signals.items():
                if representative[rule] == rule:
                    cache[rule] = universe_controls.panel_response(values[day, selected], returns)
                responses = cache[representative[rule]]
                key = rule, name
                if day == 0:
                    daily[key] = np.empty((len(dates), 2))
                    if len(responses) > 1:
                        totals[key] = np.zeros_like(responses)
                daily[key][day] = responses.mean(axis=0)
                if key in totals:
                    totals[key] += responses
    draws = pd.concat([
        pd.DataFrame(values / len(dates), columns=["rank_ic", "spread"]).assign(
            panel=name, rule=rule, draw=np.arange(len(priorities)),
        )
        for (rule, name), values in totals.items()
    ], ignore_index=True)
    return daily, draws, pd.concat(counts, ignore_index=True)


def summarize_panels(
    dates: pd.DatetimeIndex, series: dict, draws: pd.DataFrame, settings: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables, records = [], []
    for rule in settings["primary_rules"]:
        for col, metric in enumerate(settings["metrics"]):
            panels = {name: values[:, col] for (key, name), values in series.items() if key == rule}
            tables.append(pd.DataFrame({"decision_date": dates, "rule": rule, "metric": metric, **panels}))
            for name, values in panels.items():
                mean = values.mean()
                row = {"rule": rule, "metric": metric, "panel": name, "origins": len(dates), "mean": mean}
                sample = draws.loc[draws.rule.eq(rule) & draws.panel.eq(name), metric]
                if not sample.empty:
                    if not np.isclose(sample.mean(), mean, atol=1e-12, rtol=0):
                        raise WorkflowError("Draw means must reconcile with the daily estimates.")
                    row["q05"], row["q50"], row["q95"] = sample.quantile([.05, .50, .95])
                records.append(row)
    return pd.concat(tables, ignore_index=True), pd.DataFrame(records)


def paired_starts(origins: int, block: int, simulation: dict, lock: dict) -> np.ndarray:
    """Require the same paired histories across size and retraining comparisons."""
    starts = draw_starts(origins, block, draws=simulation["draws"], seed=simulation["seed"])
    if hashlib.sha256(starts.tobytes()).hexdigest() != lock["paired_starts_sha256"][str(block)]:
        raise WorkflowError("Unexpected paired bootstrap calendar or stream.")
    return starts


def compare_capitalizations(
    sources: dict[str, MomentumDiagnostics], classification: pd.DataFrame, *,
    controls: dict, inference: dict, lock: dict,
    additional_paths: dict[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    settings, simulation = inference["study"], inference["simulation"]
    dates, cohort, core = aligned_cohorts(sources, settings=settings, additional_paths=additional_paths)
    keys = universe_controls.priority_keys(
        classification.index, draws=controls["draws"], seed=simulation["seed"],
    )
    if hashlib.sha256(keys.tobytes()).hexdigest() != lock["priorities_sha256"]:
        raise WorkflowError("Size-control priorities differ from the lock.")
    rules = [*settings["primary_rules"], *(additional_paths or {})]
    sampled, draws, quotas = sample_panels(dates, cohort, classification, keys, rules)
    daily, panels = summarize_panels(dates, {**core, **sampled}, draws, {**settings, "primary_rules": rules})
    primary_daily = daily.loc[daily.rule.isin(settings["primary_rules"])]
    tests = []
    for block in simulation["block_lengths"]:
        starts = paired_starts(len(dates), block, simulation, lock)
        results = cap_controls.paired_tests(primary_daily, starts, block=block, inference=inference)
        if len(results) != controls["family_size"]:
            raise WorkflowError("Size contrast family differs from the lock.")
        tests.append(results)
    blocks = pd.concat(tests, ignore_index=True)
    primary = blocks.loc[blocks.block.eq(simulation["primary_block"])]
    stability = cap_controls.assess_stability(primary, alpha=settings["alpha"])
    return {
        "contrasts": primary, "paired_blocks": blocks, "stability": stability,
        "panel_daily": daily, "panels": panels, "control_draws": draws, "industry_counts": quotas,
        "classifications": classification.reset_index(),
    }
