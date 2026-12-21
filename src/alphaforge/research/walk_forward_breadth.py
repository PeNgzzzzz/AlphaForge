"""Run frozen breadth and random-selection paths and reconcile the original books."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd

from alphaforge.analytics.breadth import compare_breadth, path_metrics
from alphaforge.backtest.breadth import BreadthReplay, replay_breadth
from alphaforge.common.errors import WorkflowError
from alphaforge.common.validation import normalize_positive_int
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.portfolio.breadth import draw_permutations, random_names
from alphaforge.research.breadth_targets import BreadthDesign, prepare_breadth, ranked_targets
from alphaforge.research.pipeline import ExperimentInputs, run_backtest_with_config


@dataclass(frozen=True)
class BreadthStudy:
    summary: pd.DataFrame
    yearly: pd.DataFrame
    momentum: pd.DataFrame
    draws: pd.DataFrame
    decisions: pd.DataFrame
    daily: pd.DataFrame
    targets: pd.DataFrame
    checks: dict


def _reference_check(
    inputs: ExperimentInputs, design: BreadthDesign, targets: pd.DataFrame, batch: BreadthReplay,
) -> str:
    """Replay scheduled targets on the ordinary engine, including its warm-up history."""
    data = inputs.market_data
    data = data.loc[data.date.le(design.calendar.date.iloc[-1])].copy()
    lookup = targets.set_index(["decision_date", "symbol"]).target_weight
    keys = pd.MultiIndex.from_frame(data[["date", "symbol"]])
    # Unscheduled targets are unused. Prior to the first OOS decision the book
    # holds cash, preserving calendar phase without taking a training position.
    data["portfolio_weight"] = lookup.reindex(keys, fill_value=0.0).to_numpy()
    daily, panel = run_backtest_with_config(data, config=inputs.config, return_panel=True)
    daily = design.calendar[["date", "fold_index"]].merge(daily, on="date", validate="one_to_one")
    actual = panel.pivot(index="date", columns="symbol", values="effective_weight")
    actual = actual.loc[design.returns.index, design.returns.columns]
    pairs = [
        (actual, batch.first_weights),
        (daily.turnover, batch.turnover[:, 0]),
        (daily.turnover_budget_applied, batch.budget_limited[:, 0]),
        (daily.transaction_cost, batch.transaction_cost[:, 0]),
        (daily.net_return, batch.net_return[:, 0]),
        (daily.net_nav, (1 + batch.net_return[:, 0]).cumprod()),
    ]
    if any(not np.allclose(left, right, rtol=0, atol=1e-12) for left, right in pairs):
        raise WorkflowError("Batched breadth results differ from the daily backtest engine.")
    return table_digest(daily[[
        "date", "fold_index", "gross_return", "turnover", "transaction_cost", "net_return", "net_nav",
    ]])


def _target_rows(
    design: BreadthDesign, names: np.ndarray, weights: np.ndarray, lookback: int | None,
) -> pd.DataFrame:
    events = design.events
    rows = events.loc[events.index.repeat(names.shape[1])].reset_index(drop=True)
    rows = rows.rename(columns={"date": "ledger_date", "selected_parameter_value": "lookback"})
    if lookback is not None:
        rows["lookback"] = lookback
    rows["rank"] = np.tile(np.arange(1, names.shape[1] + 1), len(events))
    rows["symbol"] = design.returns.columns.to_numpy()[names.ravel()]
    rows["target_weight"] = weights.ravel()
    return rows


def _daily_rows(design: BreadthDesign, batch: BreadthReplay) -> pd.DataFrame:
    return design.calendar[["date", "fold_index"]].assign(
        net_return=batch.net_return[:, 0], net_nav=(1 + batch.net_return[:, 0]).cumprod(),
        turnover=batch.turnover[:, 0], transaction_cost=batch.transaction_cost[:, 0],
        effective_names=batch.effective_names[:, 0], budget_limited=batch.budget_limited[:, 0],
    )


def _check_name(rule: str, weighting: str, k: int, size: int, control: str) -> str | None:
    # Five known books plus one nontrivial draw from each sampling policy.
    if control == "momentum":
        if k == 2:
            return f"{rule}_{weighting}"
        if k == size and rule == "fixed" and weighting == "equal":
            return "pool_equal"
    if (control, rule, weighting, k) in {
        ("weekly", "fixed", "equal", 2), ("persistent", "rolling", "score", 2),
    }:
        return f"{control}_draw_0"
    return None


def run_breadth_study(
    inputs: ExperimentInputs, study: dict, *, holdings: list[int], draws: int, seed: int,
    reference: dict | None = None,
) -> BreadthStudy:
    """Pair all controls by draw. Do not feed diagnostic targets back into training."""
    size = study["members_per_date"]
    for k in holdings:
        normalize_positive_int(k, parameter_name="holdings", error_factory=WorkflowError)
    if not holdings or holdings != sorted(set(holdings)) or holdings[0] != 2 or holdings[-1] != size:
        raise WorkflowError("Use unique increasing breadths from two through the full pool.")
    design = prepare_breadth(
        inputs, study, expected_decisions=reference["decisions_sha256"] if reference else None,
    )
    bank = draw_permutations(seed=seed, draws=draws, events=len(design.events), size=size)
    hashes = {key: hashlib.sha256(order).hexdigest() for key, order in bank.items()}
    if reference is not None and hashes != reference["permutation_sha256"]:
        raise WorkflowError("Random slot order differs from the frozen study.")

    checks = {}
    momentum, controls, daily, targets = [], [], [], []
    starts = pd.DatetimeIndex(design.events.date)
    for k in holdings:
        for rule in ("fixed", "rolling"):
            fixed = study["fixed_reference"] if rule == "fixed" else None
            for weighting in ("equal", "score"):
                spec = {"rule": rule, "weighting": weighting, "holdings": k}
                ranked, weights = ranked_targets(design, inputs.config, rule, weighting, k)
                for control in ("momentum", "weekly", "persistent"):
                    observed = control == "momentum"
                    names = ranked[None] if observed else random_names(design.slots, ranked, bank, control)
                    batch = replay_breadth(
                        design.returns, starts, names, weights, execution=inputs.config.backtest,
                    )
                    metrics = path_metrics(design.returns.index, batch)
                    if observed:
                        momentum.append(metrics.assign(**spec))
                    else:
                        controls.append(metrics.assign(**spec, control=control, draw=np.arange(draws)))

                    # Retain the observed book and a preselected draw, never a
                    # median path chosen after inspecting the return distribution.
                    first = dict(spec, control=control, draw=-1 if observed else 0)
                    proposal = _target_rows(design, names[0], weights, fixed)
                    targets.append(proposal.assign(**first))
                    daily.append(_daily_rows(design, batch).assign(**first))
                    check = _check_name(rule, weighting, k, size, control)
                    if check:
                        checks[check] = _reference_check(inputs, design, proposal, batch)
                        if reference is not None and observed and (
                            checks[check] != reference["daily_sha256"].get(check)
                        ):
                            raise WorkflowError(f"Original {check} ledger differs from the frozen study.")

    keys = ["rule", "weighting", "holdings"]
    fields = momentum[0].columns.difference(keys, sort=False).tolist()
    ranked_paths = pd.concat(momentum, ignore_index=True)[[*keys, *fields]]
    random_paths = pd.concat(controls, ignore_index=True)[[*keys, "control", "draw", *fields]]
    summary, yearly = compare_breadth(ranked_paths, random_paths, holdings=holdings, draws=draws)
    return BreadthStudy(
        summary=summary, yearly=yearly, momentum=ranked_paths, draws=random_paths,
        decisions=design.decisions, daily=pd.concat(daily, ignore_index=True),
        targets=pd.concat(targets, ignore_index=True),
        checks={
            "decisions_sha256": design.decisions_sha256, "permutation_sha256": hashes,
            "engine_daily_sha256": checks,
        },
    )
