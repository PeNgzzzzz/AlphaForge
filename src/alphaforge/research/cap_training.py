"""Audit local training separately from the preassigned common lookback path."""

from __future__ import annotations

from dataclasses import replace
import re

import pandas as pd

from alphaforge.backtest import BacktestError
from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.research import momentum_universe, walk_forward
from alphaforge.research.momentum_diagnostics import MomentumDiagnostics
from alphaforge.research.pipeline import ExperimentInputs, run_backtest_with_config


def training_hashes(evidence: dict[str, pd.DataFrame]) -> dict[str, str]:
    # pandas versions differ at machine precision for this retrospective
    # diagnostic. Preserve raw output and hash every selection input exactly.
    return {name: table_digest(rows.round({"train_mean_ic": 12})) for name, rows in evidence.items()}


def _availability(candidate: dict, inputs: ExperimentInputs, cutoff: pd.Timestamp) -> dict:
    """Confirm the precise held weight or delayed target at a permanent quote exit."""
    frame = candidate["weighted"]
    row = {
        "parameter_value": candidate["parameter_value"], "through": cutoff.date().isoformat(),
        "first_missing": "", "symbol": "", "requirement": "", "weight": float("nan"),
    }
    try:
        run_backtest_with_config(frame.loc[frame.date.le(cutoff)], config=inputs.config)
    except BacktestError as error:
        match = re.fullmatch(
            r"(\d{4}-\d{2}-\d{2}): missing prices for (held symbols|targets from (\d{4}-\d{2}-\d{2})): ([A-Z0-9.-]+)\.",
            str(error),
        )
        if not match:
            raise
        first, requirement, origin, symbol = match.groups()
        before = frame.loc[frame.date.lt(pd.Timestamp(first))]
        last = before.date.max()
        if frame.loc[frame.symbol.eq(symbol), "date"].max() != last:
            raise
        # Reproduce the prefix using the engine itself. Never insert a
        # settlement, zero out a position or discard the failed candidate.
        _, ledger = run_backtest_with_config(before, config=inputs.config, return_panel=True)
        date = pd.Timestamp(origin) if origin else last
        field = "target_weight" if origin else "post_return_weight"
        observed = ledger.loc[ledger.symbol.eq(symbol) & ledger.date.eq(date), field]
        if len(observed) != 1 or pd.isna(observed.item()) or observed.item() == 0:
            raise
        row.update(through=last.date().isoformat(), first_missing=first, symbol=symbol,
                   requirement=requirement, weight=observed.item())
    return row


def evaluate_index(
    inputs: ExperimentInputs, universe: momentum_universe.Universe, anchor: MomentumDiagnostics,
    study: dict, protocol: dict, claims: pd.DataFrame,
) -> tuple[MomentumDiagnostics, dict[str, pd.DataFrame]]:
    """Keep local refits only through the last fold covered by every candidate."""
    design = momentum_universe.prepare_universe_design(inputs, study, universe)
    folds = design.folds
    if (
        not universe.quotes.index.equals(pd.DatetimeIndex(inputs.benchmark_data.date))
        or len(folds) != len(anchor.decisions)
        or any(
            (str(fold["train_dates"][0].date()), str(fold["train_dates"][-1].date()),
             str(fold["test_dates"][0].date()), str(fold["test_dates"][-1].date()))
            != (row.train_start, row.train_end, row.test_start, row.test_end)
            for fold, row in zip(folds, anchor.decisions.itertuples(), strict=True)
        )
    ):
        raise WorkflowError("Local training and test folds differ from the S&P 500 calendar.")
    cutoff = folds[-1]["train_dates"][-1]
    audit = pd.DataFrame([_availability(c, inputs, cutoff) for c in design.candidates])
    complete = pd.Timestamp(audit.through.min())
    usable = [fold for fold in folds if fold["train_dates"][-1] <= complete]
    if not usable:
        raise WorkflowError("No complete local training fold.")
    selection = walk_forward.select_walk_forward_candidates(
        inputs.config, replace(design, folds=usable), collect_scores=True,
    )
    local = pd.DataFrame(selection.fold_rows)
    candidates = pd.DataFrame(selection.candidate_rows)
    calendar = anchor.calendar.copy()
    if len(usable) == len(folds):
        decisions = local
        choices = walk_forward.build_decision_calendar(folds, selection.selected_candidates, study["parameter_name"])
        for field in ("selected_parameter_value", "signal_column"):
            calendar[field] = choices[field]
    else:
        # The paired protocol always uses the anchor on ALL dates. Never
        # splice a partial refit to that path or imply a complete local fit.
        decisions = anchor.decisions
    fixed = momentum_universe.universe_scores(design, universe, calendar)
    result = momentum_universe.evaluate_universe_signals(
        universe, study, protocol, claims, calendar=calendar, decisions=decisions, fixed=fixed,
    )
    evidence = {"training_audit": audit, "local_decisions": local, "candidates": candidates}
    checks = {**result.checks, "local_sha256": training_hashes(evidence)}
    if len(usable) != len(folds):
        checks["rolling_source"] = "SP500"
    return replace(result, checks=checks), evidence
