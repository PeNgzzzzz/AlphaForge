"""Replay continuous, locally selected momentum candidates through documented exits."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from alphaforge.backtest.settlements import SETTLEMENT_FIELDS
from alphaforge.common.errors import WorkflowError
from alphaforge.data.market_data import CANONICAL_OHLCV_COLUMNS, CLOSE_COLUMNS
from alphaforge.research import cap_training, momentum_universe, walk_forward
from alphaforge.research.momentum_diagnostics import MomentumDiagnostics
from alphaforge.research.pipeline import ExperimentInputs, run_backtest_with_config


def execution_frame(
    weighted: pd.DataFrame, quotes: pd.DataFrame, terms: pd.DataFrame, cutoff: pd.Timestamp,
    *, close_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach dollar units and out-of-pool successors only after targets have been formed."""
    names = set(weighted.symbol)
    current = terms.loc[terms.symbol.isin(names) & terms.first_unquoted.le(cutoff)]
    history = quotes.loc[quotes.date.le(cutoff)]
    core = history.loc[history.symbol.isin(names)].reset_index(drop=True)
    decision = weighted.loc[weighted.date.le(cutoff)].reset_index(drop=True)
    columns = list(CLOSE_COLUMNS if close_only else CANONICAL_OHLCV_COLUMNS)
    if not decision[columns].equals(core[columns]):
        raise WorkflowError("Settlement inputs must reproduce every original candidate quote.")
    core = core.assign(portfolio_weight=decision.portfolio_weight)
    outside = current.loc[current.successor.notna() & ~current.successor.isin(names)]
    if not outside.empty:
        # Price every receipt on its own date. With a cash start and no
        # chains an issuer never targeted before exit cannot deliver stock.
        # Avoid padding later cross-sections with its zero-weight rows.
        first_target = decision.loc[decision.portfolio_weight.ne(0)].groupby("symbol").date.min()
        possible = outside.first_unquoted.gt(first_target.reindex(outside.symbol).array)
        start = outside.loc[possible].groupby("successor").first_unquoted.min()
        receipt = pd.MultiIndex.from_frame(outside[["successor", "first_unquoted"]])
        priced = pd.MultiIndex.from_frame(history[["symbol", "date"]]).isin(receipt)
        extra = history.loc[priced | history.date.ge(start.reindex(history.symbol).array)].copy()
        core = pd.concat([core, extra.assign(portfolio_weight=0.)], ignore_index=True)
    return core, current


def _inventory(panel: pd.DataFrame) -> pd.DataFrame:
    fields = [
        "date", "symbol", "close", "raw_close", "target_weight", "delayed_target_date",
        "signal_delayed_target_weight", "delayed_target_weight", "previous_effective_weight",
        "is_rebalance_date", "execution_horizon_active", "execution_horizon_remaining_periods",
        "weight_change", "executed_weight", "asset_return", "gross_return_contribution",
        "post_return_weight", "turnover_contribution", "transaction_cost_contribution",
        *SETTLEMENT_FIELDS,
    ]
    live = panel[[
        "target_weight", "delayed_target_weight", "previous_effective_weight",
        "executed_weight", "post_return_weight",
    ]].ne(0.).any(axis=1)
    return panel.loc[live | panel.is_settlement | panel.execution_horizon_active, fields]


def replay_candidates(
    inputs: ExperimentInputs, design: walk_forward.WalkForwardDesign,
    quotes: pd.DataFrame, terms: pd.DataFrame,
    *, close_only: bool = False,
) -> tuple[walk_forward.TrainingSelection, dict[str, pd.DataFrame]]:
    """Stop each path at the last training cutoff. Keep even zero-exposure events."""
    cutoff = design.folds[-1]["train_dates"][-1]
    dates = pd.DatetimeIndex(inputs.benchmark_data.date)
    expected = dates[dates <= cutoff]
    paths, books = {}, []
    for candidate in design.candidates:
        value = candidate["parameter_value"]
        frame, events = execution_frame(candidate["weighted"], quotes, terms, cutoff, close_only=close_only)
        daily, panel = run_backtest_with_config(
            frame, config=inputs.config, settlements=events, return_panel=True, close_only=close_only,
        )
        if (
            not pd.DatetimeIndex(daily.date).equals(expected)
            or not np.isfinite(daily.net_return).all() or daily.net_return.le(-1).any()
            or panel.is_settlement.sum() != len(events)
        ):
            raise WorkflowError("Invalid settled training path or missing event.")
        paths[value] = daily
        books.append(_inventory(panel).assign(parameter_value=value))
    selection = walk_forward.score_training_paths(inputs.config, design, paths, collect_scores=True)
    daily = pd.concat([path.assign(parameter_value=k) for k, path in paths.items()], ignore_index=True)
    inventory = pd.concat(books, ignore_index=True)
    settlements = inventory.loc[inventory.is_settlement].merge(
        terms, left_on=["date", "symbol"], right_on=["first_unquoted", "symbol"],
        how="left", validate="many_to_one",
    )
    return selection, {
        "training_daily": daily, "inventory": inventory, "settlements": settlements,
        "local_decisions": pd.DataFrame(selection.fold_rows),
        "candidates": pd.DataFrame(selection.candidate_rows),
    }


def evaluate_local(
    inputs: ExperimentInputs, universe: momentum_universe.Universe,
    anchor: MomentumDiagnostics, *, study: dict, protocol: dict, quotes: pd.DataFrame,
    terms: pd.DataFrame, claims: pd.DataFrame, prefix: dict[str, pd.DataFrame],
) -> tuple[MomentumDiagnostics, dict[str, pd.DataFrame]]:
    """Select on net returns alone, then reconstruct the full original diagnostics."""
    design = momentum_universe.prepare_universe_design(inputs, study, universe)
    selection, tables = replay_candidates(inputs, design, quotes, terms)
    for name in ("candidates", "local_decisions"):
        prior = prefix[name]
        if not tables[name].iloc[:len(prior)].equals(prior):
            raise WorkflowError(f"Settled {name} changed the original complete prefix.")
    decisions = tables["local_decisions"]
    bounds = ["fold_index", "train_start", "train_end", "test_start", "test_end"]
    if not decisions[bounds].equals(anchor.decisions[bounds]):
        raise WorkflowError("Incomplete settled training or misaligned folds.")
    choices = walk_forward.build_decision_calendar(design.folds, selection.selected_candidates, study["parameter_name"])
    calendar = anchor.calendar.copy()
    if not choices.rename(columns={"date": "test_date"})[
        ["decision_date", "test_date", "fold_index"]
    ].equals(calendar[["decision_date", "test_date", "fold_index"]]):
        raise WorkflowError("Selected lookbacks must start on the original decision dates.")
    for field in ("selected_parameter_value", "signal_column"):
        calendar[field] = choices[field]
    fixed = momentum_universe.universe_scores(design, universe, calendar)
    source = momentum_universe.evaluate_universe_signals(
        universe, study, protocol, claims, calendar=calendar, decisions=decisions, fixed=fixed,
    )
    checks = {**source.checks, "local_sha256": cap_training.training_hashes(tables)}
    return replace(source, checks=checks), tables
