"""Replay the same walk-forward choices under controlled OOS portfolio changes."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib

import numpy as np
import pandas as pd

from alphaforge.analytics.return_gap import attribute_gap_by_symbol, compute_return_gap
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.pipeline import (
    ExperimentInputs,
    build_weights_from_config,
    require_backtest_config,
    require_portfolio_config,
)
from alphaforge.cli.walk_forward import (
    _prepare_walk_forward,
    _run_out_of_sample_backtest,
    _select_walk_forward_candidates,
)
from alphaforge.cli.walk_forward_baselines import _equal_weight_targets, _period_results
from alphaforge.cli.walk_forward_exports import attach_oos_benchmark


@dataclass(frozen=True)
class ReturnGapStudy:
    """Matched OOS ledgers, their attribution and the original-path checks."""

    summary: pd.DataFrame
    effects: pd.DataFrame
    symbol_effects: pd.DataFrame
    decisions: pd.DataFrame
    oos_daily: pd.DataFrame
    oos_positions: pd.DataFrame
    oos_trades: pd.DataFrame
    decisions_sha256: str
    daily_sha256: dict[str, str]


def _digest(frame: pd.DataFrame) -> str:
    csv = frame.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def _effective_names(positions: pd.DataFrame) -> pd.Series:
    """Inverse concentration of deployed long weights, excluding all-cash days."""
    weights = positions["ending_weight"]
    invested = weights.groupby(positions.date).sum()
    squares = weights.pow(2).groupby(positions.date).sum()
    return invested.pow(2).div(squares.where(squares.gt(0)))


def run_return_gap_study(
    inputs: ExperimentInputs,
    *,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str,
    fixed_reference: int,
    reference: dict | None = None,
) -> ReturnGapStudy:
    """Train once with the original budget, then vary only out-of-sample paths."""
    config = inputs.config
    portfolio = require_portfolio_config(config)
    backtest = require_backtest_config(config)
    if (
        portfolio.construction != "long_only" or portfolio.exposure != 1.0
        or portfolio.weighting != "score"
    ):
        raise WorkflowError("Gap attribution requires a fully invested long-only score target.")
    if backtest.turnover_budget is None or backtest.turnover_budget_frequency != "monthly":
        raise WorkflowError("Gap attribution requires an original monthly turnover budget.")
    if fixed_reference not in values:
        raise WorkflowError("The fixed reference must be in the training grid.")

    design = _prepare_walk_forward(
        config, parameter_name=parameter_name, values=values, train_periods=train_periods,
        test_periods=test_periods, selection_metric=selection_metric, inputs=inputs,
    )
    selection = _select_walk_forward_candidates(config, design, collect_scores=True)
    decisions = pd.DataFrame(selection.fold_rows)
    decision_columns = ["train_end", "test_start", "test_end", "selected_parameter_value"]
    decisions_sha256 = _digest(decisions[decision_columns].astype({"selected_parameter_value": int}))
    if reference is not None and decisions_sha256 != reference["decisions_sha256"]:
        raise WorkflowError("Training cutoffs or winners differ from the frozen study.")

    # Reuse the original lagged scores, eligibility and tie breaking. Reweight
    # only the selected names, without reranking candidates by their test returns.
    equal_config = replace(config, portfolio=replace(portfolio, weighting="equal"))
    score = {candidate["parameter_value"]: candidate for candidate in design.candidates}
    equal = {}
    for value, candidate in score.items():
        targets = build_weights_from_config(
            candidate["signaled"], score_column=candidate["signal_column"], config=equal_config,
        )
        equal[value] = {**candidate, "weighted": targets}

    folds = design.folds
    pool = {
        "weighted": _equal_weight_targets(inputs.dataset),
        "signal_column": "equal_weight",
        "parameter_value": np.nan,
    }
    paths = {
        "pool_equal": [pool] * len(folds),
        "fixed_score": [score[fixed_reference]] * len(folds),
        "rolling_score": selection.selected_candidates,
        "fixed_equal": [equal[fixed_reference]] * len(folds),
        "rolling_equal": [equal[c["parameter_value"]] for c in selection.selected_candidates],
    }
    original = {
        "pool_equal": "equal_weight", "fixed_score": f"fixed_{fixed_reference}",
        "rolling_score": "walk_forward",
    }
    # Keep the daily cap, timing, carry rules, costs and execution horizon intact.
    rules = {
        "monthly": config,
        "off": replace(config, backtest=replace(backtest, turnover_budget=None)),
    }
    daily_hashes = {}
    ledgers = {}
    summaries = []
    for budget, rule in rules.items():
        for name, candidates in paths.items():
            daily, positions, trades = _run_out_of_sample_backtest(
                rule, folds=folds, selected_candidates=candidates,
                parameter_name="none" if name == "pool_equal" else parameter_name,
            )
            if budget == "monthly" and name in original:
                anchor = original[name]
                daily_hashes[anchor] = _digest(daily[[
                    "date", "fold_index", "gross_return", "turnover", "transaction_cost",
                    "net_return", "net_nav",
                ]])
                if reference is not None and daily_hashes[anchor] != reference["daily_sha256"].get(anchor):
                    raise WorkflowError(f"Original {anchor} ledger differs from the frozen study.")
            if design.benchmark is not None:
                benchmark = design.benchmark.loc[design.benchmark.date.isin(daily.date)]
                daily = attach_oos_benchmark(daily, benchmark, initial_nav=backtest.initial_nav)
            daily["effective_names"] = daily.date.map(_effective_names(positions))
            summaries.append({
                "budget": budget, **_period_results(name, daily),
                "mean_effective_names": daily.effective_names.mean(),
                "budget_limited_days": daily.turnover_budget_applied.sum(),
            })
            ledgers[name, budget] = daily, positions, trades

    def combine(index: int) -> pd.DataFrame:
        frames = {key: tables[index] for key, tables in ledgers.items()}
        combined = pd.concat(frames, names=["portfolio", "budget"])
        return combined.reset_index(level=["portfolio", "budget"]).reset_index(drop=True)

    daily = combine(0)
    effects = compute_return_gap(daily)
    return ReturnGapStudy(
        summary=pd.DataFrame(summaries), effects=effects,
        symbol_effects=attribute_gap_by_symbol(ledgers, effects),
        decisions=decisions, oos_daily=daily, oos_positions=combine(1), oos_trades=combine(2),
        decisions_sha256=decisions_sha256, daily_sha256=daily_hashes,
    )
