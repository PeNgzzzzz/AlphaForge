"""Compare a rolling selection with independent fixed and equal-weight portfolios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.analytics import summarize_backtest
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.pipeline import ExperimentInputs, require_backtest_config, require_portfolio_config
from alphaforge.cli.walk_forward import (
    _evaluate_selected_path,
    _prepare_walk_forward,
    _run_out_of_sample_backtest,
    _select_walk_forward_candidates,
)
from alphaforge.cli.walk_forward_exports import attach_oos_benchmark
from alphaforge.common import AlphaForgeConfig


@dataclass(frozen=True)
class WalkForwardBaselines:
    """Training evidence plus full ledgers for the selected and baseline paths."""

    summary: pd.DataFrame
    yearly: pd.DataFrame
    fold_results: pd.DataFrame
    training_scores: pd.DataFrame
    oos_daily: pd.DataFrame
    oos_positions: pd.DataFrame
    oos_trades: pd.DataFrame


def _equal_weight_targets(dataset: pd.DataFrame) -> pd.DataFrame:
    """Use the lagged eligible pool, independently of any candidate's signal or ranking."""
    if "is_universe_eligible" in dataset:
        eligible = dataset["is_universe_eligible"]
        if not pd.api.types.is_bool_dtype(eligible) or eligible.isna().any():
            raise WorkflowError("Equal weighting requires explicit boolean eligibility.")
    else:
        eligible = pd.Series(True, index=dataset.index)
    count = eligible.groupby(dataset["date"]).transform("sum")
    # A date with no eligible names targets cash. Retain excluded names to mark
    # or exit outstanding positions under the same schedule and limits.
    return dataset.assign(portfolio_weight=eligible.astype(float) / count.clip(lower=1))


def _period_results(portfolio: str, daily: pd.DataFrame) -> dict:
    """Measure a slice without resetting its actual inventory or execution budget."""
    if not np.isfinite(daily[["net_return", "transaction_cost", "turnover"]]).all().all() or (
        daily["net_return"] <= -1
    ).any():
        raise WorkflowError(f"Invalid OOS accounting for {portfolio}.")
    metrics = summarize_backtest(daily).to_dict()
    if "benchmark_return" in daily:
        metrics["benchmark_cumulative_return"] = (1 + daily["benchmark_return"]).prod() - 1
    return {
        "portfolio": portfolio,
        "start": daily["date"].iloc[0],
        "end": daily["date"].iloc[-1],
        **metrics,
        "total_transaction_cost": daily["transaction_cost"].sum(),
    }


def run_walk_forward_baselines(
    config: AlphaForgeConfig,
    *,
    inputs: ExperimentInputs,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str = "cumulative_return",
) -> WalkForwardBaselines:
    """Replay all candidates and a fully invested equal-weight target on one OOS calendar."""
    portfolio = require_portfolio_config(config)
    if portfolio.construction != "long_only" or portfolio.exposure != 1.0:
        raise WorkflowError("The equal-weight study requires a 100% long-only target.")
    design = _prepare_walk_forward(
        config, parameter_name=parameter_name, values=values, train_periods=train_periods,
        test_periods=test_periods, selection_metric=selection_metric, inputs=inputs,
    )
    selection = _select_walk_forward_candidates(config, design, collect_scores=True)
    chosen = _evaluate_selected_path(config, design, selection)
    scores = pd.DataFrame(selection.candidate_rows)
    winners = chosen.fold_results.set_index("fold_index")["selected_parameter_value"]
    scores["train_selection_score"] = scores[f"train_{design.selection_metric}"]
    scores["selected"] = scores["parameter_value"].eq(scores["fold_index"].map(winners))

    # Each replay starts in cash once. No training inventory, switched holdings
    # or fixed-candidate test results feed another portfolio's decisions.
    paths = {"walk_forward": (chosen.oos_daily, chosen.oos_positions, chosen.oos_trades)}
    baselines = {
        "equal_weight": {
            "weighted": _equal_weight_targets(inputs.dataset),
            "signal_column": "equal_weight",
            "parameter_value": np.nan,
        },
        **{f"fixed_{c['parameter_value']}": c for c in design.candidates},
    }
    for name, candidate in baselines.items():
        daily, positions, trades = _run_out_of_sample_backtest(
            config, folds=design.folds, selected_candidates=[candidate] * len(design.folds),
            parameter_name="none" if name == "equal_weight" else parameter_name,
        )
        if not daily["date"].equals(chosen.oos_daily["date"]):
            raise WorkflowError(f"Test dates differ for {name}.")
        if design.benchmark is not None:
            daily = attach_oos_benchmark(
                daily, chosen.oos_daily[["date", "benchmark_return"]],
                initial_nav=require_backtest_config(config).initial_nav,
            )
        paths[name] = daily, positions, trades

    summary = []
    yearly = []
    for name, (daily, _, _) in paths.items():
        summary.append(_period_results(name, daily))
        for year, part in daily.groupby(daily["date"].dt.year):
            yearly.append({"year": year, **_period_results(name, part)})

    def combine(index: int) -> pd.DataFrame:
        frames = {name: tables[index] for name, tables in paths.items()}
        combined = pd.concat(frames, names=["portfolio"])
        return combined.reset_index(level="portfolio").reset_index(drop=True)

    # Idle paths still determine the parameter dtypes. Keep both timestamps
    # as keys so older pandas never constructs unitless NaT for empty blocks.
    ledgers = {
        name: trades.set_index(["date", "decision_date"])
        for name, (_, _, trades) in paths.items()
    }
    trades = pd.concat(ledgers, names=["portfolio"]).reset_index()
    return WalkForwardBaselines(
        summary=pd.DataFrame(summary), yearly=pd.DataFrame(yearly),
        fold_results=chosen.fold_results, training_scores=scores,
        oos_daily=combine(0), oos_positions=combine(1),
        oos_trades=trades[["portfolio", *chosen.oos_trades.columns]],
    )
