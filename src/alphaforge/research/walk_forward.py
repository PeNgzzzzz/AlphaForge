"""Prepare, select and evaluate continuous walk-forward portfolios."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from alphaforge.analytics import (
    ParameterStability,
    compute_oos_attribution,
    compute_oos_cost_sensitivity,
    compute_parameter_stability,
    summarize_backtest,
)
from alphaforge.analytics.walk_forward import summarize_walk_forward_benchmark
from alphaforge.common import AlphaForgeConfig, WorkflowError
from alphaforge.research.data_loading import load_benchmark_returns_from_config, load_market_data_from_config
from alphaforge.research.out_of_sample import (
    attach_oos_benchmark,
    build_decision_calendar,
    fixed_candidate_folds,
    run_out_of_sample_backtest,
)
from alphaforge.research.parameter_sweep import normalize_sweep_values, replace_signal_parameter
from alphaforge.research.pipeline import (
    ExperimentInputs,
    add_signal_from_config,
    align_benchmark_to_backtest,
    build_dataset_from_config,
    build_weights_from_config,
    require_backtest_config,
)
from alphaforge.research.training import (
    TrainingSelection,
    WalkForwardDesign,
    build_walk_forward_folds,
    extract_unique_dates,
    normalize_walk_forward_selection_metric,
    score_training_paths,
    select_walk_forward_candidates,
    summarize_walk_forward_slice,
)
from alphaforge.research.validation import normalize_positive_int, validate_diagnostics_column

__all__ = [
    "TrainingSelection",
    "WalkForwardDesign",
    "WalkForwardResult",
    "build_decision_calendar",
    "build_walk_forward_folds",
    "evaluate_selected_path",
    "prepare_walk_forward",
    "run_out_of_sample_backtest",
    "run_walk_forward_parameter_selection",
    "run_walk_forward_with_details",
    "score_training_paths",
    "select_walk_forward_candidates",
]


@dataclass(frozen=True)
class WalkForwardResult:
    """Fold summaries and the daily, position and trade rows that produced them."""

    fold_results: pd.DataFrame
    overall_summary: pd.Series
    oos_daily: pd.DataFrame
    oos_positions: pd.DataFrame
    oos_trades: pd.DataFrame
    stability: ParameterStability | None = None

    @property
    def oos_attribution(self) -> pd.DataFrame:
        """Link realized symbol contributions on demand, leaving selection unchanged."""
        return compute_oos_attribution(self.oos_daily, self.oos_positions, self.oos_trades)

    @property
    def oos_cost_sensitivity(self) -> pd.DataFrame:
        """Reprice the completed path with the default cost assumptions."""
        return compute_oos_cost_sensitivity(self.oos_daily)


def run_walk_forward_parameter_selection(
    config: AlphaForgeConfig,
    *,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str = "cumulative_return",
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the original pair of fold results and overall performance."""
    result = run_walk_forward_with_details(
        config,
        parameter_name=parameter_name,
        values=values,
        train_periods=train_periods,
        test_periods=test_periods,
        selection_metric=selection_metric,
        include_stability=False,
    )
    return result.fold_results, result.overall_summary


def run_walk_forward_with_details(
    config: AlphaForgeConfig,
    *,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str = "cumulative_return",
    include_stability: bool = True,
    inputs: ExperimentInputs | None = None,
) -> WalkForwardResult:
    """Execute the selected portfolio, then optionally replay each fixed parameter."""
    design = prepare_walk_forward(
        config, parameter_name=parameter_name, values=values, train_periods=train_periods,
        test_periods=test_periods, selection_metric=selection_metric, inputs=inputs,
    )
    selection = select_walk_forward_candidates(config, design, collect_scores=include_stability)
    return evaluate_selected_path(config, selection, include_stability=include_stability)


def prepare_walk_forward(
    config: AlphaForgeConfig,
    *,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str = "cumulative_return",
    inputs: ExperimentInputs | None = None,
) -> WalkForwardDesign:
    """Build one aligned panel and one set of targets for each candidate."""
    require_backtest_config(config)
    candidate_values = normalize_sweep_values(values)
    train_periods = normalize_positive_int(
        train_periods,
        parameter_name="train_periods",
    )
    test_periods = normalize_positive_int(
        test_periods,
        parameter_name="test_periods",
    )
    selection_metric = normalize_walk_forward_selection_metric(selection_metric)

    if inputs is not None:
        dataset = inputs.for_config(config)
        market_data = inputs.market_data
        benchmark = inputs.benchmark_data
    else:
        market_data = load_market_data_from_config(config)
        benchmark = load_benchmark_returns_from_config(config) if config.benchmark else None
    if benchmark is not None:
        # Check the full input calendar before OOS slicing, including any unfinished tail.
        benchmark = align_benchmark_to_backtest(market_data[["date"]].drop_duplicates(), benchmark)
    if inputs is None:
        dataset = build_dataset_from_config(
            config, market_data=market_data, benchmark_returns=benchmark,
        )
    unique_dates = extract_unique_dates(dataset)
    folds = build_walk_forward_folds(
        unique_dates,
        train_periods=train_periods,
        test_periods=test_periods,
    )

    candidates = []
    for parameter_value in candidate_values:
        candidate_config = replace_signal_parameter(
            config,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
        )
        signaled, signal_column = add_signal_from_config(dataset, candidate_config)
        validate_diagnostics_column(signaled, candidate_config)
        weighted = build_weights_from_config(
            signaled,
            score_column=signal_column,
            config=candidate_config,
        )
        candidates.append(
            {
                "parameter_value": parameter_value,
                "signal_column": signal_column,
                "signaled": signaled,
                "weighted": weighted,
            }
        )

    return WalkForwardDesign(parameter_name, selection_metric, candidates, folds, benchmark)


def evaluate_selected_path(
    config: AlphaForgeConfig,
    selection: TrainingSelection,
    *,
    include_stability: bool = False,
) -> WalkForwardResult:
    """Replay a fixed sequence of training decisions from cash across all test dates."""
    if include_stability and not selection.candidate_rows:
        raise WorkflowError("Stability requires training with collect_scores=True.")
    design = selection.design
    backtest_config = require_backtest_config(config)
    parameter_name, benchmark, folds = design.parameter_name, design.benchmark, design.folds
    selected_candidates = selection.selected_candidates
    # Each execution rule adds its own test metrics to the same training evidence.
    fold_rows = [row.copy() for row in selection.fold_rows]
    oos_backtest, positions, trades = run_out_of_sample_backtest(
        config, folds=folds, selected_candidates=selected_candidates, parameter_name=parameter_name,
    )
    if benchmark is not None:
        # Compound only completed OOS returns. The first one already spans the
        # final training close to the first test close, even when still in cash.
        test_benchmark = benchmark.loc[benchmark["date"].isin(oos_backtest["date"])]
        oos_backtest = attach_oos_benchmark(
            oos_backtest, test_benchmark, initial_nav=backtest_config.initial_nav
        )
    for row, fold, winner in zip(fold_rows, folds, selected_candidates, strict=True):
        test = summarize_walk_forward_slice(
            signaled=winner["signaled"],
            signal_column=winner["signal_column"],
            config=config,
            evaluation_dates=fold["test_dates"],
            backtest=oos_backtest,
        )
        performance = test["performance_summary"]
        row.update(
            {
                "test_cumulative_return": performance["cumulative_return"],
                "test_max_drawdown": performance["max_drawdown"],
                "test_sharpe_ratio": performance["sharpe_ratio"],
                "test_mean_ic": test["ic_summary"]["mean_ic"],
                "test_joint_coverage_ratio": test["coverage_summary"][
                    "joint_coverage_ratio"
                ],
                "test_total_turnover": performance["total_turnover"],
                "test_transaction_cost": test["backtest"]["transaction_cost"].sum(),
            }
        )
        if benchmark is not None:
            relative = summarize_walk_forward_benchmark(test["backtest"])
            row.update({f"test_{key}": value for key, value in relative.items()})

    overall_summary = summarize_backtest(oos_backtest)
    overall_summary["total_transaction_cost"] = oos_backtest["transaction_cost"].sum()
    if benchmark is not None:
        for key, value in summarize_walk_forward_benchmark(oos_backtest).items():
            overall_summary[key] = value
    fold_results = pd.DataFrame(fold_rows)
    stability = None
    if include_stability:
        # Finish every decision and the realized portfolio before any fixed
        # candidate's test returns are computed. These paths never feed training.
        fixed = fixed_candidate_folds(config, design.candidates, folds, parameter_name, oos_backtest)
        evidence = pd.DataFrame(selection.candidate_rows).merge(
            fixed, on=["fold_index", "parameter_value"], validate="one_to_one"
        )
        stability = compute_parameter_stability(
            fold_results, evidence,
            values=[candidate["parameter_value"] for candidate in design.candidates],
            train_periods=len(folds[0]["train_dates"]), test_periods=len(folds[0]["test_dates"]),
        )
    return WalkForwardResult(
        fold_results=fold_results,
        overall_summary=overall_summary,
        oos_daily=oos_backtest,
        oos_positions=positions,
        oos_trades=trades,
        stability=stability,
    )
