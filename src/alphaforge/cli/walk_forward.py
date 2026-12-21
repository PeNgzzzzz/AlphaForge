"""Walk-forward evaluation helpers for CLI workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from alphaforge.analytics import (
    ParameterStability,
    compute_ic_series,
    compute_oos_attribution,
    compute_oos_cost_sensitivity,
    compute_parameter_stability,
    summarize_backtest,
    summarize_ic,
    summarize_signal_coverage,
)
from alphaforge.analytics.walk_forward import summarize_walk_forward_benchmark
from alphaforge.cli.data_loading import load_benchmark_returns_from_config, load_market_data_from_config
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.parameter_sweep import (
    normalize_sweep_values,
    replace_signal_parameter,
)
from alphaforge.cli.pipeline import (
    ExperimentInputs,
    add_signal_from_config,
    align_benchmark_to_backtest,
    build_dataset_from_config,
    build_weights_from_config,
    require_backtest_config,
    run_backtest_with_config,
)
from alphaforge.cli.report_context import validate_diagnostics_column
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.cli.validation import normalize_positive_int
from alphaforge.cli.walk_forward_exports import attach_oos_benchmark, build_oos_tables
from alphaforge.common import AlphaForgeConfig, AlphaForgeError
from alphaforge.common.config import BacktestConfig
from alphaforge.common.validation import (
    normalize_choice_string as _common_choice_string,
)

__all__ = [
    "WalkForwardResult",
    "build_walk_forward_artifact_metadata",
    "build_walk_forward_artifact_metadata_from_config",
    "build_walk_forward_folds",
    "evaluate_walk_forward_slice",
    "extract_unique_dates",
    "extract_walk_forward_selection_score",
    "normalize_walk_forward_selection_metric",
    "run_walk_forward_parameter_selection",
    "run_walk_forward_with_details",
    "select_augmented_dates",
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


@dataclass(frozen=True)
class _WalkForwardDesign:
    """Signal targets and evaluation dates shared by different execution rules."""

    parameter_name: str
    selection_metric: str
    candidates: list[dict[str, Any]]
    folds: list[dict[str, list[pd.Timestamp]]]
    benchmark: pd.DataFrame | None


@dataclass(frozen=True)
class _TrainingSelection:
    """Decisions and their training evidence, before any test returns are computed."""

    fold_rows: list[dict[str, Any]]
    selected_candidates: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]


def build_walk_forward_artifact_metadata(
    *,
    config_path: str,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str,
    fold_results: pd.DataFrame,
    overall_summary: pd.Series,
    research_context: dict[str, Any],
) -> dict[str, Any]:
    """Build enriched metadata for a walk-forward artifact bundle."""
    selected_values = pd.Series(dtype=float)
    if "selected_parameter_value" in fold_results.columns:
        selected_values = pd.to_numeric(
            fold_results["selected_parameter_value"],
            errors="coerce",
        ).dropna()

    selection_distribution: dict[str, int] = {}
    if not selected_values.empty:
        value_counts = selected_values.value_counts(sort=False).sort_index()
        selection_distribution = {
            _format_compact_numeric(float(value)): int(count)
            for value, count in value_counts.items()
        }

    return {
        "command": "walk-forward-signal",
        "config": config_path,
        "parameter": parameter_name,
        "values": values,
        "train_periods": train_periods,
        "test_periods": test_periods,
        "selection_metric": selection_metric,
        "row_count": int(len(fold_results)),
        "overall_summary": _series_to_metadata_dict(overall_summary),
        "research_context": research_context,
        "fold_count": int(len(fold_results)),
        "selected_parameter_values": [
            _scalar_or_none(value)
            for value in sorted(selected_values.unique().tolist())
        ],
        "selection_distribution": selection_distribution,
        "test_period_start": (
            str(fold_results["test_start"].min())
            if "test_start" in fold_results.columns and not fold_results.empty
            else None
        ),
        "test_period_end": (
            str(fold_results["test_end"].max())
            if "test_end" in fold_results.columns and not fold_results.empty
            else None
        ),
    }


def build_walk_forward_artifact_metadata_from_config(
    config: AlphaForgeConfig,
    *,
    config_path: str,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str,
    fold_results: pd.DataFrame,
    overall_summary: pd.Series,
    inputs: ExperimentInputs | None = None,
) -> dict[str, Any]:
    """Build enriched Stage 4 metadata for a walk-forward artifact bundle."""
    return build_walk_forward_artifact_metadata(
        config_path=config_path,
        parameter_name=parameter_name,
        values=values,
        train_periods=train_periods,
        test_periods=test_periods,
        selection_metric=selection_metric,
        fold_results=fold_results,
        overall_summary=overall_summary,
        research_context=build_artifact_research_context(config, inputs=inputs),
    )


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
    design = _prepare_walk_forward(
        config, parameter_name=parameter_name, values=values, train_periods=train_periods,
        test_periods=test_periods, selection_metric=selection_metric, inputs=inputs,
    )
    selection = _select_walk_forward_candidates(config, design, collect_scores=include_stability)
    return _evaluate_selected_path(config, design, selection, include_stability=include_stability)


def _prepare_walk_forward(
    config: AlphaForgeConfig,
    *,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str,
    inputs: ExperimentInputs | None,
) -> _WalkForwardDesign:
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

    return _WalkForwardDesign(parameter_name, selection_metric, candidates, folds, benchmark)


def _select_walk_forward_candidates(
    config: AlphaForgeConfig, design: _WalkForwardDesign, *, collect_scores: bool,
) -> _TrainingSelection:
    """Score each training window under one execution assumption."""
    paths = _shared_training_paths(config, design.candidates, design.folds)
    return _score_training_paths(config, design, paths, collect_scores=collect_scores)


def _score_training_paths(
    config: AlphaForgeConfig, design: _WalkForwardDesign, training_paths: dict[int, pd.DataFrame],
    *, collect_scores: bool,
) -> _TrainingSelection:
    """Use the same fold cutoffs and tie order for ordinary and settled replays."""
    parameter_name, selection_metric = design.parameter_name, design.selection_metric
    candidates, folds = design.candidates, design.folds
    if training_paths and set(training_paths) != {c["parameter_value"] for c in candidates}:
        raise WorkflowError("A replay must cover every training candidate.")
    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    selected_candidates: list[dict[str, Any]] = []
    for fold_index, fold in enumerate(folds, start=1):
        best_candidate = None
        best_score = float("-inf")
        best_train_evaluation = None

        for candidate in candidates:
            slice_inputs = dict(
                signaled=candidate["signaled"],
                signal_column=candidate["signal_column"],
                config=config,
                evaluation_dates=fold["train_dates"],
            )
            path = training_paths.get(candidate["parameter_value"])
            if path is None:
                train_evaluation = evaluate_walk_forward_slice(
                    weighted=candidate["weighted"], **slice_inputs,
                )
            else:
                train_evaluation = _summarize_walk_forward_slice(backtest=path, **slice_inputs)
            candidate_score = extract_walk_forward_selection_score(
                train_evaluation,
                selection_metric=selection_metric,
            )
            if collect_scores:
                if (train_evaluation["backtest"]["net_return"] <= -1).any():
                    raise WorkflowError(
                        f"Non-positive daily growth in training fold {fold_index} "
                        f"for {parameter_name}={candidate['parameter_value']}."
                    )
                performance = train_evaluation["performance_summary"]
                candidate_rows.append({
                    "fold_index": fold_index,
                    "parameter_value": candidate["parameter_value"],
                    "train_cumulative_return": performance["cumulative_return"],
                    "train_sharpe_ratio": performance["sharpe_ratio"],
                    "train_mean_ic": train_evaluation["ic_summary"]["mean_ic"],
                })
            if candidate_score > best_score:
                best_candidate = candidate
                best_score = candidate_score
                best_train_evaluation = train_evaluation

        if best_candidate is None or best_train_evaluation is None:
            raise WorkflowError(
                f"walk-forward fold {fold_index} has no valid training {selection_metric} "
                "for any candidate. Check the training window and signal history."
            )

        selected_candidates.append(best_candidate)
        fold_rows.append(
            {
                "fold_index": float(fold_index),
                "parameter_name": parameter_name,
                "selected_parameter_value": float(best_candidate["parameter_value"]),
                "signal_column": best_candidate["signal_column"],
                "selection_metric": selection_metric,
                "train_start": fold["train_dates"][0].date().isoformat(),
                "train_end": fold["train_dates"][-1].date().isoformat(),
                "test_start": fold["test_dates"][0].date().isoformat(),
                "test_end": fold["test_dates"][-1].date().isoformat(),
                "train_selection_score": best_score,
                "train_cumulative_return": best_train_evaluation["performance_summary"][
                    "cumulative_return"
                ],
                "train_mean_ic": best_train_evaluation["ic_summary"]["mean_ic"],
            }
        )

    return _TrainingSelection(fold_rows, selected_candidates, candidate_rows)


def _evaluate_selected_path(
    config: AlphaForgeConfig,
    design: _WalkForwardDesign,
    selection: _TrainingSelection,
    *,
    include_stability: bool = False,
) -> WalkForwardResult:
    """Replay a fixed sequence of training decisions from cash across all test dates."""
    backtest_config = require_backtest_config(config)
    parameter_name, benchmark, folds = design.parameter_name, design.benchmark, design.folds
    selected_candidates = selection.selected_candidates
    # Each execution rule adds its own test metrics to the same training evidence.
    fold_rows = [row.copy() for row in selection.fold_rows]
    oos_backtest, positions, trades = _run_out_of_sample_backtest(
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
        test = _summarize_walk_forward_slice(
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
        fixed = _fixed_candidate_folds(config, design.candidates, folds, parameter_name, oos_backtest)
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


def _run_out_of_sample_backtest(
    config: AlphaForgeConfig,
    *,
    folds: list[dict[str, list[pd.Timestamp]]],
    selected_candidates: list[dict[str, Any]],
    parameter_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the realized ledgers, releasing the full panel before fixed-path replays."""
    targets, calendar = _oos_inputs(folds, selected_candidates, parameter_name)
    daily, panel = run_backtest_with_config(targets, config=config, return_panel=True)
    return build_oos_tables(daily, panel, calendar=calendar, backtest=require_backtest_config(config))


def _oos_inputs(
    folds: list[dict[str, list[pd.Timestamp]]],
    selected_candidates: list[dict[str, Any]],
    parameter_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Start from cash, switching targets only after each training close."""
    first_decision = folds[0]["train_dates"][-1]
    last_close = folds[-1]["test_dates"][-1]
    prices = selected_candidates[0]["weighted"]

    # Preserve calendar phase and price/volume history without taking hypothetical
    # training positions or spending any of the OOS turnover budget.
    warmup = prices.loc[prices["date"] < first_decision].assign(portfolio_weight=0.0)
    parts = [warmup]
    calendar = []
    for index, (fold, winner) in enumerate(
        zip(folds, selected_candidates, strict=True), start=1
    ):
        weighted = winner["weighted"]
        # The final test close is the next decision date. Let the engine delay
        # these targets so an earlier winner's pending trades can cross the split.
        decisions = [fold["train_dates"][-1], *fold["test_dates"][:-1]]
        parts.append(weighted.loc[weighted["date"].isin(decisions)])
        calendar.append(
            pd.DataFrame(
                {
                    "date": fold["test_dates"],
                    "decision_date": decisions,
                    "fold_index": index,
                    "parameter_name": parameter_name,
                    "selected_parameter_value": winner["parameter_value"],
                    "signal_column": winner["signal_column"],
                }
            )
        )
    # The final mark is needed to earn the last return. No exit is forced.
    parts.append(prices.loc[prices["date"] == last_close].assign(portfolio_weight=0.0))
    return pd.concat(parts, ignore_index=True), pd.concat(calendar, ignore_index=True)


def _fixed_candidate_folds(
    config: AlphaForgeConfig,
    candidates: list[dict[str, Any]],
    folds: list[dict[str, list[pd.Timestamp]]],
    parameter_name: str,
    realized: pd.DataFrame,
) -> pd.DataFrame:
    """Run each fixed parameter once, preserving its own inventory and fee history."""
    results = []
    metrics = ["net_return", "turnover", "transaction_cost"]
    for candidate in candidates:
        value = candidate["parameter_value"]
        if realized["selected_parameter_value"].eq(value).all():
            path = realized[["date", "fold_index", *metrics]]
        else:
            targets, calendar = _oos_inputs(folds, [candidate] * len(folds), parameter_name)
            daily = run_backtest_with_config(targets, config=config)
            path = calendar[["date", "fold_index"]].merge(
                daily[["date", *metrics]], on="date", validate="one_to_one"
            )
        # Grouped products and sums would otherwise silently skip missing values.
        if (
            not path["date"].equals(realized["date"])
            or not np.isfinite(path[metrics]).all().all()
            or (path["net_return"] <= -1).any()
        ):
            raise WorkflowError(f"Invalid fixed-parameter OOS path for {parameter_name}={value}.")
        totals = path.assign(growth=1 + path["net_return"]).groupby("fold_index").agg(
            fixed_test_cumulative_return=("growth", "prod"),
            fixed_test_total_turnover=("turnover", "sum"),
            fixed_test_transaction_cost=("transaction_cost", "sum"),
        )
        totals["fixed_test_cumulative_return"] -= 1
        totals["parameter_value"] = value
        results.append(totals.reset_index())
    return pd.concat(results, ignore_index=True)


def _training_history_periods(backtest_config: BacktestConfig) -> int | None:
    """Return the original warm-up length, or None for a replay from inception."""
    if (
        backtest_config.rebalance_frequency != "daily"
        or backtest_config.rebalance_stagger_column is not None
        or backtest_config.partial_rebalance_fraction != 1.0
        or backtest_config.max_turnover is not None
        or backtest_config.shortable_column is not None
        or backtest_config.tradable_column is not None
        or backtest_config.can_buy_column is not None
        or backtest_config.can_sell_column is not None
        or backtest_config.max_trade_weight_column is not None
        or backtest_config.max_participation_rate is not None
        or backtest_config.min_trade_weight is not None
        or backtest_config.execution_horizon_periods != 1
        or backtest_config.turnover_budget is not None
    ):
        return None
    fill_delay_periods = 1 if backtest_config.fill_timing == "next_close" else 0
    return backtest_config.signal_delay + fill_delay_periods + 1


def _shared_training_paths(
    config: AlphaForgeConfig,
    candidates: list[dict[str, Any]],
    folds: list[dict[str, list[pd.Timestamp]]],
) -> dict[int, pd.DataFrame]:
    """Replay each full-history candidate once, only through the last training close."""
    if len(folds) < 2 or _training_history_periods(require_backtest_config(config)) is not None:
        return {}

    # All these replays start in cash on the same date. Trades and drift depend
    # only on prior state and that session's inputs, so their prefixes agree.
    cutoff = folds[-1]["train_dates"][-1]
    paths = {}
    for candidate in candidates:
        weighted = candidate["weighted"]
        try:
            daily = run_backtest_with_config(weighted.loc[weighted["date"] <= cutoff], config=config)
        except AlphaForgeError:
            # A late bad quote could otherwise mask an earlier fold's selection
            # error. Let the original fold-by-fold path raise the first failure.
            return {}
        # Only these inputs enter training performance. IC and coverage still
        # use each fold's own label cutoff. OOS paths start separately in cash.
        paths[candidate["parameter_value"]] = daily[["date", "net_return", "turnover"]].copy()
    return paths


def evaluate_walk_forward_slice(
    *,
    signaled: pd.DataFrame,
    weighted: pd.DataFrame,
    signal_column: str,
    config: AlphaForgeConfig,
    evaluation_dates: list[pd.Timestamp],
) -> dict[str, object]:
    """Replay one candidate's history for standalone evaluation or training."""
    if not evaluation_dates:
        raise WorkflowError("walk-forward evaluation dates must not be empty.")

    augmented_dates = select_augmented_dates(
        weighted,
        evaluation_dates=evaluation_dates,
        history_periods=_training_history_periods(require_backtest_config(config)),
    )
    weighted_slice = weighted.loc[weighted["date"].isin(augmented_dates)].copy()
    backtest = run_backtest_with_config(weighted_slice, config=config)
    return _summarize_walk_forward_slice(
        signaled=signaled,
        signal_column=signal_column,
        config=config,
        evaluation_dates=evaluation_dates,
        backtest=backtest,
    )


def _summarize_walk_forward_slice(
    *,
    signaled: pd.DataFrame,
    signal_column: str,
    config: AlphaForgeConfig,
    evaluation_dates: list[pd.Timestamp],
    backtest: pd.DataFrame,
) -> dict[str, object]:
    """Score realized path rows and diagnostics bounded by this slice's cutoff."""
    filtered_backtest = (
        backtest.loc[backtest["date"].isin(evaluation_dates)]
        .sort_values("date", kind="mergesort")
        .reset_index(drop=True)
    )
    if filtered_backtest.empty:
        raise WorkflowError("walk-forward backtest evaluation produced no rows.")

    diagnostics_slice = _slice_diagnostics(
        signaled,
        signal_column=signal_column,
        config=config,
        evaluation_dates=evaluation_dates,
    )
    ic_series = compute_ic_series(
        diagnostics_slice,
        signal_column=signal_column,
        forward_return_column=config.diagnostics.forward_return_column,
        method=config.diagnostics.ic_method,
        min_observations=config.diagnostics.min_observations,
    )

    return {
        "backtest": filtered_backtest,
        "performance_summary": summarize_backtest(filtered_backtest),
        "ic_summary": summarize_ic(ic_series),
        "coverage_summary": summarize_signal_coverage(
            diagnostics_slice,
            signal_column=signal_column,
            forward_return_column=config.diagnostics.forward_return_column,
        ),
    }


def _slice_diagnostics(
    signaled: pd.DataFrame,
    *,
    signal_column: str,
    config: AlphaForgeConfig,
    evaluation_dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """Mask forward returns whose final close is outside the evaluation window."""
    label = config.diagnostics.forward_return_column
    horizons = {
        f"forward_return_{horizon}d": horizon for horizon in config.dataset.forward_horizons
    }
    if label not in horizons:
        raise WorkflowError(
            "walk-forward diagnostics.forward_return_column must be a forward "
            f"return generated by dataset.forward_horizons, got {label!r}."
        )

    window = signaled.loc[
        signaled["date"].between(evaluation_dates[0], evaluation_dates[-1]),
        ["date", "symbol", signal_column, label],
    ].sort_values(["date", "symbol"], kind="mergesort")
    # Mirror the per-symbol shift used to build labels, but stop at the fold
    # boundary. A missing endpoint can occur earlier for a symbol with gaps.
    label_end = window.groupby("symbol", sort=False)["date"].shift(-horizons[label])
    window[label] = window[label].where(label_end.notna())
    return window.loc[window["date"].isin(evaluation_dates)]


def extract_walk_forward_selection_score(
    evaluation: dict[str, object],
    *,
    selection_metric: str,
) -> float:
    """Extract one train-slice selection metric from a fold evaluation."""
    performance_summary = evaluation["performance_summary"]
    ic_summary = evaluation["ic_summary"]

    if not isinstance(performance_summary, pd.Series) or not isinstance(
        ic_summary, pd.Series
    ):
        raise WorkflowError("walk-forward evaluation summaries must be pandas Series.")

    if selection_metric == "cumulative_return":
        score = performance_summary["cumulative_return"]
    elif selection_metric == "sharpe_ratio":
        score = performance_summary["sharpe_ratio"]
    else:
        score = ic_summary["mean_ic"]

    if pd.isna(score):
        return float("-inf")
    return float(score)


def normalize_walk_forward_selection_metric(selection_metric: str) -> str:
    """Validate the train-slice metric used for walk-forward selection."""
    return _common_choice_string(
        selection_metric,
        parameter_name="selection_metric",
        choices={"cumulative_return", "sharpe_ratio", "mean_ic"},
        error_factory=WorkflowError,
    )


def build_walk_forward_folds(
    unique_dates: list[pd.Timestamp],
    *,
    train_periods: int,
    test_periods: int,
) -> list[dict[str, list[pd.Timestamp]]]:
    """Create rolling fixed-length train/test folds over unique dates."""
    if len(unique_dates) < train_periods + test_periods:
        raise WorkflowError(
            "walk-forward requires at least train_periods + test_periods unique dates."
        )

    folds: list[dict[str, list[pd.Timestamp]]] = []
    split_index = train_periods
    while split_index + test_periods <= len(unique_dates):
        folds.append(
            {
                "train_dates": unique_dates[split_index - train_periods : split_index],
                "test_dates": unique_dates[split_index : split_index + test_periods],
            }
        )
        split_index += test_periods

    if not folds:
        raise WorkflowError("walk-forward configuration produced no valid folds.")

    return folds


def extract_unique_dates(frame: pd.DataFrame) -> list[pd.Timestamp]:
    """Extract sorted unique dates from a dated panel."""
    if "date" not in frame.columns:
        raise WorkflowError("dated workflow inputs must contain a 'date' column.")

    unique_dates = (
        pd.to_datetime(frame["date"], errors="coerce")
        .drop_duplicates()
        .sort_values(kind="mergesort")
        .tolist()
    )
    if not unique_dates:
        raise WorkflowError("dated workflow inputs must contain at least one date.")
    return unique_dates


def select_augmented_dates(
    frame: pd.DataFrame,
    *,
    evaluation_dates: list[pd.Timestamp],
    history_periods: int | None,
) -> list[pd.Timestamp]:
    """Select evaluation dates plus enough prior history for conservative backtests."""
    all_dates = extract_unique_dates(frame)
    start_date = evaluation_dates[0]
    end_date = evaluation_dates[-1]
    try:
        start_index = all_dates.index(start_date)
        end_index = all_dates.index(end_date)
    except ValueError as exc:
        raise WorkflowError(
            "walk-forward evaluation dates must exist in the input panel."
        ) from exc

    if history_periods is None:
        augmented_start = 0
    else:
        augmented_start = max(0, start_index - history_periods)
    return all_dates[augmented_start : end_index + 1]


def _series_to_metadata_dict(summary: pd.Series) -> dict[str, Any]:
    """Convert a summary series into JSON-safe scalar metadata."""
    return {
        str(key): _scalar_or_none(value)
        for key, value in summary.items()
    }


def _scalar_or_none(value: Any) -> Any:
    """Convert pandas/numpy scalars into JSON-safe Python values."""
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            return value
    return value


def _format_compact_numeric(value: float) -> str:
    """Render numeric parameter values without unnecessary decimals."""
    if pd.isna(value):
        return "NaN"
    return str(int(value))
