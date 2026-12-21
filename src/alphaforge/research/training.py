"""Walk-forward training paths, window cutoffs and candidate selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from alphaforge.analytics import compute_ic_series, summarize_backtest, summarize_ic, summarize_signal_coverage
from alphaforge.common import AlphaForgeConfig, AlphaForgeError, WorkflowError
from alphaforge.common.config import BacktestConfig
from alphaforge.common.validation import normalize_choice_string
from alphaforge.research.pipeline import require_backtest_config, run_backtest_with_config
from alphaforge.research.validation import normalize_positive_int


@dataclass(frozen=True)
class WalkForwardDesign:
    """Signal targets and evaluation dates shared by different execution rules."""

    parameter_name: str
    selection_metric: str
    candidates: list[dict[str, Any]]
    folds: list[dict[str, list[pd.Timestamp]]]
    benchmark: pd.DataFrame | None


@dataclass(frozen=True)
class TrainingSelection:
    """Bind decisions to the original candidates and calendar, before test scoring."""

    design: WalkForwardDesign
    fold_rows: list[dict[str, Any]]
    selected_candidates: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]


def select_walk_forward_candidates(
    config: AlphaForgeConfig, design: WalkForwardDesign, *, collect_scores: bool = False,
) -> TrainingSelection:
    """Score each training window under one execution assumption."""
    paths = _shared_training_paths(config, design.candidates, design.folds)
    return score_training_paths(config, design, paths, collect_scores=collect_scores)


def score_training_paths(
    config: AlphaForgeConfig, design: WalkForwardDesign, training_paths: dict[int, pd.DataFrame],
    *, collect_scores: bool,
) -> TrainingSelection:
    """Score the supplied candidate histories in caller order, without observing test metrics.

    A nonempty mapping supplies one daily backtest for every parameter. With
    no paths, each training window replays its own history from the proper start.
    """
    parameter_name, selection_metric = design.parameter_name, design.selection_metric
    candidates, folds = design.candidates, design.folds
    if training_paths:
        if set(training_paths) != {c["parameter_value"] for c in candidates}:
            raise WorkflowError("A replay must cover every training candidate.")
        required_dates = {date for fold in folds for date in fold["train_dates"]}
        for value, path in training_paths.items():
            if not isinstance(path, pd.DataFrame) or not {"date", "net_return", "turnover"} <= set(path):
                raise WorkflowError(f"Missing daily backtest fields for {parameter_name}={value}.")
            dates = path.loc[path["date"].isin(required_dates), "date"]
            if len(dates) != len(required_dates) or not dates.is_unique:
                raise WorkflowError(f"Expected one row per training date for {parameter_name}={value}.")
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
                train_evaluation = summarize_walk_forward_slice(backtest=path, **slice_inputs)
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

    return TrainingSelection(design, fold_rows, selected_candidates, candidate_rows)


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
    # Preserve the original training prefix. The engine validates execution
    # settings when it receives that slice, including programmatic configs.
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
    return summarize_walk_forward_slice(
        signaled=signaled,
        signal_column=signal_column,
        config=config,
        evaluation_dates=evaluation_dates,
        backtest=backtest,
    )


def summarize_walk_forward_slice(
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
    return normalize_choice_string(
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
    train_periods = normalize_positive_int(train_periods, parameter_name="train_periods")
    test_periods = normalize_positive_int(test_periods, parameter_name="test_periods")
    dates = pd.Index(unique_dates)
    if not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans:
        raise WorkflowError("Walk-forward dates must be unique and strictly increasing.")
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
