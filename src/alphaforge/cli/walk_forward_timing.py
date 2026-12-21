"""Separate fill timing in walk-forward training from out-of-sample execution."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.cli.pipeline import ExperimentInputs, require_backtest_config
from alphaforge.cli.walk_forward import (
    WalkForwardResult,
    _evaluate_selected_path,
    _prepare_walk_forward,
    _select_walk_forward_candidates,
)
from alphaforge.common import AlphaForgeConfig


@dataclass(frozen=True)
class FillTimingStudy:
    """Paths are keyed by (training fill timing, OOS fill timing)."""

    paths: dict[tuple[str, str], WalkForwardResult]
    training_scores: pd.DataFrame
    summary: pd.DataFrame
    effects: pd.Series


def run_fill_timing_study(
    config: AlphaForgeConfig,
    *,
    parameter_name: str,
    values: list[int],
    train_periods: int,
    test_periods: int,
    selection_metric: str = "cumulative_return",
    inputs: ExperimentInputs | None = None,
) -> FillTimingStudy:
    """Fit two sequences of fold winners and replay each under both fill timings."""
    design = _prepare_walk_forward(
        config, parameter_name=parameter_name, values=values, train_periods=train_periods,
        test_periods=test_periods, selection_metric=selection_metric, inputs=inputs,
    )
    backtest = require_backtest_config(config)
    rules = {
        timing: replace(config, backtest=replace(backtest, fill_timing=timing))
        for timing in ("close", "next_close")
    }
    # Finish both sets of selections before evaluating any test portfolio.
    selections = {
        timing: _select_walk_forward_candidates(rule, design, collect_scores=True)
        for timing, rule in rules.items()
    }
    scores = []
    paths = {}
    rows = []
    for training, selection in selections.items():
        folds = pd.DataFrame(selection.fold_rows)[[
            "fold_index", "train_start", "train_end", "test_start", "test_end",
            "parameter_name", "selection_metric", "selected_parameter_value",
        ]]
        candidates = pd.DataFrame(selection.candidate_rows).merge(
            folds, on="fold_index", validate="many_to_one",
        )
        candidates.insert(0, "training_fill_timing", training)
        candidates["train_selection_score"] = candidates[f"train_{design.selection_metric}"]
        candidates["selected"] = candidates["parameter_value"].eq(
            candidates.pop("selected_parameter_value")
        )
        scores.append(candidates)

        for execution, rule in rules.items():
            result = _evaluate_selected_path(rule, design, selection)
            daily = result.oos_daily
            if (daily["net_return"] <= -1).any() or not np.isfinite(
                result.overall_summary["cumulative_return"]
            ):
                raise WorkflowError(f"Invalid OOS growth for fill timings {training}/{execution}.")
            paths[training, execution] = result
            rows.append({
                "training_fill_timing": training,
                "oos_fill_timing": execution,
                "test_start": daily["date"].iloc[0],
                "test_end": daily["date"].iloc[-1],
                **result.overall_summary.to_dict(),
            })

    summary = pd.DataFrame(rows)
    return FillTimingStudy(
        paths=paths, training_scores=pd.concat(scores, ignore_index=True),
        summary=summary, effects=_return_effects(summary),
    )


def _return_effects(summary: pd.DataFrame) -> pd.Series:
    """Difference compounded net returns in decimal units, with close as baseline."""
    returns = summary.set_index(["training_fill_timing", "oos_fill_timing"])["cumulative_return"]
    baseline = returns["close", "close"]
    delay_only = returns["close", "next_close"]
    reselect_only = returns["next_close", "close"]
    both = returns["next_close", "next_close"]
    return pd.Series({
        "delay_with_close_training": delay_only - baseline,
        "delay_with_next_close_training": both - reselect_only,
        "reselection_with_close_oos": reselect_only - baseline,
        "reselection_with_next_close_oos": both - delay_only,
        "interaction": (both - reselect_only) - (delay_only - baseline),
        "joint_change": both - baseline,
    }, name="return_delta").rename_axis("effect")
