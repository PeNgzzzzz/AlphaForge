"""Build ranked decision lists only after selecting the original training winners."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from alphaforge.backtest.breadth import EXECUTION
from alphaforge.backtest.schedule import build_rebalance_date_lookup, fill_delay_periods
from alphaforge.common.config import AlphaForgeConfig, PortfolioConfig
from alphaforge.common.errors import WorkflowError
from alphaforge.data.adjusted_prices import return_close_column
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.portfolio.breadth import membership_slots
from alphaforge.research.pipeline import ExperimentInputs, build_weights_from_config
from alphaforge.research.walk_forward import (
    build_decision_calendar,
    prepare_walk_forward,
    select_walk_forward_candidates,
)


@dataclass(frozen=True)
class BreadthDesign:
    decisions: pd.DataFrame
    decisions_sha256: str
    calendar: pd.DataFrame
    events: pd.DataFrame
    returns: pd.DataFrame
    slots: np.ndarray
    signals: dict[str, pd.DataFrame]


def prepare_breadth(
    inputs: ExperimentInputs, study: dict, *, expected_decisions: str | None = None,
) -> BreadthDesign:
    """Train once under score weighting and the original top-two execution contract."""
    config = inputs.config
    if config.backtest != EXECUTION or config.portfolio != PortfolioConfig(
        construction="long_only", top_n=2, weighting="score", max_position_weight=0.6,
    ):
        raise WorkflowError("Breadth diagnostics require the original portfolio and execution rules.")
    design = prepare_walk_forward(config, inputs=inputs, **{
        key: study[key] for key in (
            "parameter_name", "values", "train_periods", "test_periods", "selection_metric",
        )
    })
    selection = select_walk_forward_candidates(config, design, collect_scores=True)
    decisions = pd.DataFrame(selection.fold_rows)
    columns = ["train_end", "test_start", "test_end", "selected_parameter_value"]
    digest = table_digest(decisions[columns].astype({"selected_parameter_value": int}))
    if expected_decisions is not None and digest != expected_decisions:
        raise WorkflowError("Training cutoffs or winners differ from the frozen study.")

    calendar = build_decision_calendar(design.folds, selection.selected_candidates, study["parameter_name"])
    data = inputs.dataset
    close = data.pivot(index="date", columns="symbol", values=return_close_column(data))
    returns = close.pct_change(fill_method=None).loc[calendar.date]
    # Use the full calendar for weekly phase. A ledger date at t+2 uses the
    # winner at t, including when that decision belongs to the previous fold.
    scheduled = build_rebalance_date_lookup(data.date, rebalance_frequency=EXECUTION.rebalance_frequency)
    delay = EXECUTION.signal_delay + fill_delay_periods(EXECUTION.fill_timing)
    source = close.index.to_series().shift(delay)
    events = calendar.loc[calendar.date.map(scheduled), ["date"]].copy()
    events["decision_date"] = events.date.map(source)
    events = events.merge(
        calendar[["decision_date", "fold_index", "selected_parameter_value"]],
        on="decision_date", how="inner", validate="one_to_one",
    ).rename(columns={"fold_index": "decision_fold_index"})
    eligible = data.pivot(index="date", columns="symbol", values="is_universe_eligible")
    eligible = eligible.loc[events.decision_date, close.columns]
    slots = membership_slots(eligible)
    if slots.shape[1] != study["members_per_date"]:
        raise WorkflowError("Unexpected decision-date pool size.")

    signals = {}
    for rule in ("fixed", "rolling"):
        lookbacks = events.selected_parameter_value if rule == "rolling" else pd.Series(
            study["fixed_reference"], index=events.index,
        )
        parts = []
        for candidate in design.candidates:
            dates = events.loc[lookbacks.eq(candidate["parameter_value"]), "decision_date"]
            if dates.empty:
                continue
            frame = candidate["signaled"]
            score = candidate["signal_column"]
            fields = ["date", "symbol", "open", "high", "low", "close", "volume", score]
            parts.append(frame.loc[frame.date.isin(dates), fields].rename(columns={score: "rank_score"}))
        panel = pd.concat(parts, ignore_index=True)
        scores = panel.pivot(index="date", columns="symbol", values="rank_score")
        if not scores.notna().equals(eligible) or np.isinf(scores.to_numpy()).any():
            raise WorkflowError("Every ranked list must use exactly the eligible decision-date pool.")
        signals[rule] = panel
    return BreadthDesign(decisions, digest, calendar, events, returns, slots, signals)


def ranked_targets(
    design: BreadthDesign, config: AlphaForgeConfig, rule: str, weighting: str, holdings: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the existing tie-break, score normalisation and single-name cap."""
    portfolio = replace(config.portfolio, top_n=holdings, weighting=weighting)
    weighted = build_weights_from_config(
        design.signals[rule], score_column="rank_score", config=replace(config, portfolio=portfolio),
    )
    selected = weighted.loc[weighted.portfolio_weight.gt(0)].sort_values(
        ["date", "rank_score", "symbol"], ascending=[True, False, True],
    )
    if not np.array_equal(selected.date, np.repeat(design.events.decision_date.to_numpy(), holdings)):
        raise WorkflowError("Ranked targets do not match the scheduled dates and breadth.")
    names = design.returns.columns.get_indexer(selected.symbol).reshape(-1, holdings)
    weights = selected.portfolio_weight.to_numpy().reshape(-1, holdings)
    return names, weights
