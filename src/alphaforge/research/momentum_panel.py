"""Recover the original momentum ranks and known market state at each decision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.analytics.momentum_diagnostics import rank_groups
from alphaforge.common.errors import WorkflowError
from alphaforge.data.adjusted_prices import return_close_column
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.research.breadth_targets import BreadthDesign
from alphaforge.research.parameter_sweep import replace_signal_parameter
from alphaforge.research.pipeline import ExperimentInputs, add_signal_from_config


@dataclass(frozen=True)
class MomentumPanel:
    calendar: pd.DataFrame
    close: pd.DataFrame
    fixed: dict[int, np.ndarray]
    lookbacks: dict[str, np.ndarray]
    scores: dict[str, np.ndarray]
    groups: dict[str, np.ndarray]
    rankings: pd.DataFrame
    weekly_ranks_sha256: dict[str, str]


def market_states(
    benchmark: pd.DataFrame | None, sessions: pd.DatetimeIndex, *, window: int, high_volatility: float,
) -> pd.DataFrame:
    """Label decision t from the last window of SPY returns ending at t-1."""
    if (
        benchmark is None or not sessions.is_unique or not sessions.is_monotonic_increasing
        or not sessions.equals(pd.DatetimeIndex(benchmark.date))
    ):
        raise WorkflowError("SPY and stock sessions must align exactly.")
    returns = benchmark.set_index("date").benchmark_return
    if not np.isfinite(returns.to_numpy()).all() or (returns <= -1).any():
        raise WorkflowError("Invalid SPY daily return.")
    past = returns.shift(1).rolling(window)
    trend = past.apply(lambda values: np.prod(1 + values) - 1, raw=True)
    volatility = past.std(ddof=1) * np.sqrt(252)
    states = pd.DataFrame({
        "market_asof": sessions.to_series().shift(1),
        "spy_return": trend, "spy_volatility": volatility,
        "trend": np.where(trend > 0, "up", "down"),
        "volatility": np.where(volatility >= high_volatility, "high", "low"),
    })
    return states.dropna()


def scores_at_age(
    fixed: dict[int, np.ndarray], lookbacks: np.ndarray, age: int,
) -> np.ndarray:
    """Re-evaluate the same lookback at t+age, including across a fold boundary."""
    length = len(lookbacks) - age
    values = np.full_like(next(iter(fixed.values()))[:length], np.nan)
    for lookback, matrix in fixed.items():
        use = lookbacks[:length] == lookback
        values[use] = matrix[age:][use]
    return values


def _fixed_scores(
    inputs: ExperimentInputs, study: dict, origins: pd.DatetimeIndex, symbols: pd.Index,
) -> dict[int, np.ndarray]:
    data = inputs.dataset
    eligible = data.pivot(index="date", columns="symbol", values="is_universe_eligible")
    eligible = eligible.loc[origins, symbols]
    if eligible.isna().any().any() or not eligible.sum(axis=1).eq(study["members_per_date"]).all():
        raise WorkflowError("Unexpected decision-date membership.")
    fixed = {}
    for value in study["values"]:
        config = replace_signal_parameter(inputs.config, parameter_name="lookback", parameter_value=value)
        frame, name = add_signal_from_config(data, config)
        matrix = frame.pivot(index="date", columns="symbol", values=name).loc[origins, symbols]
        if not matrix.notna().equals(eligible) or np.isinf(matrix.to_numpy()).any():
            raise WorkflowError("Missing or invalid momentum score for the lagged pool.")
        fixed[value] = matrix.to_numpy()
    return fixed


def rank_scores(
    scores: dict[str, np.ndarray], lookbacks: dict[str, np.ndarray],
    close: pd.DataFrame, quantiles: int,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    groups, records = {}, []
    for rule, values in scores.items():
        ranks, groups[rule] = rank_groups(values, quantiles)
        rows, names = np.nonzero(np.isfinite(values))
        records.append(pd.DataFrame({
            "decision_date": close.index[rows], "rule": rule, "lookback": lookbacks[rule][rows],
            "symbol": close.columns[names], "score": values[rows, names],
            "rank": ranks[rows, names].astype(int), "quantile": groups[rule][rows, names],
        }).sort_values(["decision_date", "rank"]))
    return groups, pd.concat(records, ignore_index=True)


def weekly_digest(calendar: pd.DataFrame, rows: pd.DataFrame) -> str:
    events = calendar.loc[calendar.weekly, ["decision_date", "ledger_date", "fold_index"]]
    events = events.rename(columns={"fold_index": "decision_fold_index"})
    weekly = events.merge(
        rows[["decision_date", "lookback", "rank", "symbol"]],
        on="decision_date", validate="one_to_many",
    )
    return table_digest(weekly.sort_values(["decision_date", "rank"]))


def prepare_panel(
    inputs: ExperimentInputs, design: BreadthDesign, study: dict, protocol: dict,
) -> MomentumPanel:
    """Use t for scoring, t+1 for test attribution, and the last completed OOS close as cutoff."""
    settings = protocol["study"]
    data = inputs.dataset
    prices = data.pivot(index="date", columns="symbol", values=return_close_column(data))
    calendar = design.calendar.rename(columns={"date": "test_date"}).copy()
    close = prices.loc[calendar.decision_date.iloc[0]:study["test_end"]].sort_index(axis=1)
    origins = close.index[:-1]
    if (
        not origins.equals(pd.DatetimeIndex(calendar.decision_date))
        or not close.index[1:].equals(pd.DatetimeIndex(calendar.test_date))
        or close.index[1] != pd.Timestamp(study["test_start"])
        or close.index[-1] != pd.Timestamp(study["test_end"])
    ):
        raise WorkflowError("Decision and test dates must span the complete test sessions.")
    if not np.isfinite(close.to_numpy()).all() or (close <= 0).any().any():
        raise WorkflowError("Every price through the last test close must be finite and positive.")

    states = market_states(inputs.benchmark_data, prices.index, **protocol["market"])
    if not origins.isin(states.index).all():
        raise WorkflowError("Insufficient SPY history at a decision.")
    calendar = calendar.join(states, on="decision_date", validate="one_to_one")
    calendar["year"] = calendar.test_date.dt.year
    calendar["ledger_date"] = calendar.decision_date.map(design.events.set_index("decision_date").date)
    calendar["weekly"] = calendar.ledger_date.notna()
    max_offset = max(max(settings["horizons"]) + 1, settings["max_age"] + 1)
    calendar["common"] = np.arange(len(calendar)) + max_offset < len(close)
    if not calendar.common.any():
        raise WorkflowError("No complete common sample for the specified horizons.")

    fixed = _fixed_scores(inputs, study, origins, close.columns)
    lookbacks = {f"fixed_{k}": np.full(len(origins), k) for k in fixed}
    lookbacks["rolling"] = calendar.selected_parameter_value.to_numpy()
    if not calendar.selected_parameter_value.isin(fixed).all():
        raise WorkflowError("Unknown winning momentum lookback.")
    scores = {f"fixed_{k}": values for k, values in fixed.items()}
    scores["rolling"] = scores_at_age(fixed, lookbacks["rolling"], 0)
    groups, rankings = rank_scores(scores, lookbacks, close, settings["quantiles"])
    hashes = {
        name: weekly_digest(calendar, rankings.loc[rankings.rule.eq(rule)])
        for name, rule in (("fixed", f"fixed_{study['fixed_reference']}"), ("rolling", "rolling"))
    }
    return MomentumPanel(calendar, close, fixed, lookbacks, scores, groups, rankings, hashes)
