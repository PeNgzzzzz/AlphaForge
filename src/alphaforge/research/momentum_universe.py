"""Replay the parent signal and decision calendar on a changing stock universe."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.research import momentum_panel, walk_forward
from alphaforge.research.momentum_diagnostics import MomentumDiagnostics, compute_responses, summarize_responses
from alphaforge.research.parameter_sweep import replace_signal_parameter
from alphaforge.research.pipeline import ExperimentInputs, add_signal_from_config, build_weights_from_config


@dataclass(frozen=True)
class Universe:
    quotes: pd.DataFrame
    eligible: pd.DataFrame
    seats: pd.DataFrame
    coverage: pd.DataFrame


def _symbols(mask: pd.DataFrame) -> list[str]:
    return [",".join(mask.columns[row]) for row in mask.to_numpy()]


def decision_universe(
    data: pd.DataFrame, events: pd.DataFrame, *, settings: dict, opening: str, lookback: int,
    allow_vacancies: bool = False,
) -> Universe:
    """Check the engine's one-session lag against independently replayed effective dates."""
    quotes = data.pivot(index="date", columns="symbol", values="close").sort_index(axis=1)
    dates = quotes.index
    grid = dates.insert(0, pd.Timestamp(opening))
    if (
        not grid.is_unique or not grid.is_monotonic_increasing or lookback < 1
        or len(quotes.columns) != settings["symbols"] or set(events.symbol) != set(quotes.columns)
        or not events.index_name.eq(settings["index"]).all() or not events.effective_date.isin(grid).all()
        or events.duplicated(["symbol", "effective_date"]).any()
    ):
        raise WorkflowError("Unexpected historical roster, dates or index.")
    changes = events.pivot(index="effective_date", columns="symbol", values="is_member")
    # Membership is a state, effective until the next change. Never carry a price.
    state = changes.reindex(index=grid, columns=quotes.columns).astype("boolean").ffill().fillna(False)
    current = state.astype(bool)
    if (
        current.iloc[0].sum() != settings["opening_members"]
        or (current.ne(current.shift(1, fill_value=False)).sum().sum() != len(events))
    ):
        raise WorkflowError("Unexpected opening roster or redundant membership change.")
    active = current.loc[dates]
    lagged = active.shift(1, fill_value=False)
    quoted = quotes.notna()
    expected = lagged & quoted & quoted.shift(1, fill_value=False)
    flags = data.pivot(index="date", columns="symbol", values="is_universe_eligible")
    if not flags.notna().equals(quoted) or not np.array_equal(flags.eq(True).fillna(False), expected):
        raise WorkflowError("Pipeline membership differs from the one-session historical lag.")

    history = quoted.rolling(lookback + 1, min_periods=1).min().eq(1)
    eligible = expected & history
    prefix = settings["priority_prefix"]
    order = sorted(quotes.columns, key=lambda name: hashlib.sha256((prefix + name).encode()).digest())
    ordered = eligible[order]
    seats = (ordered & ordered.cumsum(axis=1).le(settings["seats"]))[quotes.columns]
    full = seats.iloc[1:].sum(axis=1).eq(settings["seats"])
    if seats.iloc[0].any() or (not allow_vacancies and not full.all()):
        raise WorkflowError("Insufficient lagged, priced names for equal groups and persistent slots.")
    coverage = pd.DataFrame({
        "date": dates, "members": active.sum(axis=1), "unquoted_members": (active & ~quoted).sum(axis=1),
        "lagged_members": lagged.sum(axis=1), "unquoted_lagged": (lagged & ~quoted).sum(axis=1),
        "short_history": (lagged & quoted & ~history).sum(axis=1),
        "eligible": eligible.sum(axis=1), "selected": seats.sum(axis=1),
        "omitted": _symbols(eligible & ~seats), "unquoted": _symbols(lagged & ~quoted),
        "warming_up": _symbols(lagged & quoted & ~history),
    }).reset_index(drop=True)
    return Universe(quotes, eligible, seats, coverage)


def _training_data(inputs: ExperimentInputs, universe: Universe) -> pd.DataFrame:
    data = inputs.dataset.copy()
    seats = universe.seats
    days, names = seats.index.get_indexer(data.date), seats.columns.get_indexer(data.symbol)
    if (days < 0).any() or (names < 0).any():
        raise WorkflowError("Unknown stock or session in the training data.")
    data["is_universe_eligible"] = seats.to_numpy()[days, names]
    return data


def audit_delayed_valuation(
    inputs: ExperimentInputs, universe: Universe, study: dict, *,
    symbol: str, effective: str, priced: str,
) -> dict:
    """Fail if an early, retrospectively valued distribution can affect a training target."""
    first, available = pd.Timestamp(effective), pd.Timestamp(priced)
    quotes = universe.quotes
    if (
        symbol not in quotes or first not in quotes.index or available not in quotes.index
        or not first < available <= quotes.index[study["train_periods"] - 1]
        or study["selection_metric"] != "cumulative_return"
    ):
        raise WorkflowError("Delayed valuation must be known by the first training cutoff.")
    data = _training_data(inputs, universe)
    early = data.loc[data.date.lt(available)]
    best_ranks = {}
    for lookback in study["values"]:
        config = replace_signal_parameter(inputs.config, parameter_name="lookback", parameter_value=lookback)
        scored, field = add_signal_from_config(early, config)
        affected = scored.symbol.eq(symbol) & scored.date.ge(first)
        ranks = scored.groupby("date")[field].rank(ascending=False, method="min")
        best = ranks.loc[affected].min()
        best_ranks[str(lookback)] = None if pd.isna(best) else int(best)
        original = build_weights_from_config(scored, score_column=field, config=config)
        scored.loc[affected, field] = np.nan
        masked = build_weights_from_config(scored, score_column=field, config=config)
        # Also rule out an existing position or pending order going into the event.
        if (
            original.loc[original.symbol.eq(symbol), "portfolio_weight"].ne(0).any()
            or not original[["date", "symbol", "portfolio_weight"]].equals(
                masked[["date", "symbol", "portfolio_weight"]]
            )
        ):
            raise WorkflowError("A delayed valuation may affect training holdings or target weights.")
    return {
        "symbol": symbol, "effective": effective, "priced": priced,
        "best_rank_before_pricing": best_ranks, "targets_unchanged": True,
    }


def prepare_universe_design(
    inputs: ExperimentInputs, study: dict, universe: Universe,
) -> walk_forward.WalkForwardDesign:
    """Use only actual quotes and current eligibility for the original walk-forward training."""
    data = _training_data(inputs, universe)
    return walk_forward.prepare_walk_forward(inputs.config, inputs=replace(inputs, dataset=data), **{
        key: study[key] for key in (
            "parameter_name", "values", "train_periods", "test_periods", "selection_metric",
        )
    })


def _fit(
    inputs: ExperimentInputs, study: dict, universe: Universe, prior: MomentumDiagnostics,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, np.ndarray], pd.DataFrame]:
    design = prepare_universe_design(inputs, study, universe)
    selection = walk_forward.select_walk_forward_candidates(inputs.config, design, collect_scores=True)
    decisions = pd.DataFrame(selection.fold_rows)
    cutoffs = ["fold_index", "train_start", "train_end", "test_start", "test_end"]
    choices = walk_forward.build_decision_calendar(design.folds, selection.selected_candidates, study["parameter_name"])
    choices = choices.rename(columns={"date": "test_date"})
    calendar = prior.calendar.copy()
    shared = ["test_date", "decision_date", "fold_index", "parameter_name"]
    if (
        not decisions[cutoffs].equals(prior.decisions[cutoffs])
        or not choices[shared].equals(calendar[shared])
        or not universe.quotes.index.equals(pd.DatetimeIndex(inputs.benchmark_data.date))
    ):
        raise WorkflowError("Walk-forward dates, SPY sessions or folds do not match the DJIA replay.")
    for field in ("selected_parameter_value", "signal_column"):
        calendar[field] = choices[field]
    fixed = universe_scores(design, universe, calendar)
    return calendar, decisions, fixed, pd.DataFrame(selection.candidate_rows)


def universe_scores(
    design: walk_forward.WalkForwardDesign, universe: Universe, calendar: pd.DataFrame,
) -> dict[int, np.ndarray]:
    """Check every fixed lookback against its own uninterrupted quote history."""
    fixed = {}
    for candidate in design.candidates:
        lookback = candidate["parameter_value"]
        scores = candidate["signaled"].pivot(index="date", columns="symbol", values=candidate["signal_column"])
        # A row-based shift may not jump a gap on the exchange calendar.
        expected = universe.quotes.pct_change(periods=lookback, fill_method=None).where(universe.seats)
        if not scores.equals(expected):
            raise WorkflowError("Signal differs from the lagged, quote-only trading-session calculation.")
        fixed[lookback] = scores.loc[calendar.decision_date].to_numpy()
    return fixed


def label_levels(quotes: pd.DataFrame, claims: pd.DataFrame, field: str) -> pd.DataFrame:
    """Add cash and share marks to permanent quote tails only, after training and scoring."""
    if (
        not claims.date.isin(quotes.index).all() or not claims.symbol.isin(quotes.columns).all()
        or claims.duplicated(["date", "symbol"]).any()
        or not np.isfinite(claims[field]).all() or (claims[field] <= 0).any()
    ):
        raise WorkflowError("Misaligned, duplicate or invalid post-acquisition marks.")
    marks = claims.pivot(index="date", columns="symbol", values=field).reindex_like(quotes)
    tail = quotes.notna().cummax() & quotes.isna()
    if not marks.notna().equals(tail) or (marks.notna().cummax() & quotes.notna()).any().any():
        raise WorkflowError("Claims must cover exactly the permanent unquoted tails.")
    return quotes.where(~tail, marks)


def run_universe_diagnostics(
    inputs: ExperimentInputs, universe: Universe, prior: MomentumDiagnostics,
    study: dict, protocol: dict, claims: pd.DataFrame,
) -> tuple[MomentumDiagnostics, pd.DataFrame]:
    """Reuse the original response and aggregation kernels after matching the calendars."""
    calendar, decisions, fixed, candidates = _fit(inputs, study, universe, prior)
    source = evaluate_universe_signals(
        universe, study, protocol, claims, calendar=calendar, decisions=decisions, fixed=fixed,
    )
    return source, candidates


def evaluate_universe_signals(
    universe: Universe, study: dict, protocol: dict, claims: pd.DataFrame, *,
    calendar: pd.DataFrame, decisions: pd.DataFrame, fixed: dict[int, np.ndarray],
) -> MomentumDiagnostics:
    """Evaluate previously determined lookbacks without feeding label marks into training."""
    dates = calendar.decision_date
    quotes = universe.quotes.loc[dates.iloc[0]:study["test_end"]]
    if (
        not quotes.index[:-1].equals(pd.DatetimeIndex(dates))
        or not quotes.index[1:].equals(pd.DatetimeIndex(calendar.test_date))
    ):
        raise WorkflowError("Incomplete or misaligned test sessions.")
    lookbacks = {f"fixed_{k}": np.full(len(calendar), k) for k in fixed}
    lookbacks["rolling"] = calendar.selected_parameter_value.to_numpy()
    scores = {f"fixed_{k}": values for k, values in fixed.items()}
    scores["rolling"] = momentum_panel.scores_at_age(fixed, lookbacks["rolling"], 0)
    settings = protocol["study"]
    groups, ranks = momentum_panel.rank_scores(scores, lookbacks, quotes, settings["quantiles"])
    hashes = {
        name: momentum_panel.weekly_digest(calendar, ranks.loc[ranks.rule.eq(rule)])
        for name, rule in (("fixed", f"fixed_{study['fixed_reference']}"), ("rolling", "rolling"))
    }
    close = label_levels(universe.quotes, claims, "base").loc[quotes.index]
    panel = momentum_panel.MomentumPanel(calendar, close, fixed, lookbacks, scores, groups, ranks, hashes)
    daily, labels = compute_responses(panel, settings)
    summary, decay, regimes, yearly = summarize_responses(daily, calendar, settings)
    columns = ["train_end", "test_start", "test_end", "selected_parameter_value"]
    checks = {
        "decisions_sha256": table_digest(decisions[columns].astype({"selected_parameter_value": int})),
        "weekly_ranks_sha256": hashes, "coverage_sha256": table_digest(universe.coverage),
        "seat_mask_sha256": hashlib.sha256(universe.seats.to_numpy().tobytes()).hexdigest(),
    }
    return MomentumDiagnostics(
        summary, decay, regimes, yearly, daily, labels, ranks, calendar, decisions, checks,
    )
