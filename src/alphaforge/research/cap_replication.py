"""Replay one fiscal-calendar sample with no state crossing into another year."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_controls, universe_controls
from alphaforge.common.config import AlphaForgeConfig
from alphaforge.common.errors import WorkflowError
from alphaforge.data.market_data import CLOSE_COLUMNS
from alphaforge.features.membership_join import attach_memberships_asof
from alphaforge.research import momentum_cap, momentum_universe, pipeline, settled_training, walk_forward
from alphaforge.signals.price_signals import add_momentum_signal


@dataclass(frozen=True)
class AnnualMarket:
    dates: pd.DatetimeIndex
    benchmark: pd.DataFrame
    memberships: pd.DataFrame
    history: pd.DataFrame
    terms: pd.DataFrame
    gaps: pd.DataFrame
    classification: pd.DataFrame


def prepare_pool(
    market: AnnualMarket, *, settings: dict, base: str, lookback: int,
) -> tuple[pd.DataFrame, momentum_universe.Universe]:
    """Run the normal as-of join, then independently verify the lag and count vacant seats."""
    index = settings["index"]
    events = market.memberships.loc[market.memberships.index_name.eq(index)]
    quotes = market.history.loc[market.history.symbol.isin(events.symbol), list(CLOSE_COLUMNS)]
    calendar = market.dates.insert(0, pd.Timestamp(base))
    data = attach_memberships_asof(
        quotes.reset_index(drop=True), events, trading_calendar=pd.DataFrame({"date": calendar}),
    )
    member = data[f"membership_{index.lower()}"]
    previous = data.date.map(market.dates.to_series().shift())
    adjacent = data.groupby("symbol").date.shift().eq(previous)
    lag = member.groupby(data.symbol).shift().fillna(False)
    data["is_universe_eligible"] = (lag & adjacent).astype(bool)
    universe = momentum_universe.decision_universe(
        data, events, settings={
            **settings, "symbols": events.symbol.nunique(),
            "opening_members": int(events.effective_date.eq(calendar[0]).sum()),
        },
        opening=base, lookback=lookback, allow_vacancies=True,
    )
    if not universe.quotes.index.equals(market.dates):
        raise WorkflowError("Pool and SPY calendars differ.")
    data["is_universe_eligible"] = universe.seats.to_numpy()[
        market.dates.get_indexer(data.date), universe.seats.columns.get_indexer(data.symbol),
    ]
    return data, universe


def common_origins(
    dates: pd.DatetimeIndex, period: dict, *, train: int, maximum_horizon: int, delay: int,
) -> pd.DatetimeIndex:
    """The first decision is the final training close. The longest outcome fixes the last."""
    origins = dates[train - 1:len(dates) - maximum_horizon - delay]
    if (
        not len(origins) or origins[0] != pd.Timestamp(period["decision"])
        or origins[-1] != pd.Timestamp(period["last_common"])
        or origins[0] <= pd.Timestamp(period["schedule_filed"])
    ):
        raise WorkflowError("Historical classifications or decision dates breach the frozen calendar.")
    return origins


def evaluate_support(
    universe: momentum_universe.Universe, labels: pd.DataFrame, origins: pd.DatetimeIndex, *,
    tier: int, delay: int, horizon: int,
) -> pd.DataFrame:
    """Keep every seat, including a missing end or start mark. Never shift across a gap."""
    grid = universe.quotes
    if not labels.index.equals(grid.index) or not grid.columns.isin(labels.columns).all():
        raise WorkflowError("Endpoint calendar or security mismatch.")
    selected = universe.seats.loc[origins]
    day, name = np.nonzero(selected.to_numpy())
    entry = grid.index.get_indexer(origins)[day] + delay
    end = entry + horizon
    if delay < 1 or horizon < 1 or not len(day) or end.max() >= len(grid):
        raise WorkflowError("An endpoint crosses the sample boundary.")
    marks = labels[grid.columns].to_numpy()
    start_price, end_price = marks[entry, name], marks[end, name]
    if any(np.isinf(x).any() or (x <= 0).any() for x in (start_price, end_price)):
        raise WorkflowError("Invalid forward price.")
    return pd.DataFrame({
        "decision_date": origins[day], "symbol": grid.columns[name], "tier": tier,
        "entry_date": grid.index[entry], "end_date": grid.index[end],
        "missing_entry": np.isnan(start_price), "missing_end": np.isnan(end_price),
        "outcome": end_price / start_price - 1,
    }).set_index(["decision_date", "symbol"])


def _design(
    inputs: pipeline.ExperimentInputs, universe: momentum_universe.Universe, study: dict,
) -> walk_forward.WalkForwardDesign:
    """Use the original signal, weights and fold builder on close-only observations."""
    config = inputs.config
    if (
        config.signal.name != "momentum" or study["parameter_name"] != "lookback"
        or config.portfolio.construction != "long_only" or study["selection_metric"] != "cumulative_return"
        or config.diagnostics.forward_return_column != "forward_return_1d"
    ):
        raise WorkflowError("Unexpected candidate or objective in the frozen replay.")
    prices = universe.quotes
    folds = walk_forward.build_walk_forward_folds(
        prices.index.tolist(), train_periods=study["train_periods"], test_periods=study["test_periods"],
    )
    candidates = []
    # The one-day training diagnostic is not the transported 5-session
    # response. Keep it out of weight construction and off missing sessions.
    forward = prices.shift(-1) / prices - 1
    for value in study["values"]:
        data = add_momentum_signal(inputs.dataset, lookback=value, close_only=True)
        field = f"momentum_signal_{value}d"
        data[field] = data[field].where(data.is_universe_eligible)
        weighted = pipeline.build_weights_from_config(data, score_column=field, config=config, close_only=True)
        data["forward_return_1d"] = forward.to_numpy()[
            prices.index.get_indexer(data.date), prices.columns.get_indexer(data.symbol),
        ]
        candidates.append({
            "parameter_value": value, "signal_column": field, "signaled": data, "weighted": weighted,
        })
    return walk_forward.WalkForwardDesign(
        study["parameter_name"], study["selection_metric"], candidates, folds, inputs.benchmark_data,
    )


def verify_empty_gaps(
    inventory: pd.DataFrame, gaps: pd.DataFrame, dates: pd.DatetimeIndex, *, delay: int,
) -> pd.DataFrame:
    """Independently audit all noncontractual quote stops, including zero-weight plans."""
    records = []
    for gap in gaps.loc[gaps.first_missing.isin(dates)].itertuples():
        pos = dates.get_loc(gap.first_missing)
        previous = dates[pos - 1]
        for value, rows in inventory.groupby("parameter_value"):
            security = rows.loc[rows.symbol.eq(gap.symbol)]
            final = security.loc[security.date.eq(previous)]
            residual = final.post_return_weight.abs().sum()
            remaining = final.execution_horizon_remaining_periods.sum()
            pending = security.loc[security.date.isin(dates[max(0, pos - delay):pos]), "target_weight"].ne(0).sum()
            if residual != 0 or remaining or pending:
                raise WorkflowError(f"Unpriced holding, plan or delayed order for {gap.symbol}.")
            records.append({
                "parameter_value": value, "symbol": gap.symbol, "first_missing": gap.first_missing,
                "residual": residual, "remaining": remaining, "pending": pending,
            })
    return pd.DataFrame(records)


def fit_pool(
    data: pd.DataFrame, universe: momentum_universe.Universe, market: AnnualMarket,
    config: AlphaForgeConfig, study: dict, origins: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Start three fresh candidate books. Only their own net training scores select the path."""
    inputs = pipeline.ExperimentInputs(config, data[list(CLOSE_COLUMNS)], market.benchmark, data, {})
    design = _design(inputs, universe, study)
    selection, tables = settled_training.replay_candidates(
        inputs, design, market.history[list(CLOSE_COLUMNS)], market.terms, close_only=True,
    )
    cutoff = design.folds[-1]["train_dates"][-1]
    tables["gap_checks"] = verify_empty_gaps(
        tables["inventory"], market.gaps.loc[market.gaps.symbol.isin(universe.quotes.columns)],
        market.dates[market.dates <= cutoff], delay=config.backtest.signal_delay + 1,
    )
    calendar = walk_forward.build_decision_calendar(design.folds, selection.selected_candidates, study["parameter_name"])
    if not pd.DatetimeIndex(calendar.decision_date.iloc[:len(origins)]).equals(origins):
        raise WorkflowError("Lookback choices are not aligned with the common decision closes.")
    calendar["common"] = calendar.decision_date.isin(origins)
    fixed = momentum_universe.universe_scores(design, universe, calendar)
    day, name = np.nonzero(universe.seats.loc[origins].to_numpy())
    values = pd.DataFrame({
        "decision_date": origins[day], "symbol": universe.quotes.columns[name],
        **{value: scores[day, name] for value, scores in fixed.items()},
    }).set_index(["decision_date", "symbol"])
    if not np.isfinite(values).all().all():
        raise WorkflowError("An eligible seat lacks a continuous lookback history.")
    return calendar, values, tables


def transport(
    origins: pd.DatetimeIndex, cohort: pd.DataFrame, calendars: dict[str, pd.DataFrame],
    fixed: pd.DataFrame, *, reference: int, folds: int,
) -> pd.DataFrame:
    """Use one lookback per rule and date across all securities, before looking at outcomes."""
    if (
        set(calendars) != {"sp500", "sp400", "sp600"} or reference not in fixed
        or not fixed.columns.is_unique or not fixed.index.is_unique or not cohort.index.is_unique
        or not fixed.index.equals(cohort.index) or not np.isfinite(fixed).all().all()
        or not pd.Index(cohort.index.get_level_values("decision_date").unique()).equals(origins)
    ):
        raise WorkflowError("Misaligned historical cohorts, training indices or scores.")
    calendar = calendars["sp500"]
    grid = ["date", "decision_date", "fold_index", "common"]
    if (
        not pd.DatetimeIndex(calendar.loc[calendar.common, "decision_date"]).equals(origins)
        or not calendar.decision_date.is_unique or not calendar.decision_date.is_monotonic_increasing
        or not calendar.date.gt(calendar.decision_date).all()
        or not np.array_equal(calendar.fold_index.unique(), np.arange(1, folds + 1))
    ):
        raise WorkflowError("Incomplete or misdated historical selection.")
    result = cohort.assign(**{f"fixed_{reference}": fixed[reference]})
    rows = np.arange(len(fixed))
    for name, choices in calendars.items():
        if (
            not choices[grid].equals(calendar[grid])
            or not choices.selected_parameter_value.isin(fixed.columns).all()
            or not choices.groupby("fold_index").selected_parameter_value.nunique().eq(1).all()
        ):
            raise WorkflowError("Misaligned or inconsistent historical winners.")
        path = choices.set_index("decision_date").selected_parameter_value
        selected = path.loc[fixed.index.get_level_values("decision_date")]
        result["rolling" if name == "sp500" else name] = fixed.to_numpy()[rows, fixed.columns.get_indexer(selected)]
    return result


def matched_responses(
    origins: pd.DatetimeIndex, scored: pd.DataFrame, classification: pd.DataFrame,
    priorities: np.ndarray, settings: dict,
) -> dict[str, pd.DataFrame]:
    """Condition only the evaluation panels on observable marks. Preserve the entire date grid."""
    observed = scored.loc[scored.outcome.notna()].sort_index()
    rules = [*settings["primary_rules"], "sp400", "sp600"]
    core = {}
    for tier_id, tier in enumerate(cap_controls.TIERS):
        by_date = observed.loc[observed.tier.eq(tier_id)].groupby(level="decision_date", sort=True)
        if not by_date.size().index.equals(origins):
            raise WorkflowError("An evaluation date is missing.")
        for rule in rules:
            # The original score tie-break is ascending ticker, including after a transfer.
            core[rule, f"core_{tier}"] = np.vstack([
                universe_controls.panel_response(
                    group[rule].to_numpy()[None, :], group.outcome.to_numpy()[None, :],
                ) for _, group in by_date
            ])
    sampled, draws, quotas = momentum_cap.sample_panels(origins, observed, classification, priorities, rules)
    daily, panels = momentum_cap.summarize_panels(
        origins, {**core, **sampled}, draws, {**settings, "primary_rules": rules},
    )
    return {
        "panel_daily": daily, "panels": panels, "control_draws": draws, "industry_counts": quotas,
        "classifications": classification.reset_index(),
    }


def event_coverage(
    market: AnnualMarket, cohort: pd.DataFrame, settlements: pd.DataFrame,
) -> pd.DataFrame:
    """Reconcile every scheduled exchange with its accounting rows and affected label endpoints."""
    nominal = market.history.set_index(["date", "symbol"]).raw_close
    marks = cohort.reset_index().merge(
        market.terms[["symbol", "first_unquoted"]], on="symbol", validate="many_to_one",
    )
    rows = []
    for term in market.terms.itertuples():
        date = term.first_unquoted
        prior = market.dates[market.dates.get_loc(date) - 1]
        last = nominal.at[prior, term.symbol]
        successor = nominal.at[date, term.successor] if term.shares else np.nan
        stock = successor * term.shares if term.shares else 0.
        expected = term.cash / last + stock / last - 1
        events = settlements.loc[settlements.symbol.eq(term.symbol)]
        labels = marks.loc[marks.symbol.eq(term.symbol)]
        if (
            not events.date.eq(date).all() or events.duplicated(["pool", "parameter_value"]).any()
            or not np.allclose(events.asset_return, expected, rtol=0, atol=1e-14)
            or labels.decision_date.ge(date).any() or labels.outcome.isna().any()
        ):
            raise WorkflowError(f"Inconsistent conversion or missing contracted mark for {term.symbol}.")
        rows.append({
            "symbol": term.symbol, "first_unquoted": date, "last_trade": prior, "last_price": last,
            "successor_price": successor, "terminal_return": expected, "candidate_rows": len(events),
            "held": events.executed_weight.ne(0).sum(), "delivered": events.stock_delivered_weight.ne(0).sum(),
            "cancelled_plans": events.cancelled_plan_periods.gt(0).sum(),
            "late_signals": events.cancelled_signal_count.sum(),
            "entry_claims": labels.entry_date.ge(date).sum(), "end_claims": labels.end_date.ge(date).sum(),
        })
    audit = pd.DataFrame(rows)
    if audit.candidate_rows.sum() != len(settlements):
        raise WorkflowError("Settlement without a corresponding contractual event.")
    return audit
