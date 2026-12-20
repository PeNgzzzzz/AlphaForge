"""Account for unavailable lagged members before using scores or returns."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations, product

import numpy as np
import pandas as pd

from alphaforge.analytics.performance import AnalyticsError


def priority(symbols, prefix: str) -> list[str]:
    """Use the same per-index ordering for incumbents and blocked members."""
    return sorted(symbols, key=lambda name: hashlib.sha256((prefix + name).encode()).digest())


def _lagged(dates: pd.DatetimeIndex, names: pd.Index, events: pd.DataFrame) -> np.ndarray:
    """Replay changes strictly before each decision. The first close has no prior quote."""
    if (
        len(dates) < 2 or not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans
        or not names.is_unique or not names.is_monotonic_increasing or names.hasnans
        or events.duplicated(["symbol", "effective_date"]).any() or events.effective_date.isna().any()
        or set(events.symbol) != set(names) or not pd.api.types.is_bool_dtype(events.is_member)
        or events.is_member.isna().any() or not events.effective_date.lt(dates[0]).any()
        or not events.loc[events.effective_date.ge(dates[0]), "effective_date"].isin(dates).all()
    ):
        raise AnalyticsError("Invalid historical membership or decision grid.")
    active = np.zeros(len(names), dtype=bool)
    lagged = np.zeros((len(dates), len(names)), dtype=bool)
    events = events.sort_values("effective_date")
    start = 1
    for day, changes in events.groupby("effective_date"):
        stop = max(1, dates.searchsorted(day, side="right"))
        lagged[start:stop] = active
        positions = names.get_indexer(changes.symbol)
        flags = changes.is_member.to_numpy(dtype=bool)
        if (active[positions] == flags).any():
            raise AnalyticsError("Redundant membership event.")
        active[positions] = flags
        start = stop
    lagged[start:] = active
    return lagged


def audit_pool(
    quotes: pd.DataFrame, eligible: pd.DataFrame, seats: pd.DataFrame,
    events: pd.DataFrame, origins: pd.DatetimeIndex, *, settings: dict, lookback: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verify every seat. Keep the surplus separate from the actual number of holes."""
    dates, names = quotes.index, quotes.columns
    limit = settings["seats"]
    if (
        lookback < 1 or limit < 1 or not events.index_name.eq(settings["index"]).all()
        or not origins.isin(dates[1:]).all() or not origins.is_unique or not origins.is_monotonic_increasing
        or any(not frame.index.equals(dates) or not frame.columns.equals(names)
               or not all(pd.api.types.is_bool_dtype(t) for t in frame.dtypes)
               or frame.isna().any().any() for frame in (eligible, seats))
        or np.isinf(quotes.to_numpy()).any() or quotes.le(0).any().any()
    ):
        raise AnalyticsError("Misaligned observed seats, prices or pool.")
    lagged = _lagged(dates, names, events)
    observed = quotes.notna().to_numpy()
    positions = np.arange(len(dates))[:, None]
    last_gap = np.maximum.accumulate(np.where(observed, -1, positions), axis=0)
    run = positions - last_gap
    required = np.minimum(positions + 1, lookback + 1)
    valid = lagged & (run >= required)
    order = names.get_indexer(priority(names, settings["priority_prefix"]))
    selected = valid[:, order] & (valid[:, order].cumsum(axis=1) <= limit)
    if not np.array_equal(valid, eligible) or not np.array_equal(selected, seats.to_numpy()[:, order]):
        raise AnalyticsError("Historical lag, uninterrupted history or seat priorities disagree.")

    records, blocked, removals = [], [], []
    for i, day in enumerate(dates):
        count = int(lagged[i].sum())
        held = order[selected[i]]
        failed = order[(lagged[i] & ~valid[i])[order]]
        short = int(observed[i, failed].sum())
        common = day in origins
        holes = limit - len(held) if i else 0
        if i and count < limit:
            raise AnalyticsError("A roster shortage has no corresponding lagged identity.")
        info = {"date": day, "pool": settings["index"].lower(), "common": common, "vacancies": holes}
        records.append({
            **info, "lagged_members": count, "surplus": max(0, count - limit),
            "unquoted_lagged": len(failed) - short, "short_history": short,
            "eligible": int(valid[i].sum()), "selected": len(held),
        })
        if not holes:
            continue
        if holes != len(failed) - (count - limit) or len(held) < holes:
            raise AnalyticsError("Cannot reconcile the historical seat deficit.")
        for ordinal, stock in enumerate(failed, 1):
            prior = np.flatnonzero(observed[:i + 1, stock])
            reason = "unquoted"
            if observed[i, stock]:
                reason = "interrupted" if prior[0] < last_gap[i, stock] else "new_history"
            blocked.append({
                **info, "previous_session": dates[i - 1], "symbol": names[stock],
                "reason": reason, "streak": int(run[i, stock]), "required": int(required[i, 0]),
                "first_quote": dates[prior[0]] if len(prior) else pd.NaT,
                "last_quote": dates[prior[-1]] if len(prior) else pd.NaT,
                "priority_order": ordinal, "allocated": ordinal <= holes,
            })
        # An additional shortage on these same dates, by pre-existing priority alone.
        if common:
            removals.extend({**info, "symbol": names[j]} for j in held[-holes:])
    return pd.DataFrame(records), pd.DataFrame(blocked), pd.DataFrame(removals)


@dataclass(frozen=True)
class Roster:
    attempted: tuple[str, ...]
    added: tuple[str, ...]
    displaced: tuple[str, ...]
    priority: bool
    fill: bool
    all_blocked: bool


def _options(held: set[str], failed: set[str], settings: dict) -> list[Roster]:
    limit, prefix = settings["seats"], settings["priority_prefix"]
    holes = limit - len(held)
    if held & failed or not 0 < holes <= len(failed):
        raise AnalyticsError("Expected a deficit of known lagged members.")
    ordered = priority(failed, prefix)
    result = []
    for n in range(len(ordered) + 1):
        for attempt in combinations(ordered, n):
            # Reapplying the prefix to ALL names can displace an incumbent
            # when more than k blocked names are assumed available.
            kept = set(priority(held.union(attempt), prefix)[:limit])
            result.append(Roster(
                attempt, tuple(sorted(kept - held)), tuple(sorted(held - kept)),
                attempt == tuple(ordered[:holes]), n == holes, n == len(ordered),
            ))
    return result


def alternatives(seated: pd.DataFrame, blocked: pd.DataFrame, indices: dict) -> list[Roster]:
    """Cross affected pools on one day. Count that day once even on overlapping deficits."""
    if (
        blocked.empty or not blocked.date.nunique() == 1 or blocked.date.isna().any()
        or not seated.symbol.is_unique or not blocked.symbol.is_unique
        or set(blocked.symbol) & set(seated.symbol) or not set(blocked.pool) <= set(indices)
        or not set(seated.pool) <= set(indices)
    ):
        raise AnalyticsError("Ambiguous date, pool or symbol in a seat alternative.")
    groups = []
    for pool, rows in blocked.groupby("pool", sort=True):
        held = set(seated.loc[seated.pool.eq(pool), "symbol"])
        if not rows.vacancies.eq(indices[pool]["seats"] - len(held)).all():
            raise AnalyticsError("Reported holes disagree with the seated cohort.")
        groups.append(_options(held, set(rows.symbol), indices[pool]))
    return [
        Roster(
            tuple(name for part in batch for name in part.attempted),
            tuple(name for part in batch for name in part.added),
            tuple(name for part in batch for name in part.displaced),
            all(part.priority for part in batch), all(part.fill for part in batch),
            all(part.all_blocked for part in batch),
        )
        for batch in product(*groups)
    ]
