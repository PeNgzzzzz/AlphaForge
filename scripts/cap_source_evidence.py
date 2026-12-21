"""Evidence tables for the frozen cross-source replication."""

from __future__ import annotations

import pandas as pd

from alphaforge.analytics import cap_source_check as checks
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.data import cap_source_events as events

if __package__:
    from . import prepare_cap_source_check as prepare
else:
    import prepare_cap_source_check as prepare

parent = prepare.parent


def source(name: str, *dates: str) -> pd.DataFrame:
    table = read_csv_round_trip(prepare.RAW / f"{name}.csv", dtype={"cusip": str})
    for field in dates:
        table[field] = pd.to_datetime(table[field], format="%Y-%m-%d").astype("datetime64[ns]")
    return table


def follow_up(changes: pd.DataFrame) -> pd.DataFrame:
    """Keep uncovered intervals visible even if a subsequent filing agrees."""
    reports = source("reports", "as_of")
    holdings = source("holdings").set_index("symbol")
    extra = source("later_holdings", "as_of", "filed")
    results = []
    for event in changes.loc[changes.status.isin(["unconfirmed", "open_interval"])].itertuples():
        cutoff = event.effective_date if pd.isna(event.after) else event.after
        subsequent = reports.loc[reports.pool.eq(event.pool) & reports.as_of.gt(cutoff)].sort_values("as_of")
        if not subsequent.empty:
            day = subsequent.iloc[0].as_of
            source_id = subsequent.iloc[0].report
            held = event.symbol in holdings.index and pd.notna(holdings.at[event.symbol, source_id])
        else:
            match = extra.loc[extra.pool.eq(event.pool) & extra.symbol.eq(event.symbol)]
            if len(match) != 1 or not cutoff < match.as_of.item() < match.filed.item():
                raise WorkflowError("Ambiguous post-window holdings evidence.")
            day = match.as_of.item()
            source_id = match.accession_number.item()
            held = pd.notna(match.holding_id.item())
        results.append({
            "pool": event.pool, "symbol": event.symbol, "effective_date": event.effective_date,
            "status": event.status, "later_report": source_id, "later_session": day,
            "held": held, "consistent": held == event.admitted,
        })
    return pd.DataFrame(results)


def membership(
    plan: parent.Plan, market: parent.annual.AnnualMarket, year: int, fit: parent.AnnualFit,
) -> dict[str, pd.DataFrame]:
    reports = source("reports", "as_of", "period_end", "filed")
    reports = reports.loc[reports.year.eq(year)]
    opening = parent._roster_file("opening")
    rows = source("holdings").set_index("symbol")[reports.report]
    period = plan.protocol["periods"][str(year)]
    comparison, differences = checks.compare_holdings(
        reports, rows, opening.loc[opening.year.eq(year)], market.memberships,
        market.dates, fit.scored, tiers=list(plan.indices), opening_date=pd.Timestamp(period["opening"]),
    )
    notes = source("membership_notes")
    differences = differences.merge(notes, how="left", on="symbol", validate="many_to_one")
    for row in differences.loc[differences.category.isna()].itertuples():
        actions = market.memberships.loc[
            market.memberships.symbol.eq(row.symbol) & market.memberships.index_name.eq(row.pool.upper())
        ]
        if pd.notna(row.next_change):
            category = "before_change"
        elif (actions.effective_date.lt(row.as_of) & ~actions.is_member).any():
            category = "after_removal"
        else:
            raise WorkflowError(f"Unreviewed holding discrepancy in {row.report} for {row.symbol}.")
        differences.at[row.Index, "category"] = category
    priorities = parent.priority_paths(plan, market, year)
    seated = differences.loc[differences.seated_on_common_decision.eq(True)]
    if not seated.side.eq("parent_only").all():
        raise WorkflowError("A fund-only observation acquired a decision seat.")
    selected = seated[["report", "symbol", "lagged_decision"]].rename(columns={"lagged_decision": "decision_date"})
    exposure = checks.ranked_exposure(selected, fit.scored, market.classification, priorities)
    # A contractual end mark can affect the spread even when no candidate held it.
    claims = fit.scored[["entry_date", "end_date"]].reset_index().merge(
        market.terms[["symbol", "first_unquoted"]], on="symbol", validate="many_to_one",
    )
    claims = claims.loc[claims.end_date.ge(claims.first_unquoted)].copy()
    claims["entry_claim"] = claims.entry_date.ge(claims.first_unquoted)
    exits = checks.ranked_exposure(claims, fit.scored, market.classification, priorities)
    changes = parent._roster_file("changes", "effective_date")
    brackets = checks.bracket_changes(reports, rows, changes.loc[changes.effective_date.dt.year.eq(year)])
    return {
        "memberships": comparison, "membership_differences": differences,
        "change_checks": brackets, "later_checks": follow_up(brackets), "seat_exposure": exposure,
        "exit_exposure": exits,
    }


def price_checks(
    audit: pd.DataFrame, dates: pd.DatetimeIndex, fit: parent.AnnualFit, pools: list[str],
) -> dict[str, pd.DataFrame]:
    """Count every archived trade once, then separately describe decision-date exposure."""
    fields = ["date", "symbol"]
    seats = fit.scored.reset_index().rename(columns={"decision_date": "date"})
    seats["pool"] = seats.tier.map(dict(enumerate(pools)))
    tracked = seats[fields + ["pool"]].merge(audit, on=fields, validate="one_to_one")
    if len(tracked) != len(seats):
        raise WorkflowError("A seated observation has no price comparison.")
    all_names = audit.assign(pool="all_trades")
    records = pd.concat([all_names, tracked], ignore_index=True)
    records["over_half_cent"] = records.absolute_difference.gt(.005 + 1e-12)
    counts = records.groupby(["pool", "status"], as_index=False).agg(
        observations=("symbol", "size"), symbols=("symbol", "nunique"),
        over_half_cent=("over_half_cent", "sum"), prior_copy=("prior_copy", "sum"),
    )
    # A third price field can help distinguish a stale record from a new trade.
    # It is deliberately kept out of price_variant and all training code.
    candidates = audit.loc[audit.prior_copy].copy()
    candidates["settlement"] = candidates.date.map(dates.to_series().shift(-1))
    records = source("prior_copies", "date", "settlement")
    records = records.loc[records.date.dt.year.eq(dates[0].year)]
    checked = candidates.merge(
        records, on=[*fields, "settlement"], how="outer", validate="one_to_one", indicator=True,
    )
    other_ticker = checked.ftd_symbol.notna() & checked.ftd_symbol.ne(checked.symbol)
    if not checked._merge.eq("both").all() or other_ticker.any():
        raise WorkflowError("NSCC checks must cover precisely the suspected prior-close copies.")
    checked["supports_parent"] = (checked.previous_close - checked.raw_close).abs().le(.005 + 1e-12)
    checked["supports_alternate"] = (checked.previous_close - checked.dollars).abs().le(.005 + 1e-12)
    return {
        "price_counts": counts,
        "prior_copies": checked.drop(columns="_merge").sort_values(fields, ignore_index=True),
        "price_changes": audit.loc[audit.status.eq("replaced")],
        "price_exclusions": audit.loc[~audit.status.isin(["replaced", "identical"])],
    }


def event_checks(
    market: parent.annual.AnnualMarket, year: int, quotes: pd.DataFrame, audit: pd.DataFrame,
    observations: pd.DataFrame, original: dict, revalued: dict, half_cent: float,
) -> dict[str, pd.DataFrame]:
    contracts = source("contracts")
    prices = source("event_quotes", "date", "settlement")
    prices = prices.loc[prices.date.dt.year.eq(year)]
    # A field on a later settlement day could refer to an intervening trade.
    # The final delivery also has a check just beyond the research calendar.
    expected = prices.date.map(market.dates.to_series().shift(-1))
    if not prices.date.isin(market.dates).all() or (expected.notna() & expected.ne(prices.settlement)).any():
        raise WorkflowError("Unexpected prior-price date on an event leg.")
    names = market.terms.symbol
    returns, legs = events.event_prices(
        original["event_coverage"], market.terms, contracts.loc[contracts.symbol.isin(names)],
        prices, audit, half_cent=half_cent,
    )
    alternate = revalued["event_coverage"].set_index("symbol")
    for field in ("terminal_return", "held", "cancelled_plans", "late_signals"):
        returns[f"alternate_{field}"] = returns.symbol.map(alternate[field])
    returns["change"] = returns.alternate_terminal_return - returns.terminal_return
    halts = source("halts", "halt_date", "resume_date")
    gap = events.gap_evidence(
        market.gaps, observations, halts.loc[halts.halt_date.dt.year.eq(year)],
        quotes, original["missing_endpoints"], original["gap_checks"], market.dates,
    )
    return {"events": returns, "event_legs": legs, "gap_evidence": gap}
