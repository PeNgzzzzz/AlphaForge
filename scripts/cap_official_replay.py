"""Controlled observation swaps and independent vendor replays on the locked books."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.data import cap_payments, cap_returns, cap_source_check

if __package__:
    from . import cap_official_evidence as evidence
    from . import cap_source_evidence, prepare_cap_official as prepare
else:
    import cap_official_evidence as evidence
    import cap_source_evidence
    import prepare_cap_official as prepare

parent = prepare.parent
CASES = ("marks", "both", "hbi", "mat", "pair", "stale_pair", "nominal", "total")
CHECKS = ("cta", "actions")
# Only 2019 contains the Feb 14 intervention. All other inputs are identical.
BASES = {"hbi": "both", "mat": "both", "pair": "both", "stale_pair": "marks"}


def histories(
    plan: parent.Plan, study: dict, rules: dict, market: parent.annual.AnnualMarket, year: int,
    alternate: pd.DataFrame, vendor: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    settings = rules["closes"]
    band = {key: settings[key] for key in ("relative_tolerance", "absolute_usd")}
    original, dates = market.history, market.dates
    other, _ = cap_source_check.price_variant(original, alternate, dates, **band)
    nominal, total, audit = cap_returns.vendor_histories(
        original, vendor, dates, excluded=prepare.exclusions(plan, year), **band,
    )
    cases = {"marks": original, "both": other, "nominal": nominal, "total": total}
    day = pd.Timestamp(study["quotes"]["date"])
    names = study["quotes"]["symbols"]
    if day.year == year:
        for name in names:
            cases[name.lower()] = cap_returns.swap_observations(other, original, day, [name])
        cases["pair"] = cap_returns.swap_observations(other, original, day, names)
        cases["stale_pair"] = cap_returns.swap_observations(original, other, day, names)
    return cases, audit


def scenarios(
    plan: parent.Plan, study: dict, rules: dict, checks: dict, market: parent.annual.AnnualMarket,
    year: int, sources: dict,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Make the two exploratory challenges only after constructing the locked histories."""
    def current(key: str) -> pd.DataFrame:
        frame = sources[key]
        return frame.loc[frame.date.dt.year.eq(year)]

    cases, audit = histories(plan, study, rules, market, year, current("alternate"), current("vendor"))
    tape = current("tape")
    copies = evidence.checked_copies(current("prior_copies"), tape, audit)
    covered = copies.loc[copies.status.eq("replaced") & copies.listing_price.notna()]
    cases["cta"] = cap_returns.reprice_copies(cases["both"], covered)
    cases["actions"], actions = cap_returns.review_actions(
        cases["total"], audit, current("actions"), tape, market.dates, threshold=checks["actions"]["threshold"],
    )
    return cases, {"prior_copies": copies, "actions": actions, "vendor_coverage": evidence.coverage(audit)}


def marked_fit(
    plan: parent.Plan, market: parent.annual.AnnualMarket, year: int, half_cent: float,
) -> parent.AnnualFit:
    fit = parent.train_year(plan, market, year)
    observations = cap_source_evidence.source("gap_observations", "date", "settlement")
    transition = observations.loc[observations.gap_symbol.eq("SPN") & observations.date.dt.year.eq(year)]
    if transition.empty:
        return fit
    # The identical SPN sensitivity is applied only after training and scoring.
    scored, _ = cap_source_check.mark_transition(
        fit.scored, market.history, market.dates, transition, symbol="SPN", successor="SPNV",
        cusip="868157108", half_cent=half_cent,
    )
    return replace(fit, scored=scored)


def replay_year(
    plan: parent.Plan, rules: dict, market: parent.annual.AnnualMarket, year: int,
    variants: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    priorities = parent.priority_paths(plan, market, year)
    result = {}
    keys = ["decision_date", "symbol", "tier", "entry_date", "end_date", "missing_entry", "missing_end"]
    for case in (*CASES, *CHECKS):
        if case in BASES and case not in variants:
            result[case] = result[BASES[case]]
            continue
        print(f"{year} {case}   replaying all training books", flush=True)
        modified = replace(market, history=variants[case])
        fit = marked_fit(plan, modified, year, rules["marks"]["half_cent"])
        if case != "marks":
            anchor = result["marks"]
            if (
                not anchor["coverage"].equals(fit.coverage)
                or not anchor["evaluation"][keys].equals(fit.scored.reset_index()[keys])
            ):
                raise WorkflowError("Changed dates, available endpoints or as-of seats in price replay.")
        print(f"{year} {case}   evaluating matched responses", flush=True)
        result[case] = parent.evaluate_year(plan, modified, priorities, fit)
    return result


def training_trace(history: pd.DataFrame, books: dict, spec: dict) -> pd.DataFrame:
    """Link the disputed closes to observed targets in the 20-day candidate."""
    day = pd.Timestamp(spec["date"])
    selection = ["COTY", *spec["symbols"]]
    calendar = pd.DatetimeIndex(history.date.unique()).sort_values()
    index = calendar.get_loc(day)
    start = calendar[index - 20]
    marks = history.loc[history.symbol.isin(selection)].set_index(["symbol", "date"])
    inventory = books["inventory"]
    active = inventory.loc[
        inventory.pool.eq("sp500") & inventory.parameter_value.eq(20) & inventory.date.eq(day)
    ].set_index("symbol")
    fills = inventory.loc[
        inventory.pool.eq("sp500") & inventory.parameter_value.eq(20) & inventory.delayed_target_date.eq(day)
    ]
    if fills.date.nunique() != 1 or fills.date.min() <= day:
        raise WorkflowError("Ambiguous delayed target date in the S&P 500 candidate.")
    execution = fills.date.min()
    executed = fills.set_index("symbol").executed_weight
    daily = books["training_daily"]
    month = daily.loc[
        daily.pool.eq("sp500") & daily.parameter_value.eq(20) & daily.turnover_budget_period.eq(day.strftime("%Y-%m"))
    ].set_index("date")
    exhausted = month.index[month.turnover_budget_remaining_after.eq(0)].min()
    rows = []
    for name in selection:
        mark = marks.loc[(name, day)]
        base = marks.loc[(name, start)]
        rows.append({
            "symbol": name, "date": day, "raw_close": mark.raw_close, "start": start,
            "start_price": base.raw_close, "score": mark.close / base.close - 1,
            "target_weight": active.target_weight.get(name, 0.),
            "execution_date": execution, "executed_weight": executed.get(name, 0.),
            "turnover": month.at[execution, "turnover"], "budget_exhausted": exhausted,
        })
    return pd.DataFrame(rows)


def reverse_books(
    plan: parent.Plan, market: parent.annual.AnnualMarket, spec: dict, other: pd.DataFrame,
) -> dict[str, dict]:
    """Post-hoc mechanism check. Inject one repeated price at a time into the original S&P 500 book."""
    day = pd.Timestamp(spec["date"])
    results = {}
    for symbol in spec["symbols"]:
        history = cap_returns.swap_observations(market.history, other, day, [symbol])
        modified = replace(market, history=history)
        origins, pools, _, _ = parent.audit_year(plan, modified, day.year)
        _, _, books = parent._fit(plan, modified, origins, {"sp500": pools["sp500"]})
        results["stale_" + symbol.lower()] = {
            "trace": training_trace(history, books, spec), "local_decisions": books["local_decisions"],
        }
    return results


def combined(plan: parent.Plan, case: str, runs: dict, expected: pd.DataFrame) -> dict:
    """Keep both complete families and verify all 31 tables of each replayed control."""
    print(f"{case}   annual and joint draws", flush=True)
    tables = parent.combine(plan, runs, parent.discovery_table())
    digests = parent.result_hashes(tables)
    if case in ("marks", "both"):
        control = expected.loc[expected.case.eq(case)].set_index("table").sha256.to_dict()
        if digests != control:
            changed = [k for k in digests.keys() | control.keys() if digests.get(k) != control.get(k)]
            raise WorkflowError(f"Source control {case} diverged in {sorted(changed)}.")
    keep = [
        "paired_blocks", "parent_paired_blocks", "replication", "support", "missing_endpoints",
        "sensitivity", "event_coverage", "settlements", "gap_checks", "local_decisions", "candidates",
    ]
    results = {key: tables[key] for key in keep}
    results["fold_comparison"] = tables["fold_comparison"]
    paths = tables["attribution_daily"]
    target = plan.protocol["replication"]
    focus = paths.loc[paths.metric.eq(target["metric"]) & paths.contrast.eq(target["contrast"])]
    calendar = tables["calendar"]
    dates = calendar.loc[calendar.pool.eq("sp500") & calendar.common, ["year", "decision_date", "fold_index"]]
    results["daily"] = focus.merge(dates, on=["year", "decision_date"], how="left", validate="one_to_one")
    if len(focus) != len(dates) or results["daily"].fold_index.isna().any():
        raise WorkflowError("A common interaction date did not map to a training fold.")
    training = tables["training_daily"]
    results["training"] = training.loc[training.pool.eq("sp500") & training.parameter_value.eq(20)]
    contracts = tables["event_coverage"].merge(
        tables["terms"], on=["year", "symbol", "first_unquoted"], how="left", validate="one_to_one",
    )
    results["settlements"] = cap_payments.ledger_check(contracts, tables["settlements"], training)
    results["digests"] = pd.DataFrame({"table": list(digests), "sha256": list(digests.values())})
    return {key: table.assign(case=case) for key, table in results.items()}
