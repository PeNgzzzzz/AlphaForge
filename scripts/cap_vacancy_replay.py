"""Rebuild the frozen seats and run paired vacancy diagnostics on all ten price cases."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError

if __package__:
    from . import cap_vacancy_evidence as evidence
    from . import cap_vacancy_inference as inference
    from . import cap_vacancy_inputs as inputs
    from . import cap_vacancy_panels as panels
    from . import cap_vacancy_stress as stress
else:
    import cap_vacancy_evidence as evidence
    import cap_vacancy_inference as inference
    import cap_vacancy_inputs as inputs
    import cap_vacancy_panels as panels
    import cap_vacancy_stress as stress

parent = inputs.parent
prices = inputs.official.replay


@dataclass(frozen=True)
class Year:
    market: parent.annual.AnnualMarket
    origins: pd.DatetimeIndex
    coverage: pd.DataFrame
    seats: dict[str, pd.DataFrame]
    histories: dict[str, pd.DataFrame]
    scores: dict[str, pd.DataFrame]
    choices: dict[str, pd.DataFrame]
    daily: dict[str, pd.DataFrame]
    keys: np.ndarray

    def variant(self, case: str) -> str:
        return case if case in self.histories else prices.BASES[case]


def reconstruct(base: inputs.Inputs, year: int) -> Year:
    plan = base.plan
    market = parent.load_year(plan, year)
    origins, pools, coverage, cohort = parent.audit_year(plan, market, year)
    seats = inputs.seat_tables(plan, market, origins, pools, coverage)
    histories, _ = prices.scenarios(plan, base.prices, base.rules, base.checks, market, year, base.sources)
    choices, daily, scores = {}, {}, {}
    for case in inputs.CASES:
        choices[case] = base.choices.loc[base.choices.year.eq(year) & base.choices.case.eq(case)]
        daily[case] = base.daily.loc[base.daily.year.eq(year) & base.daily.case.eq(case)]
        if case not in histories:
            # Only the four single-date 2019 diagnostics share a 2018 run.
            alias = prices.BASES[case]
            keys = ["pool", "fold_index", "selected_parameter_value", "return_5", "return_10", "return_20"]
            if (
                not choices[case][keys].reset_index(drop=True).equals(choices[alias][keys].reset_index(drop=True))
                or not np.array_equal(daily[case].interaction, daily[alias].interaction)
            ):
                raise WorkflowError("Different original decisions or effects for identical annual prices.")
            scores[case] = scores[alias]
            continue
        rows, _ = inputs.returns.reconstruct(
            cohort, market.dates, histories[case], choices[case], market.terms, base.otc,
        )
        frame = rows.set_index(["decision_date", "symbol"])
        if not frame.index.is_unique or not frame.index.equals(cohort.index) or (
            scores and not frame.outcome.isna().equals(scores["marks"].outcome.isna())
        ):
            raise WorkflowError("Different seat or observable cohort across price cases.")
        scores[case] = frame
    return Year(market, origins, coverage, seats, histories, scores, choices, daily,
                parent.priority_paths(plan, market, year))


def inventory(base: inputs.Inputs, runs: dict[int, Year]) -> dict[str, pd.DataFrame]:
    grid = pd.concat([run.coverage.assign(year=y) for y, run in runs.items()], ignore_index=True)
    digest = parent.result_hashes({"coverage": grid})["coverage"]
    if not base.digests.coverage.eq(digest).all():
        raise WorkflowError("The original daily membership or support changed.")
    evaluations = {
        case: [run.scores[case].reset_index().assign(year=y) for y, run in runs.items()]
        for case in inputs.CASES
    }
    tables = {
        key: pd.concat([run.seats[key] for run in runs.values()], ignore_index=True)
        for key in ("coverage", "blocked", "removed")
    }
    inputs.verify_counts(tables, base.spec)
    tables["parents"] = inputs.verified_hashes(evaluations, base.digests).assign(coverage_sha256=digest)
    reports = prices.cap_source_evidence.source("reports", "filed")
    tables["funds"] = inputs.fund_check(tables["coverage"], base.funds, reports)
    return tables


def _paths(plan: parent.Plan, run: Year, blocked: pd.DataFrame) -> tuple[dict, dict]:
    lookbacks, proxy = {}, {}
    timing, market = plan.inference["study"], run.market
    delay, horizon = timing["primary_delay"], timing["primary_horizon"]
    for name, history in run.histories.items():
        entry = market.dates.get_indexer(run.origins) + delay
        paths = inputs.returns.lookbacks(market.dates, run.choices[name], entry)
        lookbacks[name] = pd.DataFrame({
            "large_lookback": paths["rolling"], "small_lookback": paths["sp600"],
        }, index=run.origins)
        marks = parent.archives.outcome_levels(history, market.terms, market.dates)
        proxy[name] = panels.proxy_returns(blocked, marks, market.classification, delay=delay, horizon=horizon)
    return lookbacks, proxy


def _expand(run: Year, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([tables[run.variant(case)].assign(case=case) for case in inputs.CASES], ignore_index=True)


def sensitivities(base: inputs.Inputs, run: Year) -> dict[str, pd.DataFrame]:
    """Matching depends on the common support, never on the price variant's magnitudes."""
    plan, classification = base.plan, run.market.classification
    blocked = run.seats["blocked"].loc[lambda rows: rows.common]
    removed = run.seats["removed"]
    lookbacks, proxy = _paths(plan, run, blocked)
    anchor = {key: frame.set_index("decision_date").interaction for key, frame in run.daily.items()}
    options, quotas = [], []
    effects = {key: [] for key in run.histories}
    churn = {key: [] for key in run.histories}
    for day, unavailable in blocked.groupby("date", sort=True):
        occupied = run.scores["marks"].loc[day, ["tier", "outcome"]]
        groups, states, alternatives, industry = panels.layouts(
            occupied, unavailable, removed.loc[removed.date.eq(day)], classification, plan.indices, run.keys,
        )
        options.append(alternatives.assign(date=day))
        if len(industry):
            quotas.append(industry.assign(date=day))
        # Several price variants coincide on individual days. Reuse only exact inputs.
        cache = {}
        for name in run.histories:
            rows = run.scores[name].loc[day, ["tier", "rolling", "sp600", "outcome"]]
            labels = proxy[name].loc[lambda x: x.date.eq(day)].set_index("symbol").proxy_return
            paths = lookbacks[name].loc[day]
            same = paths.large_lookback == paths.small_lookback
            key = (rows.to_numpy().tobytes(), tuple(labels.items()), same)
            if key not in cache:
                cache[key] = (
                    panels.churn(rows, unavailable, plan.indices, classification, groups, states),
                    panels.interactions(rows, labels, classification, groups, same,
                                        plan.support, anchor[name].at[day]),
                )
            ranks, cells = cache[key]
            churn[name].extend(dict(row, date=day) for row in ranks)
            effects[name].extend(dict(row, date=day) for row in cells)
    options = pd.concat(options, ignore_index=True)
    effects = {key: pd.DataFrame(value) for key, value in effects.items()}
    daily = []
    for case in inputs.CASES:
        key = run.variant(case)
        ledger = inference.daily_ledger(
            run.daily[case], run.seats["coverage"], options, effects[key], base.spec["limits"],
        )
        # The published CSV identifies the price case before its two lookback columns.
        daily.append(ledger.assign(case=case).join(lookbacks[key], on="decision_date", validate="one_to_one"))
    return {
        "options": options, "quotas": pd.concat(quotas, ignore_index=True),
        "proxy": _expand(run, proxy), "effects": _expand(run, effects),
        "ranks": _expand(run, {key: pd.DataFrame(value) for key, value in churn.items()}),
        "daily": pd.concat(daily, ignore_index=True),
    }


def pressure(plan: parent.Plan, run: Year, year: int, name: str) -> tuple[dict, dict]:
    market = replace(run.market, history=run.histories[name])
    origins, pools, coverage, cohort = parent.audit_year(plan, market, year)
    if (
        not origins.equals(run.origins) or not coverage.equals(run.coverage)
        or not cohort.index.equals(run.scores[name].index)
    ):
        raise WorkflowError("Unexpected coverage change before the stress test.")
    return stress.run(plan, market, origins, pools, run.seats["removed"], run.choices[name], run.scores[name], run.keys)


def challenge(base: inputs.Inputs, runs: dict[int, Year]) -> dict[str, pd.DataFrame]:
    annual, audits = {}, []
    for year, run in runs.items():
        responses, ledgers = {}, {}
        for name in run.histories:
            print(f"{year} {name}   replaying the extra shortage", flush=True)
            responses[name], ledgers[name] = pressure(base.plan, run, year, name)
        annual[year] = {case: responses[run.variant(case)] for case in inputs.CASES}
        audits.append({
            key: _expand(run, {name: data[key] for name, data in ledgers.items()}).assign(year=year)
            for key in ledgers["marks"]
        })
    tables = combine(audits)
    paired = []
    for case in inputs.CASES:
        paths = {year: responses[case] for year, responses in annual.items()}
        result = stress.paired(base.plan, paths, base.tests, case)
        paired.append(result["stress_tests"].assign(case=case))
    tables["stress_tests"] = pd.concat(paired, ignore_index=True)
    return tables


def combine(parts: list[dict]) -> dict[str, pd.DataFrame]:
    return {name: pd.concat([part[name] for part in parts], ignore_index=True) for name in parts[0]}


def validate_daily(plan: parent.Plan, tables: dict) -> None:
    """Reconcile the full independent replay with the changed-date-only computation."""
    target = plan.protocol["replication"]
    full = tables["stress_daily"]
    focus = full.loc[full.metric.eq(target["metric"]) & full.contrast.eq(target["contrast"])]
    keys = ["case", "decision_date"]
    actual = focus.set_index(keys).sort_index()
    expected = tables["daily"].set_index(keys).sort_index()
    if (
        not expected.index.is_unique or not actual.index.equals(expected.index)
        or not np.allclose(actual.interaction, expected.extra, atol=1e-14, rtol=0)
        or not np.isfinite(actual.refitted_interaction).all()
    ):
        raise WorkflowError("The independent extra-shortage path disagrees with the full replay.")


def run(base: inputs.Inputs) -> dict[str, pd.DataFrame]:
    years = {year: reconstruct(base, year) for year in base.plan.protocol["study"]["years"]}
    tables = inventory(base, years)
    tables.update(evidence.audit(base, years, tables))
    print("Verified all parent evaluations. Enumerating the affected dates.", flush=True)
    tables.update(combine([sensitivities(base, year) for year in years.values()]))
    tables["contributions"] = inference.contributions(tables["daily"])
    tables["bounds"] = inference.inference(base.plan, tables["daily"], base.spec["limits"])
    tables.update(challenge(base, years))
    validate_daily(base.plan, tables)
    return tables
