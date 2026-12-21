"""Check whether independent historical sources change the frozen size interaction."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_source_check as checks
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError
from alphaforge.data import cap_source_check as prices

if __package__:
    from . import cap_source_evidence as evidence
    from . import cap_source_report as reporting
    from . import prepare_cap_source_check as prepare
else:
    import cap_source_evidence as evidence
    import cap_source_report as reporting
    import prepare_cap_source_check as prepare

parent = prepare.parent
CASES = ["original", "closes", "marks", "both"]
MARK_COLUMNS = ["decision_date", "symbol", "entry_date", "end_date", "dollars", "low", "return", "high"]


def _endpoints(
    plan: parent.Plan, market: parent.annual.AnnualMarket, priorities: np.ndarray,
    fit: parent.AnnualFit, observations: pd.DataFrame, half_cent: float,
) -> tuple[dict, dict, pd.DataFrame, dict]:
    before = parent.evaluate_year(plan, market, priorities, fit)
    transition = observations.loc[observations.gap_symbol.eq("SPN")]
    if transition.empty:
        after, marks = before, pd.DataFrame(columns=MARK_COLUMNS)
    else:
        scored, marks = prices.mark_transition(
            fit.scored, market.history, market.dates, transition,
            symbol="SPN", successor="SPNV", cusip="868157108", half_cent=half_cent,
        )
        after = parent.evaluate_year(plan, market, priorities, replace(fit, scored=scored))
    sensitivity = checks.fixed_rank_range(
        before["support"].iloc[0], before["missing_endpoints"], marks,
        lower=plan.support["sensitivity_lower"], upper=plan.support["sensitivity_upper"],
    )
    if not np.isclose(sensitivity["known_after"], after["support"].known.item(), rtol=0, atol=1e-14):
        raise WorkflowError("Restored returns disagree with the original ranked exposures.")
    return before, after, marks, sensitivity


def analyze_year(plan: parent.Plan, study: dict, year: int, quotes: pd.DataFrame) -> tuple[dict, dict]:
    market = parent.load_year(plan, year)
    priorities = parent.priority_paths(plan, market, year)
    rule = study["closes"]
    revised, audit = prices.price_variant(
        market.history, quotes, market.dates, relative_tolerance=rule["relative_tolerance"],
        absolute_usd=rule["absolute_usd"],
    )
    observations = evidence.source("gap_observations", "date", "settlement")
    observations = observations.loc[observations.date.dt.year.eq(year)]
    half_cent = study["marks"]["half_cent"]
    cases, ranges, marks = {}, [], []
    for key, marked, data in [
        ("original", "marks", market), ("closes", "both", replace(market, history=revised)),
    ]:
        print(f"{year}   {key}   training three pools, then evaluating paired endpoints", flush=True)
        fit = parent.train_year(plan, data, year)
        if key == "original":
            tables = evidence.membership(plan, market, year, fit)
            tables.update(evidence.price_checks(audit, market.dates, fit, list(plan.indices)))
        else:
            baseline = cases["original"]
            keys = ["decision_date", "symbol", "tier", "entry_date", "end_date", "missing_entry", "missing_end"]
            if (
                not baseline["coverage"].equals(fit.coverage)
                or not baseline["evaluation"][keys].equals(fit.scored.reset_index()[keys])
            ):
                raise WorkflowError("A nominal price check changed decision seats or endpoint availability.")
        initial, restored, labels, limits = _endpoints(plan, data, priorities, fit, observations, half_cent)
        cases[key], cases[marked] = initial, restored
        ranges.append({"case": marked, "period": str(year), **limits})
        if len(labels):
            marks.append(labels.assign(case=marked))
    tables.update(evidence.event_checks(
        market, year, quotes, audit, observations, cases["original"], cases["closes"], half_cent,
    ))
    tables["fixed_ranks"] = pd.DataFrame(ranges)
    tables["restored_endpoints"] = pd.concat(marks, ignore_index=True) if marks else pd.DataFrame()
    return cases, tables


def _fixed_ranges(rows: pd.DataFrame) -> pd.DataFrame:
    # Mean of the two annual scenarios, just as in the parent study.
    annual = rows.drop(columns="year")
    joint = annual.drop(columns="period").groupby("case", sort=False, as_index=False).mean()
    return pd.concat([annual, joint.assign(period="joint")], ignore_index=True)


def _compare_decisions(original: pd.DataFrame, revised: pd.DataFrame) -> pd.DataFrame:
    keys = ["year", "pool", "fold_index", "train_start", "train_end", "test_start", "test_end"]
    fields = ["selected_parameter_value", "train_selection_score"]
    pairs = original[keys + fields].merge(
        revised[keys + fields], on=keys, suffixes=("", "_alternate"), validate="one_to_one",
    )
    if len(pairs) != len(original) or len(original) != len(revised):
        raise WorkflowError("Cross-source training folds are not paired.")
    return pairs.assign(changed=pairs.selected_parameter_value.ne(pairs.selected_parameter_value_alternate))


def compare_cases(plan: parent.Plan, runs: dict, expected: dict) -> dict[str, pd.DataFrame]:
    """Preserve both original test families, all blocks and the two within-year calendars."""
    discovery = parent.discovery_table()
    target = plan.protocol["replication"]
    keep = [
        "paired_blocks", "parent_paired_blocks", "replication", "support",
        "missing_endpoints", "gap_checks", "settlements",
    ]
    parts = {name: [] for name in [*keep, "daily", "digests"]}
    for case in CASES:
        print(f"{case}   paired annual and joint inference", flush=True)
        tables = parent.combine(plan, runs[case], discovery)
        digests = parent.result_hashes(tables)
        if case == "original" and digests != expected:
            raise WorkflowError("The unchanged case differs from the original replication.")
        parts["digests"].append(pd.DataFrame({
            "case": case, "table": list(digests), "sha256": list(digests.values()),
        }))
        for name in keep:
            parts[name].append(tables[name].assign(case=case))
        paths = tables["attribution_daily"]
        focus = paths.loc[paths.metric.eq(target["metric"]) & paths.contrast.eq(target["contrast"])]
        parts["daily"].append(focus.assign(case=case))
        if case == "original":
            decisions = tables["local_decisions"]
        elif case == "closes":
            choices = _compare_decisions(decisions, tables["local_decisions"])
    combined = {name: pd.concat(rows, ignore_index=True) for name, rows in parts.items()}
    blocks = combined["paired_blocks"]
    tests = blocks.loc[blocks.block.eq(plan.inference["simulation"]["primary_block"])]
    periods = [str(y) for y in plan.protocol["study"]["years"]] + ["joint"]
    results = checks.focal_comparison(tests, target=target, periods=periods)
    return {**combined, "decisions": choices, "results": results}


def run(plan: parent.Plan, study: dict, lock: dict) -> dict[str, pd.DataFrame]:
    if study["study"]["cases"] != CASES:
        raise WorkflowError("Unexpected price or endpoint scenarios.")
    path = prepare.CACHE / "quotes.csv"
    parent.prepare.require_file(path, lock["cache"][path.name])
    quotes = read_csv_round_trip(path)
    quotes["date"] = pd.to_datetime(quotes.date, format="%Y-%m-%d").astype("datetime64[ns]")
    original = parse_artifact_json(parent.REFERENCE.read_bytes())
    runs, evidence_parts = {case: {} for case in CASES}, {}
    for year in plan.protocol["study"]["years"]:
        annual, sources = analyze_year(plan, study, year, quotes.loc[quotes.date.dt.year.eq(year)])
        for case in CASES:
            runs[case][year] = annual[case]
        for key, frame in sources.items():
            if not frame.empty:
                evidence_parts.setdefault(key, []).append(frame.assign(year=year))
    output = {key: pd.concat(parts, ignore_index=True) for key, parts in evidence_parts.items()}
    output["fixed_ranks"] = _fixed_ranges(output["fixed_ranks"])
    output["fund_marks"] = checks.fund_marks(evidence.source("fund_marks", "report_date", "filing_date"))
    return {**output, **compare_cases(plan, runs, original["tables_sha256"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty output directory.")
    output = parser.parse_args().artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    lock, study, plan = prepare.inputs()
    reference = parse_artifact_json(prepare.REFERENCE.read_bytes())
    if (
        reference["study_id"] != lock["study_id"]
        or reference["lock_sha256"] != parent.prepare._sha256(prepare.LOCK)
    ):
        raise WorkflowError("Source check reference does not match the input lock.")
    tables = run(plan, study, lock)
    observed = parent.result_hashes(tables)
    expected = reference["tables_sha256"]
    changed = sorted(name for name in observed.keys() | expected.keys() if observed.get(name) != expected.get(name))
    if changed:
        raise WorkflowError(f"Changed cross-source tables: {', '.join(changed)}.")
    report = reporting.report(tables, lock["study_id"])
    modules = (
        prepare, evidence, evidence.events, reporting, prices, checks, parent, parent.annual,
        parent.prepare, parent.archives, parent.market_data, parent.exit_claims, parent.engine,
        parent.settlements, parent.annual.pipeline, parent.annual.walk_forward, parent.annual.settled_training,
        parent.annual.momentum_universe, parent.weights, parent.price_signals, parent.cap_training,
        parent.momentum_cap, parent.universe_controls, parent.cap_controls, parent.cap_attribution,
        parent.analysis, parent.analysis.resampling,
    )
    write_artifact_bundle(
        output, results=tables["results"], report_text=report,
        additional_tables={key: table for key, table in tables.items() if key != "results"},
        metadata={
            "command": "study_cap_source_check", "protocol": study, "lock": lock,
            "replay_reference": reference, "parent_protocol": plan.protocol,
            "parent_lock": plan.lock, "parent_sources": plan.sources, "availability_protocol": plan.support,
            "inference": plan.inference, "indices": plan.indices, "controls": plan.controls,
            "pipeline": plan.pipeline, "script_sha256": parent.prepare._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): parent.prepare._sha256(Path(module.__file__))
                for module in modules
            },
        },
    )
    reporting.plot(tables, output / "cap_source_check.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
