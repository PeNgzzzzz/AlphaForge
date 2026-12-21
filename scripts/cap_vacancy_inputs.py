"""Frozen inputs and independent calendar checks for the vacant-seat study."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_vacancies
from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import verify_cap_returns as returns
else:
    import verify_cap_returns as returns

parent, prepare = returns.parent, returns.prepare
official = returns.study
LOCK = parent.CONFIG / "cap_vacancies.lock.json"
EVIDENCE = parent.CONFIG / "cap_vacancies_evidence.json"
REFERENCE = parent.CONFIG / "cap_vacancies_reference.json"
CASES = (*official.replay.CASES, *official.replay.CHECKS)


def protocol() -> tuple[dict, dict, parent.Plan, dict, dict, dict, dict]:
    lock = parse_artifact_json(LOCK.read_bytes())
    expected = {"cap_vacancies.toml", prepare.LOCK.name, prepare.REFERENCE.name, prepare.EVIDENCE.name}
    if set(lock["files"]) != expected:
        raise WorkflowError("Incomplete vacancy protocol lineage.")
    for name, digest in lock["files"].items():
        parent.prepare.require_file(parent.CONFIG / name, digest)
    spec = parent._toml("cap_vacancies")
    prior, prices, rules, plan = prepare.inputs()
    _, checks = prepare.evidence_manifest(prior)
    if (
        lock["study_id"] != spec["study"]["id"] or spec["study"]["parent"] != prior["study_id"]
        or tuple(spec["study"]["cases"]) != CASES
        or spec["limits"]["scenarios"] != ["priority", "fill", "all", "any"]
        or spec["limits"]["values"] != ["claim", "free"]
    ):
        raise WorkflowError("Unexpected vacancy protocol, scenarios or price cases.")
    return lock, spec, plan, prior, prices, rules, checks


def evidence_manifest() -> dict:
    lock, *_ = protocol()
    manifest = parse_artifact_json(EVIDENCE.read_bytes())
    parent.prepare.require_file(LOCK, manifest["lock_sha256"])
    extracts = ("notices", "starts", "cta", "activity", "nasdaq", "suspensions")
    files = {f"data/raw/cap_vacancy_{name}.csv" for name in extracts}
    if manifest["study_id"] != lock["study_id"] or set(manifest["files"]) != files:
        raise WorkflowError("Unexpected supplemental vacancy evidence.")
    for name, digest in manifest["files"].items():
        parent.prepare.require_file(prepare.ROOT / name, digest)
    return manifest


def verified_reference(manifest: dict) -> dict:
    reference = parse_artifact_json(REFERENCE.read_bytes())
    parent.prepare.require_file(EVIDENCE, reference["evidence_sha256"])
    if reference["study_id"] != manifest["study_id"] or reference["lock_sha256"] != manifest["lock_sha256"]:
        raise WorkflowError("Vacancy output reference is for a different study.")
    return reference


@dataclass(frozen=True)
class Inputs:
    plan: parent.Plan
    spec: dict
    prices: dict
    rules: dict
    checks: dict
    sources: dict
    otc: pd.Series
    choices: pd.DataFrame
    daily: pd.DataFrame
    digests: pd.DataFrame
    funds: pd.DataFrame
    tests: dict[str, pd.DataFrame]


def inputs(official_dir: Path, source_dir: Path) -> Inputs:
    _, spec, plan, prior, prices, rules, checks = protocol()
    reference = prepare.verified_reference(prior)
    official.verify_output(official_dir, reference["tables_sha256"])
    source = parse_artifact_json(prepare.source.REFERENCE.read_bytes())
    diff = source_dir / "membership_differences.csv"
    parent.prepare.require_file(diff, source["tables_sha256"]["membership_differences"])
    funds = read_csv_round_trip(diff, parse_dates=["as_of", "lagged_decision", "next_change"])
    sources = prepare.market_inputs(prior, source_dir)
    marks = official.replay.cap_source_evidence.source("gap_observations", "date", "settlement")
    otc = marks.loc[marks.gap_symbol.eq("SPN")].set_index("date").previous_close
    daily = read_csv_round_trip(official_dir / "daily.csv", parse_dates=["decision_date"])
    decisions = read_csv_round_trip(official_dir / "decisions.csv")
    digests = read_csv_round_trip(official_dir / "digests.csv").pivot(index="case", columns="table", values="sha256")
    tests = {key: read_csv_round_trip(official_dir / f"{key}.csv")
             for key in ("paired_blocks", "parent_paired_blocks")}
    return Inputs(plan, spec, prices, rules, checks, sources, otc, decisions, daily, digests, funds, tests)


def seat_tables(
    plan: parent.Plan, market: parent.annual.AnnualMarket,
    origins: pd.DatetimeIndex, pools: dict, coverage: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Rebuild from dated changes and quote streaks independently of the parent rolling mask."""
    parts = {"coverage": [], "blocked": [], "removed": []}
    for name, (_, universe) in pools.items():
        settings = plan.indices[name]
        events = market.memberships.loc[market.memberships.index_name.eq(settings["index"])]
        tables = cap_vacancies.audit_pool(
            universe.quotes, universe.eligible, universe.seats, events, origins,
            settings=settings, lookback=max(plan.pipeline["study"]["values"]),
        )
        for key, table in zip(parts, tables):
            if len(table):
                parts[key].append(table)
    result = {key: pd.concat(rows, ignore_index=True) for key, rows in parts.items()}
    if any(not np.array_equal(values, coverage[key]) for key, values in result["coverage"].items() if key != "surplus"):
        raise WorkflowError("Independent daily vacancy counts differ from the historical run.")
    return result


def verify_counts(tables: dict, spec: dict) -> None:
    grid = tables["coverage"]
    holes = grid.loc[grid.common & grid.vacancies.gt(0)]
    counts = {
        "all_vacancies": grid.vacancies.sum(), "common_vacancies": holes.vacancies.sum(),
        "common_days_with_vacancies": holes.date.nunique(), "common_pool_days_with_vacancies": len(holes),
        "common_unquoted": holes.unquoted_lagged.sum(), "common_short": holes.short_history.sum(),
        "common_surplus": holes.surplus.sum(),
    }
    keys = ["pool", "date"]
    blocked, removed = tables["blocked"], tables["removed"]
    allocated = blocked.loc[blocked.allocated].groupby(keys).size()
    deficits = grid.loc[grid.vacancies.gt(0)].set_index(keys).vacancies.sort_index()
    if (
        counts != spec["coverage"] or len(tables["removed"]) != spec["stress"]["removed"]
        or grid.duplicated(keys).any() or blocked.duplicated([*keys, "symbol"]).any()
        or not allocated.equals(deficits) or not removed.groupby(keys).size().equals(
            holes.set_index(keys).vacancies.sort_index()
        )
        or not (holes.unquoted_lagged + holes.short_history - holes.surplus).equals(holes.vacancies)
    ):
        raise WorkflowError("Changed number or overlap of historical vacancies.")


def fund_check(grid: pd.DataFrame, differences: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    """Audit later fund-only discrepancies on precisely the next session, never carry one forward."""
    extras = differences.loc[differences.side.eq("fund_only")].rename(columns={"lagged_decision": "date"})
    deficient = grid.loc[grid.vacancies.gt(0), ["date", "pool", "common", "vacancies"]]
    hits = deficient.merge(extras, on=["date", "pool"], validate="one_to_many")
    hits = hits.merge(reports[["report", "filed", "url"]], on="report", how="left", validate="many_to_one")
    previous = grid.sort_values(["pool", "date"]).copy()
    previous["previous"] = previous.groupby("pool").date.shift()
    hits = hits.merge(previous[["pool", "date", "previous"]], on=["pool", "date"], validate="many_to_one")
    if (
        not hits.as_of.eq(hits.previous).all() or not hits.filed.gt(hits.date).all()
        or hits.duplicated(["date", "pool", "symbol"]).any()
        or (hits.next_change.notna() & hits.next_change.lt(hits.date)).any()
    ):
        raise WorkflowError("Fund-only row has an ambiguous next session or publication date.")
    return hits[["date", "pool", "common", "vacancies", "symbol", "as_of", "filed",
                 "category", "next_change", "lead_sessions", "report", "filing_row", "url"]]


def verified_hashes(parts: dict[str, list[pd.DataFrame]], expected: pd.DataFrame) -> pd.DataFrame:
    """Check the two-year digests before drawing any conclusion from a historical case."""
    if not expected.index.is_unique or set(parts) != set(expected.index):
        raise WorkflowError("Incomplete or duplicated price controls.")
    rows = []
    for case, frames in parts.items():
        digest = parent.result_hashes({"evaluation": pd.concat(frames, ignore_index=True)})["evaluation"]
        if expected.at[case, "evaluation"] != digest:
            raise WorkflowError(f"Changed observation dates, scores or returns for {case}.")
        rows.append({"case": case, "rows": sum(map(len, frames)), "evaluation_sha256": digest})
    return pd.DataFrame(rows)
