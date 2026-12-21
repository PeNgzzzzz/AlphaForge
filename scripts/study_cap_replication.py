"""Recheck the frozen capitalization-by-reselection interaction on two earlier years."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_attribution, cap_controls, universe_controls
from alphaforge.analytics import cap_replication as analysis
from alphaforge.backtest import constraints, costs, engine, positions, schedule, settlements, validation
from alphaforge.common.config import parse_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError, WorkflowError
from alphaforge.data import cap_replication as archives
from alphaforge.data import exit_claims, market_data
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.portfolio import weights
from alphaforge.research import cap_replication as annual
from alphaforge.research import cap_training, momentum_cap, out_of_sample, training
from alphaforge.signals import price_signals

if __package__:
    from . import cap_replication_report as reporting
    from . import prepare_cap_replication as prepare
else:
    import cap_replication_report as reporting
    import prepare_cap_replication as prepare

CONFIG, RAW, CACHE = prepare.CONFIG, prepare.RAW, prepare.CACHE
REFERENCE = CONFIG / "cap_replication_reference.json"

# All child studies that replay the daily engine record the same source components.
TRAINING_MODULES = (
    constraints, costs, engine, positions, schedule, settlements, validation,
    annual.pipeline, annual.walk_forward, training, out_of_sample, annual.settled_training, cap_training,
)


def _toml(name: str) -> dict:
    return prepare.tomllib.loads((CONFIG / f"{name}.toml").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Plan:
    lock: dict
    protocol: dict
    sources: dict
    support: dict
    pipeline: dict
    inference: dict
    indices: dict
    controls: dict
    annual_starts: dict
    maximum_horizon: int


def load_plan() -> Plan:
    lock = prepare.frozen_inputs()
    protocol = _toml("cap_replication")
    sources = _toml("cap_replication_inputs")
    supplemental = _toml("cap_replication_support")["diagnostic"]
    settlement = _toml("cap_settlement")
    study = protocol["study"]
    size = _toml("cap_momentum")
    pipeline = _toml("djia_walk_forward")
    # Reuse the frozen settings. load_year builds both the close panel and
    # SPY series from this archive, independently of the old DJIA caches.
    market_path = "../../artifacts/cap_replication_inputs/market.csv"
    pipeline["data"]["path"] = market_path
    pipeline["benchmark"]["path"] = market_path
    pipeline["memberships"]["path"] = "../../data/raw/cap_replication/changes.csv"
    inference = _toml("djia_momentum_inference")
    diagnostics = _toml("djia_momentum_diagnostics")["study"]
    annual_starts = json.loads((CONFIG / "cap_momentum.lock.json").read_bytes())["paired_starts_sha256"]
    if (
        study["id"] != lock["study_id"] or study["parent"] != settlement["study"]["id"]
        or supplemental["parent"] != study["id"]
        or supplemental["parent_sha256"] != prepare._sha256(CONFIG / "cap_replication.toml")
        or study["first_prior_price"] != pipeline["study"]["previous_benchmark_date"]
        or study["years"] != sorted(int(y) for y in protocol["periods"])
        or study["discovery"] in study["years"]
        or protocol["replication"]["family_size"] != settlement["comparison"]["family_size"]
        or inference["study"]["metrics"] != settlement["comparison"]["metrics"]
    ):
        raise WorkflowError("Inconsistent discovery, calendar or comparison protocol.")
    indices = {"sp500": _toml("sp500_momentum")["study"], "sp400": size["sp400"], "sp600": size["sp600"]}
    return Plan(lock, protocol, sources, supplemental, pipeline, inference, indices, size["controls"],
                annual_starts, max(diagnostics["horizons"]))


def _roster_file(name: str, *dates: str) -> pd.DataFrame:
    table = read_csv_round_trip(RAW / f"{name}.csv")
    for field in dates:
        table[field] = pd.to_datetime(table[field], format="%Y-%m-%d").astype("datetime64[ns]")
    return table


def _calendar(plan: Plan, year: int, spy: pd.DataFrame) -> pd.DatetimeIndex:
    period = plan.protocol["periods"][str(year)]
    study = plan.protocol["study"]
    grid = pd.DatetimeIndex(spy.date)
    if (
        len(grid) != study["sessions"] + 1 or not grid.is_monotonic_increasing or not grid.is_unique
        or grid.hasnans or not (grid.year == year).all()
        or [grid[0], grid[1], grid[-1]] != [pd.Timestamp(period[k]) for k in ("base", "first", "last")]
        or grid[-1] >= pd.Timestamp(study["first_prior_price"])
        or not np.isfinite(spy[["price", "daily_return"]]).all().all()
        or spy.price.le(0).any() or spy.daily_return.le(-1).any()
    ):
        raise WorkflowError("Invalid or reused benchmark history.")
    return grid


def load_year(plan: Plan, year: int) -> annual.AnnualMarket:
    """Validate inputs without consuming any previous year's observations or choices."""
    if year not in plan.protocol["study"]["years"]:
        raise WorkflowError("Year outside the locked sample.")
    key = str(year)
    period, spec = plan.protocol["periods"][key], plan.sources["years"][key]
    for name, digest in plan.lock["cache"].items():
        prepare.require_file(CACHE / name, digest)
    main = read_csv_round_trip(CACHE / "market.csv", na_values=["B", "C"])
    main["date"] = pd.to_datetime(main.date, format="%Y-%m-%d").astype("datetime64[ns]")
    main = main.loc[main.date.dt.year.eq(year)]
    extra = read_csv_round_trip(CACHE / "supplements.csv")
    extra["date"] = pd.to_datetime(extra.date, format="%Y-%m-%d").astype("datetime64[ns]")
    identifiers = _roster_file("securities")
    identifiers = identifiers.loc[identifiers.year.eq(year)]
    spy_id = identifiers.loc[identifiers.role.eq("calendar"), "permno"].item()
    spy = main.loc[main.permno.eq(spy_id)].reset_index(drop=True)
    grid = _calendar(plan, year, spy)
    opening = _roster_file("opening")
    opening = opening.loc[opening.year.eq(year)]
    if not opening.schedule_filed.eq(period["schedule_filed"]).all():
        raise WorkflowError("Unexpected fund reporting date.")
    changes = _roster_file("changes", "effective_date")
    memberships = archives.effective_memberships(
        opening, changes.loc[changes.effective_date.dt.year.eq(year)], grid,
    )
    mapping = identifiers.loc[identifiers.role.isin(["index", "delivery"])].set_index("permno").symbol
    members = set(identifiers.loc[identifiers.role.eq("index"), "symbol"])
    if members != set(memberships.symbol) or not set(opening.symbol) <= set(identifiers.symbol):
        raise WorkflowError("Historical roster and security identifiers differ.")
    gaps = _roster_file("gaps", "first_missing", "through")
    gaps = gaps.loc[gaps.first_missing.dt.year.eq(year)].copy()
    exits = _roster_file("exits", "first_unquoted")
    exits = exits.loc[exits.first_unquoted.dt.year.eq(year)]
    if len(exits) != spec["events"] or not set(exits.symbol) <= members:
        raise WorkflowError("Missing historical exit terms or event outside the sample.")
    history, terms = archives.traded_levels(
        main.loc[main.permno.ne(spy_id) & main.date.ne(grid[0])], mapping, grid[1:], exits, gaps,
        extra.loc[extra.date.dt.year.eq(year)], first_quotes=spec["first_quotes"],
        supplements={k: v for k, v in plan.sources["supplements"].items() if v["first"].startswith(key)},
    )
    controls = {
        "as_of": period["opening"], "minimum_fact_date": f"{year - 1}-07-01",
        "minimum_filing_date": f"{year - 1}-08-01", "rated": spec["rated"],
    }
    classification = cap_controls.classify_opening(
        opening.drop(columns="year"), opening.set_index("symbol").index_name,
        first_decision=pd.Timestamp(period["decision"]), controls=controls,
    )
    benchmark = spy.loc[1:, ["date", "daily_return"]].rename(columns={"daily_return": "benchmark_return"})
    return annual.AnnualMarket(grid[1:], benchmark.reset_index(drop=True), memberships, history,
                               terms, gaps, classification)


def priority_paths(plan: Plan, market: annual.AnnualMarket, year: int) -> np.ndarray:
    keys = universe_controls.priority_keys(
        market.classification.index, draws=plan.controls["draws"], seed=plan.inference["simulation"]["seed"],
    )
    if hashlib.sha256(keys.tobytes()).hexdigest() != plan.lock["streams"][str(year)]["priorities"]:
        raise WorkflowError("Unexpected historical priority draws.")
    return keys


def audit_year(plan: Plan, market: annual.AnnualMarket, year: int) -> tuple:
    period = plan.protocol["periods"][str(year)]
    study, timing = plan.pipeline["study"], plan.inference["study"]
    origins = annual.common_origins(
        market.dates, period, train=study["train_periods"], maximum_horizon=plan.maximum_horizon,
        delay=timing["primary_delay"],
    )
    if len(origins) != plan.protocol["study"]["common_dates"]:
        raise WorkflowError("Incorrect number of common decisions.")
    levels = archives.outcome_levels(market.history, market.terms, market.dates)
    pools, coverage, observations = {}, [], []
    for tier, (name, settings) in enumerate(plan.indices.items()):
        data, universe = annual.prepare_pool(
            market, settings=settings, base=period["base"], lookback=max(study["values"]),
        )
        pools[name] = data, universe
        vacancies = settings["seats"] - universe.coverage.selected
        coverage.append(universe.coverage.assign(
            pool=name, vacancies=vacancies.mask(universe.coverage.date.eq(market.dates[0]), 0),
            common=universe.coverage.date.isin(origins),
        ))
        observations.append(annual.evaluate_support(
            universe, levels, origins, tier=tier, delay=timing["primary_delay"], horizon=timing["primary_horizon"],
        ))
    cohort = pd.concat(observations)
    if not cohort.index.is_unique:
        raise WorkflowError("An evaluation security is seated twice.")
    return origins, pools, pd.concat(coverage, ignore_index=True), cohort


def _fit(plan: Plan, market: annual.AnnualMarket, origins: pd.DatetimeIndex, pools: dict) -> tuple:
    calendars, scores, books = {}, [], {}
    study = plan.pipeline["study"]
    for name, (data, universe) in pools.items():
        membership = {**plan.pipeline["universe"], "required_membership_indexes": [plan.indices[name]["index"]]}
        config = parse_pipeline_config(
            {**plan.pipeline, "universe": membership}, config_path=CONFIG / "cap_replication.toml",
        )
        calendar, values, tables = annual.fit_pool(data, universe, market, config, study, origins)
        calendars[name] = calendar
        scores.append(values)
        for key, table in {**tables, "calendar": calendar}.items():
            if not table.empty:
                books.setdefault(key, []).append(table.assign(pool=name))
    return calendars, pd.concat(scores), {key: pd.concat(parts, ignore_index=True) for key, parts in books.items()}


def _folds(tables: dict, study: dict) -> pd.DataFrame:
    decisions = tables["local_decisions"]
    dates = ["fold_index", "train_start", "train_end", "test_start", "test_end"]
    folds = decisions.pivot(index=dates, columns="pool", values="selected_parameter_value").astype(int)
    anchor = tables["calendar"].query("pool == 'sp500'")
    folds = folds.reset_index()
    folds["common_dates"] = folds.fold_index.map(anchor.groupby("fold_index").common.sum())
    if (
        len(folds) != study["folds"] or folds.common_dates.sum() != study["common_dates"]
        or not folds.train_end.lt(folds.test_start).all() or not folds.train_start.is_monotonic_increasing
    ):
        raise WorkflowError("Inconsistent fold schedule across the three training pools.")
    return folds


@dataclass(frozen=True)
class AnnualFit:
    origins: pd.DatetimeIndex
    coverage: pd.DataFrame
    scored: pd.DataFrame
    books: dict[str, pd.DataFrame]


def train_year(plan: Plan, market: annual.AnnualMarket, year: int) -> AnnualFit:
    """Freeze seats, books and transported scores before any endpoint sensitivity."""
    origins, pools, coverage, cohort = audit_year(plan, market, year)
    study = plan.protocol["study"]
    calendars, fixed, books = _fit(plan, market, origins, pools)
    scored = annual.transport(
        origins, cohort, calendars, fixed, reference=plan.pipeline["study"]["fixed_reference"], folds=study["folds"],
    )
    return AnnualFit(origins, coverage, scored, books)


def evaluate_year(
    plan: Plan, market: annual.AnnualMarket, priorities: np.ndarray, fit: AnnualFit,
) -> dict[str, pd.DataFrame]:
    settings, study = plan.inference["study"], plan.protocol["study"]
    coverage, scored, books = fit.coverage, fit.scored, fit.books
    compared = annual.matched_responses(fit.origins, scored, market.classification, priorities, settings)
    daily = compared["panel_daily"]
    rolling = daily.loc[daily.rule.isin(cap_attribution.PATHS.values())]
    effects = cap_attribution.decompose(rolling, metrics=settings["metrics"])
    paths = effects["attribution_daily"]
    target = plan.protocol["replication"]
    focal = paths.loc[
        paths.metric.eq(target["metric"]) & paths.contrast.eq(target["contrast"])
    ].set_index("decision_date")[target["rule"]]
    sensitivity, missing = analysis.exposure_audit(
        scored, market.classification, priorities, focal, lower=plan.support["sensitivity_lower"],
        upper=plan.support["sensitivity_upper"],
    )
    summary = {
        "full_seats": bool(coverage.vacancies.eq(0).all()),
        "matched_complete": sensitivity["missing_matched"] == 0,
        "vacant_seat_days": coverage.vacancies.sum(),
        "common_vacancies": coverage.loc[coverage.common, "vacancies"].sum(),
        "common_seats": len(scored), **sensitivity,
    }
    return {
        **books, **compared, **effects, "fold_comparison": _folds(books, study),
        "coverage": coverage, "evaluation": scored.reset_index(), "terms": market.terms,
        "event_coverage": annual.event_coverage(market, scored, books["settlements"]),
        "support": pd.DataFrame([summary]), "missing_endpoints": missing,
    }


def analyze_year(plan: Plan, year: int) -> dict[str, pd.DataFrame]:
    market = load_year(plan, year)
    priorities = priority_paths(plan, market, year)
    return evaluate_year(plan, market, priorities, train_year(plan, market, year))


def _families(tables: dict, settings: dict) -> dict:
    daily = tables["panel_daily"]
    rolling = daily.loc[daily.rule.isin(cap_attribution.PATHS.values())]
    return {
        "": cap_attribution.paired_family(rolling, tables["attribution_daily"], metrics=settings["metrics"]),
        "parent_": cap_controls.contrast_paths(daily.loc[daily.rule.isin(settings["primary_rules"])], study=settings),
    }


def paired_analysis(plan: Plan, runs: dict[int, dict]) -> dict[str, pd.DataFrame]:
    """Reuse the parent annual streams and check separate within-year streams for the joint draw."""
    study, simulation = plan.inference["study"], plan.inference["simulation"]
    years = plan.protocol["study"]["years"]
    span = plan.protocol["study"]["common_dates"]
    if set(runs) != set(years):
        raise WorkflowError("Only the locked replication years can enter joint inference.")
    families = {}
    for year, tables in runs.items():
        if not tables["panel_daily"].decision_date.dt.year.eq(year).all():
            raise WorkflowError("A paired path crosses the annual boundary.")
        families[year] = _families(tables, study)
    sizes = {"": plan.protocol["replication"]["family_size"], "parent_": plan.controls["family_size"]}
    results = {name: [] for name in sizes}
    for block in simulation["block_lengths"]:
        starts = momentum_cap.paired_starts(span, block, simulation, {"paired_starts_sha256": plan.annual_starts})
        independent = {}
        for year in years:
            sample = analysis.joint_starts(span, block, year, simulation)
            expected = plan.lock["streams"][str(year)]["joint_starts"][str(block)]
            if hashlib.sha256(sample.tobytes()).hexdigest() != expected:
                raise WorkflowError("Joint bootstrap stream differs from the protocol.")
            independent[year] = sample
        for name, count in sizes.items():
            records = families[years[0]][name][0]
            paths = {}
            for year in years:
                columns, values = families[year][name]
                if columns != records or values.shape != (span, count):
                    raise WorkflowError("Unpaired annual tests or different contrast family.")
                paths[year] = values
                table = cap_controls.summarize_pairs(records, values, starts, block=block, inference=plan.inference)
                results[name].append(table.assign(period=str(year)))
            joint = analysis.joint_pairs(
                records, paths, independent, years=years, block=block, inference=plan.inference,
            )
            results[name].append(joint.assign(period="joint"))
    output = {}
    for name, parts in results.items():
        blocks = pd.concat(parts, ignore_index=True)
        primary = blocks.loc[blocks.block.eq(simulation["primary_block"])]
        rules = study["primary_rules"] if name else ["sp400", "sp600"]
        transported = primary.loc[primary.rule.isin(rules)]
        output[name + "paired_blocks"] = blocks
        output[name + "contrasts"] = primary
        output[name + "stability"] = pd.concat([
            cap_controls.assess_stability(rows, alpha=study["alpha"]).assign(period=period)
            for period, rows in transported.groupby("period", sort=False)
        ], ignore_index=True)
    return output


def discovery_table() -> pd.DataFrame:
    reference = json.loads((CONFIG / "cap_settlement_reference.json").read_bytes())
    source = CONFIG / "cap_replication_discovery.csv"
    prepare.require_file(source, reference["comparison_sha256"]["contrasts"])
    return read_csv_round_trip(source)


def combine(plan: Plan, runs: dict[int, dict], discovery: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Keep the previous discovery out of every estimate and resampling distribution."""
    study = plan.protocol["study"]
    years = study["years"]
    paired = paired_analysis(plan, runs)
    tables = {
        key: pd.concat([runs[y][key].assign(year=y) for y in years], ignore_index=True)
        for key in runs[years[0]]
    }
    summary = analysis.replication_status(
        paired["contrasts"], discovery, tables["support"], years=years, target=plan.protocol["replication"],
        alpha=plan.inference["study"]["alpha"],
    )
    prior = discovery.assign(period=str(study["discovery"]), sample="discovery")
    checks = paired["contrasts"].assign(sample=plan.support["panel"])
    estimates = tables["support"][["conditional", "known", "low", "high"]].copy()
    estimates.index = tables["support"].year.astype(str).rename("period")
    estimates.loc["joint"] = estimates.mean()
    tables["sensitivity"] = estimates.reset_index()
    tables["missing_endpoints"]["joint_coefficient"] = tables["missing_endpoints"].annual_coefficient / len(years)
    results = pd.concat([prior, checks], ignore_index=True)
    results = results.loc[results.rule.eq("interaction")].merge(
        summary[["metric", "contrast", "focal"]], on=["metric", "contrast"], validate="many_to_one",
    )
    return {**tables, **paired, "results": results, "replication": summary}


def result_hashes(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Cover all published tables. Round only the unused training IC as in the parent."""
    return cap_training.training_hashes(tables)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty output directory.")
    output = parser.parse_args().artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    plan = load_plan()
    reference = parse_artifact_json(REFERENCE.read_bytes())
    if (
        reference.get("lock_sha256") != prepare._sha256(prepare.LOCK)
        or reference.get("study_id") != plan.lock["study_id"]
    ):
        raise WorkflowError("Replication reference and lock differ.")
    discovery = discovery_table()
    runs = {}
    for year in plan.protocol["study"]["years"]:
        print(f"Replaying {year} with fresh candidate books and paired industry panels.", flush=True)
        runs[year] = analyze_year(plan, year)
    tables = combine(plan, runs, discovery)
    observed = result_hashes(tables)
    expected = reference["tables_sha256"]
    changed = sorted(key for key in observed.keys() | expected.keys() if observed.get(key) != expected.get(key))
    if changed:
        raise WorkflowError(f"Changed replication tables: {', '.join(changed)}.")
    report = reporting.report(tables, plan.lock["study_id"])
    modules = (
        prepare, archives, market_data, exit_claims, annual, *TRAINING_MODULES,
        annual.momentum_universe, weights, price_signals,
        momentum_cap, universe_controls, cap_controls, cap_attribution, analysis, analysis.resampling, reporting,
    )
    write_artifact_bundle(
        output, results=tables["results"], report_text=report,
        additional_tables={name: frame for name, frame in tables.items() if name != "results"},
        metadata={
            "command": "study_cap_replication", "protocol": plan.protocol, "lock": plan.lock,
            "source_specification": plan.sources, "availability_protocol": plan.support,
            "parent_settlement": _toml("cap_settlement"), "inference": plan.inference,
            "pipeline": plan.pipeline, "controls": plan.controls, "indices": plan.indices,
            "replay_reference": reference, "script_sha256": prepare._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): prepare._sha256(Path(module.__file__))
                for module in modules
            },
        },
    )
    reporting.plot(tables, output / "cap_replication.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
