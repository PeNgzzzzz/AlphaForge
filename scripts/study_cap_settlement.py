"""Refit the two interrupted capitalization panels with contractual exit settlement."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_attribution, cap_controls
from alphaforge.backtest import constraints, costs, engine, positions, schedule, settlements, validation
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError, WorkflowError
from alphaforge.data import exit_claims, load_memberships
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.research import momentum_cap, momentum_hypotheses, momentum_universe, pipeline, settled_training
from alphaforge.research.metadata import build_artifact_research_context

if __package__:
    from . import cap_settlement_report as reporting
    from . import study_cap_momentum as parent
else:
    import cap_settlement_report as reporting
    import study_cap_momentum as parent

prepare = parent.prepare
original = parent.parent.original
PROTOCOL = parent.PROTOCOL.with_name("cap_settlement.toml")
LOCK = PROTOCOL.with_suffix(".lock.json")
REFERENCE = PROTOCOL.with_name("cap_settlement_reference.json")
RAW = prepare.ROOT / "artifacts" / "cap_inputs" / "raw"


@dataclass(frozen=True)
class StudyPlan:
    protocol: dict
    lock: dict
    prior: parent.CapPlan


def _locked_spec() -> StudyPlan:
    lock = parse_artifact_json(LOCK.read_bytes())
    for path, field in (
        (PROTOCOL, "protocol_sha256"), (parent.LOCK, "parent_lock_sha256"),
        (parent.REFERENCE, "parent_reference_sha256"),
    ):
        if original._sha256(path) != lock[field]:
            raise WorkflowError(f"Unexpected settlement study dependency: {path.name}.")
    protocol = original.tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    prior = parent._locked_spec()
    if (
        protocol["study"]["id"] != lock["study_id"]
        or protocol["study"]["parent"] != prior.lock["study_id"]
        or protocol["settlement"]["terms"] != prior.protocol["study"]["exits"]
        or protocol["comparison"]["metrics"] != prior.previous.inference["study"]["metrics"]
        or protocol["comparison"]["training_paths"] != list(parent.INDICES.values())
        or protocol["study"]["refit"] != list(lock["complete_prefix"])
        or protocol["study"]["anchor"] != parent.INDICES["large"]
    ):
        raise WorkflowError("Inconsistent settlement study or reference.")
    return StudyPlan(protocol, lock, prior)


def _market(plan: StudyPlan, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the as-traded and rebased closes independently of forward labels."""
    settings = original.tomllib.loads(prepare.PRICES.read_text(encoding="utf-8"))
    tables = {}
    for name, expected in plan.prior.lock["archive_sha256"].items():
        path = RAW / f"{name}.csv"
        if not path.is_file() or original._sha256(path) != expected:
            raise WorkflowError(f"Missing or altered {path.name}. Rebuild the cap archive.")
        tables[name] = read_csv_round_trip(path)
    bars = prepare.adjusted_bars(tables, settings)
    terms = read_csv_round_trip(PROTOCOL.parent / plan.protocol["settlement"]["terms"])
    names = set.union(*prepare.pool_symbols(plan.prior.protocol).values())
    if len(terms) != plan.protocol["settlement"]["events"] or not set(terms.symbol) <= names:
        raise WorkflowError("Incomplete or unknown settlement terms.")
    levels, validated = exit_claims.validated_levels(
        bars, dates=dates, symbols=names | set(terms.successor.dropna()),
        first_quotes=settings["first_quotes"], exits=terms.assign(max_contingent=0.),
        allowed_sources=("dolt", "yahoo"),
    )
    quotes = exit_claims.indexed_quotes(levels).merge(
        levels[["symbol", "date", "close"]].rename(columns={"close": "raw_close"}),
        on=["symbol", "date"], how="left", validate="one_to_one",
    )
    return quotes, validated.reset_index(drop=True)


def _settlement_prices(terms: pd.DataFrame, quotes: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Expose each terminal ratio in dollars, including events beyond training."""
    ledger = terms.copy()
    previous = quotes.sort_values("date").groupby("symbol").tail(1).set_index("symbol")
    ledger["last_date"] = ledger.symbol.map(previous.date)
    ledger["last_close"] = ledger.symbol.map(previous.raw_close)
    receipt = pd.MultiIndex.from_frame(ledger[["successor", "first_unquoted"]])
    nominal = quotes.set_index(["symbol", "date"]).raw_close
    ledger["successor_close"] = nominal.reindex(receipt).to_numpy()
    if not ledger.successor.notna().equals(ledger.successor_close.notna()):
        raise WorkflowError("Missing as-traded successor price.")
    stock = (ledger.shares * ledger.successor_close).where(ledger.shares.ne(0), 0.)
    ledger["gross_multiplier"] = (ledger.cash + stock) / ledger.last_close
    ledger["in_training"] = ledger.first_unquoted.le(cutoff)
    return ledger


def _fold_comparison(sources: dict) -> pd.DataFrame:
    anchor = sources["large"]
    folds = anchor.decisions[["fold_index", "train_start", "train_end", "test_start", "test_end"]].copy()
    counts = anchor.calendar.groupby("fold_index").common.sum()
    folds["common_dates"] = folds.fold_index.map(counts)
    for tier, key in parent.INDICES.items():
        folds[key] = sources[tier].decisions.selected_parameter_value.astype(int)
    return folds


def _refit(
    plan: StudyPlan, sources: dict, inputs: dict, data: dict,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Reproduce the old diagnoses first, then replace only the two interrupted paths."""
    previous = parse_artifact_json(parent.REFERENCE.read_bytes())
    for tier, key in parent.INDICES.items():
        if (
            sources[tier].checks != previous[key]["checks"]
            or momentum_hypotheses.diagnostic_hashes(sources[tier]) != previous[key]["source_tables_sha256"]
        ):
            raise WorkflowError(f"Changed parent replay for {key}.")
    study, prior = plan.protocol["study"], plan.prior
    anchor = sources["large"]
    if len(anchor.decisions) != study["folds"] or anchor.calendar.common.sum() != study["common_dates"]:
        raise WorkflowError("Unexpected number of folds or decision dates.")

    dates = pd.DatetimeIndex(inputs["large"].benchmark_data.date)
    quotes, terms = _market(plan, dates)
    claims = read_csv_round_trip(prepare.derived_paths(prior.protocol)["claims"], parse_dates=["date"])
    opening = prior.previous.parent.protocol["study"]["membership_asof"]
    records, updated = {}, dict(sources)
    for tier in ("mid", "small"):
        key = parent.INDICES[tier]
        section = prior.protocol[key]
        events, settings = parent._project_roster(
            load_memberships(PROTOCOL.parent / section["memberships"]), section,
            pd.Timestamp(opening), dates[0],
        )
        config = prior.config(key)["study"]
        universe = momentum_universe.decision_universe(
            inputs[tier].dataset, events, settings=settings, opening=opening, lookback=max(config["values"]),
        )
        if len(data[tier]["local_decisions"]) != plan.lock["complete_prefix"][key]:
            raise WorkflowError("Unexpected length of the original training prefix.")
        source, tables = settled_training.evaluate_local(
            inputs[tier], universe, anchor, study=config, protocol=prior.previous.parent.diagnostics,
            quotes=quotes, terms=terms, claims=claims.loc[claims.symbol.isin(universe.quotes.columns)],
            prefix=data[tier],
        )
        _check_controls(sources[tier], source)
        updated[tier] = source
        records[tier] = {**data[tier], **tables}

    stacked = parent._stack(updated, {**data, **records})
    stacked["parent_training_audit"] = stacked.pop("training_audit")
    # All three local decisions now appear in decisions.csv.
    stacked.pop("local_decisions")
    # Compare the original labels using their original provenance column.
    if table_digest(stacked["labels"].assign(rolling_source="SP500")) != plan.lock["parent_checks_sha256"]["labels"]:
        raise WorkflowError("Forward labels changed after settlement.")
    for name in ("training_daily", "settlements", "inventory"):
        stacked[name] = pd.concat([
            rows[name].assign(index_name=parent.INDICES[tier].upper()) for tier, rows in records.items()
        ], ignore_index=True)
    cutoff = pd.Timestamp(anchor.decisions.train_end.iloc[-1])
    stacked["terms"] = _settlement_prices(terms, quotes, cutoff)
    stacked["fold_comparison"] = _fold_comparison(updated)
    _check_events(stacked, prior.previous.config["study"]["values"])
    return updated, stacked


def _check_controls(previous, current) -> None:
    for name in ("coverage_sha256", "seat_mask_sha256"):
        if previous.checks[name] != current.checks[name]:
            raise WorkflowError("Changed eligibility or index seats after settlement.")
    if not current.labels.equals(previous.labels):
        raise WorkflowError("Changed forward returns after settlement.")
    for name in ("scores", "daily"):
        before, after = getattr(previous, name), getattr(current, name)
        if not before.loc[before.rule.ne("rolling")].equals(after.loc[after.rule.ne("rolling")]):
            raise WorkflowError("Changed fixed-lookback scores or responses after settlement.")


def _check_events(tables: dict, values: list[int]) -> None:
    rows = tables["settlements"]
    terms = tables["terms"]
    active = terms.loc[terms.in_training].set_index("symbol")
    expected = pd.MultiIndex.from_product([active.index, values])
    observed = pd.MultiIndex.from_frame(rows[["symbol", "parameter_value"]])
    if (
        not observed.is_unique or not observed.sort_values().equals(expected.sort_values())
        or not rows.first_unquoted.eq(rows.date).all() or rows.post_return_weight.ne(0).any()
        or not np.allclose(rows.asset_return + 1, rows.symbol.map(active.gross_multiplier), atol=1e-12, rtol=0)
    ):
        raise WorkflowError("Incomplete event replay or incorrect terminal return.")


def _paired_analysis(plan: StudyPlan, compared: dict) -> dict[str, pd.DataFrame]:
    """Check the old 36 tests and their inputs before adding the new family."""
    inference = plan.prior.previous.inference
    settings, sim = inference["study"], inference["simulation"]
    primary_rules = settings["primary_rules"]
    daily = compared["panel_daily"]
    for name, expected in plan.lock["parent_checks_sha256"].items():
        if name == "labels":
            continue  # Validated on the unpooled cohorts in _refit.
        table = compared[name]
        if name in ("panel_daily", "control_draws"):
            table = table.loc[table.rule.isin(primary_rules)].drop(
                columns=["refit_mid", "refit_small"], errors="ignore",
            )
        if table_digest(table) != expected:
            raise WorkflowError(f"Changed parent control or test: {name}.")

    # Check the diagonal against the source diagnostics. Retain just the
    # explicit panel × training path grid, without duplicate refit columns.
    for tier, rule in cap_attribution.PATHS.items():
        local = daily.loc[daily.rule.eq("rolling"), f"refit_{tier}"]
        applied = daily.loc[daily.rule.eq(rule), f"core_{tier}"]
        if not np.allclose(local, applied, atol=1e-12, rtol=0):
            raise WorkflowError("Full-index transported lookback differs from its local replay.")
    daily = daily.drop(columns=[f"refit_{tier}" for tier in parent.INDICES])
    rolling = daily.loc[daily.rule.isin(cap_attribution.PATHS.values())]
    metrics = plan.protocol["comparison"]["metrics"]
    effects = cap_attribution.decompose(rolling, metrics=metrics)
    records, paths = cap_attribution.paired_family(rolling, effects["attribution_daily"], metrics=metrics)
    if (
        len(records) != plan.protocol["comparison"]["family_size"]
        or len(paths) != plan.protocol["study"]["common_dates"]
    ):
        raise WorkflowError("Inconsistent attribution family or calendar.")
    tests = []
    for block in sim["block_lengths"]:
        starts = momentum_cap.paired_starts(len(paths), block, sim, plan.prior.lock)
        tests.append(cap_controls.summarize_pairs(records, paths, starts, block=block, inference=inference))
    blocks = pd.concat(tests, ignore_index=True)
    primary = blocks.loc[blocks.block.eq(sim["primary_block"])]
    transported = primary.loc[primary.rule.isin(plan.protocol["study"]["refit"])]
    stability = cap_controls.assess_stability(transported, alpha=settings["alpha"])
    panels = compared["panels"]
    return {
        **compared, **effects,
        **{f"parent_{k}": compared[k] for k in ("contrasts", "paired_blocks", "stability")},
        "panels": panels.loc[~panels.panel.str.startswith("refit_")], "panel_daily": daily,
        "contrasts": primary, "stability": stability, "paired_blocks": blocks,
    }


def _comparison_hashes(tables: dict) -> dict[str, str]:
    return {name: table_digest(tables[name]) for name in (
        "panel_daily", "panels", "control_draws", "matrix", "attribution_daily", "attribution",
        "contrasts", "paired_blocks", "stability", "fold_comparison", "terms",
    )}


def _analysis(plan: StudyPlan, sources: dict, classification: pd.DataFrame) -> dict:
    controls = momentum_cap.compare_capitalizations(
        sources, classification, controls=plan.prior.protocol["controls"],
        inference=plan.prior.previous.inference, lock=plan.prior.lock,
        additional_paths={name: tier for tier, name in cap_attribution.PATHS.items() if tier != "large"},
    )
    return _paired_analysis(plan, controls)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Parent S&P 500 and DJIA Parquet snapshot if needed.")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty output directory.")
    args = parser.parse_args()
    output = args.artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    plan = _locked_spec()
    reference = parse_artifact_json(REFERENCE.read_bytes())
    if reference["lock_sha256"] != original._sha256(LOCK) or reference["study_id"] != plan.lock["study_id"]:
        raise WorkflowError("Replay reference belongs to a different settlement study.")

    prior = plan.prior
    previous, inputs, data, classification, snapshot = parent._diagnostics(prior, args.prices)
    sources, tables = _refit(plan, previous, inputs, data)
    del previous
    tables.update(parent._index_inference(prior, sources, reference))
    tables.update(_analysis(plan, sources, classification))
    observed = _comparison_hashes(tables)
    expected = reference["comparison_sha256"]
    changed = sorted(key for key in observed.keys() | expected.keys() if observed.get(key) != expected.get(key))
    if changed:
        raise WorkflowError(f"Changed settlement study tables: {', '.join(changed)}.")
    tables["input_audit"] = read_csv_round_trip(prepare.derived_paths(prior.protocol)["input_audit"])
    report = reporting.report(tables, plan.lock["study_id"])
    modules = (
        *parent.STUDY_MODULES, parent, constraints, costs, engine, positions, schedule, settlements, validation,
        pipeline, settled_training, cap_attribution, reporting,
    )
    write_artifact_bundle(
        output, results=tables.pop("results"), report_text=report,
        metadata={
            "command": "study_cap_settlement", "protocol": plan.protocol, "lock": plan.lock,
            "replay_reference": reference, "parent_study": prior.protocol, "parent_lock": prior.lock,
            "diagnostic_protocol": prior.previous.parent.diagnostics, "inference": prior.previous.inference,
            "parent_stable_gradient": parent._overall(tables["parent_stability"]),
            "transported_stable_gradient": parent._overall(tables["stability"]),
            "observed_parent_snapshot_sha256": snapshot,
            "script_sha256": original._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): original._sha256(Path(module.__file__))
                for module in modules
            },
            "research_contexts": {
                parent.INDICES[tier]: build_artifact_research_context(item.config, inputs=item)
                for tier, item in inputs.items()
            },
        },
        additional_tables=tables,
    )
    reporting.plot(tables, output / "cap_settlement.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
