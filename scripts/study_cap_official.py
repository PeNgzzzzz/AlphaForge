"""Replay the frozen size interaction with CTA, adjusted prices and dated settlement checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from alphaforge.experiments.artifacts import write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_cells
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import cap_official_evidence as evidence
    from . import cap_official_replay as replay
    from . import cap_official_report as reporting
    from . import cap_official_tables as summary
    from . import prepare_cap_official as prepare
else:
    import cap_official_evidence as evidence
    import cap_official_replay as replay
    import cap_official_report as reporting
    import cap_official_tables as summary
    import prepare_cap_official as prepare

parent = prepare.parent


def diagnostic_tables(
    market: parent.annual.AnnualMarket, sources: dict, variants: dict, annual: dict,
    spec: dict, injections: dict,
) -> dict[str, pd.DataFrame]:
    cohort = annual["marks"]["evaluation"]
    gaps = evidence.gap_marks(
        cohort.loc[cohort.outcome.isna()], market.history, sources["vendor"], sources["tape"],
    )
    parts = {"gaps": gaps}
    if not injections:
        return parts
    parts["carry"] = summary.carry_path(annual["both"], annual["mat"])
    traces = [replay.training_trace(variants[case], books, spec).assign(case=case) for case, books in annual.items()]
    traces.extend(book["trace"].assign(case=case) for case, book in injections.items())
    parts["trace"] = pd.concat(traces, ignore_index=True)
    parts["injections"] = pd.concat([
        book["local_decisions"].assign(case=case) for case, book in injections.items()
    ], ignore_index=True)
    return parts


def assemble(plan: parent.Plan, parts: list[dict], annual: list[dict], exits: pd.DataFrame) -> dict:
    """Keep source evidence outside every candidate, exposure calculation and test family."""
    tables = {key: pd.concat([part[key] for part in parts], ignore_index=True) for key in parts[0]}
    for key in dict.fromkeys(name for group in annual for name in group):
        tables[key] = pd.concat([group[key] for group in annual if key in group], ignore_index=True)
    folds = tables.pop("fold_comparison")
    tables["decisions"] = summary.decisions(tables.pop("local_decisions"), tables["candidates"], folds)
    tables["missing_endpoints"] = summary.exposure(
        tables["missing_endpoints"], tables["sensitivity"], tables["gaps"], plan.support,
    )
    held = tables["event_coverage"].groupby("symbol").held.max()
    exits = exits.assign(max_held=exits.symbol.map(held))
    if exits.max_held.isna().any() or set(held.index) != set(exits.symbol):
        raise WorkflowError("Unpaired event and settlement evidence.")
    tables["exits"] = exits
    tables["results"] = summary.results(tables, plan)
    tables["fold_effects"] = summary.fold_effects(tables["daily"], folds, tables["results"])
    return tables


def run(plan: parent.Plan, study: dict, rules: dict, checks: dict, sources: dict) -> dict:
    cases = (*replay.CASES, *replay.CHECKS)
    if (
        tuple(study["study"]["cases"]) != replay.CASES or tuple(checks["checks"]["cases"]) != replay.CHECKS
        or tuple(summary.AGAINST) != cases
    ):
        raise WorkflowError("Unexpected close or return scenarios.")
    exits = evidence.exits(sources["events"], sources["tape"])
    runs = {case: {} for case in cases}
    diagnostics = []
    for year in plan.protocol["study"]["years"]:
        market = parent.load_year(plan, year)
        variants, checks_year = replay.scenarios(plan, study, rules, checks, market, year, sources)
        annual = replay.replay_year(plan, rules, market, year, variants)
        spec = study["quotes"]
        reverse = {}
        if pd.Timestamp(spec["date"]).year == year:
            reverse = replay.reverse_books(plan, market, spec, variants["both"])
        checks_year.update(diagnostic_tables(market, sources, variants, annual, spec, reverse))
        diagnostics.append({name: table.assign(year=year) for name, table in checks_year.items()})
        for case in cases:
            runs[case][year] = annual[case]
    parts = [replay.combined(plan, case, runs[case], sources["digests"]) for case in cases]
    return assemble(plan, parts, diagnostics, exits)


def compare(tables: dict, expected: dict) -> None:
    digests = parent.result_hashes(tables)
    changed = [k for k in expected.keys() | digests.keys() if expected.get(k) != digests.get(k)]
    if changed:
        raise WorkflowError(f"Changed validation tables: {', '.join(sorted(changed))}.")


def verify_output(directory: Path, expected: dict) -> None:
    """Preserve text and leading zeros. Only the unused retrospective training IC is rounded."""
    tables = {}
    for path in directory.glob("*.csv"):
        try:
            table = read_csv_cells(path)
            if "train_mean_ic" in table:
                table["train_mean_ic"] = table.train_mean_ic.replace("", "nan").astype(float)
        except (OSError, ValueError) as error:
            raise WorkflowError(f"Invalid validation table {path.name}.") from error
        tables[path.stem] = table
    compare(tables, expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source-dir", type=Path, default=prepare.ROOT / "artifacts" / "cap_source_check")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty directory for the replay.")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing CSV bundle without replaying.")
    args = parser.parse_args()
    output = args.artifact_dir
    if not args.verify_only and output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    lock, study, rules, plan = prepare.inputs()
    manifest, checks = prepare.evidence_manifest(lock)
    reference = prepare.verified_reference(lock)
    expected = reference["tables_sha256"]
    if args.verify_only:
        verify_output(output, expected)
        print(f"Verified {len(expected)} replay tables.")
        return
    tables = run(plan, study, rules, checks, prepare.market_inputs(lock, args.source_dir))
    compare(tables, expected)
    report = reporting.report(tables, lock["study_id"])
    modules = (
        prepare, prepare.source, replay, reporting, summary, evidence, replay.cap_source_evidence,
        replay.cap_returns, replay.cap_payments, replay.cap_source_check, parent, parent.annual,
        parent.prepare, parent.archives, parent.market_data, parent.exit_claims, parent.engine,
        parent.settlements, parent.annual.pipeline, parent.annual.walk_forward, parent.annual.settled_training,
        parent.annual.momentum_universe, parent.weights, parent.price_signals, parent.cap_training,
        parent.momentum_cap, parent.universe_controls, parent.cap_controls, parent.cap_attribution,
        parent.analysis, parent.analysis.resampling,
    )
    write_artifact_bundle(
        output, results=tables["results"], report_text=report,
        additional_tables={name: frame for name, frame in tables.items() if name != "results"},
        metadata={
            "command": "study_cap_official", "protocol": study, "lock": lock, "evidence": manifest,
            "checks": checks, "replay_reference": reference, "source_protocol": rules,
            "parent_protocol": plan.protocol, "parent_lock": plan.lock, "parent_sources": plan.sources,
            "availability_protocol": plan.support, "inference": plan.inference, "indices": plan.indices,
            "controls": plan.controls, "pipeline": plan.pipeline, "script_sha256": parent.prepare._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): parent.prepare._sha256(Path(module.__file__))
                for module in modules
            },
        },
    )
    verify_output(output, expected)
    reporting.plot(tables, output / "cap_official.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
