"""Cross historical seat vacancies with missing five-session returns at frozen lookbacks."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from alphaforge.analytics import vacancy_ranks
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import cap_joint_gap_panels as panels
    from . import cap_joint_gap_report as reporting
    from . import cap_joint_gap_tables as summary
else:
    import cap_joint_gap_panels as panels
    import cap_joint_gap_report as reporting
    import cap_joint_gap_tables as summary

replay = panels.replay
inputs = replay.inputs
parent = replay.parent
LOCK = parent.CONFIG / "cap_joint_gaps.lock.json"
REFERENCE = parent.CONFIG / "cap_joint_gaps_reference.json"
TABLES = {"results", "endpoints", "overlap", "daily", "bounds", "contrasts", "days"}


def protocol() -> tuple[dict, dict, dict]:
    lock = parse_artifact_json(LOCK.read_bytes())
    files = {"cap_joint_gaps.toml", inputs.LOCK.name, inputs.EVIDENCE.name, inputs.REFERENCE.name}
    if set(lock["files"]) != files:
        raise WorkflowError("Incomplete joint-gap protocol lineage.")
    for name, digest in lock["files"].items():
        parent.prepare.require_file(parent.CONFIG / name, digest)
    spec = parent._toml("cap_joint_gaps")
    previous = inputs.verified_reference(inputs.evidence_manifest())
    old = parent._toml("cap_vacancies")
    simulation = parent._toml("djia_momentum_inference")["simulation"]
    if (
        lock["study_id"] != spec["study"]["id"] or previous["study_id"] != spec["study"]["parent"]
        or tuple(spec["study"]["cases"]) != inputs.CASES
        or spec["comparison"]["cells"] != ["observed", "vacancies", "endpoints", "combined"]
        or any(spec["comparison"][field] != old["limits"][field] for field in ("scenarios", "values"))
        or spec["inference"]["blocks"] != simulation["block_lengths"]
        or spec["inference"]["primary"] != simulation["primary_block"]
    ):
        raise WorkflowError("The joint-gap design differs from the locked comparisons.")
    return lock, spec, previous


def verified_reference(lock: dict) -> dict:
    reference = parse_artifact_json(REFERENCE.read_bytes())
    parent.prepare.require_file(LOCK, reference["lock_sha256"])
    if reference["study_id"] != lock["study_id"] or set(reference["tables_sha256"]) != TABLES:
        raise WorkflowError("Incomplete or incompatible joint-gap result reference.")
    return reference


def _prior_tables(vacancy_dir: Path, official_dir: Path) -> dict:
    tables = {}
    for name in ("options", "effects", "proxy", "daily", "bounds"):
        dates = None if name == "bounds" else ["decision_date" if name == "daily" else "date"]
        tables[name] = read_csv_round_trip(vacancy_dir / f"{name}.csv", parse_dates=dates, na_filter=False)
    tables["missing_endpoints"] = read_csv_round_trip(
        official_dir / "missing_endpoints.csv", parse_dates=["decision_date", "entry_date", "end_date"],
    )
    tables["sensitivity"] = read_csv_round_trip(official_dir / "sensitivity.csv")
    return tables


def run(base: inputs.Inputs, spec: dict, prior: dict) -> dict:
    plan = base.plan
    years = {year: replay.reconstruct(base, year) for year in plan.protocol["study"]["years"]}
    replay.inventory(base, years)
    dates = pd.DatetimeIndex(np.concatenate([run.origins.to_numpy() for run in years.values()]))
    summary.check_support(prior["daily"], prior["missing_endpoints"], prior["options"], dates, spec)
    # Price controls are stored case-first, seat controls year-first.
    fields = ["fold_index", "interaction"]
    seats = prior["daily"].set_index(summary.KEYS)[fields].sort_index()
    prices = base.daily.set_index(summary.KEYS)[fields].sort_index()
    if not seats.equals(prices):
        raise WorkflowError("Original price and vacancy paths are not aligned.")
    print("Verified all original evaluations. Rebuilding endpoint matches and the shared date.", flush=True)
    endpoints, overlap = panels.audit(plan, years, prior, spec["coverage"])
    daily = summary.daily_cells(prior["daily"], endpoints, overlap, plan.support, spec["comparison"])
    print("Computing paired annual and joint bounds.", flush=True)
    bounds = summary.inference_bounds(plan, daily, spec["comparison"])
    contrasts = summary.contrasts(plan, daily, overlap, bounds, prior)
    # A compact primary-case extract allows a calendar and bootstrap check without market caches.
    columns = [c for c in daily if not c.startswith(("vacancy_", "combined_")) or "_any_" in c]
    days = daily.loc[daily.case.eq("marks"), columns]
    return {
        "endpoints": endpoints, "overlap": overlap, "daily": daily, "bounds": bounds,
        "contrasts": contrasts, "results": summary.estimates(daily, contrasts), "days": days,
    }


def publish(output: Path, base: inputs.Inputs, spec: dict, lock: dict, reference: dict, tables: dict) -> None:
    inputs.official.compare(tables, reference["tables_sha256"])
    report = reporting.report(tables, lock["study_id"])
    modules = (
        panels, panels.joint_gaps, vacancy_ranks, panels.cap_replication, panels.cap_controls, summary, reporting,
        replay, replay.panels, replay.inference, replay.prices, inputs, inputs.cap_vacancies, inputs.returns,
        inputs.prepare, inputs.official, inputs.prepare.source, parent, parent.prepare, parent.archives, parent.annual,
        parent.annual.momentum_universe, parent.cap_training, parent.momentum_cap, parent.universe_controls,
        parent.analysis.resampling,
    )
    write_artifact_bundle(
        output, results=tables["results"], report_text=report,
        additional_tables={key: rows for key, rows in tables.items() if key != "results"},
        metadata={
            "command": "study_cap_joint_gaps", "protocol": spec, "lock": lock, "replay_reference": reference,
            "vacancy_protocol": base.spec, "price_protocol": base.prices, "source_protocol": base.rules,
            "parent_protocol": base.plan.protocol, "parent_lock": base.plan.lock,
            "availability_protocol": base.plan.support, "inference": base.plan.inference,
            "indices": base.plan.indices, "controls": base.plan.controls, "pipeline": base.plan.pipeline,
            "script_sha256": parent.prepare._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): parent.prepare._sha256(Path(module.__file__))
                for module in modules
            },
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        },
    )
    inputs.official.verify_output(output, reference["tables_sha256"])
    reporting.plot(tables, output / "cap_joint_gaps.png")
    print(report, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    artifacts = inputs.prepare.ROOT / "artifacts"
    parser.add_argument("--vacancy-dir", type=Path, default=artifacts / "cap_vacancies")
    parser.add_argument("--official-dir", type=Path, default=artifacts / "cap_official")
    parser.add_argument("--source-dir", type=Path, default=artifacts / "cap_source_check")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty result directory.")
    parser.add_argument("--verify-only", action="store_true", help="Check all seven saved CSVs without market data.")
    args = parser.parse_args()
    output = args.artifact_dir
    if not args.verify_only and output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    lock, spec, previous = protocol()
    reference = verified_reference(lock)
    if args.verify_only:
        inputs.official.verify_output(output, reference["tables_sha256"])
        print(f"Verified {len(TABLES)} joint-gap tables.")
        return
    inputs.official.verify_output(args.vacancy_dir, previous["tables_sha256"])
    base = inputs.inputs(args.official_dir, args.source_dir)
    tables = run(base, spec, _prior_tables(args.vacancy_dir, args.official_dir))
    publish(output, base, spec, lock, reference, tables)


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
