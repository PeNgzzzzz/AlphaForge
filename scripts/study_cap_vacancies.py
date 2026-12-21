"""Attribute historical seat shortfalls while keeping the cap-replication rules fixed."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from alphaforge.analytics import vacancy_ranks
from alphaforge.experiments.artifacts import write_artifact_bundle
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import cap_vacancy_replay as replay
    from . import cap_vacancy_report as reporting
    from . import cap_vacancy_tables as summary
else:
    import cap_vacancy_replay as replay
    import cap_vacancy_report as reporting
    import cap_vacancy_tables as summary

inputs = replay.inputs
parent = inputs.parent


def assemble(tables: dict, plan: parent.Plan) -> dict:
    return {**tables, "results": summary.estimates(plan, tables), "days": summary.affected_days(tables)}


def publish(output: Path, base: inputs.Inputs, tables: dict, reference: dict, evidence: dict) -> None:
    expected = reference["tables_sha256"]
    inputs.official.compare(tables, expected)
    report = reporting.report(tables, reference["study_id"])
    modules = (
        replay, inputs, replay.evidence, replay.evidence.verify, replay.evidence.verify.activity,
        replay.panels, replay.inference, replay.stress,
        reporting, summary, inputs.cap_vacancies, vacancy_ranks, inputs.returns, inputs.official, replay.prices,
        inputs.prepare, inputs.prepare.source, parent, parent.annual, parent.prepare, parent.archives, parent.engine,
        parent.settlements, parent.annual.settled_training, parent.annual.momentum_universe, parent.weights,
        parent.price_signals, parent.cap_training, parent.momentum_cap, parent.universe_controls, parent.cap_controls,
        parent.cap_attribution, parent.analysis, parent.analysis.resampling,
    )
    write_artifact_bundle(
        output, results=tables["results"], report_text=report,
        additional_tables={name: frame for name, frame in tables.items() if name != "results"},
        metadata={
            "command": "study_cap_vacancies", "protocol": base.spec, "lock": inputs.protocol()[0],
            "evidence": evidence, "replay_reference": reference, "price_protocol": base.prices,
            "price_checks": base.checks, "source_protocol": base.rules, "parent_protocol": base.plan.protocol,
            "parent_lock": base.plan.lock, "availability_protocol": base.plan.support,
            "inference": base.plan.inference, "indices": base.plan.indices, "controls": base.plan.controls,
            "pipeline": base.plan.pipeline, "script_sha256": parent.prepare._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): parent.prepare._sha256(Path(module.__file__))
                for module in modules
            },
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        },
    )
    inputs.official.verify_output(output, expected)
    reporting.plot(tables, output / "cap_vacancies.png")
    print(report, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    artifacts = inputs.prepare.ROOT / "artifacts"
    parser.add_argument("--official-dir", type=Path, default=artifacts / "cap_official")
    parser.add_argument("--source-dir", type=Path, default=artifacts / "cap_source_check")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty directory for the study.")
    parser.add_argument("--verify-only", action="store_true", help="Verify the saved CSV tables without replaying.")
    args = parser.parse_args()
    output = args.artifact_dir
    if not args.verify_only and output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    evidence = inputs.evidence_manifest()
    reference = inputs.verified_reference(evidence)
    if args.verify_only:
        inputs.official.verify_output(output, reference["tables_sha256"])
        print(f"Verified {len(reference['tables_sha256'])} vacancy tables.")
        return
    base = inputs.inputs(args.official_dir, args.source_dir)
    tables = assemble(replay.run(base), base.plan)
    publish(output, base, tables, reference, evidence)


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
