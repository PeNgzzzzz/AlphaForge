"""Validate frozen DJIA momentum on the unused 2025 gap between the two earlier datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import pandas as pd

from alphaforge.cli import momentum_holdout, momentum_inference
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.pipeline import ExperimentInputs, load_experiment_inputs
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.common.config import parse_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError
from alphaforge.data import load_memberships

if __package__:
    from . import study_momentum_inference as earlier
else:
    import study_momentum_inference as earlier

original = earlier.original
PROTOCOL = original.CONFIG.with_name("djia_momentum_holdout.toml")
LOCK = PROTOCOL.with_suffix(".lock.json")
PRIOR = PROTOCOL.with_name("djia_momentum_prior.csv")
REFERENCE = PROTOCOL.with_name("djia_momentum_holdout_reference.json")


@dataclass(frozen=True)
class HoldoutPlan:
    protocol: dict
    lock: dict
    config: dict
    diagnostics: dict
    inference: dict


def _locked_spec() -> HoldoutPlan:
    lock = parse_artifact_json(LOCK.read_bytes())
    for path, key in [
        (PROTOCOL, "protocol_sha256"), (earlier.LOCK, "inference_lock_sha256"),
        (PRIOR, "prior_comparisons_sha256"),
    ]:
        if original._sha256(path) != lock[key]:
            raise WorkflowError(f"{path.name} differs from the holdout lock.")
    inference, _, diagnostics, _, _ = earlier._locked_spec()
    parent_lock = parse_artifact_json(original.LOCK.read_bytes())
    if original._sha256(original.CONFIG) != parent_lock["config_sha256"]:
        raise WorkflowError("The original walk-forward configuration has changed.")
    parent = original.tomllib.loads(original.CONFIG.read_text(encoding="utf-8"))
    protocol = original.tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    settings = protocol["study"]
    if settings["id"] != lock["study_id"] or settings["parent"] != inference["study"]["id"]:
        raise WorkflowError("Holdout and inference identifiers disagree.")
    config = momentum_holdout.holdout_config(parent, protocol)
    return HoldoutPlan(protocol, lock, config, diagnostics, inference)


def _inputs(plan: HoldoutPlan, prices: Path | None) -> tuple[ExperimentInputs, str | None]:
    raw = plan.config
    settings, study = plan.protocol["study"], raw["study"]
    paths = {key: PROTOCOL.parent / path for key, path in plan.protocol["paths"].items()}
    expected = plan.lock["inputs_sha256"]
    for key, path in paths.items():
        if path.exists() and original._sha256(path) != expected[key]:
            raise WorkflowError(f"Holdout {key} file differs from its lock.")
    pool = load_memberships(paths["memberships"])
    if (
        pool.symbol.nunique() != study["members_per_date"] or not pool.is_member.all()
        or not pool.index_name.eq("DJIA").all()
        or not pool.effective_date.eq(pd.Timestamp(settings["membership_asof"])).all()
        or pd.Timestamp(settings["membership_asof"]) > pd.Timestamp(study["input_start"])
    ):
        raise WorkflowError("Expected the historical DJIA roster as of the locked date.")

    snapshot = None
    if prices is not None:
        snapshot = original._sha256(prices)
        tables = original._read_prices(prices, paths["memberships"], raw["benchmark"]["name"], study)
        for key, data in tables.items():
            if hashlib.sha256(data).hexdigest() != expected[key]:
                raise WorkflowError(f"Revised holdout {key} in snapshot. Use the original vintage.")
        for key, data in tables.items():
            if not paths[key].exists():
                paths[key].parent.mkdir(parents=True, exist_ok=True)
                with paths[key].open("xb") as stream:
                    stream.write(data)

    if not all(path.is_file() for path in paths.values()):
        raise WorkflowError("Missing holdout inputs. Supply --prices with the local Parquet snapshot.")
    inputs = load_experiment_inputs(parse_pipeline_config(raw, config_path=PROTOCOL))
    sources = inputs.fingerprints["data"]["sources"]
    if {key: source["sha256"] for key, source in sources.items()} != expected:
        raise WorkflowError("Loaded inputs differ from the holdout lock.")
    momentum_holdout.check_calendar(inputs, study, settings, plan.diagnostics["study"])
    return inputs, snapshot


def _report(comparison: pd.DataFrame, plan: HoldoutPlan) -> str:
    study = plan.protocol["study"]
    rules = plan.config["study"]
    primary = comparison[comparison.primary]
    lines = [
        f"{study['id']}   |   {rules['test_start']} to {rules['test_end']}   |   "
        f"{study['folds']} folds   |   {study['common_origins']} matched decisions",
        f"{primary.negative_repeat.sum()}/4 primary signs remain negative. "
        f"{primary.negative_supported.sum()}/4 also pass the two-sided 40-session bootstrap Holm test.",
        "Matched next-close means. Spreads are gross basis points. Intervals are pointwise.",
        "",
        "Role       Rule       Days  Metric          Prior    Holdout       95% interval       Holm    Perm Holm",
    ]
    for row in comparison[comparison.role.ne("context")].itertuples():
        scale = 10000 if row.metric == "spread" else 1
        lines.append(
            f"{row.role:10} {row.rule:10} {row.horizon:4}  {row.metric:9} "
            f"{scale*row.observed_prior:+10.5f} {scale*row.observed:+10.5f} "
            f"[{scale*row.boot_low:+10.5f}, {scale*row.boot_high:+10.5f}] "
            f"{row.boot_holm:8.5f} {row.perm_holm:10.5f}"
        )
    lines += [
        "", f"Holm covers all {study['family_size']} distinct holdout tests per method.",
        "Prior estimates are for comparison only. Overlapping forward returns limit precision.",
    ]
    return "\n".join(lines) + "\n"


def _plot(comparison: pd.DataFrame, path: Path) -> None:
    """Pair original and holdout means on the same scale within each metric."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    navy, slate, teal = "#15364D", "#4A6476", "#00776F"
    primary = comparison.loc[comparison.primary].set_index(["rule", "metric"])
    secondary = comparison.loc[comparison.role.eq("secondary")].set_index("metric")
    first = primary.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.65))
    fig.subplots_adjust(left=.152, right=.885, top=.638, bottom=.325, wspace=.53)
    fig.text(.045, .902, "Did the negative five-day relationship persist in 2025?",
             color=navy, size=18, weight="bold")
    fig.text(.045, .835, "Historical DJIA members   /   Five sessions from the next close   /   "
             "Pointwise 95% bootstrap intervals from 40-session blocks", size=10, color=slate)
    periods = [
        ("_prior", .195, "o", slate, f"2021–2024    {first.origins_prior} matched decisions"),
        ("", -.195, "D", teal, f"2025 holdout    {first.origins} matched decisions"),
    ]
    handles = [Line2D([], [], marker=m, color=c, ls="none", label=s) for _, _, m, c, s in periods]
    fig.legend(handles=handles, bbox_to_anchor=(.035, .803), loc="upper left",
               frameon=False, ncol=2, labelcolor=navy, fontsize=10, handletextpad=.45)
    for ax, metric, title, scale in [
        (axes[0], "rank_ic", "Mean daily Rank IC", 1),
        (axes[1], "spread", "Strongest minus weakest quintile (bp)", 10000),
    ]:
        ax.set_title(title, loc="left", pad=13, weight="bold", color=navy, fontsize=11)
        ax.axvline(0, color="#809BAA", linewidth=1.1)
        ax.axhline(.5, color="#DBE4E9", linewidth=.8)
        for rule, y in [("fixed_20", 1), ("rolling", 0)]:
            row = primary.loc[(rule, metric)]
            for suffix, delta, marker, color, _ in periods:
                mean = row["observed" + suffix] * scale
                bounds = [row[key + suffix] * scale for key in ("boot_low", "boot_high")]
                ax.hlines(y + delta, *bounds, colors=color, linewidth=2)
                ax.plot(mean, y + delta, marker=marker, ms=7, color=color, markeredgecolor="white")
                value = f"{mean:+.5f}" if metric == "rank_ic" else f"{mean:+.2f}"
                ax.text(1.04, y + delta, value, transform=ax.get_yaxis_transform(),
                        va="center", color=color, weight="bold" if not suffix else "normal", size=10)
        ax.set_yticks([1, 0], ["Fixed 20d", "Rolling"] if ax is axes[0] else ["", ""])
        ax.set_ylim(-.48, 1.48)
        ax.locator_params(axis="x", nbins=5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9, colors=slate, labelsize=9.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4EBEF", lw=.7)
    fig.text(.045, .173, f"Negative again    {primary.negative_repeat.sum()} of 4"
             f"          /          Negative with support after Holm correction at 5%    "
             f"{primary.negative_supported.sum()} of 4",
             color=navy, weight="bold", size=11)
    ic, gap = secondary.loc["rank_ic"], secondary.loc["spread"]
    fig.text(.045, .085, f"Secondary check, rolling 20-session outcomes     /     "
             f"Rank IC   {ic.observed_prior:+.5f} → {ic.observed:+.5f}     /     "
             f"Gross spread   {gap.observed_prior*10000:+.2f} → {gap.observed*10000:+.2f} bp",
             color=slate, size=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Local Parquet snapshot for preparing the locked slice.")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty output directory.")
    args = parser.parse_args()
    output = args.artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    plan = _locked_spec()
    settings = plan.protocol["study"]
    # These checks were recorded after deriving the new diagnostics. They
    # protect replays separately from the pre-outcome sample and rule lock.
    reference = parse_artifact_json(REFERENCE.read_bytes())
    if reference["holdout_lock_sha256"] != original._sha256(LOCK) or reference["study_id"] != settings["id"]:
        raise WorkflowError("Replay reference belongs to a different holdout lock.")
    inputs, snapshot = _inputs(plan, args.prices)
    diagnostics = earlier.diagnostics
    source = diagnostics.workflow.run_momentum_diagnostics(
        inputs, plan.config["study"], plan.diagnostics, reference=reference,
    )
    # The only change to the inference plan is the number of distinct date sets.
    study = {**plan.inference["study"], "family_size": settings["family_size"]}
    result = momentum_inference.run_momentum_inference(
        source, {**plan.inference, "study": study},
        reference={**plan.lock, "source_tables_sha256": reference["source_tables_sha256"]},
    )
    comparison = momentum_holdout.compare_periods(
        result.summary, read_csv_round_trip(PRIOR), settings, plan.inference["study"],
    )
    report = _report(comparison, plan)
    write_artifact_bundle(
        output, results=result.summary, report_text=report,
        metadata={
            "command": "study_momentum_holdout", "protocol": plan.protocol, "lock": plan.lock,
            "replay_reference": reference, "study": {**plan.config["study"], "id": settings["id"]},
            "parent_study_id": plan.config["study"]["id"],
            "diagnostic_protocol": plan.diagnostics, "parent_inference": plan.inference,
            "observed_snapshot_sha256": snapshot, "script_sha256": original._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): original._sha256(Path(module.__file__))
                for module in (original, diagnostics, earlier, diagnostics.workflow, diagnostics.metrics,
                               diagnostics.momentum_panel, earlier.momentum_hypotheses, earlier.resampling,
                               momentum_inference, momentum_holdout)
            },
            "diagnostic_checks": source.checks, "checks": result.checks,
            "research_context": build_artifact_research_context(inputs.config, inputs=inputs),
        },
        additional_tables={
            "comparison": comparison, "blocks": result.blocks, "families": result.families,
            "aliases": result.aliases, "primary_draws": result.primary_draws, "slots": result.slots,
            "decisions": source.decisions, "calendar": source.calendar, "scores": source.scores,
            "labels": source.labels, "daily": source.daily, "diagnostics": source.summary,
            "regimes": source.regimes, "yearly": source.yearly, "decay": source.decay,
        },
    )
    _plot(comparison, output / "momentum_holdout.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
