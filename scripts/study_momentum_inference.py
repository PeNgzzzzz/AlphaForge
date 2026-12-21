"""Run the locked block bootstrap and slot permutation tests on DJIA momentum."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alphaforge.analytics import resampling
from alphaforge.cli import momentum_hypotheses, momentum_inference
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import study_momentum_diagnostics as diagnostics
else:
    import study_momentum_diagnostics as diagnostics

original = diagnostics.original
PROTOCOL = original.CONFIG.with_name("djia_momentum_inference.toml")
LOCK = PROTOCOL.with_suffix(".lock.json")


def _locked_spec() -> tuple[dict, dict, dict, dict, dict]:
    lock = parse_artifact_json(LOCK.read_bytes())
    if original._sha256(PROTOCOL) != lock["protocol_sha256"]:
        raise WorkflowError("Inference protocol differs from its lock.")
    if original._sha256(diagnostics.LOCK) != lock["diagnostics_lock_sha256"]:
        raise WorkflowError("The parent diagnostics lock has changed.")
    protocol = original.tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    parent, parent_lock, reference = diagnostics._locked_spec()
    if protocol["study"]["id"] != lock["study_id"] or protocol["study"]["parent"] != parent["study"]["id"]:
        raise WorkflowError("Inference and diagnostic identifiers disagree.")
    return protocol, lock, parent, parent_lock, reference


def _report(result: momentum_inference.MomentumInference, protocol: dict) -> str:
    study, simulation = protocol["study"], protocol["simulation"]
    summary = result.summary
    focal = summary.loc[summary.primary]
    block = simulation["primary_block"]
    alpha = study["alpha"]
    lines = [
        f"{study['id']}   |   {len(summary)} distinct tests   |   {simulation['draws']:,} draws per method",
        f"{focal.origins.iloc[0]} matched decisions    /    {study['primary_horizon']}-session returns "
        "from next close    /    Gross Q5-Q1 in bp",
        f"Two-sided tests at {alpha:.0%}. Primary method uses circular {block}-session blocks and global Holm.",
        "",
        "Rule       Metric       Estimate   Pointwise 95% interval   Boot p     Holm    Perm p     Holm",
    ]
    for row in focal.itertuples():
        scale = 10000 if row.metric == "spread" else 1
        lines.append(
            f"{row.rule:10} {row.metric:10} {scale*row.observed:+10.5f}  "
            f"[{scale*row.boot_low:+10.5f}, {scale*row.boot_high:+10.5f}] "
            f"{row.boot_p:8.5f} {row.boot_holm:8.5f} {row.perm_p:8.5f} {row.perm_holm:8.5f}"
        )
    lines += [
        "", "Rejections across all unique estimates. Negative counts use the observed sign.",
        "Method            Raw   Negative    Holm   Negative    BH   Negative",
    ]
    for row in result.families.itertuples():
        lines.append(
            f"{row.method:16} {row.reject_p:4d} {row.negative_p:10d} {row.reject_holm:7d}"
            f" {row.negative_holm:10d} {row.reject_bh:5d} {row.negative_bh:10d}"
        )
    discoveries = summary[summary.boot_holm.le(alpha)]
    lines += ["", f"Global Holm rejections at the primary block length    /    {len(discoveries)}"]
    for row in discoveries.itertuples():
        trials = result.blocks[result.blocks.test_id.eq(row.test_id)]
        by_length = ", ".join(f"{s.block_length}d {s.holm:.5f}" for s in trials.itertuples())
        lines += [
            f"#{row.test_id}  {row.sample} {row.stratum}, {row.rule}, delay {row.delay}, "
            f"horizon {row.horizon}, {row.metric}, {row.origins} dates",
            f"  Adjusted p by block  {by_length}. Permutation Holm {row.perm_holm:.5f}.",
        ]
    return "\n".join(lines + [
        "",
        "The bootstrap resamples realized daily outcomes. Permutations reassign whole slot histories.",
        "The latter require exchangeable slots. BH is exploratory. Short spans can restrict block support.",
        "The observed signs were known before this follow-up. No holdings or lookbacks changed.",
    ]) + "\n"


def _plot(result: momentum_inference.MomentumInference, protocol: dict, path: Path) -> None:
    """Show marginal intervals and the number of surviving tests in the full family."""
    from matplotlib import pyplot as plt

    settings = protocol["study"]
    block = protocol["simulation"]["primary_block"]
    navy, slate, teal, amber = "#15364D", "#4A6476", "#00776F", "#B45023"
    common = result.summary.query("sample == 'common' and delay == 1")
    horizons = sorted(common.horizon.unique())
    positions = np.arange(len(horizons))
    focus = horizons.index(settings["primary_horizon"])
    fig = plt.figure(figsize=(11.7, 7.7))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.16, 1], hspace=0.49, wspace=0.26,
                            top=0.765, bottom=0.105, left=0.09, right=0.96)
    fig.text(0.045, 0.932, "How strong is the evidence for reversal?",
             fontsize=18, weight="bold", color=navy)
    fig.text(0.045, 0.886, f"Historical DJIA members   /   {common.origins.iloc[0]} matched decisions"
             f"   /   Returns from the next close   /   Pointwise 95% intervals from {block}-session blocks",
             color=slate, fontsize=10)
    for col, (metric, title, scale) in enumerate([
        ("rank_ic", "Mean daily Rank IC", 1), ("spread", "Strongest minus weakest quintile (bp)", 10000),
    ]):
        axis = fig.add_subplot(grid[0, col])
        axis.axvspan(focus - .44, focus + .44, color="#EEF3F6")
        axis.axhline(0, lw=1, color="#7791A2")
        for rule, name, marker, color, offset in [
            ("fixed_20", "Fixed 20d", "o", amber, -0.115),
            ("rolling", "Rolling winner", "D", teal, 0.115),
        ]:
            rows = common[common.rule.eq(rule) & common.metric.eq(metric)].set_index("horizon").loc[horizons]
            x = positions + offset
            axis.vlines(x, rows.boot_low * scale, rows.boot_high * scale, color=color, lw=1.9)
            axis.scatter(x, rows.observed * scale, marker=marker, color=color, label=name,
                         s=40, edgecolor="white", linewidth=.45, zorder=3)
        axis.set_title(title, loc="left", weight="bold", color=navy, fontsize=11, pad=11)
        axis.set_xticks(positions, [f"{h}d" for h in horizons])
        axis.get_xticklabels()[focus].set_fontweight("bold")
        axis.tick_params(colors=slate, labelsize=9, length=0, pad=6)
        axis.spines[:].set_visible(False)
        axis.margins(y=0.11)
        axis.set_xlim(-.51, len(horizons) - .49)
        axis.grid(axis="y", color="#DCE5EA", lw=0.7)
        axis.set_axisbelow(True)
        if col == 0:
            fig.legend(*axis.get_legend_handles_labels(), ncol=2, frameon=False, labelcolor=navy,
                       loc="upper left", bbox_to_anchor=(0.037, 0.875), fontsize=10)
    counts = fig.add_subplot(grid[1, :])
    counts.set_axis_off()
    counts.set_xlim(0, 1)
    counts.set_ylim(0, 1)
    counts.text(0, 1.05, f"Tests passing a 5% threshold across all {len(result.summary)} comparisons",
                fontsize=12, color=navy, weight="bold")
    columns = [(0, "Method"), (.49, "Raw"), (.66, "Holm"), (.82, "Negative after Holm"), (.99, "BH")]
    for x, text in columns:
        counts.text(x, .86, text, color=slate, ha="left" if x == 0 else "right", fontsize=9.5)
    for index, row in enumerate(result.families.itertuples()):
        y = .69 - index * .19
        selected = row.method == f"bootstrap_{block}"
        color = teal if selected else navy
        if selected:
            counts.axhspan(y - .096, y + .096, color="#E4F4F0")
        counts.axhline(y + .096, color="#DCE5EA", lw=.7)
        label = row.method.replace("bootstrap_", "Block bootstrap  /  ") + " days"
        if row.method == "permutation":
            label = "Persistent slot permutation"
        elif selected:
            label += "   (primary)"
        fields = [label, row.reject_p, row.reject_holm, row.negative_holm, row.reject_bh]
        for (x, _), text in zip(columns, fields, strict=True):
            counts.text(x, y, str(text), va="center", ha="right" if x else "left",
                        color=color, fontsize=10, weight="bold" if selected else "normal")
    fig.text(0.045, 0.039, "Holm adjusts the full family separately for each method. BH is exploratory. "
             "The shaded five-day horizon was fixed in the earlier study.", fontsize=9, color=slate)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Optional local Parquet snapshot.")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty output directory.")
    args = parser.parse_args()
    output = args.artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    protocol, lock, parent, parent_lock, reference = _locked_spec()
    inputs, study, study_lock, snapshot = original._frozen_inputs(args.prices)
    source = diagnostics.workflow.run_momentum_diagnostics(inputs, study, parent, reference=reference)
    result = momentum_inference.run_momentum_inference(source, protocol, reference=lock)
    report = _report(result, protocol)
    write_artifact_bundle(
        output, results=result.summary, report_text=report,
        metadata={
            "command": "study_momentum_inference", "protocol": protocol, "lock": lock,
            "diagnostic_protocol": parent, "diagnostic_lock": parent_lock,
            "parent_study": study, "parent_lock": study_lock, "observed_snapshot_sha256": snapshot,
            "script_sha256": original._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): original._sha256(Path(module.__file__))
                for module in (original, diagnostics, diagnostics.workflow, diagnostics.metrics,
                               diagnostics.momentum_panel, momentum_hypotheses, momentum_inference, resampling)
            },
            "diagnostic_checks": source.checks, "checks": result.checks,
            "research_context": build_artifact_research_context(inputs.config, inputs=inputs),
        },
        additional_tables={
            "blocks": result.blocks, "families": result.families, "aliases": result.aliases,
            "primary_draws": result.primary_draws, "slots": result.slots, "calendar": source.calendar,
        },
    )
    _plot(result, protocol, output / "momentum_inference.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
