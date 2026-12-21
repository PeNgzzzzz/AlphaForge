"""Measure the frozen DJIA momentum signals without changing portfolio or training rules."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from alphaforge.analytics import momentum_diagnostics as metrics
from alphaforge.cli import momentum_diagnostics as workflow, momentum_panel
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import study_multiyear as original
else:
    import study_multiyear as original

PROTOCOL = original.CONFIG.with_name("djia_momentum_diagnostics.toml")
LOCK = PROTOCOL.with_suffix(".lock.json")
GAP = PROTOCOL.with_name("djia_gap_reference.json")


def _locked_spec() -> tuple[dict, dict, dict]:
    lock = parse_artifact_json(LOCK.read_bytes())
    if original._sha256(PROTOCOL) != lock["protocol_sha256"]:
        raise WorkflowError("Momentum protocol differs from its lock.")
    if original._sha256(GAP) != lock["gap_reference_sha256"]:
        raise WorkflowError("Gap reference differs from the momentum lock.")
    parent = parse_artifact_json(GAP.read_bytes())
    if original._sha256(original.LOCK) != parent["study_lock_sha256"]:
        raise WorkflowError("The original study lock has changed.")
    protocol = original.tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    settings = protocol["study"]
    if settings["id"] != lock["study_id"] or settings["parent"] != parent["study_id"]:
        raise WorkflowError("Momentum protocol and reference identifiers disagree.")
    return protocol, lock, {
        "decisions_sha256": parent["decisions_sha256"],
        "weekly_ranks_sha256": lock["weekly_ranks_sha256"],
    }


def _report(result: workflow.MomentumDiagnostics, study: dict, protocol: dict) -> str:
    settings = protocol["study"]
    horizon = settings["primary_horizon"]
    fixed = f"fixed_{study['fixed_reference']}"
    main = result.summary.query("sample == 'common' and delay == 1")
    focus = main[main.rule.isin([fixed, "rolling"]) & main.horizon.eq(horizon)]
    lines = [
        f"{settings['id']}   |   {study['test_start']} to {study['test_end']}",
        f"{len(result.decisions)} frozen winners   |   {len(result.calendar):,} decisions   |   "
        f"{result.calendar.common.sum()} matched origins   |   "
        f"{(result.calendar.common & result.calendar.weekly).sum()} matched weekly origins",
        "Main returns start at the next close. Each signal ranks the lagged pool at the decision close.",
        "HAC standard errors use a Bartlett kernel and 20 trading-session lags.",
        "",
        "Mean daily Rank IC by forward horizon",
        main.pivot(index="rule", columns="horizon", values="mean_rank_ic")
            .reindex(main.rule.unique()).to_string(float_format="{:+.5f}".format),
        "",
        f"{horizon}-session gross returns in bp, Q1 weakest to Q5 strongest",
        "Rule         Rank IC     SE        Q1     Q2     Q3     Q4     Q5    Q5-Q1     SE   Rises  Strict",
    ]
    for row in focus.itertuples():
        buckets = "".join(f"{q * 10000:7.2f}" for q in [row.q1, row.q2, row.q3, row.q4, row.q5])
        lines.append(
            f"{row.rule:10} {row.mean_rank_ic:+8.5f} {row.ic_hac_se:8.5f}  {buckets}"
            f" {10000*row.spread:+8.2f} {10000*row.spread_hac_se:6.2f} "
            f" {row.adjacent_rises:4g}/4  {row.strict_monotone_rate:6.2%}"
        )
    lines += [
        "Rises count adjacent increases in group means. Strict is the share of fully increasing days.",
        "",
        "Signal age in sessions   |   One-day Rank IC and same-lookback rank persistence",
        "           Fixed IC    Rolling IC    Fixed persistence    Rolling persistence",
    ]
    for age, rows in result.decay.groupby("delay"):
        values = rows.set_index("rule")
        ic, corr = values.mean_rank_ic, values.rank_persistence
        lines.append(f"{age:4d} {ic[fixed]:+14.5f} {ic['rolling']:+13.5f} "
                     f"{corr[fixed]:+19.5f} {corr['rolling']:+21.5f}")
    lines += [
        "", f"{horizon}-session Rank IC by prior SPY trend and volatility",
        "Trend   Vol    Origins   Fixed IC    SE      Rolling IC    SE",
    ]
    states = result.regimes[result.regimes.horizon.eq(horizon)]
    for (trend, vol), rows in states.groupby(["trend", "volatility"], sort=False):
        values = rows.set_index("rule")
        ic, se = values.mean_rank_ic, values.ic_hac_se
        lines.append(
            f"{trend:7} {vol:5} {values.origins.iloc[0]:7d} {ic[fixed]:+10.5f} {se[fixed]:8.5f}"
            f" {ic['rolling']:+11.5f} {se['rolling']:8.5f}"
        )
    return "\n".join(lines + [
        "", "Overlapping outcomes are descriptive. Prices after the last completed test are excluded.",
        "Group returns omit execution, turnover and costs. These results do not alter any trading rule.",
    ]) + "\n"


def _plot(result: workflow.MomentumDiagnostics, study: dict, protocol: dict, path: Path) -> None:
    """Keep predictiveness, portfolio-free bucket returns and persistence on separate scales."""
    from matplotlib import pyplot as plt

    settings = protocol["study"]
    horizon = settings["primary_horizon"]
    horizons = settings["horizons"]
    common = result.summary.query("sample == 'common' and delay == 1")
    navy, slate = "#14364B", "#496779"
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 10.6))
    fig.subplots_adjust(top=0.83, bottom=0.105, left=0.095, right=0.96, hspace=0.66, wspace=0.28)
    (curve, groups), (stale, persistence), (states, years) = axes
    fig.text(0.055, 0.944, "Do momentum ranks predict subsequent returns?",
             weight="bold", color=navy, fontsize=18)
    fig.text(0.055, 0.909, f"Historical DJIA members    /    {study['test_start'][:4]}–"
             f"{study['test_end'][:4]}    /    {result.calendar.common.sum()} matched decisions"
             f"    /    Returns start at the next close unless age is shown", color=slate, fontsize=10)
    styles = [
        (f"fixed_{study['fixed_reference']}", f"Fixed {study['fixed_reference']}d", "#B35121", "o", -1),
        ("rolling", "Rolling winner", "#007871", "D", 1),
    ]
    for rule, label, color, marker, side in styles:
        main = common[common.rule.eq(rule)].set_index("horizon").loc[horizons]
        x = np.arange(len(horizons))
        curve.errorbar(x + side * 0.085, main.mean_rank_ic, yerr=main.ic_hac_se,
                       color=color, marker=marker, ms=4.8, capsize=3, lw=1.4, label=label)
        means = main.loc[horizon, ["q1", "q2", "q3", "q4", "q5"]].to_numpy(dtype=float)
        groups.bar(np.arange(5) + side * 0.18, 10000 * means, width=0.34, color=color)
        decay = result.decay[result.decay.rule.eq(rule)].sort_values("delay")
        stale.fill_between(decay.delay, decay.mean_rank_ic - decay.ic_hac_se,
                           decay.mean_rank_ic + decay.ic_hac_se, color=color, alpha=0.1, lw=0)
        for axis, column in [(stale, "mean_rank_ic"), (persistence, "rank_persistence")]:
            axis.plot(decay.delay, decay[column], color=color, lw=1.65, marker=marker, ms=3.1)
            axis.set_xticks(range(0, settings["max_age"] + 1, 5))
        for axis, table in [(states, result.regimes), (years, result.yearly)]:
            part = table[table.rule.eq(rule) & table.horizon.eq(horizon)]
            ticks = [
                f"{r.trend.title()} / {r.volatility}\n{r.origins} days" if axis is states
                else f"{r.year}\n{r.origins} days" for r in part.itertuples()
            ]
            valid = part.mean_rank_ic.notna()
            axis.errorbar(np.arange(len(part))[valid] + side * 0.08, part.mean_rank_ic[valid],
                          yerr=part.ic_hac_se[valid], color=color, marker=marker, ms=5.5,
                          capsize=4, lw=1.6, ls="none")
            axis.set_xticks(np.arange(len(part)), labels=ticks)
            axis.set_xlim(-0.48, len(part) - 0.52)
    curve.set_xticks(np.arange(len(horizons)), labels=[f"{h}d" for h in horizons])
    groups.set_xticks(np.arange(5), labels=["Q1 weak", "Q2", "Q3", "Q4", "Q5 strong"])
    fig.legend(*curve.get_legend_handles_labels(), ncol=2, loc="upper left",
               bbox_to_anchor=(0.047, 0.901), frameon=False, labelcolor=navy, fontsize=10)
    titles = [
        "Rank IC by forward horizon", f"Mean {horizon}-day group return (bp)",
        "Next one-day Rank IC by signal age (days)", "Rank persistence by signal age (days)",
        f"{horizon}-day Rank IC by prior SPY trend / volatility", f"{horizon}-day Rank IC by test year",
    ]
    for axis, title in zip(axes.flat, titles, strict=True):
        axis.set_title(title, loc="left", color=navy, fontsize=11, pad=12, weight="bold")
        axis.tick_params(length=0, labelsize=9, colors=slate, pad=6)
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color="#D9E4EA", lw=0.75)
        axis.axhline(0, color="#8BA3B0", lw=0.95, zorder=1)
        axis.set_axisbelow(True)
        axis.margins(y=0.12)
    fig.text(0.055, 0.035, "Whiskers and bands show ±1 HAC SE (20 lags). Group returns are gross. "
             "SPY states use the prior 20 sessions through t−1.",
             color=slate, fontsize=9.5)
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

    protocol, lock, reference = _locked_spec()
    inputs, study, parent_lock, snapshot = original._frozen_inputs(args.prices)
    result = workflow.run_momentum_diagnostics(inputs, study, protocol, reference=reference)
    report = _report(result, study, protocol)
    write_artifact_bundle(
        output, results=result.summary, report_text=report,
        metadata={
            "command": "study_momentum_diagnostics", "protocol": protocol, "lock": lock,
            "parent_study": study, "parent_lock": parent_lock, "observed_snapshot_sha256": snapshot,
            "script_sha256": original._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): original._sha256(Path(module.__file__))
                for module in (original, workflow, momentum_panel, metrics)
            },
            "checks": result.checks, "reference": reference,
            "research_context": build_artifact_research_context(inputs.config, inputs=inputs),
        },
        additional_tables={
            "calendar": result.calendar, "decisions": result.decisions, "scores": result.scores,
            "labels": result.labels, "daily": result.daily, "regimes": result.regimes,
            "yearly": result.yearly, "decay": result.decay,
        },
    )
    _plot(result, study, protocol, output / "momentum_diagnostics.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
