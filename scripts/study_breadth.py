"""Replay the locked DJIA selection-breadth study on the original price slice."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.cli.walk_forward_breadth import BreadthStudy, run_breadth_study
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import study_multiyear as original
else:
    import study_multiyear as original

PROTOCOL = original.CONFIG.with_name("djia_breadth.toml")
LOCK = PROTOCOL.with_suffix(".lock.json")
GAP = PROTOCOL.with_name("djia_gap_reference.json")


def _locked_spec() -> tuple[dict, dict, dict]:
    lock = parse_artifact_json(LOCK.read_bytes())
    if original._sha256(PROTOCOL) != lock["protocol_sha256"]:
        raise WorkflowError("Breadth protocol differs from its lock.")
    if original._sha256(GAP) != lock["gap_reference_sha256"]:
        raise WorkflowError("Gap reference differs from the breadth lock.")
    parent = parse_artifact_json(GAP.read_bytes())
    if original._sha256(original.LOCK) != parent["study_lock_sha256"]:
        raise WorkflowError("The original study lock has changed.")
    protocol = original.tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    study = protocol["study"]
    if study["id"] != lock["study_id"] or study["parent"] != parent["study_id"]:
        raise WorkflowError("Breadth protocol and reference identifiers disagree.")
    daily = parent["daily_sha256"]
    reference = {
        "decisions_sha256": parent["decisions_sha256"],
        "permutation_sha256": lock["permutation_sha256"],
        "daily_sha256": {
            "pool_equal": daily["equal_weight"], "fixed_score": daily["fixed_20"],
            "rolling_score": daily["walk_forward"],
            **{f"{rule}_equal": digest for rule, digest in lock["equal_top_two_sha256"].items()},
        },
    }
    return protocol, lock, reference


def _report(result: BreadthStudy, study: dict, protocol: dict) -> str:
    summary = result.summary
    fixed = study["fixed_reference"]
    lines = [
        f"{protocol['study']['id']}   |   {study['test_start']} to {study['test_end']}",
        f"{len(result.decisions)} frozen winners, fixed {fixed}d, original monthly budget.",
        f"{protocol['random']['draws']:,} draws per control, seed {protocol['random']['seed']}.",
        "Weekly redraws use the same eligible pool and breadth. Persistent permutations",
        "retain the target overlap for a stable pool. Both reuse the rank weights.",
        "",
        "Equal-weight random portfolios, weekly redraws",
        "  K    Return p05    Median       p95     Volatility   Max drawdown   Turnover  Effective names",
    ]
    weekly = summary.query("weighting == 'equal' and control == 'weekly' and rule == 'fixed'")
    for row in weekly.itertuples():
        lines.append(
            f"{row.holdings:3d} {row.random_return_p05:12.2%} {row.random_return_median:9.2%} "
            f"{row.random_return_p95:9.2%} {row.random_annualized_volatility_median:13.2%} "
            f"{row.random_max_drawdown_median:14.2%} {row.random_total_turnover_median:10.2f} "
            f"{row.random_mean_effective_names_median:15.2f}"
        )
    lines += [
        "Risk, turnover and effective names are medians across books.",
        "Volatility is annualized over 252 sessions. Drawdown includes opening capital.",
    ]
    for weighting in ("equal", "score"):
        lines += [
            "", f"{weighting.capitalize()} weights   |   Full-period net returns and differences in pp",
            "  K     Rule      Return    Weekly gap   Percentile    Persistent gap   Percentile",
        ]
        part = summary.loc[summary.weighting.eq(weighting)]
        for (k, rule), rows in part.groupby(["holdings", "rule"], sort=False):
            pair = rows.set_index("control")
            left, right = pair.loc["weekly"], pair.loc["persistent"]
            lines.append(
                f"{k:3d}  {rule:>7} {left.momentum_return:+11.2%} {100*left.ranking_gap:+13.2f} "
                f"{left.return_percentile:11.1%} {100*right.ranking_gap:+17.2f} "
                f"{right.return_percentile:11.1%}"
            )
    lines += [
        "", "Gap = momentum minus the median matched control. Percentile splits ties equally.",
        "At full breadth, equal weights always match the pool. Score weights can still tilt it.",
        "These draws condition on one observed market history. Percentiles are descriptive.",
    ]
    return "\n".join(lines) + "\n"


def _plot(summary: pd.DataFrame, study: dict, path: Path) -> None:
    """Show the return spread and the risk of the same weekly random portfolios."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    subset = summary.query("weighting == 'equal' and control == 'weekly'")
    fixed = subset.loc[subset.rule.eq("fixed")].set_index("holdings").sort_index()
    rolling = subset.loc[subset.rule.eq("rolling")].set_index("holdings").loc[fixed.index]
    x = np.arange(len(fixed))
    navy, slate, teal, amber = "#173750", "#506A7D", "#087E76", "#B55923"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.7), width_ratios=[1.2, 1])
    fig.subplots_adjust(left=0.075, right=0.955, top=0.69, bottom=0.20, wspace=0.26)
    fig.text(0.045, 0.91, "Momentum versus random portfolios of the same size",
             color=navy, fontsize=17, weight="bold")
    years = f"{study['test_start'][:4]}–{study['test_end'][:4]}"
    fig.text(0.045, 0.845, f"Historical DJIA members    ·    {years}    ·    Equal weights    ·    "
             f"{fixed.draws.iloc[0]:,} weekly random paths per size    ·    Original turnover limits",
             color=slate, fontsize=10)

    left.set_title("Cumulative net return", loc="left", color=navy, fontsize=12, weight="bold", pad=27)
    left.vlines(x, fixed.random_return_p05, fixed.random_return_p95,
                lw=12, color="#D6E5EC", label="Random 5–95%")
    left.scatter(x, fixed.random_return_median, color=navy, marker="_", s=215,
                 linewidth=2.2, label="Median", zorder=3)
    left.scatter(x - 0.12, fixed.momentum_return, color=amber, s=46, zorder=4,
                 label=f"Fixed {study['fixed_reference']}d")
    left.scatter(x + 0.12, rolling.momentum_return, marker="D", color=teal, s=33, zorder=4,
                 label="Rolling")
    left.axhline(0, color="#9BB2C2", lw=0.8)
    left.margins(y=0.10)

    right.set_title("Median risk of random portfolios", loc="left", color=navy,
                    fontsize=12, weight="bold", pad=27)
    risk = [
        (-fixed.random_max_drawdown_median, "Max drawdown size", "#93485C", "D", 9),
        (fixed.random_annualized_volatility_median, "Annualized volatility", navy, "o", -16),
    ]
    for values, label, color, marker, offset in risk:
        right.plot(x, values, label=label, color=color, marker=marker, lw=2, ms=5)
        for point in (0, len(x) - 1):
            right.annotate(f"{values.iloc[point]:.1%}", (point, values.iloc[point]),
                           textcoords="offset points", xytext=(0, offset), ha="center",
                           fontsize=9, color=color, weight="bold")
    right.margins(y=0.27)
    right.yaxis.set_major_locator(MultipleLocator(0.03))
    for axis, columns in [(left, 4), (right, 2)]:
        axis.set_xlim(-0.48, len(x) - 0.52)
        axis.set_xticks(x, labels=fixed.index)
        axis.set_xlabel("Target number of stocks", color=slate, labelpad=8, fontsize=10)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", color="#DCE6EC", lw=0.75)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=9, colors=slate, pad=6)
        axis.legend(frameon=False, fontsize=9, ncol=columns, loc="lower left",
                    bbox_to_anchor=(0, 1.01), borderaxespad=0, borderpad=0,
                    handletextpad=0.3, columnspacing=0.9, labelcolor=slate)
    fig.text(0.045, 0.042, "The range describes different selections on one price history. "
             "At full breadth every equal-weight path holds the same pool.",
             fontsize=9.5, color=slate)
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
    if study["id"] != protocol["study"]["parent"] or study["fixed_reference"] != 20:
        raise WorkflowError("Unexpected parent study or fixed reference.")
    result = run_breadth_study(
        inputs, study, holdings=protocol["study"]["holdings"], **protocol["random"], reference=reference,
    )
    report = _report(result, study, protocol)
    write_artifact_bundle(
        output, results=result.summary, report_text=report,
        metadata={
            "command": "study_breadth", "protocol": protocol, "lock": lock,
            "parent_study": study, "parent_lock": parent_lock, "observed_snapshot_sha256": snapshot,
            "script_sha256": original._sha256(Path(__file__)),
            "input_script_sha256": original._sha256(Path(original.__file__)),
            "reference": reference, "checks": result.checks,
            "research_context": build_artifact_research_context(inputs.config, inputs=inputs),
        },
        additional_tables={
            "momentum": result.momentum, "draws": result.draws, "yearly": result.yearly,
            "decisions": result.decisions, "oos_daily": result.daily, "targets": result.targets,
        },
    )
    _plot(result.summary, study, output / "breadth.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
