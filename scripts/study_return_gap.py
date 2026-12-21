"""Attribute the frozen four-year return gap without refitting any counterfactual."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from alphaforge.analytics.return_gap import BUDGETS, COMPONENTS, PORTFOLIOS
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.cli.walk_forward_gap import ReturnGapStudy, run_return_gap_study
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import study_multiyear as original
else:
    import study_multiyear as original

REFERENCE = original.CONFIG.with_name("djia_gap_reference.json")
LABELS = {
    "selection_fixed_off": "Top two at equal weights",
    "weighting_fixed_off": "Score weighting",
    "budget_fixed": "Budget at fixed lookback",
    "dynamic_off": "Rolling rule without budget",
    "interaction": "Budget × rolling rule",
    "observed_gap": "Rolling minus pool",
}


def _report(result: ReturnGapStudy, study: dict) -> str:
    summary = result.summary
    full = result.effects.loc[result.effects.period.eq("full")].set_index("effect")
    net = full.net_contribution * 100
    matrix = summary.pivot(index="portfolio", columns="budget", values="cumulative_return")
    matrix = matrix.loc[list(PORTFOLIOS), list(BUDGETS)]
    table = matrix.map("{:+.2%}".format)
    table["Change (pp)"] = ((matrix.monthly - matrix.off) * 100).map("{:+.2f}".format)
    fields = ["gross_contribution", "cost_contribution", "net_contribution"]
    bridge = full.loc[[*COMPONENTS, "observed_gap"], fields].rename(index=LABELS) * 100
    bridge.columns = ["Gross", "Cost effect", "Net"]
    years = result.effects.loc[result.effects.period.ne("full")]
    annual = years.pivot(index="period", columns="effect", values="net_contribution") * 100
    annual = annual[[*COMPONENTS, "observed_gap"]]
    annual.columns = ["Selection", "Sizing", "Budget", "Rolling", "Interaction", "Gap"]
    return "\n".join([
        f"{study['id']}  |  {study['test_start']} to {study['test_end']}",
        f"{len(result.decisions)} frozen choices, fixed reference {study['fixed_reference']} days.",
        "Only the OOS monthly turnover budget changes between columns. Daily limits stay in force.",
        "",
        "Compounded net returns",
        table.rename_axis(index=None, columns=None).to_string(),
        "",
        "Return gap in percentage points. Start with fixed selection and the monthly budget off.",
        bridge.rename_axis(index=None).to_string(float_format="{:+.3f}".format),
        "Gross and signed costs use each book's prior net wealth. Sum the first five rows once.",
        "",
        "Conditional effects in percentage points",
        f"Rolling minus fixed    off {net.dynamic_off:+.3f}    monthly {net.dynamic_monthly:+.3f}",
        f"Budget vs pool       fixed {net.budget_fixed:+.3f}    rolling {net.budget_rolling:+.3f}",
        "The interaction is the difference within either row. Do not add it again.",
        "",
        "Annual contributions to the full gap in points of original OOS capital",
        annual.rename_axis(index=None).to_string(float_format="{:+.3f}".format),
        "",
        "The selection term combines momentum ranking and narrower breadth.",
        "Historical counterfactuals use the same sample and cannot establish causal effects.",
    ]) + "\n"


def _plot_gap(result: ReturnGapStudy, study: dict, path: Path) -> None:
    """Show conditional return levels alongside the additive gap components."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    returns = result.summary.pivot(index="portfolio", columns="budget", values="cumulative_return")
    effects = result.effects.loc[result.effects.period.eq("full")].set_index("effect")
    scores = effects.loc[[*COMPONENTS, "observed_gap"], "net_contribution"] * 100
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5), width_ratios=[1, 1.4])
    figure.subplots_adjust(left=0.105, right=0.96, top=0.73, bottom=0.16, wspace=0.72)
    title = "#16364C"
    figure.text(0.045, 0.91, "The effect of a monthly turnover budget",
                color=title, fontsize=16, weight="bold")
    years = f"{study['test_start'][:4]}–{study['test_end'][:4]}"
    figure.text(0.045, 0.84, f"Historical DJIA members    ·    {years}    ·    "
                "Same training decisions, daily limits and costs", color="#486581", fontsize=10)
    left.set_title("Cumulative net return", loc="left", color=title, fontsize=11, weight="bold")
    for offset, name, label, color in [
        (-0.17, "fixed_score", f"Fixed {study['fixed_reference']}d", "#B4611F"),
        (0.17, "rolling_score", "Rolling", "#0B4F6C"),
    ]:
        values = returns.loc[name, ["off", "monthly"]] * 100
        bars = left.barh([offset, 1 + offset], values, height=0.28, label=label, color=color)
        left.bar_label(bars, labels=[f"{x:+.2f}%" for x in values], padding=4, fontsize=9)
    left.set_yticks([0, 1], labels=["Budget off", "Budget on"])
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.margins(x=0.33, y=0.20)
    left.legend(frameon=False, ncol=2, loc="upper left", fontsize=9, borderaxespad=0)
    right.set_title("Rolling minus pool equal weight  ·  pp", loc="left", color=title,
                    fontsize=11, weight="bold")
    colors = ["#09816D" if x >= 0 else "#BB493F" for x in scores]
    colors[-1] = "#0B4F6C"
    bars = right.barh(range(len(scores)), scores, height=0.55, color=colors)
    right.bar_label(bars, labels=[f"{x:+.2f}" for x in scores], padding=4, fontsize=9)
    right.set_yticks(range(len(scores)), labels=[LABELS[k] for k in scores.index])
    right.axhline(len(scores) - 1.5, color="#BCCCDC", lw=0.9)
    right.margins(x=0.23)
    for axis in (left, right):
        axis.invert_yaxis()
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#D9E2EC", lw=0.7)
        axis.axvline(0, lw=0.85, color="#8399AC")
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelsize=9, colors="#334E60", pad=6)
    figure.text(0.045, 0.04, "The first five contributions sum to the gap before rounding. "
                "Selection includes both momentum ranking and concentration.",
                fontsize=9, color="#486581")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Optional local Parquet snapshot.")
    parser.add_argument(
        "--artifact-dir", type=Path, required=True, help="New or empty output directory.",
    )
    args = parser.parse_args()
    output = args.artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")

    reference = parse_artifact_json(REFERENCE.read_bytes())
    if original._sha256(original.LOCK) != reference["study_lock_sha256"]:
        raise WorkflowError("The original study lock has changed.")
    inputs, study, lock, snapshot = original._frozen_inputs(args.prices)
    if study["id"] != reference["study_id"]:
        raise WorkflowError("Gap reference belongs to a different study.")
    settings = {key: study[key] for key in (
        "parameter_name", "values", "train_periods", "test_periods",
        "selection_metric", "fixed_reference",
    )}
    result = run_return_gap_study(inputs, reference=reference, **settings)
    report = _report(result, study)
    write_artifact_bundle(
        output, results=result.summary, report_text=report,
        metadata={
            "command": "study_return_gap", "study": study, "lock": lock,
            "reference": reference, "observed_snapshot_sha256": snapshot,
            "script_sha256": original._sha256(Path(__file__)),
            "input_script_sha256": original._sha256(Path(original.__file__)),
            "decisions_sha256": result.decisions_sha256, "daily_sha256": result.daily_sha256,
            "components": list(COMPONENTS),
            "oos_overrides": {
                "off": {"turnover_budget": None},
                "pool_equal": {"weighting": "equal", "universe": "all eligible"},
                "fixed_equal": {"weighting": "equal", "lookback": study["fixed_reference"]},
                "fixed_score": {"lookback": study["fixed_reference"]},
                "rolling_equal": {"weighting": "equal"},
            },
            "research_context": build_artifact_research_context(inputs.config, inputs=inputs),
        },
        additional_tables={
            "effects": result.effects, "symbol_effects": result.symbol_effects,
            "decisions": result.decisions, "oos_daily": result.oos_daily,
            "oos_positions": result.oos_positions, "oos_trades": result.oos_trades,
        },
    )
    _plot_gap(result, study, output / "return_gap.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
