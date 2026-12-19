"""Compact matched-gap tables and paired uncertainty for the settlement study."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PAIRS = {
    "index_mid_minus_large": "Mid 400 − 500",
    "index_small_minus_mid": "Small 600 − Mid 400",
    "index_small_minus_large": "Small 600 − 500",
}


def report(tables: dict, study_id: str) -> str:
    folds = tables["fold_comparison"]
    events = tables["settlements"]
    tests = tables["contrasts"]
    lines = [
        f"{study_id}   |   {folds.common_dates.sum()} paired decisions in 2025",
        f"{len(events)} event rows across six candidate books. "
        f"{events.executed_weight.ne(0).sum()} nonzero positions, "
        f"{events.stock_delivered_weight.gt(0).sum()} stock deliveries.",
        f"Unfinished plans cancelled = {events.cancelled_plan_periods.gt(0).sum()}. "
        f"Late nonzero signals = {events.cancelled_signal_count.sum()}.",
        "", "Rolling lookbacks by training index",
        "           Folds    5d   10d   20d    Different from 500    Different common dates",
    ]
    for name in ("sp500", "sp400", "sp600"):
        values = folds[name]
        changed = values.ne(folds.sp500)
        lines.append(
            f"{name.upper():9} {len(values):6}" + "".join(f"{values.eq(k).sum():6}" for k in (5, 10, 20))
            + f"{changed.sum():22}{folds.loc[changed, 'common_dates'].sum():26}"
        )
    lines += [
        "", "Industry-matched means. Q5 minus Q1 is gross, in bp over five sessions from the next close.",
        "Metric       Evaluated on   Trained on 500   Trained on 400   Trained on 600",
    ]
    for (metric, panel), rows in tables["matrix"].groupby(["metric", "panel"], sort=False):
        values = rows.set_index("training")["mean"] * (10000 if metric == "spread" else 1)
        lines.append(f"{metric:13}{panel:11}" + "".join(f"{values[t]:17.5f}" for t in ("large", "mid", "small")))
    lines += [
        "", "Smaller minus larger. Common gap + reselection = local gap.",
        "Interaction measures how much the matched gap changes between the two training paths.",
        "Metric       Pair                       Common     Reselection       Local    Interaction",
    ]
    for row in tables["attribution"].itertuples():
        scale = 10000 if row.metric == "spread" else 1
        lines.append(
            f"{row.metric:13}{PAIRS[row.contrast]:22}{row.common_gap * scale:+11.5f}"
            f"{row.reselection * scale:+16.5f}{row.local_gap * scale:+12.5f}{row.interaction * scale:+15.5f}"
        )
    lines += [
        "", f"Stable endpoints under the two new shared lookbacks = {tables['stability'].stable.sum()}/4. "
        f"Parent endpoints = {tables['parent_stability'].stable.sum()}/4.",
        "Paired two-sided tests. Holm at 5% within each block length.",
    ]
    for block, group in tables["paired_blocks"].groupby("block"):
        lines.append(f"{block} sessions   {group.holm.le(.05).sum()}/{len(group)} pass")
    lines.append("Primary 40-session rejections")
    for row in tests.loc[tests.holm.le(.05)].itertuples():
        lines.append(f"{row.rule}   {row.metric}   {row.contrast}   Holm p = {row.holm:.5f}")
    lines += [
        "", "See contrasts.csv for all primary tests and paired_blocks.csv for sensitivity.",
        "The 36 original comparisons and each index's 544 hypotheses remain separate.",
        "Inference conditions on realized lookbacks. The same dates were used in the earlier study.",
    ]
    return "\n".join(lines) + "\n"


def plot(tables: dict, path: Path) -> None:
    """Display the same 500 anchor, net reselection, local result and interaction for every pair."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    navy, slate, teal, ochre = "#102F45", "#476275", "#00756F", "#AD5017"
    rows = [
        ("rolling", "Shared 500 path", slate),
        ("reselection", "Reselection", ochre),
        ("local_gap", "Local paths", teal),
        ("interaction", "Interaction", "#6449A0"),
    ]
    anchor = tables["parent_contrasts"]
    anchor = anchor.loc[anchor.rule.eq("rolling")]
    tests = tables["contrasts"]
    combined = pd.concat([anchor, tests]).set_index(["metric", "contrast", "rule"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.6))
    fig.subplots_adjust(left=.228, right=.902, bottom=.164, top=.804, wspace=.40)
    fig.text(.042, .927, "How much does retraining change the size gap?", color=navy, size=21, weight="bold")
    fig.text(.042, .876, f"{tests.origins.iloc[0]} decisions in 2025     /     Equal industry mix and breadth"
             "     /     Five sessions from the next close", color=slate, size=11)
    for ax, (metric, label, scale) in zip(axes, [
        ("rank_ic", "Mean Rank IC difference", 1),
        ("spread", "Gross Q5 − Q1 difference (bp)", 10000),
    ], strict=True):
        ax.set_title(label, color=navy, fontsize=11.5, weight="bold", pad=10, loc="left")
        ax.set_ylim(-.65, 14.65)
        ax.axvline(0, color="#7693A5", lw=1)
        for i, (pair, title) in enumerate(PAIRS.items()):
            y = 14.1 - 5.14 * i
            ax.axhline(y, color="#D5E2E9", lw=1.1)
            if ax is axes[0]:
                ax.text(-.625, y, title, transform=ax.get_yaxis_transform(), va="center",
                        color=navy, size=10.8, weight="bold")
            for j, (rule, caption, color) in enumerate(rows):
                height = y - j - 1
                if ax is axes[0]:
                    ax.text(-.053, height, caption, transform=ax.get_yaxis_transform(), ha="right",
                            va="center", color=color, size=10.2)
                row = combined.loc[metric, pair, rule]
                ax.plot([row.low * scale, row.high * scale], [height, height], color=color, lw=2)
                ax.plot(row.difference * scale, height, "o", color=color, ms=7.5, mec="white", mew=.9)
                number = f"{row.difference:+.4f}" if scale == 1 else f"{row.difference * scale:+.2f}"
                ax.text(1.257, height, number + (" *" if row.holm <= .05 else "  "),
                        transform=ax.get_yaxis_transform(), va="center", ha="right",
                        family="monospace", color=color, size=10)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=slate, length=0, pad=5, labelsize=9.5)
        ax.grid(axis="x", color="#E1EBF0", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.042, .081, "Shared gap + reselection = local gap. Interaction compares the two gaps obtained"
             " by applying each path to both pools.", size=10, color=navy)
    fig.text(.042, .039, "Bars show pointwise 95% intervals from paired 40-session blocks."
             "   * Holm p ≤ 0.05 in the relevant family. Only matched index pairs are shown.",
             size=9.5, color=slate)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
