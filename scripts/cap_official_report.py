"""Human-readable diagnostics for the paired price and total-return replays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {
    "marks": "Original closes", "both": "Dolt closes", "hbi": "Dolt, restore HBI",
    "mat": "Dolt, restore MAT", "pair": "Dolt, restore both", "stale_pair": "Original, inject both",
    "nominal": "Yahoo close", "total": "Yahoo adjusted", "cta": "Dolt + CTA prices",
    "actions": "Yahoo + action review",
}


def report(tables: dict, study_id: str) -> str:
    results = tables["results"]
    gates = tables["replication"].loc[lambda t: t.focal]
    copies = tables["prior_copies"].query("status == 'replaced'")
    vendor = tables["vendor_coverage"]
    exits = tables["exits"]
    held = exits.loc[exits.max_held.gt(0)]
    gap = tables["missing_endpoints"].query("case == 'marks'")
    reference = tables["support"].query("case == 'marks'")
    lines = [
        study_id, "", "Industry-matched small minus large spread interaction, in basis points.",
        "Both panels switch from the S&P 500 lookback path to the S&P 600 path.",
        "Rank at d, enter d+1, exit d+6. Gross Q5 minus Q1. Equal weight across years.",
        "The same three retrospective SPN marks enter every case after training.",
        "Intervals are pointwise. Holm correction uses the original family of 54 per replay.",
        "The final two cases are exploratory. All comparisons reuse the same dates.", "",
        "Case                        2018      2019     Joint       95% interval     Holm   Changed   Pool-days",
    ]
    for case, label in LABELS.items():
        frame = results.loc[results.case.eq(case)].set_index("period")
        joint = frame.loc["joint"]
        annual = frame.difference * 1e4
        lines.append(
            f"{label:25} {annual['2018']:+7.3f}   {annual['2019']:+7.3f}   {annual['joint']:+7.3f}"
            f"  [{joint.low * 1e4:+6.2f}, {joint.high * 1e4:+6.2f}]"
            f"   {joint.holm:.4f}   {int(joint.changed):3}/{int(joint.decisions)}   {int(joint.changed_pool_days):4}"
        )
    lines.extend([
        "", "Changed counts compare all pool windows to parent closes. Pool-days count only common dates.",
        "The two stand-alone injections are training-only diagnostics in injections.csv.",
        f"CTA listing-market EOD records cover {copies.listing_price.count()} of {len(copies)} admitted repeats.",
        "Consolidated and listing prices are separate. No Nasdaq official close was recovered for MAT.",
        f"Adjusted pairs {vendor.pairs.sum():,} across {vendor.rows.sum():,} input rows. "
        f"Distribution checks {len(tables['actions'])}.",
        "The vendor screens for survivors. Uncovered pairs retain the nominal history.",
        f"Exits {len(exits)}, including {len(held)} held by at least one candidate. "
        f"Form 4 records {exits.accession.count()}, complete CTA price comparisons {exits.tape_return.count()}.",
        "Per-share disclosures cannot establish individual account credits or receipt dates.",
        f"Unresolved outcomes {len(gap)}, including {gap.joint_coefficient.ne(0).sum()} with nonzero parent slope.",
        f"Vacant seat-days {reference.vacant_seat_days.sum()}, including {reference.common_vacancies.sum()} on common dates.",
        "Only observable-endpoint sensitivities are available. The 2025 discovery is excluded.",
        f"Focal replication gates passed in {gates.replicated.sum()} of {len(gates)} cases.",
    ])
    return "\n".join(lines) + "\n"


def plot(tables: dict, path: Path) -> None:
    """Align the changed windows with their joint estimates and pointwise uncertainty."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ink, grey, cool, warm = "#112D43", "#466079", "#116F72", "#B74F1E"
    cases = list(LABELS)
    results = tables["results"]
    joint = results.loc[results.period.eq("joint")].set_index("case").loc[cases]
    values = results.pivot(index="case", columns="period", values="difference").loc[cases] * 1e4
    choices = tables["decisions"].query("year == 2019 and pool == 'sp500'")
    windows = choices.pivot(index="case", columns="fold_index", values="selected_parameter_value").loc[cases, [1, 4, 9]]
    y = np.arange(len(cases))
    figure, (grid, effect) = plt.subplots(
        1, 2, figsize=(14, 7.6), gridspec_kw={"width_ratios": [1, 2.25], "wspace": .075},
    )
    figure.subplots_adjust(left=.226, right=.915, top=.765, bottom=.176)
    for axis in (grid, effect):
        axis.set_ylim(len(cases) - .5, -.5)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=ink, labelsize=11, pad=8)
        for row in y[::2]:
            axis.axhspan(row - .5, row + .5, color="#F1F5F7", zorder=-2)
        axis.axhline(7.5, color=grey, linewidth=.85, linestyle="--", zorder=3)
    grid.set_xlim(-.5, 2.5)
    grid.set_yticks(y, list(LABELS.values()))
    grid.set_xticks(range(3), ["Fold 1", "Fold 4", "Fold 9"])
    grid.xaxis.tick_top()
    for i, row in enumerate(windows.to_numpy()):
        for j, win in enumerate(row):
            changed = win != windows.iloc[0, j]
            grid.add_patch(Rectangle((j - .46, i - .43), .92, .86, color=warm if changed else "#D7EAE8", lw=0))
            grid.text(j, i, f"{win:.0f} d", ha="center", va="center", color="white" if changed else cool,
                      fontsize=11, weight="bold")
    effect.set_yticks([])
    effect.set_xlim(-26, 26)
    effect.set_xticks([-20, -10, 0, 10, 20])
    effect.grid(axis="x", color="#CCD6DA", linewidth=.65)
    effect.axvline(0, color=grey, linestyle=":", lw=1.3)
    effect.hlines(y, joint.low * 1e4, joint.high * 1e4, color="#8296A5", linewidth=1.8, zorder=2)
    for period, marker, color in [("2018", "^", cool), ("2019", "v", warm), ("joint", "o", ink)]:
        effect.scatter(values[period], y, marker=marker, color=color, s=68, zorder=4, edgecolor="white", lw=.7)
    for row, value in enumerate(values.joint):
        effect.text(1.01, row, f"{value:+.2f}", transform=effect.get_yaxis_transform(),
                    ha="left", va="center", weight="bold", color=ink, fontsize=11)
    effect.text(1.01, 1.025, "Joint", transform=effect.transAxes, color=ink, fontsize=11)
    legend = [
        Line2D([], [], color=color, marker=marker, markersize=7, linewidth=0, label=period)
        for period, marker, color in [("2018", "^", cool), ("2019", "v", warm), ("Equal-year mean", "o", ink)]
    ]
    legend.append(Line2D([], [], color="#8296A5", lw=1.8, label="Joint 95% interval"))
    effect.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, 1.002), ncol=4,
                  frameon=False, handlelength=1.4, handletextpad=.4, columnspacing=1.4, fontsize=10)
    figure.text(.045, .929, "One repeated MAT close changes three S&P 500 training windows",
                color=ink, weight="bold", fontsize=20)
    figure.text(.046, .882, "February 14, 2019   /   Restoring MAT to $16.91 reverses all three choices. "
                "Nasdaq’s official close remains unverified.", color=grey, fontsize=12)
    figure.text(.046, .821, "S&P 500 lookback", color=ink, fontsize=12, weight="bold")
    figure.text(.444, .821, "Small minus large interaction (bp)", color=ink, fontsize=12, weight="bold")
    figure.text(.046, .085, "Every case uses the same 344 ranking dates and three retrospective SPN marks. "
                "The last two rows are exploratory.", fontsize=11, color=grey)
    figure.text(.046, .049, "Gross five-session spread, 40-session blocks. All joint intervals include zero. "
                "Nine missing returns and vacant seats limit replication.", fontsize=11, color=grey)
    figure.savefig(path, dpi=155, facecolor="white")
    plt.close(figure)
