"""Reporting for the historical vacancy study. All ranges are conditional on the locked inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .cap_official_report import LABELS
else:
    from cap_official_report import LABELS


def report(tables: dict, study_id: str) -> str:
    cases = tables["results"]
    joint = cases.loc[cases.period.eq("joint")]
    blocked = tables["blocked"].loc[lambda rows: rows.common]
    dates = tables["days"]
    grid = tables["coverage"]
    original = joint.loc[joint.case.eq("marks")].iloc[0]
    ranks = tables["ranks"].loc[
        lambda r: r.case.eq("marks") & r.layer.eq("matched") & r.scenario.eq("priority")
    ]
    choices = tables["stress_choices"]
    lines = [
        study_id, "", "Matched small minus large, switching both groups from the 500 to the 600 lookback.",
        "Gross five-session Q5 minus Q1 spread interaction in bp. Equal years. Decisions at d, labels d+1 to d+6.",
        "Three SPN endpoint marks, nine missing outcomes. No new historical price, score, trade or fund replacement.",
        "", f"{grid.vacancies.sum()} vacant seat-days in the full calendar. "
        f"{dates.vacancies.sum()} on {len(dates)} common dates, "
        f"including {(dates.mid.gt(0) & dates.small.gt(0)).sum()} dates with both pools short.",
        f"{len(blocked)} blocked name-days on deficient decisions. {blocked.reason.eq('unquoted').sum()} unquoted, "
        f"{blocked.reason.eq('new_history').sum()} recent issues, {blocked.reason.eq('interrupted').sum()} after a halt.",
        f"{(~blocked.allocated).sum()} surplus member-days offset those absences. Hash order gives one allocation.",
        f"Of {blocked.allocated.sum()} allocated, {(blocked.allocated & blocked.rated).sum()} have opening ratings. "
        f"The equal industry quotas change on {dates.changed_quotas.gt(0).sum()} dates.",
        f"Only {dates.priority_channel.eq('exposed').sum()} of the {len(dates)} affected dates change a focal "
        "panel when the two lookbacks differ.",
        f"Across {ranks.retained.sum():,} retained name/draw/path observations, "
        f"{ranks.rank_forced.sum():,} ranks must change and {ranks.rank_possible.sum():,} can change.",
        f"{ranks.tail_forced.sum():,} must and {ranks.tail_possible.sum():,} could switch among Q5, interior and Q1.",
        "Counts include repeated observations. Individual possibilities need not hold simultaneously.",
        "", f"Original prices, observed contributions at full weights. Affected dates {original.affected_bp:+.4f} bp, "
        f"remaining dates {original.complete_bp:+.4f} bp.",
        f"Placing priority additions between the tails changes the estimate by {original.membership_delta_bp:+.4f} bp "
        f"at old quotas and a further {original.quota_delta_bp:+.4f} bp at new quotas.",
        "", "All blocked subsets with original caps and choices. Outer ranges allow unknown ranks by draw.",
        "Claim uses observable contract or trade endpoints. Free allows one shared return in [-1, +1] per name-day.",
        "Extra removes the last k real seats on the same deficient decisions, then repeats selection.",
        "", "Prices                   Observed      Claim range          Free range        p floor    Extra   Switches",
    ]
    for row in joint.itertuples():
        lines.append(
            f"{LABELS[row.case]:23}  {row.observed_bp:+7.3f}   [{row.claim_low_bp:+6.3f}, {row.claim_high_bp:+6.3f}]"
            f"    [{row.free_low_bp:+7.3f}, {row.free_high_bp:+7.3f}]    {row.p_floor:.5f}   "
            f"{row.extra_refit_bp:+7.3f}   {row.choices_changed:3}/{choices.case.eq(row.case).sum()}"
        )
    lines.extend([
        "", "The p floor bounds the raw two-sided 40-session joint p-value throughout the free range.",
        "The ranges describe missing information. Bootstrap confidence limits are reported separately.",
        f"Extra shortages involve only {tables['removed'].symbol.nunique()} distinct securities.",
        "The original support requirement still fails. These paired checks do not establish replication.",
    ])
    return "\n".join(lines) + "\n"


def plot(tables: dict, path: Path) -> None:
    """Map the affected sessions and show how the return assumption changes the bounds."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ink, muted, rule = "#172f42", "#506376", "#d8e1e8"
    mid, small, change = "#24737a", "#e5ab54", "#a43852"
    joint = tables["results"].loc[lambda rows: rows.period.eq("joint")]
    rows = tables["daily"].loc[lambda frame: frame.case.eq("marks")]
    days = tables["days"]
    switches = days.loc[days.changed_quotas.gt(0), "date"]
    fig = plt.figure(figsize=(13, 8.6), facecolor="white")
    fig.text(.06, .936, "Vacant seats and the size interaction", fontsize=22, weight="bold", color=ink)
    fig.text(.06, .896, f"{days.vacancies.sum()} vacant seat-days across {len(days)} of {len(rows)} decisions. "
             f"Filling by priority would change industry quotas on {len(switches)} dates.",
             fontsize=12, color=muted)

    def style(ax):
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.tick_params(axis="both", length=0, colors=muted, pad=7, labelsize=10)
        ax.set_axisbelow(True)

    for offset, (year, group) in enumerate(rows.groupby(rows.decision_date.dt.year)):
        ax = fig.add_axes([.065 + .473 * offset, .666, .412, .138])
        style(ax)
        sessions = np.arange(len(group))
        ax.bar(sessions, group.mid, width=.96, color=mid)
        ax.bar(sessions, group.small, bottom=group.mid, width=.96, color=small)
        selected = sessions[group.decision_date.isin(switches)]
        ax.scatter(selected, np.full(len(selected), -.3), marker="|", s=65, linewidths=2, color=change)
        ax.set(xlim=(-1, len(group)), ylim=(-.5, 4.25), yticks=range(5))
        ax.axhline(0, color=rule, lw=.9)
        ax.yaxis.grid(color=rule, lw=.65)
        months = group.decision_date.dt.month
        ticks = sessions[(~months.duplicated()) & months.mod(2).eq(1)]
        ax.set_xticks(ticks, group.decision_date.iloc[ticks].dt.strftime("%b"))
        ax.set_title(f"{year}    /    {group.mid.sum()} mid, {group.small.sum()} small",
                     color=ink, loc="left", fontsize=12, fontweight="bold", pad=9)
    fig.legend(handles=[
        Patch(color=mid, label="MidCap 400"), Patch(color=small, label="SmallCap 600"),
        Line2D([0], [0], color=change, marker="|", mew=2, ls="", markersize=10, label="Quota change"),
    ], frameon=False, loc="center", bbox_to_anchor=(.5, .596), ncol=3, labelcolor=muted)

    fig.text(.06, .53, "Joint estimate in basis points", color=ink, fontsize=16, fontweight="bold")
    fig.text(.06, .493, "Dots show observed values. Lines bound every subset of blocked names at fixed choices. "
             "The horizontal scales differ.", color=muted, fontsize=11)
    axis_labels = [LABELS[key] for key in joint.case]
    vertical = np.arange(len(joint))[::-1]
    for x, field, label, limits, ticks, color in [
        (.219, "claim", "Contract or traded endpoints", (-3.1, 2.1), [-3, -2, -1, 0, 1, 2], mid),
        (.595, "free", "Returns between −100% and +100%", (-12.6, 12.6), [-12, -6, 0, 6, 12], "#56729b"),
    ]:
        ax = fig.add_axes([x, .135, .332, .308])
        style(ax)
        ax.set(xlim=limits, ylim=(-.5, len(joint) - .5), xticks=ticks)
        ax.set_yticks(vertical, axis_labels if field == "claim" else [""] * len(joint))
        ax.set_title(label, fontsize=11, color=ink, weight="bold", pad=9)
        ax.xaxis.grid(color=rule, lw=.6)
        for i in vertical[::2]:
            ax.axhspan(i - .5, i + .5, color="#f2f6f8", zorder=-1)
        ax.axvline(0, color=ink, lw=1, alpha=.65)
        ax.hlines(vertical, joint[field + "_low_bp"], joint[field + "_high_bp"], color=color, lw=3.3)
        ax.scatter(joint.observed_bp, vertical, s=48, color=ink, edgecolor="white", lw=1, zorder=3)
    fig.text(.06, .055, f"Across the broad return ranges, every 40-session joint raw p-value is at least "
             f"{joint.p_floor.min():.5f}. The full-seat requirement still fails.", fontsize=11, color=ink)
    fig.text(.06, .025, "Five-session gross spread  ·  Small minus large  ·  600 versus 500 lookbacks  ·  "
             "Equal years  ·  The ranges describe missing data, separate from bootstrap intervals.",
             fontsize=9.6, color=muted)
    fig.savefig(path, dpi=150)
    plt.close(fig)
