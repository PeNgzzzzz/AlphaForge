"""Show the 2025 discovery separately from conditional evidence on the two earlier years."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def report(tables: dict[str, pd.DataFrame], study_id: str) -> str:
    target = tables["replication"].loc[lambda rows: rows.focal].iloc[0]
    focus = tables["results"].loc[lambda rows: rows.focal]
    status = "available" if target.formal_available else "unavailable"
    lines = [
        f"{study_id}   |   Formal replication {status}",
        "Target = change in the industry-matched 600 minus 500 gap when training moves from 500 to 600.",
        "Gross Q5 minus Q1 in basis points from close d+1 to d+6. The 2025 discovery stays separate.",
        "Both historical years retain every decision date and condition on observable endpoints.",
        "", "Support before evaluation",
        "Year    Seats on common dates    Vacancies (all / common)    Missing    Missing in matching    Full seats",
    ]
    for row in tables["support"].itertuples():
        lines.append(
            f"{row.year}{row.common_seats:25,}{row.vacant_seat_days:16} / {row.common_vacancies:<8}"
            f"{row.missing:11}{row.missing_matched:23}    {row.full_seats!s:>10}"
        )
    lines += [
        "", "Forty-session circular blocks. The intervals are pointwise. Holm adjusts all 54 tests per period.",
        "Period        Dates      Change           95% interval        Raw p      Holm p     First half    Second half",
    ]
    for row in focus.itertuples():
        lines.append(
            f"{row.period:9}{row.origins:10}{row.difference * 1e4:+12.4f}"
            f"   [{row.low * 1e4:+9.4f}, {row.high * 1e4:+9.4f}]{row.p:12.5f}{row.holm:12.5f}"
            f"{row.first_half * 1e4:+15.4f}{row.second_half * 1e4:+15.4f}"
        )
    lines += [
        f"Direction repeated in both years = {target.direction_repeated}. "
        f"Both years and joint Holm pass = {target.all_holm_pass}.",
        f"Stable replication established = {target.replicated}. Joint means weight the two earlier years equally.",
        "", "Matched small minus large spread (bp)",
        "Year     Shared 500     Reselection     Local paths     Shared 600     Interaction",
    ]
    targets = tables["attribution"].query("metric == 'spread' and contrast == 'index_small_minus_large'")
    for row in targets.itertuples():
        lines.append(
            f"{row.year}{row.common_gap * 1e4:+15.4f}{row.reselection * 1e4:+16.4f}"
            f"{row.local_gap * 1e4:+16.4f}{row.size_at_smaller * 1e4:+15.4f}{row.interaction * 1e4:+16.4f}"
        )
    lines += [
        "", "Original matched draws with vacancies. Sensitivity to each unmarked return in [-100%, +100%].",
        "These are illustrative limits. A stock can gain more than 100%. No returns were filled.",
        "Period     Conditional (bp)     Known part (bp)     Sensitivity range (bp)",
    ]
    for row in tables["sensitivity"].itertuples():
        lines.append(
            f"{row.period:9}{row.conditional * 1e4:+18.4f}{row.known * 1e4:+20.4f}"
            f"      [{row.low * 1e4:+8.4f}, {row.high * 1e4:+8.4f}]"
        )
    lines += [
        "", "Independent net-return training",
        "Year    Pool   Folds     5d    10d    20d    Folds differing from 500    Common dates differing",
    ]
    for year, rows in tables["fold_comparison"].groupby("year"):
        for name in ("sp500", "sp400", "sp600"):
            changed = rows[name].ne(rows.sp500)
            lines.append(
                f"{year}   {name.upper():>5}{len(rows):8}" + "".join(f"{rows[name].eq(k).sum():7}" for k in (5, 10, 20))
                + f"{changed.sum():28}{rows.loc[changed, 'common_dates'].sum():26}"
            )
    events = tables["event_coverage"]
    lines += [
        "", f"{len(events)} contractual exits, {events.candidate_rows.gt(0).sum()} within training, "
        f"{events.candidate_rows.sum()} candidate event rows.",
        f"{events.held.sum()} nonzero holdings, {events.delivered.sum()} stock deliveries, "
        f"{events.cancelled_plans.sum()} cancelled plans, {events.late_signals.sum()} late signals.",
        f"{events.end_claims.sum()} observations end on a claim, including {events.entry_claims.sum()} "
        "starting on a claim.",
        f"{len(tables['gap_checks'])} gap checks with zero exposure, pending targets and unfinished plans.",
        "", "Holm rejections by block length. The original 36 controls stay in a separate family.",
    ]
    for (period, block), rows in tables["paired_blocks"].groupby(["period", "block"]):
        previous = tables["parent_paired_blocks"]
        parent = previous.loc[previous.period.eq(period) & previous.block.eq(block)]
        lines.append(
            f"{period:7}  {block} sessions   {rows.holm.le(.05).sum()}/{len(rows)} new"
            f"    {parent.holm.le(.05).sum()}/{len(parent)} controls"
        )
    lines += [
        "", "See results.csv for all six interactions and replication.csv for the separate evidence gates.",
        "Estimates condition on historical choices, matched coverage and these specific years.",
    ]
    return "\n".join(lines) + "\n"


def plot(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Show estimates and uncertainty above a direct comparison of the two training paths."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ink, muted, grid = "#132f43", "#486376", "#d7e2e7"
    teal, blue, gold = "#006e67", "#2e638d", "#a45a22"
    focus = tables["results"].loc[lambda rows: rows.focal].set_index("period")
    rows = tables["attribution"].query("metric == 'spread' and contrast == 'index_small_minus_large'")
    new = rows.set_index("year")[["size_at_larger", "size_at_smaller", "interaction"]] * 1e4
    new.loc["Joint"] = new.mean()
    fig = plt.figure(figsize=(12.2, 8.0), facecolor="white")

    def label(x, y, text, size=11, color=ink, **style):
        fig.text(x, y, text, fontsize=size, color=color, va="center", **style)

    def line(y):
        fig.add_artist(Line2D([.05, .95], [y, y], transform=fig.transFigure, lw=.85, color=grid))

    label(.05, .943, "Did the effect of retraining on the size gap persist?", 20, weight="bold")
    label(.05, .892, "Change in the 600 minus 500 gap when both panels switch from the 500 to the 600 lookback path.",
          11.5, muted)
    label(.05, .832, "SAMPLE", 9.5, muted, weight="bold")
    label(.215, .832, "INTERACTION   /   BASIS POINTS", 9.5, muted, weight="bold")
    label(.748, .832, "ESTIMATE   [95% INTERVAL]", 9.5, muted, weight="bold", ha="center")
    label(.903, .832, "HOLM p", 9.5, muted, weight="bold", ha="center")
    line(.815)
    axis = fig.add_axes([.215, .49, .425, .318], facecolor="none")
    axis.set_xlim(-50, 60)
    axis.set_ylim(-.5, 3.5)
    axis.set_yticks([])
    axis.set_xticks(np.arange(-40, 61, 20))
    axis.tick_params(axis="x", labelsize=10, colors=muted, length=0)
    axis.spines[:].set_visible(False)
    axis.grid(axis="x", color="#e9eff2", lw=.8)
    axis.axvline(0, color="#7995a6", lw=1)
    fig.add_artist(Rectangle((.047, .49), .906, .0795, color="#eaf5f4", lw=0, zorder=-1))
    for i, ((period, row), color) in enumerate(zip(focus.iterrows(), [gold, blue, blue, teal], strict=True)):
        y = .49 + (3.5 - i) * .0795
        title = "2025  Discovery" if i == 0 else ("Joint  2018–19" if period == "joint" else period)
        label(.05, y, title, 11, color, weight="bold")
        value, low, high = np.array([row.difference, row.low, row.high]) * 10000
        axis.hlines(3 - i, low, high, color=color, lw=2, zorder=3)
        axis.vlines([low, high], 2.91 - i, 3.09 - i, color=color, lw=1.6)
        axis.plot(value, 3 - i, marker="D" if period == "joint" else "o", ms=8,
                  color=color, markeredgecolor="white", zorder=4)
        label(.748, y, f"{value:+.2f}  [{low:+.2f}, {high:+.2f}]", 10.5, color, ha="center")
        label(.903, y, f"{row.holm:.4f}", 11, color, ha="center")
    line(.7355)
    label(.05, .41, "Industry-matched 600 minus 500 gap", 14, weight="bold")
    label(.05, .374, "Gross top minus bottom quintile return over five sessions from the next close, in basis points.",
          10.5, muted)
    x_positions = [.39, .62, .88]
    for x, header in zip(x_positions, ["500 TRAINING", "600 TRAINING", "CHANGE"], strict=True):
        label(x, .329, header, 9.5, muted, weight="bold", ha="right")
    line(.313)
    for i, (year, row) in enumerate(new.iterrows()):
        y = .286 - .046 * i
        style = {"weight": "bold", "color": teal} if i == 2 else {}
        label(.05, y, str(year), **style)
        for x, value in zip(x_positions, row, strict=True):
            label(x, y, f"{value:+.2f}", ha="right", **style)
    line(.165)
    label(.05, .13, "Full-seat replication unavailable. The two earlier samples retain every date "
          "and condition on observed marks.", 10.5, ink, weight="bold")
    label(.05, .092, "172 dates per year   /   Equal year weights   /   99,999 circular draws by year"
          "   /   40-session blocks", 10, muted)
    label(.05, .059, "Pointwise intervals. Holm adjusts 54 comparisons per sample. "
          "The 2025 discovery is excluded from the joint estimate.", 10, muted)
    fig.savefig(path, dpi=160)
    plt.close(fig)
