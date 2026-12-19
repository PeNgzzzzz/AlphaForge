"""Publish the four paired source cases without treating them as new samples."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


LABELS = {
    "original": "Original inputs", "closes": "Alternative closes",
    "marks": "OTC endpoints", "both": "Both changes",
}


def event_coverage(legs: pd.DataFrame) -> pd.DataFrame:
    """Require a comparison on every necessary leg. Duplicate tickers confer no extra coverage."""
    checks = legs[["target", "kind"]].assign(
        nscc=legs.identity.isin(["same", "renamed"]),
        closes=legs.status.isin(["identical", "replaced"]),
    )
    checks["either"] = checks.nscc | checks.closes
    return checks.groupby(["target", "kind"]).any().groupby(level="target").all()


def report(tables: dict[str, pd.DataFrame], study_id: str) -> str:
    results = tables["results"]
    exposure = tables["support"]
    flags = tables["replication"].loc[lambda frame: frame.focal]
    members = tables["memberships"]
    counts = tables["price_counts"].query("pool == 'all_trades'")
    copies = tables["prior_copies"]
    events = tables["events"]
    verified = event_coverage(tables["event_legs"])
    held = events.loc[events.held.gt(0)]
    applied = copies.loc[copies.status.eq("replaced")]
    decisions = tables["decisions"]
    joint = results.loc[results.period.eq("joint")].set_index("case")
    lines = [
        study_id, "", "Interaction in gross five-session Q5 minus Q1 spreads, in basis points.",
        "Change in the industry-matched small minus large gap when both panels switch",
        "from the 500 to the 600 lookbacks. Decisions d, entry d+1, end d+6.",
        "Each case uses the same dates. The joint estimate equally weights 2018 and 2019.",
        "Pointwise intervals, 40-session blocks and separate 54-test Holm families.",
        "2025 remains outside the historical comparisons.", "",
        "Period   Case             bp        95% interval      Change      Raw p     Holm p",
    ]
    for row in results.itertuples():
        lines.append(
            f"{row.period:8} {row.case:9} {row.difference * 1e4:+9.4f}"
            f"    [{row.low * 1e4:+7.2f}, {row.high * 1e4:+7.2f}]"
            f"   {row.change * 1e4:+9.5f}   {row.p:8.5f}   {row.holm:8.5f}"
        )
    if joint.at["original", "difference"] * joint.at["closes", "difference"] < 0:
        lines.append("\nThe joint estimate changes sign with the price source.")
    if (joint.low.le(0) & joint.high.ge(0)).all():
        lines.append("Every joint interval includes zero.")
    lines.extend([
        "", "Nonadditivity in bp equals both minus closes minus marks plus original.",
        "  ".join(f"{r.period} {r.nonadditivity * 1e4:+.8f}" for r in results.query("case == 'both'").itertuples()),
        "", "Independent observations and limitations",
        f"{len(members)} fund snapshots. {members.shared.sum():,} of {members.members.sum():,} "
        f"roster rows present. {members.fund_only.sum()} further fund rows.",
        "Holdings are retrospective proxies. No later filing changed historical seats.",
        f"{counts.observations.sum():,} original price rows. {len(tables['price_changes']):,} replaced, "
        f"{counts.loc[counts.status.eq('replaced'), 'over_half_cent'].sum():,} by more than half a cent.",
        f"{len(copies):,} possible prior-close copies, {len(applied):,} used.",
        f"{copies.previous_close.notna().sum():,} third-source checks. "
        f"{copies.supports_parent.sum():,} agree with the original to half a cent.",
        f"Among the copies used, {applied.supports_parent.sum():,} favor the original and "
        f"{applied.supports_alternate.sum():,} favor the alternate. These flags do not filter the data.",
        "Only nominal closes vary. The original total-return adjustment factors remain.",
        f"{decisions.changed.sum()} of {len(decisions)} pool-window choices changed.",
        f"Price coverage across {len(events)} exits. NSCC {verified.nscc.sum()}, "
        f"alternate archive {verified.closes.sum()}, at least one check per leg {verified.either.sum()}.",
        f"{verified.loc[held.symbol, 'either'].sum()} of {len(held)} held exits have a check on every leg.",
        "Trading evidence, complete contracts and supported returns are separate checks.",
        "OTC prices are retrospective NSCC fields. They never enter selection or fills.",
        "", "Case       Year   Vacancies   Missing   Matched missing    Full seats",
    ])
    for row in exposure.itertuples():
        lines.append(
            f"{row.case:10} {row.year:4} {row.vacant_seat_days:11} {row.missing:9} "
            f"{row.missing_matched:17}    {row.full_seats}"
        )
    lines.extend(["", "Case       Signs repeat    All Holm pass    Formal test available    Replicated"])
    for row in flags.itertuples():
        lines.append(
            f"{row.case:10} {row.direction_repeated!s:15} {row.all_holm_pass!s:16} "
            f"{row.formal_available!s:24} {row.replicated!s}"
        )
    lines.extend([
        "", "All results condition on observable endpoints. The original support gates remain in force.",
        "The alternative sources do not certify an official daily roster or a complete delisting return file.",
    ])
    return "\n".join(lines) + "\n"


def plot(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Compare annual signs with uncertainty in the equal-year estimate."""
    import matplotlib.pyplot as plt

    data = tables["results"]
    cases = list(LABELS)
    joint = data.loc[data.period.eq("joint")].set_index("case").loc[cases]
    effects = data.pivot(index="case", columns="period", values="difference") * 1e4
    members = tables["memberships"]
    choices, events = tables["decisions"], tables["events"]
    checked = event_coverage(tables["event_legs"]).either.sum()
    ink, muted, teal, rust = "#122e41", "#486173", "#006e65", "#aa4937"
    paper = "#f8f9f6"
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": True}):
        fig = plt.figure(figsize=(13, 6.7), facecolor=paper)

        def label(x, y, text, size=11, color=ink, **kwargs):
            fig.text(x, y, text, fontsize=size, color=color, va="center", **kwargs)

        label(.045, .935, "ALPHAFORGE    /    HISTORICAL SOURCE CHECK", 10, teal, weight="bold")
        title = "One historical sample, four input comparisons"
        if effects.at["original", "joint"] * effects.at["closes", "joint"] < 0:
            title = "The joint estimate changes sign with the price source"
        elif (effects["2018"] * effects["2019"]).lt(0).all():
            title = "Annual signs disagree in all four cases"
        label(.044, .86, title, 24, weight="bold")
        label(.045, .792, "Change in the small minus large spread when both panels switch from "
              "S&P 500 to SmallCap 600 lookbacks. Gross, five sessions, bp.", 11, muted)
        for x, text, alignment in [
            (.045, "Input case", "left"), (.276, "2018", "right"), (.357, "2019", "right"),
            (.455, "Joint", "right"), (.564, "Δ vs original", "right"),
            (.605, "Joint estimate and 95% interval", "left"),
        ]:
            label(x, .697, text, 10, muted, ha=alignment, weight="bold")
        ax = fig.add_axes([.605, .316, .344, .34], facecolor=paper)
        ax.set_ylim(-.5, len(cases) - .5)
        limit = max(5., 5 * np.ceil(np.abs(joint[["low", "high"]].to_numpy()).max() * 2e3))
        ax.set_xlim(-limit, limit)
        ax.set_xticks(np.linspace(-limit, limit, 5))
        ax.tick_params(axis="x", length=0, labelcolor=muted, labelsize=10)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.axvline(0, color="#8ba1ad", lw=1, ls=(0, (3, 3)))
        for i, key in enumerate(cases):
            ypos = len(cases) - i - 1
            y = .316 + .34 * (ypos + .5) / len(cases)
            label(.045, y, LABELS[key], 12, weight="bold" if not i else "normal")
            for x, period in [(.276, "2018"), (.357, "2019"), (.455, "joint")]:
                number = effects.at[key, period]
                label(x, y, f"{number:+.3f}", 11, ink if period == "joint" else teal if number > 0 else rust,
                      ha="right", family="DejaVu Sans Mono")
            row = joint.loc[key]
            label(.564, y, f"{row.change * 1e4:+.4f}" if i else "—", 11, muted, ha="right",
                  family="DejaVu Sans Mono")
            ax.plot([row.low * 1e4, row.high * 1e4], [ypos, ypos], "|-", lw=1.9, color=ink, ms=9)
            ax.scatter(row.difference * 1e4, ypos, color=teal, edgecolors=paper, s=82, zorder=3)
        label(.045, .209, f"{len(members)} holdings snapshots     /     "
              f"{checked} of {len(events)} exits with a price check on every leg     /     "
              f"{choices.changed.sum()} of {len(choices)} lookbacks changed", 11, weight="bold")
        label(.045, .135, "Equal-year mean, 40-session blocks, paired within each year. "
              "OTC marks affect evaluation only. The price check retains original adjustment factors.", 10, muted)
        caveat = "Both years have vacant seats. Estimates condition on observable returns."
        if (joint.low.le(0) & joint.high.ge(0)).all():
            caveat = "Each interval includes zero. " + caveat
        label(.045, .081, caveat + " Formal replication remains unavailable.", 10, muted)
        fig.savefig(path, dpi=150, facecolor=paper)
        plt.close(fig)
