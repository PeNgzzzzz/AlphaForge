"""Summarize the two sources of uncertainty and their paired interaction."""

from __future__ import annotations

from pathlib import Path

if __package__:
    from .cap_official_report import LABELS
else:
    from cap_official_report import LABELS


def report(tables: dict, study_id: str) -> str:
    joint = tables["results"].loc[lambda r: r.period.eq("joint")]
    marks = joint.loc[joint.case.eq("marks")].iloc[0]
    limits = tables["bounds"].loc[
        lambda r: r.scenario.eq("any") & r["values"].eq("free") & r.period.eq("joint")
    ]
    lines = [
        study_id, "",
        "Matched small minus large change in gross Q5 minus Q1 under the 600 vs 500 lookback, in bp.",
        "Fixed price-specific choices. Decisions at d, outcomes d+1 to d+6. The two years have equal weight.",
        f"{marks.vacancies} empty seat-days on {marks.vacancy_dates} dates and {marks.missing} missing outcomes.",
        f"{marks.overlap} shared date (2019-10-28), {marks.affected} distinct dates out of {marks.dates}.",
        "Missing incumbents retain their known scores and have one unknown return in [-1, +1] per symbol-date.",
        "Added names use observed claim or security endpoints (claim), or the same return box (free).",
        "The sensitivity bounds allow an unknown entrant score to vary by matching draw.", "",
        f"Original prices, endpoints alone [{marks.endpoint_low_bp:+.6f}, {marks.endpoint_high_bp:+.6f}].",
        f"Vacancies alone, claim [{marks.claim_vacancy_low_bp:+.6f}, {marks.claim_vacancy_high_bp:+.6f}], "
        f"free [{marks.free_vacancy_low_bp:+.6f}, {marks.free_vacancy_high_bp:+.6f}].",
        "", "Prices                   Observed       Combined claim       Combined free      Free p floor",
    ]
    for row in joint.itertuples():
        lines.append(
            f"{LABELS[row.case]:23}  {row.observed_bp:+7.3f}     "
            f"[{row.claim_combined_low_bp:+6.3f}, {row.claim_combined_high_bp:+6.3f}]    "
            f"[{row.free_combined_low_bp:+7.3f}, {row.free_combined_high_bp:+7.3f}]      {row.free_p_floor:.5f}"
        )
    lines.extend([
        "", "Original prices, paired interaction of the two data gaps in joint bp.",
        "Combined minus vacancies minus endpoints plus observed, holding the same subset and payoffs.",
        "The shared-score check uses one entrant score per lookback for all draws on the overlapping date.",
    ])
    for scale in ("claim", "free"):
        lines.append(
            f"{scale:5}  by draw [{marks[scale + '_cross_low_bp']:+.6f}, {marks[scale + '_cross_high_bp']:+.6f}]"
            f"   shared [{marks[scale + '_cross_shared_low_bp']:+.6f}, {marks[scale + '_cross_shared_high_bp']:+.6f}]"
        )
    lines.append("")
    for block, sample in limits.groupby("block"):
        lines.append(f"{block} sessions    minimum joint raw p floor under free returns {sample.p_floor.min():.5f}")
    lines.extend([
        "The 40-session column is primary. Bootstrap uncertainty is separate from the ranges above.",
        "No hypothetical payoff or score enters training or the historical books.",
        "Empty seats and unobserved outcomes still prevent formal replication.",
    ])
    return "\n".join(lines) + "\n"


def plot(tables: dict, path: Path) -> None:
    """Separate the focal estimate from the much smaller gap interaction."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    marks = tables["results"].loc[lambda r: r.case.eq("marks") & r.period.eq("joint")].iloc[0]
    ink, muted, rule = "#172f42", "#506376", "#d8e1e8"
    teal, plum, gold = "#13766f", "#973859", "#bd6c20"
    fig = Figure(figsize=(13, 7.8), facecolor="white")
    fig.text(.05, .932, "Two data gaps share one decision date", fontsize=22, color=ink, weight="bold")
    fig.text(.05, .885, f"{marks.vacancies} vacant seat-days on {marks.vacancy_dates} dates and "
             f"{marks.missing} missing returns affect {marks.affected} of {marks.dates} decisions. "
             "Both occur on 28 October 2019.", color=muted, fontsize=12)
    fig.text(.05, .793, "Joint size and reselection estimate", fontsize=14, weight="bold", color=ink)
    fig.text(.05, .399, "Interaction between the two data gaps", fontsize=14, weight="bold", color=ink)
    fig.text(.05, .354, "Only the shared day contributes. Both vacancy scenarios use the same proposed "
             "additions, payoffs and entrant score in each draw.", fontsize=10.7, color=muted)
    for col, (scale, title) in enumerate((("claim", "Observed values for new members"),
                                          ("free", "New members can return −100% to +100%"))):
        center = .383 + col * .391
        fig.text(center, .737, title, fontsize=11.5, weight="bold", ha="center", color=ink)
        for section in ("estimate", "interaction"):
            full = section == "estimate"
            axis = fig.add_axes([center - .163, .51 if full else .174, .326, .198 if full else .136])
            axis.set_axisbelow(True)
            axis.spines[:].set_visible(False)
            axis.axvline(0, color=muted, lw=1.1, zorder=0)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.grid(axis="x", color=rule, lw=.7, alpha=.8)
            axis.tick_params(length=0, labelcolor=muted, labelsize=10, pad=6)
            labels = ["Observed", "Missing returns only", "Vacancies only", "Both gaps"] if full else [
                "Score varies by draw", "One score per path",
            ]
            fields = [None, "endpoint", scale + "_vacancy", scale + "_combined"] if full else [
                scale + "_cross", scale + "_cross_shared",
            ]
            colors = [ink, gold, teal, plum] if full else [plum, teal]
            axis.set_yticks(range(len(labels)), labels=labels if not col else [""] * len(labels))
            axis.set_ylim(len(labels) - .42, -.68)
            digits = 3 if full else 4
            for i, (field, color) in enumerate(zip(fields, colors, strict=True)):
                low = marks[field + "_low_bp"] if field else marks.observed_bp
                high = marks[field + "_high_bp"] if field else marks.observed_bp
                axis.plot([low, high], [i, i], color=color, lw=3.4, marker="o", markersize=5)
                label = f"{low:+.{digits}f}" if not field else f"{low:+.{digits}f} to {high:+.{digits}f}"
                axis.text(.5, i - .25, label, transform=axis.get_yaxis_transform(), color=color,
                          ha="center", va="bottom", fontsize=9.3, bbox={"fc": "white", "ec": "none", "pad": .4})
            axis.margins(x=.08)
    fig.text(.05, .07, "All scales in basis points   /   Original closes   /   Equal weights for 2018 and 2019"
             "   /   2,048 matched draws per date", color=ink, fontsize=10.6, weight="bold")
    fig.text(.05, .03, "Missing incumbent returns vary from −100% to +100% in both columns. "
             "Ranges show sensitivity to missing information. Bootstrap intervals are reported separately.",
             color=muted, fontsize=9.8)
    fig.savefig(path, dpi=160)
