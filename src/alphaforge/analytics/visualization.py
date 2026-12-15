"""Static chart rendering utilities for report-style research artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from alphaforge.analytics.performance import compute_drawdown_series
from alphaforge.common.errors import AlphaForgeError
from alphaforge.common.validation import (
    normalize_finite_float as _common_finite_float,
    parse_numeric_series as _common_numeric_series,
    require_columns as _common_require_columns,
)

PRIMARY_COLOR = "#0B4F6C"
SECONDARY_COLOR = "#1F9D8B"
TERTIARY_COLOR = "#C68642"
NEGATIVE_COLOR = "#C44536"
GRID_COLOR = "#D9E2EC"
SWITCH_COLOR = "#7543A6"


class VisualizationError(AlphaForgeError):
    """Raised when chart inputs or output paths are invalid."""


def save_walk_forward_oos_chart(
    daily: pd.DataFrame,
    path: str | Path,
    *,
    switch_dates: Sequence[str],
    benchmark_name: str = "Benchmark",
) -> Path:
    """Plot the continuous OOS ledger on a shared axis of observed trading sessions."""
    columns = ["net_nav", "turnover", "trading_cost", "borrow_cost", "selected_parameter_value"]
    benchmark_columns = ["benchmark_nav", "excess_cumulative_return", "relative_drawdown"]
    has_benchmark = any(column in daily for column in benchmark_columns)
    if has_benchmark:
        columns.extend(benchmark_columns)
    data = _prepare_frame(
        daily, required_columns=["date", *columns], source="walk-forward chart input"
    )
    dates = pd.DatetimeIndex(data["date"])
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise VisualizationError("Walk-forward chart dates must be unique and increasing.")
    if not np.isfinite(data[columns].to_numpy(dtype=float)).all():
        raise VisualizationError("Walk-forward chart values must be finite.")
    switches = dates.get_indexer(pd.to_datetime(switch_dates, errors="coerce"))
    if (switches <= 0).any():
        raise VisualizationError("Switch dates must be OOS dates after the initial selection.")

    sessions = np.arange(len(data))
    titles = ["Net NAV"]
    if has_benchmark:
        titles.extend(["Cumulative excess return", "Relative drawdown"])
    titles.extend(["Realized turnover", "Daily cost (bp)"])
    figure, axes = plt.subplots(
        len(titles), 1, figsize=(11.5, 9.2 if has_benchmark else 6.1),
        sharex=True, height_ratios=[2.1] + [1] * (len(titles) - 1),
    )
    nav, *relative_axes, turnover, cost = axes
    for axis, title in zip(axes, titles, strict=True):
        axis.set_title(title, loc="left", color="#102A43", weight="bold", fontsize=11, pad=10)
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors="#486581", labelsize=9, pad=6)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4 if axis is nav else 3))
        for position in switches:
            axis.axvline(position, color=SWITCH_COLOR, linestyle=(0, (3, 3)), lw=1.3, zorder=3)

    values = data["net_nav"].to_numpy()
    marker = "o" if len(data) <= 20 else None
    nav.plot(
        sessions, values, color=PRIMARY_COLOR, lw=2.2,
        marker=marker, markersize=4, label="Strategy" if has_benchmark else None,
    )
    if has_benchmark:
        label = " ".join(benchmark_name.split())
        if len(label) > 32:
            label = label[:31] + "…"
        nav.plot(
            sessions, data["benchmark_nav"], color="#526D82", lw=1.8,
            linestyle="--", marker=marker, markersize=3, label=label,
        )
        excess, drawdown = relative_axes
        _plot_relative_percent(excess, sessions, data["excess_cumulative_return"], PRIMARY_COLOR)
        _plot_relative_percent(drawdown, sessions, data["relative_drawdown"], NEGATIVE_COLOR)
        trough = int(data["relative_drawdown"].argmin())
        loss = data["relative_drawdown"].iloc[trough]
        if loss < 0:
            drawdown.scatter(trough, loss, s=42, color=NEGATIVE_COLOR, edgecolors="white", zorder=4)
            drawdown.set_title(
                f"Low  {loss:.2%}  ·  {dates[trough]:%Y-%m-%d}",
                loc="right", color=NEGATIVE_COLOR, fontsize=9, pad=10,
            )
    nav.ticklabel_format(axis="y", useOffset=False, style="plain")
    nav.margins(y=0.16)
    if len(values) > 1 and not has_benchmark:
        nav.fill_between(sessions, values, nav.get_ylim()[0], color=PRIMARY_COLOR, alpha=0.07)
    if len(switches):
        nav.scatter(
            switches, values[switches], marker="D", s=58, color=SWITCH_COLOR,
            edgecolors="white", zorder=4, label="Parameter switch",
        )
        # Dense switches are still marked and listed individually in the HTML table.
        if len(switches) <= 8 and (np.diff(switches) >= len(data) * 0.12).all():
            winners = data["selected_parameter_value"].to_numpy()
            for position in switches:
                nav.text(
                    position, 0.96, f"{winners[position - 1]:g} → {winners[position]:g}",
                    transform=nav.get_xaxis_transform(), color=SWITCH_COLOR, weight="bold",
                    ha="center", va="top", fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5},
                )
    if has_benchmark or len(switches):
        legend = nav.legend(
            loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False, fontsize=9
        )
        for text in legend.get_texts():
            text.set_parse_math(False)

    width = min(0.82, max(0.28, len(data) / 45))
    turnover.bar(sessions, data["turnover"], color=SECONDARY_COLOR, width=width)
    turnover.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    trading = data["trading_cost"] * 10_000
    borrow = data["borrow_cost"] * 10_000
    cost.bar(sessions, trading, color=TERTIARY_COLOR, width=width, label="Trading")
    cost.bar(sessions, borrow, bottom=trading, color=NEGATIVE_COLOR, width=width, label="Borrow")
    cost.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=9)
    for axis, peak in ((turnover, data["turnover"].max()), (cost, (trading + borrow).max())):
        axis.set_ylim(0, peak * 1.12 if peak else 1)
    ticks = np.linspace(0, len(data) - 1, min(8, len(data)), dtype=int)
    cost.set_xlim(-0.5, len(data) - 0.5)
    cost.set_xticks(ticks, dates[ticks].strftime("%Y-%m-%d"))
    return _save_figure(figure, path)


def _plot_relative_percent(
    axis: plt.Axes, sessions: np.ndarray, series: pd.Series, color: str
) -> None:
    """Use zero as the visual reference for relative gains and losses."""
    axis.axhline(0, color="#829AB1", linewidth=0.9)
    axis.plot(
        sessions, series, color=color, linewidth=1.8,
        marker="o" if len(series) <= 20 else None, markersize=3,
    )
    if len(series) > 1:
        axis.fill_between(sessions, series, 0, color=color, alpha=0.12)
    axis.margins(y=0.10)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    if series.eq(0).all():
        axis.set_ylim(-0.005, 0.005)
        axis.set_yticks([0])


def save_nav_overview_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render strategy and optional benchmark NAV series into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=["date", "net_nav", "gross_nav"],
        source="nav chart input",
    )

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(dataset["date"], dataset["net_nav"], label="Net NAV", color=PRIMARY_COLOR, linewidth=2.0)
    axis.plot(
        dataset["date"],
        dataset["gross_nav"],
        label="Gross NAV",
        color=SECONDARY_COLOR,
        linewidth=1.5,
        linestyle="--",
    )
    if "benchmark_nav" in dataset.columns:
        dataset["benchmark_nav"] = _parse_numeric_series(
            dataset["benchmark_nav"],
            column_name="benchmark_nav",
            allow_na=True,
        )
        if dataset["benchmark_nav"].notna().any():
            axis.plot(
                dataset["date"],
                dataset["benchmark_nav"],
                label="Benchmark NAV",
                color=TERTIARY_COLOR,
                linewidth=1.5,
            )
    if "relative_nav" in dataset.columns:
        dataset["relative_nav"] = _parse_numeric_series(
            dataset["relative_nav"],
            column_name="relative_nav",
            allow_na=True,
        )
        if dataset["relative_nav"].notna().any():
            axis.plot(
                dataset["date"],
                dataset["relative_nav"],
                label="Relative NAV",
                color=NEGATIVE_COLOR,
                linewidth=1.5,
                linestyle=":",
            )

    axis.set_title("NAV Overview")
    axis.set_xlabel("Date")
    axis.set_ylabel("NAV")
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    axis.legend(loc="best")
    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_drawdown_chart(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    return_column: str = "net_return",
) -> Path:
    """Render drawdown from the selected return column into one PNG."""
    drawdown = compute_drawdown_series(frame, return_column=return_column)
    dataset = _prepare_frame(
        drawdown,
        required_columns=["date", "drawdown"],
        source="drawdown chart input",
    )

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.fill_between(
        dataset["date"],
        dataset["drawdown"],
        0.0,
        color=NEGATIVE_COLOR,
        alpha=0.25,
    )
    axis.plot(dataset["date"], dataset["drawdown"], color=NEGATIVE_COLOR, linewidth=1.5)
    axis.set_title("Drawdown")
    axis.set_xlabel("Date")
    axis.set_ylabel("Drawdown")
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_exposure_turnover_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render exposures and turnover in a two-panel PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=[
            "date",
            "gross_exposure",
            "net_exposure",
            "turnover",
            "target_turnover",
        ],
        source="exposure/turnover chart input",
    )

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(
        dataset["date"],
        dataset["gross_exposure"],
        label="Gross Exposure",
        color=PRIMARY_COLOR,
        linewidth=1.8,
    )
    axes[0].plot(
        dataset["date"],
        dataset["net_exposure"],
        label="Net Exposure",
        color=SECONDARY_COLOR,
        linewidth=1.8,
    )
    axes[0].set_title("Exposure")
    axes[0].set_ylabel("Exposure")
    axes[0].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[0].legend(loc="best")

    axes[1].bar(
        dataset["date"],
        dataset["turnover"],
        label="Realized Turnover",
        color=TERTIARY_COLOR,
        alpha=0.7,
        width=0.8,
    )
    axes[1].plot(
        dataset["date"],
        dataset["target_turnover"],
        label="Target Turnover",
        color=NEGATIVE_COLOR,
        linewidth=1.6,
    )
    axes[1].set_title("Turnover")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Turnover")
    axes[1].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[1].legend(loc="best")

    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_ic_series_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render a dated IC time series and its observation counts into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=["date", "ic", "observations"],
        source="IC chart input",
    )

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    axes[0].plot(dataset["date"], dataset["ic"], color=PRIMARY_COLOR, linewidth=1.8)
    valid_ic = dataset["ic"].dropna()
    if not valid_ic.empty:
        axes[0].axhline(
            float(valid_ic.mean()),
            color=TERTIARY_COLOR,
            linewidth=1.2,
            linestyle=":",
            label="Mean IC",
        )
        axes[0].legend(loc="best")
    axes[0].set_title("IC Series")
    axes[0].set_ylabel("IC")
    axes[0].grid(True, color=GRID_COLOR, linewidth=0.8)

    axes[1].bar(dataset["date"], dataset["observations"], color=SECONDARY_COLOR, alpha=0.8, width=0.8)
    axes[1].set_title("IC Observations")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, color=GRID_COLOR, linewidth=0.8)

    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_ic_cumulative_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render cumulative IC through time into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=["date", "ic"],
        source="cumulative IC chart input",
    )
    dataset["cumulative_ic"] = dataset["ic"].fillna(0.0).cumsum()

    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    axis.plot(dataset["date"], dataset["cumulative_ic"], color=PRIMARY_COLOR, linewidth=1.8)
    axis.set_title("Cumulative IC")
    axis.set_xlabel("Date")
    axis.set_ylabel("Cumulative IC")
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_ic_decay_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render per-date IC across configured forward-return horizons."""
    dataset = _prepare_frame(
        frame,
        required_columns=["date", "horizon", "ic", "observations"],
        source="IC decay chart input",
    )

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")

    for horizon, group in dataset.groupby("horizon", sort=True, dropna=False):
        sorted_group = group.sort_values("date", kind="mergesort")
        label = _format_horizon_label(horizon)
        axes[0].plot(
            sorted_group["date"],
            sorted_group["ic"],
            label=label,
            linewidth=1.6,
        )
        axes[1].plot(
            sorted_group["date"],
            sorted_group["observations"],
            label=label,
            linewidth=1.4,
        )

    axes[0].set_title("IC Decay Series")
    axes[0].set_ylabel("IC")
    axes[0].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[0].legend(loc="best")

    axes[1].set_title("IC Observations by Horizon")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[1].legend(loc="best")

    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_coverage_summary_chart(
    summary: pd.Series,
    path: str | Path,
) -> Path:
    """Render signal/label/joint coverage ratios into one PNG."""
    required_keys = [
        "signal_coverage_ratio",
        "forward_return_coverage_ratio",
        "joint_coverage_ratio",
    ]
    missing_keys = [key for key in required_keys if key not in summary.index]
    if missing_keys:
        missing_text = ", ".join(missing_keys)
        raise VisualizationError(
            f"coverage summary is missing required fields: {missing_text}."
        )

    labels = ["Signal", "Forward Return", "Joint"]
    values = [
        _parse_scalar(summary["signal_coverage_ratio"], field_name="signal_coverage_ratio"),
        _parse_scalar(
            summary["forward_return_coverage_ratio"],
            field_name="forward_return_coverage_ratio",
        ),
        _parse_scalar(summary["joint_coverage_ratio"], field_name="joint_coverage_ratio"),
    ]

    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.bar(labels, values, color=[PRIMARY_COLOR, SECONDARY_COLOR, TERTIARY_COLOR])
    axis.set_title("Coverage Summary")
    axis.set_ylabel("Coverage Ratio")
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.02,
            f"{value:.0%}",
            ha="center",
            va="bottom",
        )
    return _save_figure(figure, path)


def save_coverage_timeseries_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render per-date signal/label/joint coverage ratios into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=[
            "date",
            "signal_coverage_ratio",
            "forward_return_coverage_ratio",
            "joint_coverage_ratio",
        ],
        source="coverage timeseries chart input",
    )

    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.plot(
        dataset["date"],
        dataset["signal_coverage_ratio"],
        label="Signal Coverage",
        color=PRIMARY_COLOR,
        linewidth=1.8,
    )
    axis.plot(
        dataset["date"],
        dataset["forward_return_coverage_ratio"],
        label="Forward Return Coverage",
        color=SECONDARY_COLOR,
        linewidth=1.8,
    )
    axis.plot(
        dataset["date"],
        dataset["joint_coverage_ratio"],
        label="Joint Coverage",
        color=TERTIARY_COLOR,
        linewidth=1.8,
    )
    axis.set_title("Coverage Through Time")
    axis.set_xlabel("Date")
    axis.set_ylabel("Coverage Ratio")
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    axis.legend(loc="best")
    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_grouped_ic_summary_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render grouped IC summary diagnostics into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=["group_column", "group_value", "mean_ic", "valid_periods"],
        source="grouped IC summary chart input",
    )
    dataset = _with_group_labels(dataset)
    colors = [
        SECONDARY_COLOR if value >= 0.0 else NEGATIVE_COLOR
        for value in dataset["mean_ic"]
    ]

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].bar(dataset["group_label"], dataset["mean_ic"], color=colors, alpha=0.85)
    axes[0].axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    axes[0].set_title("Grouped IC Summary")
    axes[0].set_ylabel("Mean IC")
    axes[0].grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)

    axes[1].bar(
        dataset["group_label"],
        dataset["valid_periods"],
        color=TERTIARY_COLOR,
        alpha=0.8,
    )
    axes[1].set_title("Grouped IC Valid Periods")
    axes[1].set_ylabel("Periods")
    axes[1].grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    axes[1].tick_params(axis="x", rotation=25)

    return _save_figure(figure, path)


def save_grouped_ic_timeseries_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render grouped IC through time and observation counts into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=[
            "date",
            "group_column",
            "group_value",
            "ic",
            "observations",
        ],
        source="grouped IC timeseries chart input",
    )
    dataset = _with_group_labels(dataset).sort_values(
        ["group_label", "date"],
        kind="mergesort",
    )

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    for group_label, group in dataset.groupby("group_label", sort=False):
        sorted_group = group.sort_values("date", kind="mergesort")
        axes[0].plot(
            sorted_group["date"],
            sorted_group["ic"],
            label=str(group_label),
            linewidth=1.6,
        )
        axes[1].plot(
            sorted_group["date"],
            sorted_group["observations"],
            label=str(group_label),
            linewidth=1.4,
        )

    axes[0].set_title("Grouped IC Through Time")
    axes[0].set_ylabel("IC")
    axes[0].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[0].legend(loc="best")

    axes[1].set_title("Grouped IC Observations")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[1].legend(loc="best")

    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_grouped_coverage_summary_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render grouped signal/label coverage summary diagnostics into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=[
            "group_column",
            "group_value",
            "signal_coverage_ratio",
            "forward_return_coverage_ratio",
            "joint_coverage_ratio",
        ],
        source="grouped coverage summary chart input",
    )
    dataset = _with_group_labels(dataset)
    bar_width = 0.25
    positions = list(range(len(dataset)))

    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(
        [position - bar_width for position in positions],
        dataset["signal_coverage_ratio"],
        width=bar_width,
        label="Signal",
        color=PRIMARY_COLOR,
        alpha=0.85,
    )
    axis.bar(
        positions,
        dataset["forward_return_coverage_ratio"],
        width=bar_width,
        label="Forward Return",
        color=SECONDARY_COLOR,
        alpha=0.85,
    )
    axis.bar(
        [position + bar_width for position in positions],
        dataset["joint_coverage_ratio"],
        width=bar_width,
        label="Joint",
        color=TERTIARY_COLOR,
        alpha=0.85,
    )
    axis.set_title("Grouped Coverage Summary")
    axis.set_ylabel("Coverage Ratio")
    axis.set_ylim(0.0, 1.05)
    axis.set_xticks(positions, dataset["group_label"], rotation=25, ha="right")
    axis.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.legend(loc="best")
    return _save_figure(figure, path)


def save_grouped_coverage_timeseries_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render grouped joint coverage through time and usable rows into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=[
            "date",
            "group_column",
            "group_value",
            "joint_coverage_ratio",
            "usable_rows",
        ],
        source="grouped coverage timeseries chart input",
    )
    dataset = _with_group_labels(dataset).sort_values(
        ["group_label", "date"],
        kind="mergesort",
    )

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for group_label, group in dataset.groupby("group_label", sort=False):
        sorted_group = group.sort_values("date", kind="mergesort")
        axes[0].plot(
            sorted_group["date"],
            sorted_group["joint_coverage_ratio"],
            label=str(group_label),
            linewidth=1.6,
        )
        axes[1].plot(
            sorted_group["date"],
            sorted_group["usable_rows"],
            label=str(group_label),
            linewidth=1.4,
        )

    axes[0].set_title("Grouped Joint Coverage Through Time")
    axes[0].set_ylabel("Coverage Ratio")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[0].legend(loc="best")

    axes[1].set_title("Grouped Usable Rows")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Rows")
    axes[1].grid(True, color=GRID_COLOR, linewidth=0.8)
    axes[1].legend(loc="best")

    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_quantile_bucket_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render mean forward returns by signal quantile into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=["quantile", "mean_forward_return"],
        source="quantile chart input",
    )
    if dataset.empty:
        raise VisualizationError("quantile chart input must contain at least one row.")

    labels = dataset["quantile"].astype(int).astype(str).tolist()
    values = dataset["mean_forward_return"].tolist()
    colors = [SECONDARY_COLOR if value >= 0.0 else NEGATIVE_COLOR for value in values]

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.bar(labels, values, color=colors, alpha=0.85)
    axis.axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    axis.set_title("Quantile Bucket Returns")
    axis.set_xlabel("Quantile")
    axis.set_ylabel("Mean Forward Return")
    axis.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    return _save_figure(figure, path)


def save_quantile_cumulative_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render cumulative mean forward-return paths by signal quantile."""
    dataset = _prepare_frame(
        frame,
        required_columns=["date", "quantile", "cumulative_forward_return"],
        source="quantile cumulative chart input",
    )

    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    for quantile, group in dataset.groupby("quantile", sort=True):
        sorted_group = group.sort_values("date", kind="mergesort")
        axis.plot(
            sorted_group["date"],
            sorted_group["cumulative_forward_return"],
            label=f"Q{int(quantile)}",
            linewidth=1.8,
        )
    axis.set_title("Cumulative Quantile Mean Forward Returns")
    axis.set_xlabel("Date")
    axis.set_ylabel("Cumulative Forward Return")
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    axis.legend(loc="best")
    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_quantile_spread_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render top-minus-bottom quantile spread through time into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=["date", "top_bottom_spread"],
        source="quantile spread chart input",
    )

    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    axis.fill_between(
        dataset["date"],
        dataset["top_bottom_spread"],
        0.0,
        where=dataset["top_bottom_spread"] >= 0.0,
        color=SECONDARY_COLOR,
        alpha=0.25,
        interpolate=True,
    )
    axis.fill_between(
        dataset["date"],
        dataset["top_bottom_spread"],
        0.0,
        where=dataset["top_bottom_spread"] < 0.0,
        color=NEGATIVE_COLOR,
        alpha=0.25,
        interpolate=True,
    )
    axis.plot(dataset["date"], dataset["top_bottom_spread"], color=PRIMARY_COLOR, linewidth=1.8)
    axis.set_title("Top-Bottom Quantile Spread")
    axis.set_xlabel("Date")
    axis.set_ylabel("Spread")
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_rolling_benchmark_risk_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render rolling benchmark beta and correlation into one PNG."""
    dataset = _prepare_frame(
        frame,
        required_columns=["date", "rolling_beta", "rolling_correlation"],
        source="benchmark risk chart input",
    )

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    axes[0].plot(dataset["date"], dataset["rolling_beta"], color=PRIMARY_COLOR, linewidth=1.8)
    axes[0].set_title("Rolling Beta")
    axes[0].set_ylabel("Beta")
    axes[0].grid(True, color=GRID_COLOR, linewidth=0.8)

    axes[1].axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
    axes[1].plot(
        dataset["date"],
        dataset["rolling_correlation"],
        color=TERTIARY_COLOR,
        linewidth=1.8,
    )
    axes[1].set_title("Rolling Correlation")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Correlation")
    axes[1].grid(True, color=GRID_COLOR, linewidth=0.8)

    figure.autofmt_xdate()
    return _save_figure(figure, path)


def save_compare_summary_chart(
    frame: pd.DataFrame,
    path: str | Path,
) -> Path:
    """Render a multi-run comparison chart across headline summary metrics."""
    dataset = _prepare_frame(
        frame,
        required_columns=[
            "run_id",
            "summary_cumulative_return",
            "summary_sharpe_ratio",
            "summary_mean_ic",
        ],
        source="compare summary chart input",
    )
    run_labels = _build_compare_run_labels(frame)
    metrics = [
        ("summary_cumulative_return", "Summary Cumulative Return", PRIMARY_COLOR),
        ("summary_sharpe_ratio", "Summary Sharpe Ratio", TERTIARY_COLOR),
        ("summary_mean_ic", "Summary Mean IC", SECONDARY_COLOR),
    ]

    figure, axes = plt.subplots(3, 1, figsize=(max(10, len(dataset) * 1.4), 8), sharex=True)
    if "comparison_status" in frame:
        figure.suptitle(_comparison_title(frame), fontsize=13, color=PRIMARY_COLOR)
    for axis, (column, title, color) in zip(axes, metrics):
        values = dataset[column].to_numpy(dtype=float, na_value=np.nan)
        bars = axis.bar(run_labels, values, color=color, width=0.6)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.margins(y=0.25)
        labels = [f"{x:+.2%}" if column == "summary_cumulative_return" else f"{x:+.3f}" for x in values]
        axis.bar_label(bars, labels=labels, padding=3, fontsize=9, color="#243D4D")
        for missing in np.flatnonzero(np.isnan(values)):
            axis.annotate("N/A", (missing, 0), xytext=(0, 4), textcoords="offset points", ha="center")
        axis.axhline(0.0, color="#52606D", linewidth=1.0, linestyle="--")
        axis.set_title(title)
        axis.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
        axis.tick_params(axis="x", rotation=20 if len(dataset) > 6 else 0, length=0, pad=8)

    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[-1].set_xlabel("Run")
    return _save_figure(figure, path)


def save_walk_forward_comparison_chart(frame: pd.DataFrame, path: str | Path) -> Path:
    """Compare realized daily gaps and the impact of repricing the same trades."""
    _common_require_columns(
        frame.columns, ["run_id", "command", "summary_cumulative_return", "comparison_status"],
        source="walk-forward comparison chart", error_factory=VisualizationError,
    )
    is_oos = frame["command"].eq("walk-forward-signal")
    subset = frame.loc[is_oos]
    names = [label for label, keep in zip(_build_compare_run_labels(frame), is_oos) if keep]
    if subset.empty:
        raise VisualizationError("A walk-forward comparison needs at least one walk-forward run.")

    def metric(column: str) -> np.ndarray:
        if column not in subset:
            return np.full(len(subset), np.nan)
        return _parse_numeric_series(subset[column], column_name=column, allow_na=True).to_numpy(
            dtype=float, na_value=np.nan
        )

    gap = metric("summary_mean_realized_daily_return_gap") * 10_000
    double = (metric("summary_double_cost_return") - metric("summary_cumulative_return")) * 10_000
    combined = metric("summary_combined_cost_delta") * 10_000
    y = np.arange(len(subset))
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, max(3.4, 1.9 + len(subset) * 0.85)), sharey=True
    )
    figure.suptitle(_comparison_title(frame), fontsize=13, fontweight="bold", color=PRIMARY_COLOR)
    left.set_title("Test minus training  ·  bp/day", loc="left", fontsize=11, pad=12)
    right.set_title("Change in cumulative return  ·  bp", loc="left", fontsize=11, pad=12)
    left.set_yticks(y, labels=names)
    left.set_ylim(len(subset) - 0.5, -0.5)
    for axis in (left, right):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
        axis.axvline(0, color="#758694", linewidth=0.85)
        axis.spines[:].set_visible(False)
        axis.tick_params(axis="both", length=0, labelcolor="#334E60", pad=6)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.margins(x=0.25)
    for axis, offset, values, color, label in [
        (left, 0, gap, PRIMARY_COLOR, "Selected portfolio"),
        (right, -0.17, double, SECONDARY_COLOR, "Double cost"),
        (right, 0.17, combined, SWITCH_COLOR, "Combined increases"),
    ]:
        bars = axis.barh(y + offset, values, height=0.29, color=color, label=label)
        annotations = [
            (f"{v:+.2g}" if 0 < abs(v) < 0.01 else f"{v:+.2f}") if v else "0.00"
            for v in values
        ]
        axis.bar_label(bars, labels=annotations, padding=4, fontsize=9, color="#243D4D")
        for missing in y[np.isnan(values)]:
            axis.annotate("N/A", (0, missing + offset), xytext=(4, 0), textcoords="offset points",
                          va="center", fontsize=9, color="#52606D")
    for axis in (left, right):
        axis.legend(loc="upper left", bbox_to_anchor=(0, -0.15), frameon=False, ncol=2, fontsize=9)
    return _save_figure(figure, path)


def _comparison_title(frame: pd.DataFrame) -> str:
    status = frame["comparison_status"].iloc[0]
    sweeps = "command" in frame and frame["command"].eq("sweep-signal").all()
    if status == "comparable":
        if sweeps:
            return "In-sample sweeps   |   Matched data, code, environment and universe"
        if {"oos_start", "oos_end", "oos_periods", "benchmark_status"}.issubset(frame):
            first = frame.iloc[0]
            name = (
                first["benchmark_name"] if first["benchmark_status"] == "available" else "No benchmark"
            )
            return (
                f"Walk-forward   |   {name}   ·   {first['oos_start']} to {first['oos_end']}   ·   "
                f"{first['oos_periods']:.0f} test days"
            )
        return "Walk-forward   |   Matched dates, benchmark and costs"
    if status == "single_run":
        return "In-sample sweep   |   One run" if sweeps else "Walk-forward   |   One run"
    reasons = str(frame["comparison_issues"].iloc[0]) if "comparison_issues" in frame else ""
    issues = reasons.replace("_", " ").replace(",", ", ")
    if not issues or len(issues) > 55:
        issues = "See report.txt"
    return f"Descriptive results   |   {str(status).replace('_', ' ')}   ·   {issues}"


def _prepare_frame(
    frame: pd.DataFrame,
    *,
    required_columns: list[str],
    source: str,
) -> pd.DataFrame:
    """Validate and parse a dated numeric frame used for charting."""
    _common_require_columns(
        frame.columns,
        required_columns,
        source=source,
        error_factory=VisualizationError,
    )

    dataset = frame.loc[:, required_columns].copy()
    if dataset.empty:
        raise VisualizationError(f"{source} must contain at least one row.")

    if "date" in dataset.columns:
        dataset["date"] = pd.to_datetime(dataset["date"], errors="coerce")
        if dataset["date"].isna().any():
            raise VisualizationError(f"{source} contains invalid date values.")

    for column in required_columns:
        if column in {"date", "run_id", "command", "group_column", "group_value"}:
            continue
        dataset[column] = _parse_numeric_series(
            dataset[column],
            column_name=column,
            allow_na=True,
        )

    return dataset


def _with_group_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach stable compact labels for grouped diagnostics charts."""
    dataset = frame.copy()
    dataset["group_label"] = (
        dataset["group_column"].astype(str) + "=" + dataset["group_value"].astype(str)
    )
    return dataset.sort_values("group_label", kind="mergesort").reset_index(drop=True)


def _parse_numeric_series(
    series: pd.Series,
    *,
    column_name: str,
    allow_na: bool,
) -> pd.Series:
    """Parse one numeric series for charting."""
    return _common_numeric_series(
        series,
        column_name=column_name,
        source="chart input",
        error_factory=VisualizationError,
        allow_missing=allow_na,
    )


def _parse_scalar(value: object, *, field_name: str) -> float:
    """Parse one numeric scalar used for summary charts."""
    return _common_finite_float(
        value,
        parameter_name=field_name,
        error_factory=VisualizationError,
    )


def _build_compare_run_labels(frame: pd.DataFrame) -> list[str]:
    """Run IDs can share a parameter suffix. Include the ordinal from the report."""
    labels = []
    for index, row in enumerate(frame.itertuples(), start=1):
        command = getattr(row, "command", "")
        metric = getattr(row, "selection_metric", "")
        if command == "walk-forward-signal" and pd.notna(metric) and metric:
            name = {"cumulative_return": "Return", "sharpe_ratio": "Sharpe", "mean_ic": "Mean IC"}
            labels.append(f"R{index}   {name.get(metric, metric)}")
        else:
            label = "Sweep" if command == "sweep-signal" else str(row.run_id)[-8:]
            labels.append(f"R{index}   {label}")
    return labels


def _format_horizon_label(value: object) -> str:
    """Format a forward-return horizon for chart legends."""
    if pd.isna(value):
        return "Unknown Horizon"
    horizon = float(value)
    if horizon.is_integer():
        return f"{int(horizon)}d"
    return f"{horizon:g}d"


def _save_figure(figure: plt.Figure, path: str | Path) -> Path:
    """Persist one matplotlib figure to disk and close it."""
    output_path = Path(path)
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.tight_layout()
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    except OSError as exc:
        raise VisualizationError(
            f"Failed to write chart output to {output_path}: {exc}"
        ) from exc
    finally:
        plt.close(figure)
    return output_path
