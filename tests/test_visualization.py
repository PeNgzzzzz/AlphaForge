"""Tests for static report chart rendering."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from alphaforge.analytics import (
    VisualizationError,
    save_compare_summary_chart,
    save_coverage_summary_chart,
    save_coverage_timeseries_chart,
    save_drawdown_chart,
    save_exposure_turnover_chart,
    save_grouped_coverage_summary_chart,
    save_grouped_coverage_timeseries_chart,
    save_grouped_ic_summary_chart,
    save_grouped_ic_timeseries_chart,
    save_ic_cumulative_chart,
    save_ic_decay_chart,
    save_ic_series_chart,
    save_nav_overview_chart,
    save_quantile_bucket_chart,
    save_quantile_cumulative_chart,
    save_quantile_spread_chart,
    save_rolling_benchmark_risk_chart,
    save_walk_forward_comparison_chart,
    save_walk_forward_oos_chart,
)
from alphaforge.analytics import visualization


def test_comparison_charts_keep_shared_id_suffixes_and_distinguish_missing_from_zero(
    tmp_path: Path, monkeypatch,
) -> None:
    frame = pd.DataFrame({
        "run_id": ["first-lookback", "second-lookback", "third-lookback"],
        "command": ["walk-forward-signal", "sweep-signal", "walk-forward-signal"],
        "selection_metric": ["mean_ic", None, "mean_ic"],
        "summary_cumulative_return": [0.05, 0.12, -0.04],
        "summary_sharpe_ratio": [1.0, 1.0, None],
        "summary_mean_ic": [None, 0.0, 0.05],
        "summary_mean_realized_daily_return_gap": [-0.001, None, 0.0],
        "summary_double_cost_return": [0.04, None, -0.045],
        "summary_combined_cost_delta": [-0.02, None, None],
        "comparison_status": "mixed_scope",
    })
    figures = []

    def capture(figure, path):
        figures.append(figure)
        visualization.plt.close(figure)
        return path

    monkeypatch.setattr(visualization, "_save_figure", capture)
    save_compare_summary_chart(frame, tmp_path / "summary.png")
    save_walk_forward_comparison_chart(frame, tmp_path / "detail.png")
    summary, detail = figures
    for figure in figures:
        assert "mixed scope" in figure.texts[0].get_text()
    labels = [tick.get_text() for tick in summary.axes[-1].get_xticklabels()]
    assert len(set(labels)) == 3
    left, right = detail.axes
    assert [tick.get_text() for tick in left.get_yticklabels()] == [labels[0], labels[2]]
    assert list(left.containers[0].datavalues) == pytest.approx([-10, 0])
    assert list(right.containers[0].datavalues) == pytest.approx([-100, -50])
    assert right.containers[1].datavalues[0] == pytest.approx(-200)
    assert pd.isna(right.containers[1].datavalues[1])
    assert "N/A" in [t.get_text() for t in right.texts]
    assert "0.00" in [t.get_text() for t in left.texts]


@pytest.mark.parametrize("with_benchmark", [False, True])
def test_walk_forward_chart_aligns_realized_turnover_costs_and_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_benchmark: bool
) -> None:
    """Inspect plot data without depending on PNG pixels, fonts or tick spacing."""
    daily = pd.DataFrame({
        "date": ["2024-01-05", "2024-01-08", "2024-01-09"],
        "net_nav": [99.9, 100.0, 101.1],
        "turnover": [1.0, 0.0, 2.0],
        "target_turnover": [1.0, 2.0, 0.0],
        "trading_cost": [0.001, 0.0, 0.002],
        "borrow_cost": [0.0, 0.0001, 0.0002],
        "selected_parameter_value": [5, 10, 10],
    })
    if with_benchmark:
        daily["benchmark_nav"] = [101.0, 99.0, 101.25]
        relative = daily["net_nav"] / daily["benchmark_nav"]
        daily["excess_cumulative_return"] = relative - 1.0
        daily["relative_drawdown"] = relative / relative.cummax().clip(lower=1) - 1.0
    figures = []

    def capture(figure, path):
        figures.append(figure)
        visualization.plt.close(figure)
        return path

    monkeypatch.setattr(visualization, "_save_figure", capture)
    save_walk_forward_oos_chart(
        daily, tmp_path / "oos.png", switch_dates=["2024-01-08"], benchmark_name="SPY"
    )
    nav, *relative_axes, turnover, cost = figures[0].axes
    assert len(relative_axes) == (2 if with_benchmark else 0)
    for panel in figures[0].axes:
        markers = [line for line in panel.lines if list(line.get_xdata()) == [1, 1]]
        assert len(markers) == 1
    nav_lines = [line for line in nav.lines if len(line.get_ydata()) == len(daily)]
    assert len(nav_lines) == (2 if with_benchmark else 1)
    assert list(nav_lines[0].get_ydata()) == pytest.approx(daily["net_nav"].tolist())
    if with_benchmark:
        assert list(nav_lines[1].get_ydata()) == pytest.approx(daily["benchmark_nav"].tolist())
        assert nav_lines[1].get_label() == "SPY"
        trough = daily["relative_drawdown"].idxmin()
        assert daily.loc[trough, "date"] in relative_axes[1].get_title(loc="right")
        for axis, column in zip(relative_axes, ("excess_cumulative_return", "relative_drawdown")):
            line = next(line for line in axis.lines if len(line.get_ydata()) == len(daily))
            assert list(line.get_ydata()) == pytest.approx(daily[column].tolist())
    assert list(turnover.containers[0].datavalues) == [1.0, 0.0, 2.0]
    assert list(cost.containers[0].datavalues) == pytest.approx([10, 0, 20])
    assert list(cost.containers[1].datavalues) == pytest.approx([0, 1, 2])
    assert [bar.get_y() for bar in cost.containers[1]] == pytest.approx([10, 0, 20])


def test_walk_forward_chart_supports_one_date_and_excludes_initial_selection(tmp_path: Path) -> None:
    daily = pd.DataFrame({
        "date": ["2024-01-08"],
        "net_nav": [1.0],
        "turnover": [0.0],
        "trading_cost": [0.0],
        "borrow_cost": [0.0],
        "selected_parameter_value": [5],
    })
    path = save_walk_forward_oos_chart(daily, tmp_path / "oos.png", switch_dates=[])
    assert path.stat().st_size > 0
    with pytest.raises(VisualizationError, match="after the initial selection"):
        save_walk_forward_oos_chart(daily, path, switch_dates=["2024-01-08"])


def test_save_nav_overview_chart_writes_png(tmp_path: Path) -> None:
    """The NAV chart should write a non-empty PNG file."""
    backtest = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "gross_nav": [1.00, 1.02, 1.03],
            "net_nav": [1.00, 1.01, 1.02],
            "benchmark_nav": [1.00, 1.00, 1.01],
            "relative_nav": [1.00, 1.01, 1.01],
        }
    )

    output_path = save_nav_overview_chart(backtest, tmp_path / "nav.png")

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_save_drawdown_and_exposure_turnover_charts_write_pngs(tmp_path: Path) -> None:
    """Drawdown and exposure/turnover charts should render from backtest output."""
    backtest = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "net_return": [0.00, -0.01, 0.02],
            "gross_exposure": [1.0, 0.8, 0.9],
            "net_exposure": [1.0, 0.8, 0.9],
            "turnover": [0.0, 0.2, 0.1],
            "target_turnover": [0.0, 0.3, 0.15],
        }
    )

    drawdown_path = save_drawdown_chart(backtest, tmp_path / "drawdown.png")
    exposure_turnover_path = save_exposure_turnover_chart(
        backtest,
        tmp_path / "exposure_turnover.png",
    )

    assert drawdown_path.exists()
    assert drawdown_path.stat().st_size > 0
    assert exposure_turnover_path.exists()
    assert exposure_turnover_path.stat().st_size > 0


def test_save_ic_quantile_and_benchmark_risk_charts_write_pngs(tmp_path: Path) -> None:
    """Factor and benchmark diagnostics charts should render to disk."""
    ic_frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "ic": [0.5, -0.1, 0.3],
            "observations": [4.0, 4.0, 4.0],
        }
    )
    quantile_summary = pd.DataFrame(
        {
            "quantile": [1, 2],
            "mean_forward_return": [-0.01, 0.02],
        }
    )
    benchmark_risk = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "rolling_beta": [None, 0.3, 0.4],
            "rolling_correlation": [None, 0.2, 0.6],
        }
    )

    ic_path = save_ic_series_chart(ic_frame, tmp_path / "ic.png")
    quantile_path = save_quantile_bucket_chart(quantile_summary, tmp_path / "quantile.png")
    benchmark_risk_path = save_rolling_benchmark_risk_chart(
        benchmark_risk,
        tmp_path / "benchmark_risk.png",
    )
    ic_cumulative_path = save_ic_cumulative_chart(ic_frame, tmp_path / "ic_cumulative.png")
    ic_decay_path = save_ic_decay_chart(
        pd.DataFrame(
            {
                "date": pd.to_datetime(
                    [
                        "2024-01-02",
                        "2024-01-02",
                        "2024-01-03",
                        "2024-01-03",
                    ]
                ),
                "horizon": [1.0, 5.0, 1.0, 5.0],
                "ic": [0.5, 0.2, -0.1, 0.3],
                "observations": [4.0, 4.0, 4.0, 4.0],
            }
        ),
        tmp_path / "ic_decay.png",
    )
    quantile_spread_path = save_quantile_spread_chart(
        pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "top_bottom_spread": [0.02, -0.01],
            }
        ),
        tmp_path / "quantile_spread.png",
    )
    quantile_cumulative_path = save_quantile_cumulative_chart(
        pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
                ),
                "quantile": [1, 2, 1, 2],
                "cumulative_forward_return": [0.01, 0.02, 0.03, 0.04],
            }
        ),
        tmp_path / "quantile_cumulative.png",
    )

    assert ic_path.exists()
    assert ic_path.stat().st_size > 0
    assert ic_cumulative_path.exists()
    assert ic_cumulative_path.stat().st_size > 0
    assert ic_decay_path.exists()
    assert ic_decay_path.stat().st_size > 0
    assert quantile_path.exists()
    assert quantile_path.stat().st_size > 0
    assert quantile_spread_path.exists()
    assert quantile_spread_path.stat().st_size > 0
    assert quantile_cumulative_path.exists()
    assert quantile_cumulative_path.stat().st_size > 0
    assert benchmark_risk_path.exists()
    assert benchmark_risk_path.stat().st_size > 0


def test_save_grouped_diagnostic_charts_write_pngs(tmp_path: Path) -> None:
    """Grouped diagnostic charts should render to disk."""
    grouped_ic_series = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
            ),
            "group_column": [
                "classification_sector",
                "classification_sector",
                "classification_sector",
                "classification_sector",
            ],
            "group_value": ["Technology", "Consumer", "Technology", "Consumer"],
            "ic": [0.4, -0.2, 0.3, 0.1],
            "observations": [4.0, 3.0, 4.0, 3.0],
        }
    )
    grouped_ic_summary = pd.DataFrame(
        {
            "group_column": ["classification_sector", "classification_sector"],
            "group_value": ["Technology", "Consumer"],
            "mean_ic": [0.4, -0.2],
            "valid_periods": [3.0, 2.0],
        }
    )
    grouped_coverage_by_date = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"]
            ),
            "group_column": [
                "classification_sector",
                "classification_sector",
                "classification_sector",
                "classification_sector",
            ],
            "group_value": ["Technology", "Consumer", "Technology", "Consumer"],
            "joint_coverage_ratio": [1.0, 0.5, 0.75, 1.0],
            "usable_rows": [4.0, 2.0, 3.0, 3.0],
        }
    )
    grouped_coverage_summary = pd.DataFrame(
        {
            "group_column": ["classification_sector", "classification_sector"],
            "group_value": ["Technology", "Consumer"],
            "signal_coverage_ratio": [1.0, 0.8],
            "forward_return_coverage_ratio": [0.9, 0.7],
            "joint_coverage_ratio": [0.9, 0.6],
        }
    )

    grouped_ic_timeseries_path = save_grouped_ic_timeseries_chart(
        grouped_ic_series,
        tmp_path / "grouped_ic_timeseries.png",
    )
    grouped_ic_path = save_grouped_ic_summary_chart(
        grouped_ic_summary,
        tmp_path / "grouped_ic.png",
    )
    grouped_coverage_timeseries_path = save_grouped_coverage_timeseries_chart(
        grouped_coverage_by_date,
        tmp_path / "grouped_coverage_timeseries.png",
    )
    grouped_coverage_path = save_grouped_coverage_summary_chart(
        grouped_coverage_summary,
        tmp_path / "grouped_coverage.png",
    )

    assert grouped_ic_timeseries_path.exists()
    assert grouped_ic_timeseries_path.stat().st_size > 0
    assert grouped_ic_path.exists()
    assert grouped_ic_path.stat().st_size > 0
    assert grouped_coverage_timeseries_path.exists()
    assert grouped_coverage_timeseries_path.stat().st_size > 0
    assert grouped_coverage_path.exists()
    assert grouped_coverage_path.stat().st_size > 0


def test_save_coverage_summary_chart_rejects_missing_fields(tmp_path: Path) -> None:
    """Coverage chart input should fail loudly when required fields are missing."""
    summary = pd.Series({"signal_coverage_ratio": 0.5, "joint_coverage_ratio": 0.4})

    with pytest.raises(VisualizationError, match="missing required fields"):
        save_coverage_summary_chart(summary, tmp_path / "coverage.png")


def test_save_coverage_summary_chart_rejects_non_finite_scalar(
    tmp_path: Path,
) -> None:
    """Coverage chart scalar values should fail fast on non-finite inputs."""
    summary = pd.Series(
        {
            "signal_coverage_ratio": 0.5,
            "forward_return_coverage_ratio": float("inf"),
            "joint_coverage_ratio": 0.4,
        }
    )

    with pytest.raises(
        VisualizationError,
        match="forward_return_coverage_ratio must be a finite float",
    ):
        save_coverage_summary_chart(summary, tmp_path / "coverage.png")


def test_save_nav_overview_chart_rejects_missing_required_columns(
    tmp_path: Path,
) -> None:
    """Chart frame validation should preserve required-column error semantics."""
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02"]),
            "net_nav": [1.0],
        }
    )

    with pytest.raises(
        VisualizationError,
        match="nav chart input is missing required columns: gross_nav",
    ):
        save_nav_overview_chart(frame, tmp_path / "nav.png")


def test_save_grouped_diagnostic_charts_reject_missing_fields(
    tmp_path: Path,
) -> None:
    """Grouped chart inputs should fail loudly when required columns are missing."""
    with pytest.raises(VisualizationError, match="missing required columns"):
        save_grouped_ic_summary_chart(
            pd.DataFrame(
                {
                    "group_column": ["classification_sector"],
                    "group_value": ["Technology"],
                    "mean_ic": [0.4],
                }
            ),
            tmp_path / "grouped_ic.png",
        )

    with pytest.raises(VisualizationError, match="missing required columns"):
        save_grouped_ic_timeseries_chart(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-02"]),
                    "group_column": ["classification_sector"],
                    "group_value": ["Technology"],
                    "ic": [0.4],
                }
            ),
            tmp_path / "grouped_ic_timeseries.png",
        )

    with pytest.raises(VisualizationError, match="missing required columns"):
        save_grouped_coverage_summary_chart(
            pd.DataFrame(
                {
                    "group_column": ["classification_sector"],
                    "group_value": ["Technology"],
                    "joint_coverage_ratio": [0.9],
                }
            ),
            tmp_path / "grouped_coverage.png",
        )

    with pytest.raises(VisualizationError, match="missing required columns"):
        save_grouped_coverage_timeseries_chart(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-02"]),
                    "group_column": ["classification_sector"],
                    "group_value": ["Technology"],
                    "joint_coverage_ratio": [0.9],
                }
            ),
            tmp_path / "grouped_coverage_timeseries.png",
        )


def test_save_ic_decay_chart_rejects_missing_fields(tmp_path: Path) -> None:
    """IC decay chart input should fail loudly when required fields are missing."""
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02"]),
            "horizon": [1.0],
            "ic": [0.5],
        }
    )

    with pytest.raises(VisualizationError, match="missing required columns"):
        save_ic_decay_chart(frame, tmp_path / "ic_decay.png")


def test_save_coverage_timeseries_and_compare_summary_charts_write_pngs(
    tmp_path: Path,
) -> None:
    """Coverage-through-time and compare summary charts should render to disk."""
    coverage_by_date = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "signal_coverage_ratio": [0.5, 1.0],
            "forward_return_coverage_ratio": [1.0, 0.5],
            "joint_coverage_ratio": [0.5, 0.5],
        }
    )
    compare_summary = pd.DataFrame(
        {
            "run_id": ["run-a", "run-b"],
            "command": ["sweep-signal", "walk-forward-signal"],
            "summary_cumulative_return": [0.10, 0.05],
            "summary_sharpe_ratio": [1.2, 0.8],
            "summary_mean_ic": [0.3, 0.2],
        }
    )

    coverage_path = save_coverage_timeseries_chart(
        coverage_by_date,
        tmp_path / "coverage_timeseries.png",
    )
    compare_path = save_compare_summary_chart(
        compare_summary,
        tmp_path / "compare_summary.png",
    )

    assert coverage_path.exists()
    assert coverage_path.stat().st_size > 0
    assert compare_path.exists()
    assert compare_path.stat().st_size > 0
