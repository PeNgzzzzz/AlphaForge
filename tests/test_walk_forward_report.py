"""Cross-check walk-forward HTML, chart inputs and the saved accounting tables."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from shutil import copyfile
from statistics import mean, stdev
from xml.etree import ElementTree

import pandas as pd
import pytest

from alphaforge.analytics import (
    AnalyticsError,
    CostShocks,
    WalkForwardError,
    compute_parameter_stability,
)
from alphaforge.cli.comparison import build_compare_runs_report
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.walk_forward_html import render_walk_forward_section
from alphaforge.cli.walk_forward_report import (
    WalkForwardReport,
    build_walk_forward_report,
    load_walk_forward_report,
)
from alphaforge.common.csv_io import read_csv_round_trip


def _report_table(html: str, label: str) -> ElementTree.Element:
    """Select one named table without matching the plain-text report."""
    tables = [ElementTree.fromstring(tag) for tag in re.findall(r"<table\b.*?</table>", html, re.S)]
    matches = [table for table in tables if table.get("aria-label") == label]
    assert len(matches) == 1
    return matches[0]


def _fold_table(html: str) -> ElementTree.Element:
    return _report_table(html, "Performance by fold")


def _fold_rows(html: str) -> list[dict[str, str]]:
    table = _fold_table(html)
    columns = ["".join(cell.itertext()).strip() for cell in table.findall("thead/tr/th")]
    return [
        dict(zip(columns, ("".join(cell.itertext()).strip() for cell in row), strict=True))
        for row in table.findall("tbody/tr")
    ]


def _render_section(report: WalkForwardReport) -> str:
    return render_walk_forward_section(
        report.summary, chart={"filename": "oos.png", "description": "OOS NAV"},
        standalone=True, folds=report.folds, attribution=report.attribution,
        cost_sensitivity=report.cost_sensitivity,
        stability=report.stability,
    )


@pytest.fixture(scope="module")
def weekly_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("weekly_walk_forward")
    assert main([
        "walk-forward-signal",
        "--config", "configs/stage2_execution_example.toml",
        "--parameter", "lookback", "--values", "1", "2", "3",
        "--train-periods", "4", "--test-periods", "2",
        "--artifact-dir", str(directory),
    ]) == 0
    return directory


@pytest.fixture(scope="module")
def benchmark_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("indexed_benchmark")
    assert main([
        "walk-forward-signal",
        "--config", "configs/stage3_benchmark_example.toml",
        "--parameter", "lookback", "--values", "1", "2", "3",
        "--train-periods", "4", "--test-periods", "2",
        "--experiment-root", str(root),
    ]) == 0
    return Path(pd.read_csv(root / "runs.csv").loc[0, "artifact_dir"])


def test_fold_table_shows_realized_accounting_without_benchmark(weekly_run: Path) -> None:
    html = (weekly_run / "index.html").read_text(encoding="utf-8")
    assert 'href="#cross-fold-trades"' not in html
    assert 'id="cross-fold-trades"' not in html
    assert 'aria-label="Cross-fold trades"' not in html
    rows = _fold_rows(html)
    assert [row["Fold"] for row in rows] == ["1", "2", "3"]
    assert [row["lookback"] for row in rows] == ["1", "2", "2"]
    assert rows[0] == {
        "Fold": "1", "Test dates": "2024-01-08 – 2024-01-09", "lookback": "1",
        "Days": "2", "Net return": "+2.22%", "Turnover": "75.00%", "Cost (bp)": "3.75",
    }
    # The second fold switches winners but does not trade. The third keeps its winner.
    assert [row["Turnover"] for row in rows] == ["75.00%", "0.00%", "23.74%"]
    assert [row["Cost (bp)"] for row in rows] == ["3.75", "0.00", "1.19"]
    assert [row["Net return"] for row in rows] == ["+2.22%", "+1.86%", "+2.49%"]


def test_stability_tables_show_all_candidates_and_the_actual_switching_path(weekly_run: Path) -> None:
    report = load_walk_forward_report(weekly_run)
    html = (weekly_run / "index.html").read_text()
    assert 'href="candidate_folds.csv"' in html and 'href="parameter_stability.csv"' in html
    overview = _report_table(html, "Parameter stability")
    assert [cell.text for cell in overview.findall("thead/tr/th")] == [
        "lookback", "Selected", "Scored", "Avg. rank", "Train (bp/day)", "Test (bp/day)",
        "Gap (bp/day)", "Fixed return",
    ]
    summary = [[cell.text for cell in row] for row in overview.findall("tbody/tr")]
    assert summary[0] == ["1", "1/3 (33.3%)", "3/3", "2.33", "+52.15", "+81.28", "+29.13", "+4.97%"]
    assert [row[1] for row in summary] == ["1/3 (33.3%)", "2/3 (66.7%)", "0/3 (0.0%)"]
    assert "+56.61 bp/day" in html
    gaps = _report_table(html, "Selected path by fold")
    for row, fold in zip(gaps.findall("tbody/tr"), report.folds.itertuples(), strict=True):
        train = (1 + fold.train_cumulative_return) ** 0.25 - 1
        test = (1 + fold.test_cumulative_return) ** 0.5 - 1
        cells = [cell.text for cell in row]
        assert cells[:2] == [str(int(fold.fold_index)), str(int(fold.selected_parameter_value))]
        assert cells[3] == f"{fold.test_cumulative_return:+.2%}"
        assert cells[-1] == f"{(test - train) * 10_000:+.2f}"
    matrix = _report_table(html, "Net return by test fold")
    assert [cell.text for cell in matrix.findall("thead/tr/th")] == ["lookback", "1", "2", "3"]
    rows = matrix.findall("tbody/tr")
    assert [row.find("th").text for row in rows] == ["1", "2", "3"]
    for index, winner in enumerate([1, 2, 2]):
        assert [
            int(row.find("th").text) for row in rows
            if row.findall("td")[index].find('span[@aria-label="Training winner"]') is not None
        ] == [winner]
    assert [cell.text for cell in matrix.findall("tfoot/tr/td")] == [
        f"{ret:+.2%}" for ret in report.folds["test_cumulative_return"]
    ]
    assert len(report.stability.candidate_folds) == 9
    assert report.stability.by_parameter["selection_count"].tolist() == [1, 2, 0]


@pytest.mark.parametrize("metric", ["sharpe_ratio", "mean_ic"])
def test_unscored_candidates_round_trip_without_affecting_the_winner(tmp_path, metric) -> None:
    assert main([
        "walk-forward-signal", "--config", "configs/momentum_example.toml",
        "--parameter", "lookback", "--values", "2", "3", "12",
        "--train-periods", "4", "--test-periods", "2", "--selection-metric", metric,
        "--artifact-dir", str(tmp_path),
    ]) == 0
    report = load_walk_forward_report(tmp_path)
    summary = report.stability.by_parameter
    assert summary["valid_score_count"].tolist() == [3, 2, 0]
    assert summary.loc[2, "selection_frequency"] == 0
    assert pd.isna(summary.loc[2, "mean_realized_daily_return_gap"])
    rows = report.stability.candidate_folds
    assert rows["train_selection_score"].equals(rows[f"train_{metric}"])
    assert rows.loc[rows["parameter_value"] == 12, "train_rank"].isna().all()
    assert rows.loc[rows["selected"], "parameter_value"].tolist() == (
        report.folds["selected_parameter_value"].tolist()
    )
    table = _report_table((tmp_path / "index.html").read_text(), "Parameter stability")
    assert [cell.text for cell in table.findall("tbody/tr")[-1]][:4] == [
        "12", "0/3 (0.0%)", "0/3", "N/A",
    ]


def test_combined_report_rebuilds_stability_without_rerunning_the_source(
    benchmark_run: Path, tmp_path: Path
) -> None:
    source, dest = tmp_path / "source", tmp_path / "combined"
    source.mkdir()
    for name in ("results.csv", "oos_daily.csv", "candidate_folds.csv"):
        copyfile(benchmark_run / name, source / name)
    meta = json.loads((benchmark_run / "metadata.json").read_text())
    meta["config"] = "no-longer-available.toml"
    (source / "metadata.json").write_text(json.dumps(meta))
    assert main([
        "report", "--config", "configs/momentum_example.toml",
        "--walk-forward-dir", str(source), "--artifact-dir", str(dest),
    ]) == 0
    assert not (source / "parameter_stability.csv").exists()
    combined = json.loads((dest / "metadata.json").read_text())
    for name, count in [("candidate_folds", 9), ("parameter_stability", 3)]:
        filename = f"{name}.csv"
        assert (dest / filename).read_bytes() == (benchmark_run / filename).read_bytes()
        assert combined["additional_tables"][name] == {"path": filename, "row_count": count}
    for label in ("Parameter stability", "Selected path by fold", "Net return by test fold"):
        original = _report_table((benchmark_run / "index.html").read_text(), label)
        restored = _report_table((dest / "index.html").read_text(), label)
        assert ElementTree.tostring(original) == ElementTree.tostring(restored)


@pytest.mark.parametrize(
    ("filename", "column", "value"),
    [
        ("candidate_folds", "selected", False),
        ("candidate_folds", "test_start", "2024-01-12"),
        ("candidate_folds", "train_rank", 3),
        ("candidate_folds", "daily_return_gap", 0.0),
        ("candidate_folds", "realized_test_daily_return", math.nan),
        ("candidate_folds", "realized_test_cumulative_return", 0),
        ("parameter_stability", "selection_frequency", 1.0),
        ("parameter_stability", "fixed_oos_cumulative_return", -0.04),
    ],
)
def test_saved_stability_cannot_contradict_training_or_fold_evidence(
    weekly_run: Path, tmp_path: Path, filename: str, column: str, value: object,
) -> None:
    for name in ("metadata.json", "results.csv", "oos_daily.csv", "candidate_folds.csv"):
        copyfile(weekly_run / name, tmp_path / name)
    table = read_csv_round_trip(weekly_run / f"{filename}.csv")
    table.loc[0, column] = value
    table.to_csv(tmp_path / f"{filename}.csv", index=False)
    with pytest.raises(WorkflowError, match=column):
        load_walk_forward_report(tmp_path)


def test_saved_stability_requires_candidate_evidence(weekly_run: Path, tmp_path: Path) -> None:
    for name in ("metadata.json", "results.csv", "oos_daily.csv", "parameter_stability.csv"):
        copyfile(weekly_run / name, tmp_path / name)
    with pytest.raises(WorkflowError, match="candidate_folds.csv"):
        load_walk_forward_report(tmp_path)


@pytest.mark.filterwarnings("error")
def test_candidate_round_trip_preserves_a_one_ulp_win(weekly_run: Path, tmp_path: Path) -> None:
    for name in ("metadata.json", "results.csv", "oos_daily.csv"):
        copyfile(weekly_run / name, tmp_path / name)
    folds = read_csv_round_trip(weekly_run / "results.csv")
    candidates = read_csv_round_trip(weekly_run / "candidate_folds.csv")
    # A rounded tie in fold 2 would incorrectly award the win to candidate 1.
    score = folds.loc[1, "train_selection_score"]
    first = candidates["fold_index"].eq(2) & candidates["parameter_value"].eq(1)
    candidates.loc[first, "train_cumulative_return"] = math.nextafter(score, -math.inf)
    expected = compute_parameter_stability(
        folds, candidates, values=[1, 2, 3], train_periods=4, test_periods=2,
    )
    # The first fold is a real tie. Reversing the CSV must not change the --values order.
    expected.candidate_folds.iloc[::-1].to_csv(tmp_path / "candidate_folds.csv", index=False)
    loaded = load_walk_forward_report(tmp_path).stability
    pd.testing.assert_frame_equal(loaded.candidate_folds, expected.candidate_folds, check_exact=True)
    pd.testing.assert_frame_equal(loaded.by_parameter, expected.by_parameter, check_exact=True)
    assert loaded.candidate_folds.loc[first, "train_rank"].item() == 2
    tied = loaded.candidate_folds.loc[lambda rows: rows["fold_index"].eq(1)]
    assert tied["train_rank"].tolist() == [1, 1, 1]
    assert tied.loc[tied["selected"], "parameter_value"].tolist() == [1]
    assert tied["train_sharpe_ratio"].isna().all()


@pytest.mark.parametrize(
    ("key", "wrong"), [("selection_distribution", {"1": 2, "2": 1}), ("selected_parameter_values", [1])]
)
def test_stability_checks_the_winners_in_metadata(weekly_run, tmp_path, key, wrong) -> None:
    for name in ("results.csv", "oos_daily.csv", "candidate_folds.csv"):
        copyfile(weekly_run / name, tmp_path / name)
    meta = json.loads((weekly_run / "metadata.json").read_text())
    meta[key] = wrong
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(WorkflowError, match=key):
        load_walk_forward_report(tmp_path)


def test_cost_table_uses_the_continuous_path_and_compounded_differences(weekly_run: Path) -> None:
    html = (weekly_run / "index.html").read_text()
    assert 'href="oos_cost_sensitivity.csv"' in html
    table = _report_table(html, "Cost sensitivity")
    assert [cell.text for cell in table.findall("thead/tr/th")] == [
        "Scenario", "Net return", "Change (bp)", "Sharpe (ann.)", "Max drawdown", "Cost (bp)",
    ]
    rows = [[cell.text for cell in row] for row in table.findall("tbody/tr")]
    assert len(rows) == 8
    assert rows[0] == ["Baseline", "+6.71%", "0.00", "85.04", "0.00%", "4.94"]
    assert rows[1] == ["No costs", "+6.76%", "+5.21", "83.96", "0.00%", "0.00"]
    assert rows[6] == ["Borrow +100 bp/yr", *rows[0][1:]]
    assert rows[7] == ["Combined increases", "+6.65%", "-6.25", "85.80", "0.00%", "10.86"]
    report = load_walk_forward_report(weekly_run)
    assert report.summary["cost_shocks_bps"] == {
        "commission_bps": 1, "slippage_bps": 5, "annual_borrow_bps": 100,
    }
    costs = report.cost_sensitivity.set_index("scenario")
    assert costs.loc["baseline", "cumulative_return"] == pytest.approx(
        report.summary["cumulative_return"]
    )
    assert costs.loc["no_cost", "cumulative_return"] == pytest.approx(
        math.prod(1 + report.daily["gross_return"]) - 1
    )


def test_cost_table_preserves_fractional_rate_inputs(weekly_run: Path) -> None:
    original = load_walk_forward_report(weekly_run)
    report = build_walk_forward_report(
        original.daily, original.folds, json.loads((weekly_run / "metadata.json").read_text()),
        cost_shocks=CostShocks(-0.0, 0.12345678, 100.0001),
    )
    table = _report_table(_render_section(report), "Cost sensitivity")
    assert [cell.text for cell in table.findall("tbody/tr/th")][4:7] == [
        "Commission +0 bp", "Slippage +0.12345678 bp", "Borrow +100.0001 bp/yr",
    ]


def test_custom_cost_shocks_survive_indexing_and_attachment_without_changing_the_run(
    weekly_run: Path, tmp_path: Path
) -> None:
    root, dest = tmp_path / "indexed", tmp_path / "report"
    assert main([
        "walk-forward-signal", "--config", "configs/stage2_execution_example.toml",
        "--parameter", "lookback", "--values", "1", "2", "3",
        "--train-periods", "4", "--test-periods", "2",
        "--cost-shocks-bps", "2", "3", "252", "--experiment-root", str(root),
    ]) == 0
    source = Path(pd.read_csv(root / "runs.csv").loc[0, "artifact_dir"])
    for name in (
        "results", "oos_daily", "oos_positions", "oos_trades", "oos_attribution",
        "candidate_folds", "parameter_stability",
    ):
        assert (source / f"{name}.csv").read_bytes() == (weekly_run / f"{name}.csv").read_bytes()
    daily = pd.read_csv(source / "oos_daily.csv")
    returns = daily["net_return"] - daily["turnover"] * 0.0005
    csv = "oos_cost_sensitivity.csv"
    costs = pd.read_csv(source / csv).set_index("scenario")
    combined = costs.loc["combined"]
    assert combined["cumulative_return"] == pytest.approx(math.prod(1 + returns) - 1)
    assert combined["sharpe_ratio"] == pytest.approx(mean(returns) / stdev(returns) * math.sqrt(252))
    original = {file: file.read_bytes() for file in source.rglob("*") if file.is_file()}
    assert main([
        "report", "--config", "configs/momentum_example.toml",
        "--walk-forward-dir", str(source), "--artifact-dir", str(dest),
    ]) == 0
    assert all(file.read_bytes() == contents for file, contents in original.items())
    assert (dest / csv).read_bytes() == (source / csv).read_bytes()
    for name in ("candidate_folds.csv", "parameter_stability.csv"):
        assert (dest / name).read_bytes() == (source / name).read_bytes()
    for directory in (source, dest):
        metadata = json.loads((directory / "metadata.json").read_text())
        assert metadata["walk_forward"]["cost_shocks_bps"] == {
            "commission_bps": 2, "slippage_bps": 3, "annual_borrow_bps": 252,
        }
        assert metadata["additional_tables"]["oos_cost_sensitivity"] == {"path": csv, "row_count": 8}
        html = (directory / "index.html").read_text()
        assert f'href="{csv}"' in html
        table = _report_table(html, "Cost sensitivity")
        assert [cell.text for cell in table.findall("tbody/tr/th")][4:7] == [
            "Commission +2 bp", "Slippage +3 bp", "Borrow +252 bp/yr",
        ]


@pytest.mark.parametrize(
    ("arg", "values", "message"),
    [
        ("--output", ["2", "3", "252"], "requires --artifact-dir or --experiment-root"),
        ("--artifact-dir", ["-1", "2", "3"], "commission_bps"),
        ("--experiment-root", ["1", "inf", "3"], "slippage_bps"),
        ("--artifact-dir", ["1", "2", "nan"], "annual_borrow_bps"),
    ],
)
def test_invalid_cost_options_fail_before_export(tmp_path: Path, capsys, arg, values, message) -> None:
    dest = tmp_path / "run"
    assert main([
        "walk-forward-signal", "--config", "configs/stage2_execution_example.toml",
        "--parameter", "lookback", "--values", "1", "--train-periods", "4", "--test-periods", "2",
        "--cost-shocks-bps", *values, arg, str(dest),
    ]) == 1
    assert message in capsys.readouterr().err
    assert not dest.exists()


def test_exhausted_cost_scenario_round_trips_with_blank_metrics(tmp_path: Path) -> None:
    assert main([
        "walk-forward-signal", "--config", "configs/stage2_execution_example.toml",
        "--parameter", "lookback", "--values", "1", "--train-periods", "4", "--test-periods", "2",
        "--cost-shocks-bps", "50000", "0", "0", "--artifact-dir", str(tmp_path),
    ]) == 0
    saved = load_walk_forward_report(tmp_path).cost_sensitivity.set_index("scenario")
    assert saved.loc["commission", "status"] == "non_positive_growth"
    assert pd.isna(saved.loc["commission", "return_delta"])
    assert saved.loc["baseline", "status"] == "ok"
    table = _report_table((tmp_path / "index.html").read_text(), "Cost sensitivity")
    assert [cell.text for cell in table.findall('tbody/tr/td[@colspan="4"]')] == [
        "Non-positive daily growth", "Non-positive daily growth",
    ]


@pytest.mark.parametrize(
    ("column", "value"),
    [("scenario", "extra"), ("status", "invalid"), ("sharpe_ratio", math.nan), ("return_delta", 0.02)],
)
def test_saved_cost_table_must_match_recomputed_scenarios(
    weekly_run: Path, tmp_path: Path, column: str, value: object
) -> None:
    for name in ("metadata.json", "results.csv", "oos_daily.csv"):
        copyfile(weekly_run / name, tmp_path / name)
    saved = pd.read_csv(weekly_run / "oos_cost_sensitivity.csv")
    saved.loc[0, column] = value
    saved.to_csv(tmp_path / "oos_cost_sensitivity.csv", index=False)
    with pytest.raises(WorkflowError, match=column):
        load_walk_forward_report(tmp_path)


def test_report_checks_saved_shocks_and_actual_short_exposure(weekly_run: Path) -> None:
    report = load_walk_forward_report(weekly_run)
    metadata = json.loads((weekly_run / "metadata.json").read_text())
    metadata["walk_forward"]["cost_shocks_bps"].pop("slippage_bps")
    with pytest.raises(WorkflowError, match="cost_shocks_bps"):
        build_walk_forward_report(report.daily, report.folds, metadata)
    metadata["walk_forward"].pop("cost_shocks_bps")
    with pytest.raises(AnalyticsError, match="short_exposure"):
        build_walk_forward_report(
            report.daily.assign(short_exposure=0.2), report.folds, metadata,
            positions=pd.read_csv(weekly_run / "oos_positions.csv"),
            trades=pd.read_csv(weekly_run / "oos_trades.csv"),
        )


def test_attribution_tables_show_portfolio_and_fold_bases(weekly_run: Path) -> None:
    html = (weekly_run / "index.html").read_text(encoding="utf-8")
    assert 'href="oos_attribution.csv"' in html
    overall = _report_table(html, "Return attribution for all test days")
    assert [cell.text for cell in overall.findall("thead/tr/th")] == [
        "Symbol", "Net (bp)", "Gross (bp)", "Trading (bp)", "Borrow (bp)", "Turnover",
    ]
    assert [cell.text for cell in overall.findall("tbody/tr/th")] == [
        "AAPL", "XOM", "MSFT", "NFLX",
    ]
    # The headline sums daily fee rates (4.94 bp). Linked costs use opening NAV.
    assert ["".join(cell.itertext()) for cell in overall.findall("tfoot/tr/td")] == [
        "+671.12", "+676.12", "5.00", "0.00", "98.74%",
    ]
    returns = pd.read_csv(weekly_run / "results.csv")["test_cumulative_return"]
    for index, net_return in enumerate(returns, start=1):
        assert f'href="#attribution-fold-{index}"' in html
        assert f'id="attribution-fold-{index}"' in html
        table = _report_table(html, f"Return attribution for fold {index}")
        assert len(table.findall("tbody/tr")) == 4
        assert "".join(table.find("tfoot/tr/td").itertext()) == f"{net_return * 10_000:+.2f}"


def test_combined_report_rebuilds_legacy_attribution_from_original_ledgers(
    benchmark_run: Path, tmp_path: Path
) -> None:
    source, dest = tmp_path / "source", tmp_path / "combined"
    source.mkdir()
    for name in ("results", "oos_daily", "oos_positions", "oos_trades"):
        copyfile(benchmark_run / f"{name}.csv", source / f"{name}.csv")
    metadata = json.loads((benchmark_run / "metadata.json").read_text())
    metadata["additional_tables"].pop("oos_attribution")
    (source / "metadata.json").write_text(json.dumps(metadata))
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    assert main([
        "report", "--config", "configs/momentum_example.toml",
        "--walk-forward-dir", str(source), "--artifact-dir", str(dest),
    ]) == 0
    assert original == {path.name: path.read_bytes() for path in source.iterdir()}
    assert (dest / "oos_attribution.csv").read_bytes() == (benchmark_run / "oos_attribution.csv").read_bytes()
    combined = json.loads((dest / "metadata.json").read_text())
    assert combined["additional_tables"]["oos_attribution"]["row_count"] == 12
    html = (dest / "index.html").read_text()
    assert 'href="oos_attribution.csv"' in html
    assert "oos_positions.csv" not in html and "oos_trades.csv" not in html
    original_html = (benchmark_run / "index.html").read_text()
    for label in ("Return attribution for all test days", "Return attribution for fold 2"):
        assert ElementTree.tostring(_report_table(html, label)) == ElementTree.tostring(
            _report_table(original_html, label)
        )


def test_saved_attribution_cannot_move_contribution_between_symbols(
    weekly_run: Path, tmp_path: Path
) -> None:
    for name in ("metadata.json", "results.csv", "oos_daily.csv", "oos_positions.csv", "oos_trades.csv"):
        copyfile(weekly_run / name, tmp_path / name)
    attribution = pd.read_csv(weekly_run / "oos_attribution.csv")
    attribution.loc[0, "net_return_contribution"] += 0.01
    attribution.loc[1, "net_return_contribution"] -= 0.01
    attribution.to_csv(tmp_path / "oos_attribution.csv", index=False)
    with pytest.raises(WorkflowError, match="net_return_contribution"):
        load_walk_forward_report(tmp_path)


def test_attribution_requires_a_complete_pair_and_escapes_symbols(
    weekly_run: Path, tmp_path: Path
) -> None:
    for name in ("metadata.json", "results.csv", "oos_daily.csv"):
        copyfile(weekly_run / name, tmp_path / name)
    symbols = {"AAPL": "000001", "MSFT": "NA", "XOM": "<ABC> & Co"}
    for name in ("oos_positions.csv", "oos_trades.csv"):
        table = read_csv_round_trip(weekly_run / name)
        table["symbol"] = table["symbol"].replace(symbols)
        table.to_csv(tmp_path / name, index=False)
        if name == "oos_positions.csv":
            with pytest.raises(WorkflowError, match="oos_trades.csv"):
                load_walk_forward_report(tmp_path)
    report = load_walk_forward_report(tmp_path)
    html = _render_section(report)
    assert "<ABC>" not in html and "&lt;ABC&gt; &amp; Co" in html
    all_days = _report_table(html, "Return attribution for all test days")
    assert {cell.text for cell in all_days.findall("tbody/tr/th")} == {*symbols.values(), "NFLX"}


def test_indexed_fold_table_uses_window_returns_and_active_risk(benchmark_run: Path) -> None:
    rows = _fold_rows((benchmark_run / "index.html").read_text(encoding="utf-8"))
    assert len(rows) == 3
    assert rows[0]["Benchmark"] == "+0.90%"
    assert rows[0]["Excess"] == "+1.31%"
    assert rows[0]["TE (ann.)"] == "1.40%"
    assert rows[0]["IR (ann.)"] == "117.63"
    assert rows[1]["Test dates"] == "2024-01-10 – 2024-01-11"
    assert rows[1]["Excess"] == "+1.55%"
    assert rows[2]["Excess"] == "+1.57%"
    assert [row["Days"] for row in rows] == ["2", "2", "2"]


def test_single_day_folds_keep_repeated_winners_and_use_local_risk(tmp_path: Path) -> None:
    assert main([
        "walk-forward-signal", "--config", "configs/stage3_benchmark_example.toml",
        "--parameter", "lookback", "--values", "2", "--train-periods", "4",
        "--test-periods", "1", "--artifact-dir", str(tmp_path),
    ]) == 0
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    rows = _fold_rows(html)
    daily = pd.read_csv(tmp_path / "oos_daily.csv")
    assert [row["Test dates"] for row in rows] == daily["date"].tolist()
    assert len(rows) == 6
    assert all(row["lookback"] == "2" and row["Days"] == "1" for row in rows)
    assert "No parameter switches" in html
    assert not _fold_table(html).findall('.//td[@title="Parameter changed"]')
    # The pooled path has six paired returns, but no fold can estimate volatility.
    assert load_walk_forward_report(tmp_path).summary["tracking_error"] > 0
    assert all(row["TE (ann.)"] == row["IR (ann.)"] == "N/A" for row in rows)


def test_fold_table_escapes_the_selected_parameter(weekly_run: Path) -> None:
    report = load_walk_forward_report(weekly_run)
    parameter = "window <days> & lookback"
    report.summary["parameter"] = parameter
    html = _render_section(report)
    assert parameter not in html
    assert _fold_rows(html)[0][parameter] == "1"


def test_fold_table_formats_losses_and_small_nonzero_values(benchmark_run: Path) -> None:
    report = load_walk_forward_report(benchmark_run)
    report.folds.loc[0, "test_cumulative_return"] = -0.0123
    report.folds.loc[0, "test_benchmark_cumulative_return"] = 0.00002
    report.folds.loc[0, "test_excess_cumulative_return"] = -0.00001
    report.folds.loc[0, "test_total_turnover"] = 0.000001
    report.folds.loc[0, "test_transaction_cost"] = 0.0000001
    report.folds.loc[0, "test_tracking_error"] = 0.000001
    report.folds.loc[0, "test_information_ratio"] = -1.25
    row = _fold_rows(_render_section(report))[0]
    assert row["Net return"] == "-1.23%"
    assert row["Benchmark"] == "+0.002%"
    assert row["Excess"] == "-0.001%"
    assert row["Turnover"] == "<0.01%"
    assert row["Cost (bp)"] == "<0.01"
    assert row["TE (ann.)"] == "<0.01%"
    assert row["IR (ann.)"] == "-1.25"


def test_benchmark_report_matches_index_fold_csv_and_saved_ledger(benchmark_run: Path) -> None:
    report = load_walk_forward_report(benchmark_run)
    metadata = json.loads((benchmark_run / "metadata.json").read_text(encoding="utf-8"))
    registry = json.loads((benchmark_run.parent / "registry.json").read_text(encoding="utf-8"))
    assert registry["runs"][0]["summary"]["overall_summary"] == metadata["overall_summary"]
    assert report.summary == metadata["walk_forward"]
    assert report.summary["benchmark_name"] == "Synthetic Benchmark"
    assert report.summary["ending_benchmark_nav"] == pytest.approx(1.0211573982967126)
    assert report.summary["excess_cumulative_return"] == pytest.approx(0.04500217287223229)
    assert report.summary["max_relative_drawdown"] == 0.0
    active = (report.daily["net_return"] - report.daily["benchmark_return"]).tolist()
    assert report.summary["active_observations"] == len(active) == 6
    assert report.summary["tracking_error"] == pytest.approx(stdev(active) * math.sqrt(252))
    assert report.summary["information_ratio"] == pytest.approx(
        mean(active) / stdev(active) * math.sqrt(252)
    )
    for key in ("active_observations", "tracking_error", "information_ratio"):
        assert report.summary[key] == metadata["overall_summary"][key]
    assert report.folds["test_active_observations"].tolist() == [2, 2, 2]
    assert report.folds["test_benchmark_cumulative_return"].tolist() == pytest.approx(
        [1.005 * 1.004 - 1, 0.997 * 1.006 - 1, 1.004 * 1.005 - 1]
    )
    html = (benchmark_run / "index.html").read_text(encoding="utf-8")
    assert "Synthetic Benchmark" in html and "1.0212" in html
    assert "Cumulative excess" in html and "4.50%" in html
    assert "Max relative drawdown" in html and "2.12%" in html
    assert "Paired days" in html and "252-day" in html
    assert "Tracking error (ann.)" in html and "3.21%" in html
    assert "Information ratio (ann.)" in html and "57.95" in html
    assert "57.95%" not in html
    text = (benchmark_run / "report.txt").read_text(encoding="utf-8")
    assert "OOS Benchmark Return: 2.12%" in text
    assert "OOS Cumulative Excess Return: 4.50%" in text
    assert "OOS Max Relative Drawdown: 0.00%" in text
    assert "OOS Active Observations: 6" in text
    assert "OOS Tracking Error: 3.21%" in text
    assert "OOS Information Ratio: 57.95" in text
    comparison = build_compare_runs_report(benchmark_run.parent, run_ids=[benchmark_run.name])
    assert "test_excess_cumulative_return" in comparison
    assert "test_max_relative_drawdown" in comparison
    assert "test_active_observations" in comparison
    assert "test_tracking_error" in comparison and "1.40%" in comparison
    assert "test_information_ratio" in comparison and "117.63" in comparison
    assert "117.63%" not in comparison


def test_attached_report_uses_saved_benchmark_without_reloading_it(
    benchmark_run: Path, tmp_path: Path
) -> None:
    source, dest = tmp_path / "source", tmp_path / "combined"
    source.mkdir()
    for filename in ("results.csv", "oos_daily.csv"):
        (source / filename).write_bytes((benchmark_run / filename).read_bytes())
    metadata = json.loads((benchmark_run / "metadata.json").read_text(encoding="utf-8"))
    benchmark = metadata["research_context"]["workflow_configuration"]["benchmark"]
    benchmark.update(name="Saved <benchmark> & costs", path="unavailable.csv")
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert main([
        "report", "--config", "configs/momentum_example.toml",
        "--walk-forward-dir", str(source), "--artifact-dir", str(dest),
    ]) == 0
    combined = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    assert combined["relative_performance_summary"] is None
    assert combined["walk_forward"]["benchmark_name"] == benchmark["name"]
    assert combined["walk_forward"]["tracking_error"] == metadata["overall_summary"][
        "tracking_error"
    ]
    assert combined["walk_forward"]["active_observations"] == 6
    assert "benchmark_nav" not in pd.read_csv(dest / "results.csv")
    assert "benchmark_nav" in pd.read_csv(dest / "oos_daily.csv")
    assert "test_max_relative_drawdown" in pd.read_csv(dest / "walk_forward_folds.csv")
    html = (dest / "index.html").read_text(encoding="utf-8")
    assert "Saved &lt;benchmark&gt; &amp; costs" in html
    assert "Saved <benchmark>" not in html
    assert "3.21%" in html and "57.95" in html
    assert _fold_rows(html) == _fold_rows((benchmark_run / "index.html").read_text(encoding="utf-8"))


def test_weekly_report_marks_changed_winner_even_without_trading(weekly_run: Path) -> None:
    metadata = json.loads((weekly_run / "metadata.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(weekly_run / "oos_daily.csv")
    summary = metadata["walk_forward"]
    assert summary["parameter_switches"] == [{
        "fold_index": 2,
        "decision_date": "2024-01-09",
        "date": "2024-01-10",
        "previous_value": 1,
        "selected_parameter_value": 2,
        "turnover": 0.0,
        "transaction_cost": 0.0,
    }]
    assert summary["switch_count"] == 1
    assert summary["ending_net_nav"] == pytest.approx(daily.iloc[-1]["net_nav"])
    assert summary["cumulative_return"] == pytest.approx((1 + daily["net_return"]).prod() - 1)
    assert summary["total_turnover"] == pytest.approx(daily["turnover"].sum())
    assert summary["total_transaction_cost"] == pytest.approx(daily["transaction_cost"].sum())
    assert summary["total_turnover"] != pytest.approx(daily["target_turnover"].sum())

    manifest = json.loads((weekly_run / "charts/manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == "walk-forward-signal"
    assert manifest["chart_count"] == 1
    assert manifest["charts"] == metadata["chart_bundle"]["charts"]
    assert manifest["charts"][0]["chart_id"] == "walk_forward_oos"
    assert (weekly_run / "charts" / manifest["charts"][0]["filename"]).is_file()
    html = (weekly_run / "index.html").read_text(encoding="utf-8")
    assert html.count('src="charts/walk_forward_oos.png"') == 1
    assert html.count("configs/stage2_execution_example.toml") == 1
    assert "Max relative drawdown" not in html
    assert "Paired days" not in html and "Tracking error (ann.)" not in html
    assert "information_ratio" not in summary
    assert "benchmark_name" not in summary
    assert "1 → 2" in html and "2 → 2" not in html
    assert "1.0671" in html and "98.74%" in html and "4.94 bp" in html
    for name in ("results", "oos_daily", "oos_positions", "oos_trades"):
        assert f'href="{name}.csv"' in html


def test_report_attaches_saved_run_without_mixing_samples(weekly_run: Path, tmp_path: Path) -> None:
    """An older CSV bundle can supply the OOS section without a chart or stored summary."""
    source = tmp_path / "saved"
    source.mkdir()
    for name in ("oos_daily.csv", "results.csv"):
        (source / name).write_bytes((weekly_run / name).read_bytes())
    metadata = json.loads((weekly_run / "metadata.json").read_text(encoding="utf-8"))
    summary = metadata.pop("walk_forward")
    metadata.pop("chart_bundle")
    metadata.pop("html_report_path")
    metadata["config"] = "weekly <example> & fees.toml"
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    dest = tmp_path / "report"
    assert main([
        "report", "--config", "configs/momentum_example.toml",
        "--walk-forward-dir", str(source), "--artifact-dir", str(dest),
    ]) == 0
    combined = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    assert combined["walk_forward"] == {**summary, "config": metadata["config"]}
    assert combined["config"] == "configs/momentum_example.toml"
    assert combined["row_count"] == len(pd.read_csv(dest / "results.csv")) == 10
    assert combined["additional_tables"]["oos_daily"]["row_count"] == 6
    assert (dest / "oos_cost_sensitivity.csv").read_bytes() == (
        weekly_run / "oos_cost_sensitivity.csv"
    ).read_bytes()
    pd.testing.assert_frame_equal(pd.read_csv(dest / "oos_daily.csv"), pd.read_csv(source / "oos_daily.csv"))
    pd.testing.assert_frame_equal(pd.read_csv(dest / "walk_forward_folds.csv"), pd.read_csv(source / "results.csv"))
    html = (dest / "index.html").read_text(encoding="utf-8")
    assert "weekly &lt;example&gt; &amp; fees.toml" in html
    assert "Walk-Forward Out-of-Sample" in html and "Full-Sample Backtest" in html
    assert html.count('src="charts/walk_forward_oos.png"') == 1
    assert 'src="charts/nav_overview.png"' in html
    assert 'href="walk_forward_folds.csv"' in html and 'href="oos_daily.csv"' in html
    assert "oos_trades.csv" not in html and "oos_positions.csv" not in html
    assert "Symbol attribution is unavailable" in html
    assert "Parameter stability is unavailable" in html
    assert "candidate_folds.csv" not in html and "parameter_stability.csv" not in html
    assert not (dest / "parameter_stability.csv").exists()
    assert "oos_attribution.csv" not in html and "#attribution-fold-" not in html
    assert not (dest / "oos_attribution.csv").exists()
    assert _fold_rows(html) == _fold_rows((weekly_run / "index.html").read_text(encoding="utf-8"))
    assert not (source / "index.html").exists()


def test_legacy_daily_path_without_short_exposure_cannot_infer_borrow_fees(
    weekly_run: Path, tmp_path: Path
) -> None:
    metadata = json.loads((weekly_run / "metadata.json").read_text())
    metadata["walk_forward"].pop("cost_shocks_bps")
    metadata["additional_tables"].pop("oos_cost_sensitivity")
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    copyfile(weekly_run / "results.csv", tmp_path / "results.csv")
    daily = pd.read_csv(weekly_run / "oos_daily.csv").drop(columns="short_exposure")
    daily.to_csv(tmp_path / "oos_daily.csv", index=False)
    report = load_walk_forward_report(tmp_path)
    html = _render_section(report)
    assert report.cost_sensitivity is None and "cost_shocks_bps" not in report.summary
    assert "requires recorded daily short exposure" in html
    assert "oos_cost_sensitivity.csv" not in html
    copyfile(weekly_run / "oos_cost_sensitivity.csv", tmp_path / "oos_cost_sensitivity.csv")
    with pytest.raises(WorkflowError, match="short_exposure"):
        load_walk_forward_report(tmp_path)


def test_report_rejects_incomplete_or_overwriting_attachment(tmp_path: Path, capsys) -> None:
    source = tmp_path / "source"
    source.mkdir()
    dest = tmp_path / "report"
    args = ["report", "--config", "configs/momentum_example.toml", "--walk-forward-dir", str(source)]
    assert main(args) == 1
    assert "--walk-forward-dir requires --artifact-dir" in capsys.readouterr().err
    assert main([*args, "--artifact-dir", str(source)]) == 1
    assert "different directories" in capsys.readouterr().err
    (source / "metadata.json").write_text('{"command":"report"}', encoding="utf-8")
    assert main([*args, "--artifact-dir", str(dest)]) == 1
    assert "walk-forward-signal" in capsys.readouterr().err
    (source / "metadata.json").write_text('{"command":"walk-forward-signal"}', encoding="utf-8")
    (source / "results.csv").write_text("fold_index\n1\n", encoding="utf-8")
    assert main([*args, "--artifact-dir", str(dest)]) == 1
    assert "oos_daily.csv" in capsys.readouterr().err
    assert not dest.exists()


def test_pre_benchmark_run_is_not_backfilled_from_full_report(weekly_run: Path, tmp_path: Path) -> None:
    """Older runs could mention a benchmark in their config but lack daily benchmark data."""
    source, dest = tmp_path / "legacy", tmp_path / "combined"
    source.mkdir()
    for filename in ("results.csv", "oos_daily.csv"):
        (source / filename).write_bytes((weekly_run / filename).read_bytes())
    metadata = json.loads((weekly_run / "metadata.json").read_text(encoding="utf-8"))
    metadata["research_context"]["workflow_configuration"]["benchmark"] = {"name": "Old index"}
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert main([
        "report", "--config", "configs/stage3_benchmark_example.toml",
        "--walk-forward-dir", str(source), "--artifact-dir", str(dest),
    ]) == 0
    combined = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    assert combined["relative_performance_summary"] is not None
    assert combined["walk_forward"]["benchmark_unavailable"] is True
    assert "benchmark_cumulative_return" not in combined["walk_forward"]
    assert "relative_drawdown" not in pd.read_csv(dest / "oos_daily.csv")
    html = (dest / "index.html").read_text(encoding="utf-8")
    assert "no out-of-sample benchmark series" in html
    assert "Benchmark" not in _fold_rows(html)[0]


@pytest.mark.parametrize(
    "missing",
    [
        ["test_total_turnover"],
        ["test_transaction_cost"],
        ["test_total_turnover", "test_transaction_cost"],
    ],
)
def test_fold_table_recovers_legacy_accounting_from_daily_ledger(
    weekly_run: Path, tmp_path: Path, missing: list[str]
) -> None:
    for filename in ("metadata.json", "oos_daily.csv"):
        copyfile(weekly_run / filename, tmp_path / filename)
    source = pd.read_csv(weekly_run / "results.csv").drop(columns=missing)
    source.to_csv(tmp_path / "results.csv", index=False)
    report = load_walk_forward_report(tmp_path)
    expected = _fold_rows((weekly_run / "index.html").read_text(encoding="utf-8"))
    assert _fold_rows(_render_section(report)) == expected
    assert set(missing).isdisjoint(pd.read_csv(tmp_path / "results.csv").columns)


def test_saved_benchmark_ledger_can_supply_new_risk_metrics(
    benchmark_run: Path, tmp_path: Path
) -> None:
    """A complete pre-risk daily ledger suffices even if the benchmark file is gone."""
    expected = load_walk_forward_report(benchmark_run)
    metadata = json.loads((benchmark_run / "metadata.json").read_text(encoding="utf-8"))
    keys = ("active_observations", "tracking_error", "information_ratio")
    for key in keys:
        metadata["overall_summary"].pop(key)
        metadata["walk_forward"].pop(key)
    metadata["research_context"]["workflow_configuration"]["benchmark"]["path"] = "missing.csv"
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "oos_daily.csv").write_bytes((benchmark_run / "oos_daily.csv").read_bytes())
    expected.folds.drop(columns=[f"test_{key}" for key in keys]).to_csv(
        tmp_path / "results.csv", index=False
    )
    restored = load_walk_forward_report(tmp_path)
    assert restored.summary == expected.summary
    pd.testing.assert_frame_equal(restored.folds, expected.folds)
    assert _fold_rows(_render_section(restored)) == _fold_rows(_render_section(expected))
    assert "test_tracking_error" not in pd.read_csv(tmp_path / "results.csv")


@pytest.mark.parametrize(
    ("train", "test", "tracking_error", "reason"),
    [(9, 1, None, "at least two paired"), (6, 3, 0.0, "zero tracking error")],
)
def test_undefined_active_risk_survives_export_and_reload(
    tmp_path: Path, train: int, test: int, tracking_error: float | None, reason: str
) -> None:
    """A single date and a constant spread have different tracking-error semantics."""
    config = Path("configs/stage3_benchmark_example.toml")
    prices = Path("data/raw/example_strategies_ohlcv.csv")
    benchmark = Path("data/raw/example_benchmark_returns.csv")
    for path in (config, prices):
        (tmp_path / path.parent).mkdir(parents=True)
        copyfile(path, tmp_path / path)
    pd.read_csv(benchmark).assign(benchmark_return=0.1).to_csv(tmp_path / benchmark, index=False)
    dest = tmp_path / "report"
    assert main([
        "walk-forward-signal", "--config", str(tmp_path / config), "--parameter", "lookback",
        "--values", "2", "--train-periods", str(train), "--test-periods", str(test),
        "--artifact-dir", str(dest),
    ]) == 0
    report = load_walk_forward_report(dest)
    metadata = json.loads((dest / "metadata.json").read_text(encoding="utf-8"))
    for summary in (report.summary, metadata["walk_forward"], metadata["overall_summary"]):
        assert summary["active_observations"] == test
        assert summary["tracking_error"] == tracking_error
        assert summary["information_ratio"] is None
    assert report.folds["test_information_ratio"].isna().all()
    assert report.folds["test_tracking_error"].isna().all() == (test == 1)
    html = (dest / "index.html").read_text(encoding="utf-8")
    assert reason in html and "N/A" in html
    (row,) = _fold_rows(html)
    assert row["Days"] == str(test)
    assert row["TE (ann.)"] == ("N/A" if test == 1 else "0.00%")
    assert row["IR (ann.)"] == "N/A"
    if test == 1:
        assert row["Test dates"] == "2024-01-15"
        assert report.cost_sensitivity["sharpe_ratio"].isna().all()
        costs = _report_table(html, "Cost sensitivity")
        assert [cell.text for cell in costs.findall("tbody/tr/td[3]")] == ["N/A"] * 8
    text = (dest / "report.txt").read_text(encoding="utf-8")
    assert "OOS Information Ratio: N/A" in text
    assert ("OOS Tracking Error: N/A" if test == 1 else "OOS Tracking Error: 0.00%") in text
    metadata["overall_summary"]["information_ratio"] = 0.0
    with pytest.raises(WorkflowError, match="information_ratio"):
        build_walk_forward_report(report.daily, report.folds, metadata)


def test_csv_only_mode_prints_overall_active_risk(tmp_path: Path, capsys) -> None:
    path = tmp_path / "folds.csv"
    assert main([
        "walk-forward-signal", "--config", "configs/stage3_benchmark_example.toml",
        "--parameter", "lookback", "--values", "1", "2", "3",
        "--train-periods", "4", "--test-periods", "2", "--output", str(path),
    ]) == 0
    output = capsys.readouterr().out
    assert "OOS Tracking Error: 3.21%" in output and "OOS Information Ratio: 57.95" in output
    assert "Walk-Forward Folds" not in output
    assert pd.read_csv(path)["test_active_observations"].tolist() == [2, 2, 2]
    assert not (tmp_path / "oos_attribution.csv").exists()
    assert not (tmp_path / "oos_cost_sensitivity.csv").exists()
    assert not (tmp_path / "candidate_folds.csv").exists()
    assert not (tmp_path / "parameter_stability.csv").exists()


@pytest.mark.parametrize("key", ["active_observations", "tracking_error", "information_ratio"])
def test_saved_risk_requires_complete_and_consistent_folds_and_summary(
    benchmark_run: Path, key: str
) -> None:
    report = load_walk_forward_report(benchmark_run)
    metadata = json.loads((benchmark_run / "metadata.json").read_text(encoding="utf-8"))
    daily, folds = report.daily, report.folds
    column = f"test_{key}"
    with pytest.raises(WalkForwardError, match=column):
        build_walk_forward_report(daily, folds.drop(columns=column), metadata)
    with pytest.raises(WorkflowError, match=column):
        build_walk_forward_report(daily, folds.assign(**{column: folds[column] + 1}), metadata)
    metadata["overall_summary"][key] += 1
    with pytest.raises(WorkflowError, match=key):
        build_walk_forward_report(daily, folds, metadata)
    metadata["overall_summary"].pop(key)
    with pytest.raises(WorkflowError, match=key):
        build_walk_forward_report(daily, folds, metadata)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("test_active_observations", 1.5),
        ("test_tracking_error", -0.1),
        ("test_tracking_error", float("nan")),
        ("test_information_ratio", float("inf")),
        ("test_information_ratio", float("nan")),
    ],
)
def test_rejects_invalid_fold_risk_estimates(
    benchmark_run: Path, column: str, bad_value: float
) -> None:
    metadata = json.loads((benchmark_run / "metadata.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(benchmark_run / "oos_daily.csv")
    folds = pd.read_csv(benchmark_run / "results.csv").assign(**{column: bad_value})
    with pytest.raises(WalkForwardError, match=column):
        build_walk_forward_report(daily, folds, metadata)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("benchmark_return", -1.0),
        ("benchmark_nav", 1.0),
        ("relative_nav", 1.0),
        ("relative_return", 0.2),
        ("excess_return", 0.2),
        ("excess_cumulative_return", 0.2),
        ("relative_drawdown", -0.2),
        ("relative_drawdown", float("nan")),
    ],
)
def test_saved_report_rejects_inconsistent_benchmark_series(
    benchmark_run: Path, column: str, bad_value: float
) -> None:
    metadata = json.loads((benchmark_run / "metadata.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(benchmark_run / "oos_daily.csv")
    daily.loc[1, column] = bad_value
    with pytest.raises(WorkflowError, match=column):
        build_walk_forward_report(daily, pd.read_csv(benchmark_run / "results.csv"), metadata)


def test_benchmark_report_rejects_partial_or_mismatched_summaries(benchmark_run: Path) -> None:
    metadata = json.loads((benchmark_run / "metadata.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(benchmark_run / "oos_daily.csv")
    folds = pd.read_csv(benchmark_run / "results.csv")
    with pytest.raises(WorkflowError, match="benchmark_nav"):
        build_walk_forward_report(daily.drop(columns="benchmark_nav"), folds, metadata)
    with pytest.raises(WalkForwardError, match="test_max_relative_drawdown"):
        build_walk_forward_report(daily, folds.drop(columns="test_max_relative_drawdown"), metadata)
    with pytest.raises(WorkflowError, match="test_excess_cumulative_return"):
        build_walk_forward_report(daily, folds.assign(test_excess_cumulative_return=0.5), metadata)
    metadata["overall_summary"]["max_relative_drawdown"] = -0.4
    with pytest.raises(WorkflowError, match="max_relative_drawdown"):
        build_walk_forward_report(daily, folds, metadata)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("date", "2024-01-08", "unique"),
        ("net_nav", 1.0, "net_nav"),
        ("gross_return", 0.1, "net_return"),
        ("turnover", float("inf"), "non-finite"),
        ("turnover", 0.1, "test_total_turnover"),
        ("transaction_cost", 0.01, "transaction_cost"),
        ("selected_parameter_value", 3, "fold 1"),
    ],
)
def test_saved_report_rejects_inconsistent_daily_rows(
    weekly_run: Path, column: str, value: object, message: str
) -> None:
    metadata = json.loads((weekly_run / "metadata.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(weekly_run / "oos_daily.csv")
    daily.loc[1, column] = value
    with pytest.raises(WorkflowError, match=message):
        build_walk_forward_report(daily, pd.read_csv(weekly_run / "results.csv"), metadata)


def test_report_detects_metadata_from_another_run(weekly_run: Path) -> None:
    report = load_walk_forward_report(weekly_run)
    metadata = json.loads((weekly_run / "metadata.json").read_text(encoding="utf-8"))
    metadata["overall_summary"]["total_turnover"] = 0.0
    with pytest.raises(WorkflowError, match="total_turnover"):
        build_walk_forward_report(report.daily, report.folds, metadata)


def test_switch_back_and_borrow_cost_without_trades(weekly_run: Path) -> None:
    """Use a non-unit starting NAV and a borrow-only day on the switch back."""
    metadata = json.loads((weekly_run / "metadata.json").read_text(encoding="utf-8"))
    metadata["research_context"]["workflow_configuration"]["backtest"]["initial_nav"] = 100
    report = load_walk_forward_report(weekly_run)
    daily, folds = report.daily, report.folds
    folds.loc[2, ["selected_parameter_value", "signal_column"]] = [1, "momentum_signal_1d"]
    daily.loc[4:, "selected_parameter_value"] = 1
    daily.loc[4:, "signal_column"] = "momentum_signal_1d"
    daily.loc[4, ["borrow_cost", "transaction_cost"]] = 0.0002
    daily.loc[4, "short_exposure"] = 0.5
    daily.loc[4, "net_return"] -= 0.0002
    daily["net_nav"] = 100 * (1 + daily["net_return"]).cumprod()
    folds.loc[2, "test_transaction_cost"] += 0.0002
    folds.loc[2, "test_cumulative_return"] = (1 + daily.loc[4:, "net_return"]).prod() - 1
    metadata["overall_summary"]["total_transaction_cost"] += 0.0002
    metadata["overall_summary"]["cumulative_return"] = daily.iloc[-1]["net_nav"] / 100 - 1

    updated = build_walk_forward_report(daily, folds, metadata)
    summary = updated.summary
    assert summary["ending_net_nav"] == pytest.approx(daily["net_nav"].iloc[-1])
    assert summary["cumulative_return"] == pytest.approx(summary["ending_net_nav"] / 100 - 1)
    assert summary["total_borrow_cost"] == pytest.approx(0.0002)
    assert summary["total_transaction_cost"] == pytest.approx(summary["total_trading_cost"] + 0.0002)
    assert summary["switch_count"] == 2
    switch = summary["parameter_switches"][1]
    assert (switch["previous_value"], switch["selected_parameter_value"]) == (2, 1)
    assert switch["date"] == "2024-01-12"
    assert switch["turnover"] == 0 and switch["transaction_cost"] == pytest.approx(0.0002)
    html = _render_section(updated)
    # The switch-day borrow fee is 2 bp, and later trades add 1.19 bp to this fold.
    assert _fold_rows(html)[2]["Cost (bp)"] == "3.19"
    changes = _fold_table(html).findall('.//td[@title="Parameter changed"]')
    assert [cell.text for cell in changes] == ["2", "1"]
