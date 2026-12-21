"""Reproduce the README trade and follow its costs from the ledger to the report."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
from shutil import copytree
import subprocess
import sys
from xml.etree import ElementTree

import pytest

from alphaforge.analytics import AnalyticsError
from alphaforge.audit import LedgerError
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.walk_forward import (
    build_walk_forward_artifact_metadata_from_config,
    run_walk_forward_with_details,
)
from alphaforge.cli.walk_forward_report import build_walk_forward_report, load_walk_forward_report
from alphaforge.common import load_pipeline_config
from alphaforge.common.csv_io import read_csv_cells, read_csv_round_trip


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run = tmp_path_factory.mktemp("trade-demo")
    assert main([
        "walk-forward-signal", "--config", "configs/alpha_vantage_us_equities_example.toml",
        "--parameter", "lookback", "--values", "5", "10", "20",
        "--train-periods", "40", "--test-periods", "6", "--artifact-dir", str(run),
    ]) == 0
    return run


def test_demo_replays_all_eight_tables(demo: Path, tmp_path: Path) -> None:
    assert main(["verify-run", "--run-dir", str(demo), "--artifact-dir", str(tmp_path)]) == 0
    audit = json.loads((tmp_path / "verification.json").read_text())
    assert audit["status"] == "verified"
    assert audit["summary"]["status"] == "matched"
    assert len(audit["tables"]) == 8
    assert all(table["status"] == "matched" for table in audit["tables"].values())
    assert audit["tables"]["oos_positions"]["saved_rows"] == 240


def test_published_demo_matches_replayed_rows(demo: Path, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    subprocess.run([
        sys.executable, str(root / "scripts/export_demo.py"),
        "--run-dir", str(demo), "--output-dir", str(tmp_path),
    ], check=True)
    # A public replay has no access to the historical archives.
    assert {p.name for p in tmp_path.iterdir()} == {"walk.json", "ledger.json"}
    for name, tables, tolerance in (
        ("walk.json", {"daily", "windows", "scores", "trades"}, 1e-9),
        ("ledger.json", {"daily", "positions"}, 1e-12),
    ):
        exported = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        published = json.loads((root / "site" / name).read_text(encoding="utf-8"))
        assert exported.keys() == published.keys() == tables
        _compare_snapshot(exported, published, tolerance)


def _compare_snapshot(exported: dict, published: dict, tolerance: float) -> None:
    discrete = {"fold_index", "decision_fold_index", "parameter_value", "selected_parameter_value"}
    for table, rows in published.items():
        for index, (actual, expected) in enumerate(zip(exported[table], rows, strict=True)):
            assert actual.keys() == expected.keys()
            for key, value in expected.items():
                context = f"{table}[{index}].{key}"
                if isinstance(value, str) or key in discrete:
                    assert actual[key] == value, context
                else:
                    assert actual[key] == pytest.approx(value, rel=tolerance, abs=1e-12), context


def test_export_aligns_unordered_accounts_by_session_and_symbol(
    demo: Path, tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_demo

    saved = copytree(demo, tmp_path / "saved")
    for name in ("oos_daily.csv", "oos_positions.csv", "oos_trades.csv"):
        path = saved / name
        read_csv_cells(path).iloc[::-1].to_csv(path, index=False)
    assert export_demo.walk_forward(saved) == export_demo.walk_forward(demo)


@pytest.mark.parametrize("table, field, value", [
    ("daily", "commission_cost", "0"),
    ("positions", "post_return_weight", "0.5"),
    ("trades", "decision_date", "2026-03-03"),
])
def test_export_audits_the_whole_run_before_writing(
    demo: Path, tmp_path: Path, monkeypatch, table: str, field: str, value: str,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_demo

    saved = copytree(demo, tmp_path / "saved")
    path = saved / f"oos_{table}.csv"
    rows = read_csv_cells(path)
    match = rows.date == "2026-03-04"
    if table != "daily":
        match &= rows.symbol == "AAPL"
    rows.loc[match, field] = value
    rows.to_csv(path, index=False)
    output = tmp_path / "public"
    monkeypatch.setattr(sys, "argv", ["export_demo", "--run-dir", str(saved), "--output-dir", str(output)])
    with pytest.raises(LedgerError, match=f"2026-03-04.*{field}"):
        export_demo.main()
    assert not output.exists()


def test_demo_costs_belong_to_the_return_fold(demo: Path) -> None:
    trades = read_csv_round_trip(demo / "oos_trades.csv")
    daily = read_csv_round_trip(demo / "oos_daily.csv").set_index("date")
    folds = read_csv_round_trip(demo / "results.csv").set_index("fold_index")
    assert (len(folds), len(daily), len(trades)) == (10, 60, 63)
    assert folds.loc[[3, 4], "selected_parameter_value"].tolist() == [20, 20]
    assert daily.iloc[-1].net_nav == pytest.approx(0.98941657)
    assert daily.iloc[-1].benchmark_nav == pytest.approx(1.05021933)
    assert trades.decision_fold_index.ne(trades.fold_index).sum() == 5
    plan = trades.loc[(trades.symbol == "AAPL") & (trades.decision_date == "2026-02-27")]
    assert plan.date.tolist() == ["2026-03-02", "2026-03-03", "2026-03-04"]
    assert plan.decision_fold_index.tolist() == [3, 3, 3]
    assert plan.fold_index.tolist() == [3, 3, 4]
    assert plan.trade_weight.tolist() == pytest.approx([0.15904843, 0.15977701, 0.15870603])
    # Commission is 1 bp and slippage is 2 bp per unit of turnover.
    assert plan.trading_cost.tolist() == pytest.approx((plan.trade_weight.abs() * 0.0003).tolist())
    assert plan.iloc[-1].trading_cost * 10_000 == pytest.approx(0.47611808)
    day = trades.loc[trades.date == "2026-03-04"]
    assert day.trading_cost.sum() * 10_000 == pytest.approx(0.99566595)
    assert daily.loc["2026-03-04", "trading_cost"] == pytest.approx(day.trading_cost.sum())
    assert folds.loc[4, "test_transaction_cost"] * 10_000 == pytest.approx(3.99824243)
    for index in (3, 4):
        executed = trades.loc[trades.fold_index == index]
        assert folds.loc[index, "test_transaction_cost"] == pytest.approx(executed.trading_cost.sum())
        assert folds.loc[index, "test_total_turnover"] == pytest.approx(executed.trade_weight.abs().sum())


def _trace_rows(run: Path) -> list[list[str]]:
    html = (run / "index.html").read_text(encoding="utf-8")
    assert 'href="#cross-fold-trades"' in html and 'id="cross-fold-trades"' in html
    tables = [ElementTree.fromstring(t) for t in re.findall(r"<table\b.*?</table>", html, re.S)]
    (trace,) = [table for table in tables if table.get("aria-label") == "Cross-fold trades"]
    return [["".join(cell.itertext()).strip() for cell in row] for row in trace.findall("tbody/tr")]


def test_demo_shows_the_whole_plan_in_both_reports(demo: Path, tmp_path: Path) -> None:
    rows = _trace_rows(demo)
    assert len(rows) == 15
    assert [row for row in rows if row[:2] == ["AAPL", "2026-02-27"]] == [
        ["AAPL", "2026-02-27", "2026-03-02", "3 → 3", "+15.9048", "0.4771"],
        ["AAPL", "2026-02-27", "2026-03-03", "3 → 3", "+15.9777", "0.4793"],
        ["AAPL", "2026-02-27", "2026-03-04", "3 → 4", "+15.8706", "0.4761"],
    ]
    assert main([
        "report", "--config", "configs/stage4_flagship_example.toml",
        "--walk-forward-dir", str(demo), "--artifact-dir", str(tmp_path),
    ]) == 0
    assert _trace_rows(tmp_path) == rows
    assert not (tmp_path / "oos_trades.csv").exists()


def test_next_close_assigns_the_boundary_decision_to_the_new_fold() -> None:
    path = "configs/momentum_example.toml"
    config = load_pipeline_config(path)
    config = replace(config, backtest=replace(config.backtest, fill_timing="next_close"))
    options = dict(parameter_name="lookback", values=[1], train_periods=4, test_periods=1)
    run = run_walk_forward_with_details(config, **options, include_stability=False)
    metadata = build_walk_forward_artifact_metadata_from_config(
        config, config_path=path, selection_metric="cumulative_return",
        fold_results=run.fold_results, overall_summary=run.overall_summary, **options,
    )
    report = build_walk_forward_report(
        run.oos_daily, run.fold_results, metadata, positions=run.oos_positions, trades=run.oos_trades,
    )
    # Jan 8 closes fold 1, decides fold 2 and earns a return two sessions later in fold 3.
    trace = report.cross_fold_trades
    assert trace is not None
    trades = trace.loc[trace.decision_date == "2024-01-08"]
    assert trades.symbol.tolist() == ["AAPL", "NFLX"]
    assert trades.decision_fold_index.eq(2).all() and trades.fold_index.eq(3).all()
    assert trades.date.eq("2024-01-10").all()


def test_saved_trace_matches_unsorted_ledgers_and_escapes_symbols(demo: Path, tmp_path: Path) -> None:
    saved = copytree(demo, tmp_path / "saved")
    names = {"AAPL": "<A&B>", "MSFT": "NA", "XOM": "000001"}
    for name in ("oos_positions", "oos_trades", "oos_attribution"):
        path = saved / f"{name}.csv"
        frame = read_csv_round_trip(path)
        frame["symbol"] = frame.symbol.replace(names)
        frame.iloc[::-1].to_csv(path, index=False)
    output = tmp_path / "combined"
    assert main([
        "report", "--config", "configs/stage4_flagship_example.toml",
        "--walk-forward-dir", str(saved), "--artifact-dir", str(output),
    ]) == 0
    expected = [[names[symbol], *values] for symbol, *values in _trace_rows(demo)]
    assert sorted(_trace_rows(output)) == sorted(expected)


def test_legacy_trades_without_origins_keep_attribution(demo: Path, tmp_path: Path) -> None:
    saved = copytree(demo, tmp_path / "saved")
    path = saved / "oos_trades.csv"
    trades = read_csv_round_trip(path)
    trades.drop(columns=trades.filter(regex="^decision_").columns).to_csv(path, index=False)
    report = load_walk_forward_report(saved)
    assert report.cross_fold_trades is None
    assert report.attribution is not None


@pytest.mark.parametrize("column, value", [
    ("decision_date", "2026-02-26"),  # Same fold, but not the scheduled decision.
    ("decision_date", "2026-03-04"),
    ("decision_fold_index", 4),
    ("decision_parameter_value", 5),
    ("decision_target_weight", 0.01),
])
def test_saved_trace_rejects_wrong_trade_origin(
    demo: Path, tmp_path: Path, column: str, value: str | int,
) -> None:
    saved = copytree(demo, tmp_path / "saved")
    path = saved / "oos_trades.csv"
    trades = read_csv_round_trip(path)
    trades.loc[(trades.symbol == "AAPL") & (trades.date == "2026-03-04"), column] = value
    trades.to_csv(path, index=False)
    with pytest.raises(WorkflowError, match=column):
        load_walk_forward_report(saved)


def test_consistent_but_early_dates_in_both_ledgers_fail_the_execution_delay(
    demo: Path, tmp_path: Path,
) -> None:
    saved = copytree(demo, tmp_path / "saved")
    for file, field in (("oos_trades", "decision_date"), ("oos_positions", "delayed_target_date")):
        path = saved / f"{file}.csv"
        frame = read_csv_round_trip(path)
        frame.loc[(frame.symbol == "AAPL") & (frame[field] == "2026-02-27"), field] = "2026-02-26"
        frame.to_csv(path, index=False)
    with pytest.raises(WorkflowError, match="delayed_target_date"):
        load_walk_forward_report(saved)


def test_a_blank_target_date_cannot_inherit_an_older_decision(demo: Path, tmp_path: Path) -> None:
    saved = copytree(demo, tmp_path / "saved")
    path = saved / "oos_positions.csv"
    positions = read_csv_round_trip(path)
    row = (positions.symbol == "AAPL") & (positions.date == "2026-03-03")
    assert positions.loc[row, "delayed_target_weight"].item() != 0
    positions.loc[row, "delayed_target_date"] = ""
    positions.to_csv(path, index=False)
    with pytest.raises(WorkflowError, match="delayed_target_date"):
        load_walk_forward_report(saved)


@pytest.mark.parametrize("missing", [False, True])
def test_a_new_fold_must_open_with_the_previous_close_inventory(
    demo: Path, tmp_path: Path, missing: bool,
) -> None:
    saved = copytree(demo, tmp_path / "saved")
    for name in ("oos_positions", "oos_trades"):
        path = saved / f"{name}.csv"
        table = read_csv_round_trip(path)
        row = (table.symbol == "AAPL") & (table.date == "2026-03-04")
        if missing:
            table.loc[row, "symbol"] = "OTHER"
        else:
            # Both ledgers agree, including the total ending position.
            table.loc[row, "starting_weight"] += .01
            table.loc[row, "trade_weight"] -= .01
        table.to_csv(path, index=False)
    with pytest.raises(AnalyticsError, match="missing from the next test date" if missing else "starting_weight"):
        load_walk_forward_report(saved)


@pytest.mark.parametrize(("file", "column"), [
    ("oos_positions", "starting_weight"), ("oos_positions", "post_return_weight"),
    ("oos_trades", "starting_weight"), ("oos_trades", "ending_weight"),
])
def test_saved_inventory_cannot_change_while_daily_totals_stay_the_same(
    demo: Path, tmp_path: Path, file: str, column: str,
) -> None:
    saved = copytree(demo, tmp_path / "saved")
    path = saved / f"{file}.csv"
    frame = read_csv_round_trip(path)
    frame.loc[(frame.symbol == "AAPL") & (frame.date == "2026-03-04"), column] += 0.02
    frame.to_csv(path, index=False)
    with pytest.raises(AnalyticsError, match=column):
        load_walk_forward_report(saved)
