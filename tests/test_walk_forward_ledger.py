"""Cross-fold fills, source decisions and on-disk ledger verification."""

from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from alphaforge.audit import LedgerError, verify_walk_forward_ledger
from alphaforge.common import load_pipeline_config
from alphaforge.research import walk_forward
from scripts.verify_ledger import verify

ROOT = Path(__file__).parents[1]
EXAMPLE = ROOT / "configs/alpha_vantage_us_equities_example.toml"
SETTINGS = dict(values=[5, 10, 20], train_periods=40, test_periods=6, selection_metric="cumulative_return")


def _tables(config, design):
    selection = walk_forward.select_walk_forward_candidates(config, design)
    run = walk_forward.evaluate_selected_path(config, selection)
    return dict(
        folds=run.fold_results, daily=run.oos_daily, positions=run.oos_positions, trades=run.oos_trades,
    )


@pytest.fixture(scope="module")
def example():
    config = load_pipeline_config(EXAMPLE)
    design = walk_forward.prepare_walk_forward(config, parameter_name="lookback", **SETTINGS)
    return design, config.backtest, _tables(config, design)


def test_installments_keep_the_original_decision_and_budget_across_folds(example):
    design, config, tables = example
    unsorted = {name: df if name == "folds" else df.iloc[::-1] for name, df in tables.items()}
    path = verify_walk_forward_ledger(design, config=config, **unsorted)
    assert len(path) == 60
    assert len(tables["positions"]) == 240
    assert len(tables["trades"]) == 63
    assert path.net_nav.iloc[-1] == pytest.approx(.98941657)
    assert path.closing_cash.iloc[-1] == pytest.approx(0., abs=1e-12)
    assert path.closing_inventory.iloc[-1] == pytest.approx(.99120072)
    assert path.turnover.sum() == pytest.approx(6.)
    trades = tables["trades"]
    carried = trades.loc[trades.fold_index.ne(trades.decision_fold_index)]
    assert len(carried) == 5
    assert ((carried.date == "2026-03-04") & (carried.symbol == "AAPL")).any()


@pytest.mark.parametrize(("name", "field", "value"), [
    ("trades", "decision_fold_index", 4), ("trades", "decision_parameter_value", 999),
    ("trades", "decision_date", pd.Timestamp("2026-03-03")), ("trades", "trade_side", "sell"),
    ("trades", "commission_cost", .01), ("trades", "turnover", .25),
    ("positions", "starting_weight", 0.), ("positions", "post_return_weight", 0.),
    ("daily", "turnover_budget_remaining_after", 2.), ("daily", "cash_limit_applied", True),
    ("folds", "test_transaction_cost", 0.), ("folds", "test_cumulative_return", .99),
])
def test_march_fill_tampering_is_localized(example, name, field, value):
    design, config, tables = example
    frame = tables[name].copy()
    rows = frame.fold_index.eq(4) if name == "folds" else frame.date.eq("2026-03-04")
    if "symbol" in frame:
        rows &= frame.symbol.eq("AAPL")
    assert rows.sum() == 1
    frame.loc[rows, field] = value
    with pytest.raises(LedgerError, match=f"(2026-03-04|fold 4).*{field}"):
        verify_walk_forward_ledger(design, config=config, **{**tables, name: frame})


def test_reported_trades_must_cover_exactly_the_independent_fill_keys(example):
    design, config, tables = example
    trades = tables["trades"]
    extra = trades.iloc[[0]].assign(symbol="EXTRA")
    for changed, error in (
        (trades.iloc[1:], "missing row"),
        (pd.concat([trades, extra]), "unexpected row"),
        (pd.concat([trades, trades.iloc[[0]]]), "duplicate row"),
        (trades.drop(columns=["decision_date"]), "missing columns"),
    ):
        with pytest.raises(LedgerError, match=error):
            verify_walk_forward_ledger(design, config=config, **{**tables, "trades": changed})


def test_coordinated_symbol_swap_is_detected_even_with_identical_daily_totals(example):
    design, config, tables = example
    # Reassign the complete AAPL and XOM histories, including decisions and charges.
    changed = tables.copy()
    for name in ("positions", "trades"):
        rows = tables[name]
        changed[name] = rows.assign(symbol=rows.symbol.replace({"AAPL": "XOM", "XOM": "AAPL"}))
    with pytest.raises(LedgerError, match="positions .* AAPL"):
        verify_walk_forward_ledger(design, config=config, **changed)


@pytest.mark.parametrize("limit", [0., .75])
def test_next_close_ignores_training_inventory_and_handles_an_empty_trade_file(limit):
    config = load_pipeline_config(ROOT / "configs/stage2_execution_example.toml")
    config = replace(config, backtest=replace(config.backtest, fill_timing="next_close", max_turnover=limit))
    design = walk_forward.prepare_walk_forward(
        config, parameter_name="lookback", values=[1, 2, 3], train_periods=4, test_periods=2,
    )
    tables = _tables(config, design)
    path = verify_walk_forward_ledger(design, config=config.backtest, **tables)
    assert path.turnover.iloc[0] == 0
    assert path.closing_cash.iloc[0] == 1
    assert (path.turnover.sum() == 0) == (limit == 0)
    assert tables["trades"].empty == (limit == 0)


def test_saved_ledger_is_read_only_and_does_not_call_the_production_backtest(
    tmp_path, example, monkeypatch,
):
    _, _, tables = example
    daily = tables["daily"]
    totals = dict(
        periods=len(daily), cumulative_return=daily.net_nav.iloc[-1] - 1,
        total_turnover=daily.turnover.sum(), total_transaction_cost=daily.transaction_cost.sum(),
    )
    metadata = dict(
        command="walk-forward-signal", parameter="lookback", **SETTINGS, overall_summary=totals,
        walk_forward=dict(
            **totals, initial_nav=1., ending_net_nav=daily.net_nav.iloc[-1],
            total_trading_cost=daily.trading_cost.sum(), total_borrow_cost=0.,
        ),
    )
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    for name, df in tables.items():
        stem = "results" if name == "folds" else f"oos_{name}"
        df.to_csv(tmp_path / f"{stem}.csv", index=False)

    def forbidden(*args, **kwargs):
        pytest.fail("Auditing a recorded decision path must never rerun training or execution.")

    monkeypatch.setattr("alphaforge.research.pipeline.run_daily_backtest", forbidden)
    monkeypatch.setattr(walk_forward, "select_walk_forward_candidates", forbidden)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    report = verify(EXAMPLE, tmp_path, date(2026, 3, 4))
    assert "60 sessions, 240 positions, 63 trades" in report
    assert "trading cost 0.9957 bp" in report
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(LedgerError, match="outside"):
        verify(EXAMPLE, tmp_path, date(2024, 1, 1))
    metadata["walk_forward"]["total_trading_cost"] = .001
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(LedgerError, match="walk_forward total_trading_cost"):
        verify(EXAMPLE, tmp_path)
    (tmp_path / "metadata.json").write_bytes(before["metadata.json"])

    trade_file = tmp_path / "oos_trades.csv"
    trades = tables["trades"].copy()
    trades.loc[0, "trading_cost"] += .01
    trades.to_csv(trade_file, index=False)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/verify_ledger.py"), "--config", str(EXAMPLE),
         "--run-dir", str(tmp_path)],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert result.returncode == 1
    assert "Ledger verification failed" in result.stderr and "trading_cost" in result.stderr
    assert not result.stdout


def test_audit_binds_folds_to_the_candidate_grid_and_consecutive_sessions(example):
    design, config, tables = example
    bad_folds = tables["folds"].copy()
    bad_folds.loc[0, "selected_parameter_value"] = 500
    with pytest.raises(LedgerError, match="outside the candidate grid"):
        verify_walk_forward_ledger(design, config=config, **{**tables, "folds": bad_folds})
    first = design.folds[0]
    broken = dict(first, test_dates=first["test_dates"][:1] + first["test_dates"][2:])
    with pytest.raises(LedgerError, match="consecutive"):
        verify_walk_forward_ledger(replace(design, folds=[broken, *design.folds[1:]]), config=config, **tables)
