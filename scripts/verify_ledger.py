"""Audit exported walk-forward accounts using local quotes and frozen fold choices."""

from __future__ import annotations

import argparse
from datetime import date
from math import fsum
from pathlib import Path

from alphaforge.audit import LedgerError, verify_walk_forward_ledger
from alphaforge.audit.checks import check
from alphaforge.common import load_pipeline_config
from alphaforge.common.csv_io import read_csv_cells
from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.research.walk_forward import prepare_walk_forward


def verify(config_path: Path, run_dir: Path, session: date | None = None) -> str:
    config = load_pipeline_config(config_path)
    metadata = parse_artifact_json((run_dir / "metadata.json").read_bytes())
    if not isinstance(metadata, dict) or metadata.get("command") != "walk-forward-signal":
        raise LedgerError("Expected a walk-forward-signal run.")
    if not all(isinstance(metadata.get(k), dict) for k in ("overall_summary", "walk_forward")):
        raise LedgerError("Missing walk-forward accounting summaries.")
    # The caller chooses the trusted config. Never load code or paths from the bundle.
    design = prepare_walk_forward(
        config, parameter_name=metadata["parameter"], values=metadata["values"],
        train_periods=metadata["train_periods"], test_periods=metadata["test_periods"],
        selection_metric=metadata["selection_metric"],
    )
    positions = read_csv_cells(run_dir / "oos_positions.csv")
    trades = read_csv_cells(run_dir / "oos_trades.csv")
    path = verify_walk_forward_ledger(
        design, config=config.backtest, folds=read_csv_cells(run_dir / "results.csv"),
        daily=read_csv_cells(run_dir / "oos_daily.csv"), positions=positions, trades=trades,
    )
    totals = {
        "periods": len(path), "total_turnover": fsum(path.turnover),
        "total_transaction_cost": fsum(path.transaction_cost),
        "cumulative_return": path.net_nav.iloc[-1] / config.backtest.initial_nav - 1,
    }
    check("overall_summary", metadata["overall_summary"], totals)
    check("walk_forward", metadata["walk_forward"], {
        **totals, "initial_nav": config.backtest.initial_nav, "ending_net_nav": path.net_nav.iloc[-1],
        "total_trading_cost": fsum(path.trading_cost), "total_borrow_cost": fsum(path.borrow_cost),
    })
    report = (
        f"Ledger verified for {len(path)} sessions, {len(positions)} positions, {len(trades)} trades.\n"
        f"Closing gross cash {path.closing_cash.iloc[-1]:z.8f}, "
        f"inventory {path.closing_inventory.iloc[-1]:.8f}, "
        f"gross NAV {path.gross_nav.iloc[-1]:.8f}, net NAV {path.net_nav.iloc[-1]:.8f}."
    )
    if session is not None:
        rows = path.loc[path.date.dt.date.eq(session)]
        if rows.empty:
            raise LedgerError(f"{session} is outside the completed test sessions.")
        row = rows.iloc[0]
        report += (
            f"\n{session} cash in gross NAV units\n"
            f"  Opening {row.opening_cash:z.8f} + sales {row.sales:.8f} - purchases {row.purchases:.8f}"
            f" + settlement {row.settlement_cash:.8f} = closing {row.closing_cash:z.8f}\n"
            f"  Turnover {row.turnover:.6%}, trading cost {row.trading_cost * 10000:.4f} bp,"
            f" borrow cost {row.borrow_cost * 10000:.4f} bp"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--date", type=date.fromisoformat, help="Show a session after checking the entire path.",
    )
    args = parser.parse_args()
    try:
        print(verify(args.config, args.run_dir, args.date))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(1, f"Ledger verification failed: {exc}\n")


if __name__ == "__main__":
    main()
