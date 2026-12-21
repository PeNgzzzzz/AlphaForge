"""Export a narrow, read-only view of the existing AlphaForge demo and study tables."""

import argparse
from datetime import date
import json
from math import isfinite
from pathlib import Path

import pandas as pd

from alphaforge.audit import verify_walk_forward_ledger
from alphaforge.common import load_pipeline_config
from alphaforge.common.csv_io import read_csv_cells
from alphaforge.research.walk_forward import prepare_walk_forward


EXAMPLE = Path(__file__).resolve().parents[1] / "configs/alpha_vantage_us_equities_example.toml"
NAMES = {
    "symbol": {"AAPL", "MSFT", "NVDA", "XOM"},
    "portfolio": {"walk_forward", "equal_weight", "fixed_5", "fixed_10", "fixed_20"},
    "rule": {"fixed_20", "rolling"},
    "metric": {"rank_ic", "spread"},
}
DATES = {"date", "decision_date", "train_start", "train_end", "test_start", "test_end", "start", "end"}
type Row = dict[str, str | float]
type Tables = dict[str, list[Row]]


def _value(key: str, text: str) -> str | float:
    if key in DATES:
        return date.fromisoformat(text).isoformat()
    if key in NAMES:
        if text not in NAMES[key]:
            raise ValueError(f"Unexpected {key} in demo")
        return text
    value = float(text)
    if not isfinite(value):
        raise ValueError(f"Nonfinite {key} in demo")
    return value


def _project(table: pd.DataFrame, columns: str, count: int, name: str) -> list[Row]:
    if len(table) != count:
        raise ValueError(f"Expected {count} rows from {name}, got {len(table)}")
    fields = columns.split()
    return [
        {key: _value(key, row[key]) for key in fields}
        for row in table[fields].to_dict("records")
    ]


def _rows(path: Path, columns: str, count: int, *, primary_only: bool = False) -> list[Row]:
    table = read_csv_cells(path)
    if primary_only:
        table = table.loc[table["primary"] == "True"]
    return _project(table, columns, count, path.name)


def walk_forward(run: Path) -> tuple[Tables, Tables]:
    """Audit the bundled example and project the same checked cells into both views."""
    config = load_pipeline_config(EXAMPLE)
    design = prepare_walk_forward(
        config, parameter_name="lookback", values=[5, 10, 20], train_periods=40,
        test_periods=6, selection_metric="cumulative_return",
    )
    folds = read_csv_cells(run / "results.csv")
    # The verifier matches by key. The chart and date controls also need a stable order.
    daily = read_csv_cells(run / "oos_daily.csv").sort_values("date")
    positions = read_csv_cells(run / "oos_positions.csv").sort_values(["date", "symbol"])
    trades = read_csv_cells(run / "oos_trades.csv").sort_values(["date", "symbol"])
    journal = verify_walk_forward_ledger(
        design, config=config.backtest, folds=folds, daily=daily, positions=positions, trades=trades,
    )
    walk = {
        "windows": _project(
            folds,
            "fold_index train_start train_end test_start test_end selected_parameter_value "
            "test_cumulative_return test_benchmark_cumulative_return "
            "test_total_turnover test_transaction_cost", 10, "results.csv",
        ),
        "scores": _rows(
            run / "candidate_folds.csv", "fold_index parameter_value train_selection_score", 30,
        ),
        "daily": _project(
            daily, "date fold_index net_nav benchmark_nav turnover trading_cost turnover_budget_remaining_before",
            60, "oos_daily.csv",
        ),
        "trades": _project(
            trades,
            "date symbol decision_date decision_fold_index fold_index decision_target_weight "
            "starting_weight trade_weight commission_cost slippage_cost trading_cost", 63, "oos_trades.csv",
        ),
    }
    return walk, _ledger(journal, positions, walk["trades"], design.folds[0]["train_dates"][-1])


def _ledger(
    journal: pd.DataFrame, positions: pd.DataFrame, trades: list[Row], first_close: pd.Timestamp,
) -> Tables:
    """Keep inactive holdings but link only genuine fills to an originating decision."""
    holdings = _project(
        positions, "date symbol starting_weight trade_weight ending_weight post_return_weight "
        "transaction_cost_contribution", 240, "oos_positions.csv",
    )
    decisions = {(t["date"], t["symbol"]): t["decision_date"] for t in trades}
    for row in holdings:
        if row["trade_weight"]:
            row["decision_date"] = decisions[row["date"], row["symbol"]]

    # A fill uses the preceding session's close, even when the order began earlier.
    journal["price_date"] = journal.date.shift(fill_value=first_close)
    for key in ("date", "price_date"):
        journal[key] = journal[key].dt.strftime("%Y-%m-%d")
    fields = (
        "date price_date fold_index opening_nav opening_cash sales purchases settlement_cash "
        "closing_cash closing_inventory gross_nav net_nav turnover commission_cost slippage_cost "
        "market_impact_cost borrow_cost transaction_cost gross_return net_return"
    )
    return {"daily": journal[fields.split()].to_dict("records"), "positions": holdings}


def research(archive: Path) -> Tables:
    """Only portfolio aggregates and the four preselected five-session comparisons."""
    study = archive / "djia_multiyear"
    fields = (
        "portfolio start end periods cumulative_return max_drawdown "
        "total_transaction_cost benchmark_cumulative_return"
    )
    return {
        "overall": _rows(study / "results.csv", fields, 5),
        "yearly": _rows(study / "yearly.csv", fields, 20),
        "signals": _rows(
            archive / "djia_momentum_holdout/comparison.csv",
            "rule metric delay horizon origins_prior observed_prior boot_low_prior boot_high_prior "
            "origins observed boot_low boot_high boot_holm perm_holm", 4, primary_only=True,
        ),
    }


def write_tables(path: Path, tables: Tables) -> None:
    # One record per line keeps individual ledger changes reviewable.
    blocks = []
    for key, rows in tables.items():
        body = ",\n    ".join(json.dumps(row, allow_nan=False) for row in rows)
        blocks.append(f'  "{key}": [\n    {body}\n  ]')
    path.write_text("{\n" + ",\n".join(blocks) + "\n}\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Verified README example")
    parser.add_argument("--study-dir", type=Path, help="Optional root of separate study archives")
    parser.add_argument("--output-dir", type=Path, default=Path("site"))
    args = parser.parse_args()
    walk, ledger = walk_forward(args.run_dir)
    studies = research(args.study_dir) if args.study_dir else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tables(args.output_dir / "walk.json", walk)
    write_tables(args.output_dir / "ledger.json", ledger)
    if studies is not None:
        write_tables(args.output_dir / "research.json", studies)


if __name__ == "__main__":
    main()
