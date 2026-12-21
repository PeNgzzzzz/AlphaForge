"""Export a narrow, read-only view of the existing AlphaForge demo and study tables."""

import argparse
import csv
from datetime import date
import json
from math import isfinite
from pathlib import Path


NAMES = {
    "symbol": {"AAPL", "MSFT", "NVDA", "XOM"},
    "portfolio": {"walk_forward", "equal_weight", "fixed_5", "fixed_10", "fixed_20"},
    "rule": {"fixed_20", "rolling"},
    "metric": {"rank_ic", "spread"},
}
DATES = {"date", "decision_date", "train_start", "train_end", "test_start", "test_end", "start", "end"}
type Row = dict[str, str | float]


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


def _rows(path: Path, columns: str, count: int, *, primary_only: bool = False) -> list[Row]:
    fields = columns.split()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        rows = [
            {key: _value(key, row[key]) for key in fields}
            for row in reader if not primary_only or row["primary"] == "True"
        ]
    if len(rows) != count:
        raise ValueError(f"Expected {count} rows from {path.name}, got {len(rows)}")
    return rows


def walk_forward(run: Path) -> dict[str, list[Row]]:
    """Keep ledger fractions at source precision. The browser formats percentages and bp."""
    return {
        "windows": _rows(
            run / "results.csv",
            "fold_index train_start train_end test_start test_end selected_parameter_value "
            "test_cumulative_return test_benchmark_cumulative_return "
            "test_total_turnover test_transaction_cost", 10,
        ),
        "scores": _rows(
            run / "candidate_folds.csv", "fold_index parameter_value train_selection_score", 30,
        ),
        "daily": _rows(
            run / "oos_daily.csv",
            "date fold_index net_nav benchmark_nav turnover trading_cost turnover_budget_remaining_before", 60,
        ),
        "trades": _rows(
            run / "oos_trades.csv",
            "date symbol decision_date decision_fold_index fold_index decision_target_weight "
            "starting_weight trade_weight commission_cost slippage_cost trading_cost", 63,
        ),
    }


def research(archive: Path) -> dict[str, list[Row]]:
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


def write_tables(path: Path, tables: dict[str, list[Row]]) -> None:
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
    walk = walk_forward(args.run_dir)
    studies = research(args.study_dir) if args.study_dir else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tables(args.output_dir / "walk.json", walk)
    if studies is not None:
        write_tables(args.output_dir / "research.json", studies)


if __name__ == "__main__":
    main()
