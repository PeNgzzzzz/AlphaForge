"""Measure full daily backtests against an archived src tree and check both outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[1] / "src"
ENGINE = Path("alphaforge/backtest/engine.py")
SEED = 20261216
# Symbols, dates, execution horizon. Longer plans start on weekly rebalances.
CASES = {
    "daily64": (64, 252, 1),
    "daily500": (500, 252, 1),
    "long500": (500, 504, 1),
    "daily1500": (1500, 252, 1),
    "plans500": (500, 252, 3),
    "plans1500": (1500, 252, 3),
}


def _inputs(symbols: int, sessions: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    changes = rng.normal(0.0002, 0.015, (sessions, symbols))
    prices = 100.0 * np.exp(changes.cumsum(axis=0)).ravel()
    weights = rng.random((sessions, symbols))
    weights /= weights.sum(axis=1, keepdims=True)
    frame = pd.MultiIndex.from_product(
        [pd.bdate_range("2023-01-02", periods=sessions), [f"S{i:04d}" for i in range(symbols)]],
        names=["date", "symbol"],
    ).to_frame(index=False)
    return frame.assign(
        open=prices, high=prices * 1.01, low=prices * 0.99, close=prices,
        volume=rng.integers(100_000, 5_000_000, len(prices)), portfolio_weight=weights.ravel(),
    )


def _peak_mib() -> float | None:
    if sys.platform not in {"darwin", "linux"}:
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 2 if sys.platform == "darwin" else 1024)


def _trial(source: Path, case: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    sys.path.insert(0, str(source))
    from alphaforge.backtest import engine

    if Path(engine.__file__).resolve() != source / ENGINE:
        raise RuntimeError("The requested backtest engine was not imported.")
    symbols, sessions, horizon = CASES[case]
    frame = _inputs(symbols, sessions)
    options = dict(commission_bps=1.0, slippage_bps=2.0, return_panel=True)
    if horizon > 1:
        options.update(
            rebalance_frequency="weekly", execution_horizon_periods=horizon,
            max_turnover=1.0, turnover_budget=2.0,
        )
    start = perf_counter()
    daily, panel = engine.run_daily_backtest(frame, **options)
    sample = {"seconds": perf_counter() - start, "peak_mib": _peak_mib()}
    return sample, daily, panel


def _assert_exact(expected: pd.DataFrame, actual: pd.DataFrame, name: str) -> None:
    pd.testing.assert_frame_equal(
        expected, actual, check_exact=True, check_index_type=True, check_column_type=True, obj=name,
    )
    # Pandas treats signed zeros as equal. CSV exports distinguish them.
    for column, dtype in expected.dtypes.items():
        if pd.api.types.is_float_dtype(dtype):
            left = expected[column].to_numpy(dtype=float, na_value=np.nan)
            right = actual[column].to_numpy(dtype=float, na_value=np.nan)
            if ((left == 0.0) & (np.signbit(left) != np.signbit(right))).any():
                raise AssertionError(f"{name}.{column} differs in the sign of a zero")


def _benchmark(case: str, sources: dict[str, Path], repeats: int) -> dict:
    samples = []
    modes = ("reference", "optimized")
    # One worker at a time. Each measurement starts with a fresh process RSS.
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for iteration in range(repeats + 1):
            for mode in modes if iteration % 2 == 0 else modes[::-1]:
                sample, daily, panel = pool.apply(_trial, (sources[mode], case))
                if iteration == 0 and mode == "reference":
                    expected_daily, expected_panel = daily, panel
                _assert_exact(expected_daily, daily, "daily")
                _assert_exact(expected_panel, panel, "panel")
                if iteration:
                    samples.append({"mode": mode, **sample})
                print(case, iteration or "warmup", mode, json.dumps(sample), flush=True)

    medians = {}
    for mode in modes:
        rows = [row for row in samples if row["mode"] == mode]
        medians[mode] = {
            key: median(row[key] for row in rows) if rows[0][key] is not None else None
            for key in ("seconds", "peak_mib")
        }
    speedup = medians["reference"]["seconds"] / medians["optimized"]["seconds"]
    print(f"{case}: {speedup:.2f}x, daily and panel matched exactly", flush=True)
    return {
        "symbols": CASES[case][0], "sessions": CASES[case][1], "horizon": CASES[case][2],
        "daily_shape": daily.shape, "panel_shape": panel.shape, "exact_match": True,
        "medians": medians, "speedup": speedup, "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True, help="Trusted pre-change src directory")
    parser.add_argument("--case", choices=CASES, nargs="+", default=["daily500"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Save individual samples and medians as JSON")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    baseline = args.baseline_src.resolve()
    if not (baseline / ENGINE).is_file() or baseline == SOURCE:
        parser.error("--baseline-src must point to a separate AlphaForge src tree")
    sources = {"reference": baseline, "optimized": SOURCE}
    report = {
        "system": platform.system(), "machine": platform.machine(),
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "thread_settings": {key: os.environ.get(key) for key in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        )},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "backtest_sha256": {
            mode: {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted((source / ENGINE.parent).glob("*.py"))}
            for mode, source in sources.items()
        },
        "seed": SEED, "repeats": args.repeats, "cases": {},
    }
    for case in args.case:
        report["cases"][case] = _benchmark(case, sources, args.repeats)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
