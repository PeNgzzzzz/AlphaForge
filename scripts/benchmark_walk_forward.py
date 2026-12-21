"""Compare per-fold training and shared replays in separate, sequential processes."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
from importlib import import_module
import json
import multiprocessing
import os
from pathlib import Path
import platform
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
EXAMPLE = ROOT / "configs/alpha_vantage_us_equities_example.toml"
VALUES = [5, 10, 20]
SEED = 20261216
# Symbols, sessions, train length and test length. The last case has an incomplete tail.
CASES = {
    "us": (4, 100, 40, 6),
    "daily": (4, 100, 40, 6),
    "synthetic16": (16, 150, 60, 10),
    "synthetic64": (64, 252, 100, 10),
}


def _synthetic_prices(path: Path, symbols: int, sessions: int) -> None:
    rng = np.random.default_rng(SEED)
    changes = rng.normal(0.0002, 0.015, (sessions, symbols))
    prices = 100.0 * np.exp(changes.cumsum(axis=0)).ravel()
    frame = pd.MultiIndex.from_product(
        [pd.bdate_range("2023-01-02", periods=sessions), [f"S{i:03d}" for i in range(symbols)]],
        names=["date", "symbol"],
    ).to_frame(index=False)
    frame.assign(
        open=prices, high=prices * 1.01, low=prices * 0.99, close=prices,
        volume=rng.integers(100_000, 5_000_000, len(prices)),
    ).to_csv(path, index=False)


def _peak_mib() -> float | None:
    """Whole worker process high-water mark, including imports and input loading."""
    if sys.platform not in {"darwin", "linux"}:
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 2 if sys.platform == "darwin" else 1024)


def _workflow_path(source: Path) -> Path:
    workflow = source / "alphaforge/research/walk_forward.py"
    if source != SOURCE and not workflow.is_file():
        return source / "alphaforge/cli/walk_forward.py"
    return workflow


def _workflow_hashes(source: Path) -> dict[str, str]:
    workflow = _workflow_path(source)
    files = [workflow, workflow.with_name("pipeline.py")]
    if workflow.parent.name == "research":
        files.extend([workflow.with_name("training.py"), workflow.with_name("out_of_sample.py")])
    files.extend(sorted((source / "alphaforge/backtest").glob("*.py")))
    return {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files if path.is_file()
    }


def _trial(case: str, prices: Path | None, mode: str, baseline_src: Path | None):
    # Each worker imports exactly one implementation. An archived src directory
    # can serve as the reference even when the prior changes were uncommitted.
    reference = mode == "reference"
    source = baseline_src if reference and baseline_src else SOURCE
    sys.path.insert(0, str(source))
    from alphaforge.common import load_pipeline_config

    workflow = _workflow_path(source)
    if workflow.parent.name == "research":
        from alphaforge.research import training as trainer, walk_forward as wf
    else:
        # Older trusted archives housed the training loop in the CLI module.
        trainer = wf = import_module("alphaforge.cli.walk_forward")
    if Path(wf.__file__).resolve() != workflow:
        raise RuntimeError("The requested AlphaForge source was not imported.")
    config = load_pipeline_config(EXAMPLE)
    if prices is not None:
        config = replace(config, data=replace(config.data, path=prices), benchmark=None)
    if case == "daily":
        config = replace(config, backtest=replace(
            config.backtest, rebalance_frequency="daily", execution_horizon_periods=1,
            max_turnover=None, turnover_budget=None,
        ))
    _, _, train, test = CASES[case]
    replay = trainer.run_backtest_with_config
    lengths = []
    training_seconds = 0.0
    training = True

    def timed_replay(frame, *, config, return_panel=False):
        nonlocal training_seconds, training
        # The first panel is the selected OOS portfolio. All fixed replays follow.
        if return_panel:
            training = False
        if not training:
            return replay(frame, config=config, return_panel=return_panel)
        start = perf_counter()
        daily = replay(frame, config=config)
        training_seconds += perf_counter() - start
        lengths.append(len(daily))
        return daily

    # With no archived source, use the original per-fold evaluator still used
    # by bounded warm-ups. No benchmark options enter the production API.
    per_fold = (
        patch.object(trainer, "_shared_training_paths", lambda *_: {})
        if reference and baseline_src is None else nullcontext()
    )
    with per_fold, patch.object(trainer, "run_backtest_with_config", timed_replay):
        start = perf_counter()
        result = wf.run_walk_forward_with_details(
            config, parameter_name="lookback", values=VALUES, train_periods=train, test_periods=test,
        )
        elapsed = perf_counter() - start
    sample = {
        "mode": mode,
        "seconds": elapsed,
        "training_engine_seconds": training_seconds,
        "peak_mib": _peak_mib(),
        "training_replays": len(lengths),
        "training_sessions": sum(lengths),
    }
    # Materialize lazy tables only after timing, as in the CLI's artifact writer.
    tables = {name: getattr(result, name) for name in (
        "fold_results", "oos_daily", "oos_positions", "oos_trades",
        "oos_attribution", "oos_cost_sensitivity",
    )}
    tables["candidate_folds"] = result.stability.candidate_folds
    tables["by_parameter"] = result.stability.by_parameter
    return sample, tables, result.overall_summary


def _benchmark(case: str, repeats: int, baseline_src: Path | None, directory: Path) -> dict:
    symbols, sessions, train, test = CASES[case]
    prices = None
    if case.startswith("synthetic"):
        prices = directory / f"{case}.csv"
        _synthetic_prices(prices, symbols, sessions)

    samples = []
    modes = ("reference", "optimized")
    # A fresh process per trial keeps one variant's peak RSS out of the other.
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for iteration in range(repeats + 1):
            order = modes if iteration % 2 == 0 else modes[::-1]
            for mode in order:
                sample, tables, summary = pool.apply(_trial, (case, prices, mode, baseline_src))
                if iteration == 0 and mode == "reference":
                    expected, expected_summary = tables, summary
                for name, frame in expected.items():
                    pd.testing.assert_frame_equal(frame, tables[name], check_exact=True, obj=name)
                pd.testing.assert_series_equal(expected_summary, summary, check_exact=True)
                if iteration:
                    samples.append(sample)
                print(case, iteration or "warmup", json.dumps(sample), flush=True)

    medians = {}
    for mode in modes:
        rows = [row for row in samples if row["mode"] == mode]
        medians[mode] = {
            key: median(row[key] for row in rows) if rows[0][key] is not None else None
            for key in ("seconds", "training_engine_seconds", "peak_mib")
        }
    speedup = medians["reference"]["seconds"] / medians["optimized"]["seconds"]
    print(f"{case}: {speedup:.2f}x, exact match on 8 tables and summary", flush=True)
    return {
        "symbols": symbols, "sessions": sessions, "train": train, "test": test,
        "seed": SEED if prices else None,
        "synthetic_sha256": hashlib.sha256(prices.read_bytes()).hexdigest() if prices else None,
        "rows": {k: len(v) for k, v in expected.items()},
        "exact_match": True, "medians": medians, "speedup": speedup, "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, nargs="+", default=["us"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline-src", type=Path, help="Trusted pre-change src directory")
    parser.add_argument("--output", type=Path, help="Write measurements to this JSON file")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    baseline = args.baseline_src.resolve() if args.baseline_src else None
    sources = {"reference": baseline or SOURCE, "optimized": SOURCE}
    report = {
        "system": platform.system(), "machine": platform.machine(),
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "thread_settings": {key: os.environ.get(key) for key in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        )},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (
                EXAMPLE, ROOT / "data/raw/alpha_vantage_us_equities_daily_ohlcv.csv",
                ROOT / "data/raw/alpha_vantage_spy_benchmark_returns.csv",
            )
        },
        "lookbacks": VALUES, "repeats": args.repeats,
        "reference": "archived source" if baseline else "per-fold evaluator",
        "walk_forward_sha256": {
            key: hashlib.sha256(_workflow_path(src).read_bytes()).hexdigest()
            for key, src in sources.items()
        },
        "workflow_modules_sha256": {key: _workflow_hashes(src) for key, src in sources.items()},
        "cases": {},
    }
    with TemporaryDirectory() as directory:
        for case in args.case:
            report["cases"][case] = _benchmark(case, args.repeats, baseline, Path(directory))
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
