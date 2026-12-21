"""Prepare the same out-of-sample timeline for fresh and saved walk-forward runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphaforge.analytics import (
    CostShocks,
    ParameterStability,
    compute_oos_attribution,
    compute_oos_cost_sensitivity,
    compute_parameter_stability,
    validate_walk_forward_results,
)
from alphaforge.analytics.walk_forward import (
    ACTIVE_RISK_METRICS,
    BENCHMARK_METRICS,
    summarize_walk_forward_benchmark,
)
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import WorkflowError
from alphaforge.common.validation import (
    normalize_finite_float,
    normalize_non_empty_string,
    normalize_positive_float,
    parse_numeric_series,
    require_columns,
)
from alphaforge.research.out_of_sample import OOS_BENCHMARK_COLUMNS, attach_oos_benchmark
from alphaforge.research.validation import normalize_positive_int


@dataclass(frozen=True)
class WalkForwardReport:
    """Source tables and JSON-safe metrics shared by the chart and HTML."""

    daily: pd.DataFrame
    folds: pd.DataFrame
    summary: dict[str, Any]
    attribution: pd.DataFrame | None = None
    cost_sensitivity: pd.DataFrame | None = None
    stability: ParameterStability | None = None
    positions: pd.DataFrame | None = None
    cross_fold_trades: pd.DataFrame | None = None


def load_walk_forward_report(
    source: str | Path, *, metadata: dict[str, Any] | None = None
) -> WalkForwardReport:
    """Read an explicit run directory, including exports made before HTML support."""
    directory = Path(source)
    if metadata is None:
        try:
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkflowError(f"Failed to read {directory / 'metadata.json'}: {exc}") from exc
    if not isinstance(metadata, dict) or metadata.get("command") != "walk-forward-signal":
        raise WorkflowError(f"Expected a walk-forward-signal artifact in {directory}.")
    if not (directory / "oos_daily.csv").is_file():
        raise WorkflowError(
            f"Missing {directory / 'oos_daily.csv'}. Re-run walk-forward-signal to export daily results."
        )
    candidates = directory / "candidate_folds.csv"
    stability = directory / "parameter_stability.csv"
    if stability.is_file() and not candidates.is_file():
        raise WorkflowError("Cannot verify parameter_stability.csv without candidate_folds.csv.")
    try:
        folds = read_csv_round_trip(directory / "results.csv")
        daily = read_csv_round_trip(directory / "oos_daily.csv")
        # Only blank cells denote undefined scores.
        evidence = None
        if candidates.is_file():
            evidence = read_csv_round_trip(candidates, keep_default_na=False, na_values=[""])
    except (OSError, ValueError) as exc:
        raise WorkflowError(f"Failed to read walk-forward artifact {directory}: {exc}") from exc
    positions, trades = _read_symbol_ledgers(directory, metadata)
    report = build_walk_forward_report(
        daily, folds, metadata, positions=positions, trades=trades, candidate_folds=evidence
    )
    if report.stability is not None:
        _check_saved_table(
            candidates, report.stability.candidate_folds, saved=evidence,
            keys=["fold_index", "parameter_value"],
        )
        if stability.is_file():
            _check_saved_table(stability, report.stability.by_parameter, keys=["parameter_value"])
    saved = directory / "oos_attribution.csv"
    if report.attribution is not None and saved.is_file():
        _check_saved_table(saved, report.attribution, keys=["fold_index", "symbol"])
    sensitivity = directory / "oos_cost_sensitivity.csv"
    if sensitivity.is_file():
        if report.cost_sensitivity is None:
            raise WorkflowError("Cannot verify oos_cost_sensitivity.csv without short_exposure.")
        _check_saved_table(sensitivity, report.cost_sensitivity, keys=["scenario", "status"])
    return report


def _read_symbol_ledgers(
    directory: Path, metadata: dict[str, Any]
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Allow a summary-only legacy bundle, but never infer fills from a partial pair."""
    positions = directory / "oos_positions.csv"
    trades = directory / "oos_trades.csv"
    if not positions.exists() and not trades.exists():
        return None, None
    if not positions.is_file() or not trades.is_file():
        raise WorkflowError("Symbol attribution requires both oos_positions.csv and oos_trades.csv.")
    holdings, fills = _read_detail_csv(positions), _read_detail_csv(trades)
    manifest = metadata.get("additional_tables", {})
    for name, table in (("oos_positions", holdings), ("oos_trades", fills)):
        entry = manifest.get(name, {}) if isinstance(manifest, dict) else {}
        if isinstance(entry, dict) and "row_count" in entry and entry["row_count"] != len(table):
            raise WorkflowError(f"{name}.csv row count disagrees with metadata.")
    return holdings, fills


def _read_detail_csv(path: Path) -> pd.DataFrame:
    # Preserve tickers such as 000001 and NA when reloading an offline run.
    try:
        return read_csv_round_trip(path, dtype={"symbol": "string"}, keep_default_na=False)
    except (OSError, ValueError) as exc:
        raise WorkflowError(f"Failed to read {path}: {exc}") from exc


def _check_saved_table(
    path: Path, expected: pd.DataFrame, *, keys: list[str], saved: pd.DataFrame | None = None
) -> None:
    """Check each saved row, even if errors offset in the portfolio total."""
    if saved is None:
        saved = _read_detail_csv(path)
    require_columns(
        saved.columns, expected.columns.tolist(), source=path.name, error_factory=WorkflowError
    )
    saved = saved.set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    if not saved.index.equals(expected.index):
        raise WorkflowError(f"{path.name} has inconsistent keys: {', '.join(keys)}.")
    for column in expected:
        raw = saved[column]
        if not pd.api.types.is_numeric_dtype(expected[column]) or pd.api.types.is_bool_dtype(
            expected[column]
        ):
            if not raw.eq(expected[column]).fillna(False).all():
                raise WorkflowError(f"{path.name} disagrees with the ledgers on {column}.")
            continue
        # Undefined metrics and unselected entries are blank in the CSV.
        allow_missing = expected[column].isna().any()
        if allow_missing:
            raw = raw.mask(raw.eq(""))
        values = parse_numeric_series(
            raw, column_name=column, source=path.name, allow_missing=allow_missing,
            require_finite=True, error_factory=WorkflowError,
        )
        if not np.allclose(values, expected[column], rtol=1e-9, atol=1e-12, equal_nan=True):
            raise WorkflowError(f"{path.name} disagrees with the ledgers on {column}.")


def build_walk_forward_report(
    daily: pd.DataFrame,
    folds: pd.DataFrame,
    metadata: dict[str, Any],
    *,
    positions: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
    cost_shocks: CostShocks | None = None,
    candidate_folds: pd.DataFrame | None = None,
) -> WalkForwardReport:
    """Reconcile the exported path with each completed fold before plotting it."""
    folds = validate_walk_forward_results(folds)
    test_periods = normalize_positive_int(metadata.get("test_periods"), parameter_name="test_periods")
    train_periods = normalize_positive_int(metadata.get("train_periods"), parameter_name="train_periods")
    if len(folds) != metadata.get("fold_count") or len(daily) != len(folds) * test_periods:
        raise WorkflowError("Walk-forward report requires all dates of every completed test fold.")
    try:
        configuration = metadata["research_context"]["workflow_configuration"]
        initial_nav = configuration["backtest"]["initial_nav"]
    except (KeyError, TypeError) as exc:
        raise WorkflowError("Walk-forward metadata is missing the initial NAV.") from exc
    initial_nav = normalize_positive_float(
        initial_nav, parameter_name="initial_nav", error_factory=WorkflowError
    )
    daily = _validate_daily_path(daily, initial_nav)
    for key, column in (("parameter", "parameter_name"), ("selection_metric", "selection_metric")):
        value = normalize_non_empty_string(
            metadata.get(key), parameter_name=key, error_factory=WorkflowError
        )
        if not folds[column].eq(value).all():
            raise WorkflowError(f"Walk-forward metadata and fold results disagree on {key}.")
    if (
        folds.iloc[0]["test_start"] != metadata.get("test_period_start")
        or folds.iloc[-1]["test_end"] != metadata.get("test_period_end")
    ):
        raise WorkflowError("Walk-forward metadata and fold results disagree on test dates.")

    overall = metadata.get("overall_summary")
    if not isinstance(overall, dict):
        raise WorkflowError("Walk-forward metadata is missing the overall summary.")
    benchmark = _validate_benchmark_path(
        daily, folds, overall, configuration.get("benchmark"), initial_nav
    )
    folds = _validate_test_windows(daily, folds, test_periods)
    switches = _parameter_switches(daily, folds, test_periods)
    summary = {
        "config": metadata.get("config", ""),
        "run_id": metadata.get("run_id"),
        "parameter": metadata["parameter"],
        "selection_metric": metadata["selection_metric"],
        "train_periods": train_periods,
        "test_periods": test_periods,
        "fold_count": len(folds),
        "periods": len(daily),
        "first_date": metadata["test_period_start"],
        "last_date": metadata["test_period_end"],
        "initial_value": int(folds.iloc[0]["selected_parameter_value"]),
        "initial_nav": initial_nav,
        "ending_net_nav": float(daily["net_nav"].iloc[-1]),
        # The first OOS row already includes the first return and any entry costs.
        "cumulative_return": float((1.0 + daily["net_return"]).prod() - 1.0),
        "total_turnover": float(daily["turnover"].sum()),
        "total_trading_cost": float(daily["trading_cost"].sum()),
        "total_borrow_cost": float(daily["borrow_cost"].sum()),
        "total_transaction_cost": float(daily["transaction_cost"].sum()),
        "switch_count": len(switches),
        "parameter_switches": switches,
        **benchmark,
    }
    metrics = ["periods", "cumulative_return", "total_turnover", "total_transaction_cost"]
    if "benchmark_return" in daily:
        metrics.extend(BENCHMARK_METRICS)
        if "active_observations" in overall:
            metrics.extend(ACTIVE_RISK_METRICS)
    for key in metrics:
        if summary[key] is None:
            if overall[key] is not None:
                raise WorkflowError(f"Walk-forward {key} must be null when undefined.")
            continue
        saved = normalize_finite_float(
            overall.get(key), parameter_name=key, error_factory=WorkflowError
        )
        if key == "active_observations":
            matches = saved == summary[key]
        else:
            matches = np.isclose(saved, summary[key], rtol=1e-9, atol=1e-12)
        if not matches:
            raise WorkflowError(f"Walk-forward metadata and oos_daily.csv disagree on {key}.")
    attribution = None
    cross_fold_trades = None
    if positions is not None or trades is not None:
        if positions is None or trades is None:
            raise WorkflowError("Symbol attribution requires both positions and trades.")
        attribution = compute_oos_attribution(daily, positions, trades)
        cross_fold_trades = _cross_fold_trades(daily, folds, positions, trades, configuration["backtest"])
    if cost_shocks is None:
        cost_shocks = saved_cost_shocks(metadata, daily)
    sensitivity = None
    if cost_shocks is not None:
        sensitivity = compute_oos_cost_sensitivity(daily, shocks=cost_shocks)
        summary["cost_shocks_bps"] = asdict(cost_shocks)
    stability = None
    if candidate_folds is not None:
        stability = compute_parameter_stability(
            folds, candidate_folds, values=metadata.get("values"),
            train_periods=train_periods, test_periods=test_periods,
        )
        # The original run metadata lists only candidates that won at least once.
        wins = {
            str(row.parameter_value): row.selection_count
            for row in stability.by_parameter.itertuples(index=False)
            if row.selection_count
        }
        if "selection_distribution" in metadata and metadata["selection_distribution"] != wins:
            raise WorkflowError("Walk-forward selection_distribution disagrees with training winners.")
        winners = sorted(int(value) for value in wins)
        if "selected_parameter_values" in metadata and metadata["selected_parameter_values"] != winners:
            raise WorkflowError("Saved selected_parameter_values disagree with training winners.")
    return WalkForwardReport(
        daily, folds, summary,
        attribution=attribution, cost_sensitivity=sensitivity, stability=stability, positions=positions,
        cross_fold_trades=cross_fold_trades,
    )


def _cross_fold_trades(
    daily: pd.DataFrame, folds: pd.DataFrame, positions: pd.DataFrame, trades: pd.DataFrame,
    backtest: dict[str, Any],
) -> pd.DataFrame | None:
    """Keep all trades for a symbol and decision if any reach a later test fold."""
    origin = ["decision_date", "decision_fold_index"]
    if trades.empty or not set(origin).intersection(trades):
        # Older ledgers can support attribution without recording trade origins.
        return None
    require_columns(trades.columns, origin, source="oos_trades.csv", error_factory=WorkflowError)
    rows = trades[["symbol", "date", "fold_index", "trade_weight", "trading_cost", *origin]].copy()
    for key in ("date", "decision_date"):
        rows[key] = pd.to_datetime(rows[key], format="%Y-%m-%d", errors="coerce")
    for key in ("fold_index", "decision_fold_index"):
        rows[key] = pd.to_numeric(rows[key], errors="coerce")
    if not rows["decision_date"].lt(rows["date"]).all():
        raise WorkflowError("oos_trades.csv decision_date must precede the return date.")

    # The close before each test return belongs to that return's decision
    # window, including the last close of the preceding test fold.
    closes = daily["date"].shift(1, fill_value=pd.Timestamp(folds.iloc[0]["train_end"]))
    expected = rows["decision_date"].map(daily["fold_index"].set_axis(closes))
    if not rows["decision_fold_index"].eq(expected).fillna(False).all():
        raise WorkflowError("oos_trades.csv decision_fold_index disagrees with the decision calendar.")
    if "decision_parameter_value" in trades:
        winners = daily["selected_parameter_value"].set_axis(closes)
        values = pd.to_numeric(trades["decision_parameter_value"], errors="coerce")
        if not values.eq(rows["decision_date"].map(winners)).fillna(False).all():
            raise WorkflowError("oos_trades.csv decision_parameter_value disagrees with the trained winner.")

    timing = backtest.get("fill_timing", "close")
    if timing not in ("close", "next_close"):
        raise WorkflowError("Unknown fill_timing in walk-forward metadata.")
    delay = normalize_positive_int(backtest.get("signal_delay", 1), parameter_name="signal_delay")
    expected_dates = closes.shift(delay - 1 + int(timing == "next_close")).set_axis(daily["date"])
    _check_scheduled_targets(
        positions, expected_dates, rows.set_index(["date", "symbol"])["decision_date"],
        trades.get("decision_target_weight"),
    )
    crossed = rows["fold_index"].ne(rows["decision_fold_index"])
    if not crossed.any():
        return None
    keep = crossed.groupby([rows["symbol"], rows["decision_date"]]).transform("any")
    return rows.loc[keep].sort_values(["decision_date", "symbol", "date"])


def _check_scheduled_targets(
    positions: pd.DataFrame, expected_dates: pd.Series, actual: pd.Series, saved_weights: pd.Series | None,
) -> None:
    """A pending plan keeps the last scheduled target even when today's target changes."""
    keys = ["date", "symbol", "is_rebalance_date", "delayed_target_date"]
    if saved_weights is not None:
        keys.append("delayed_target_weight")
    require_columns(positions.columns, keys, source="oos_positions.csv", error_factory=WorkflowError)
    schedule = positions[keys].copy()
    schedule["date"] = pd.to_datetime(schedule["date"], format="%Y-%m-%d")
    schedule = schedule.sort_values("date").set_index(["date", "symbol"])
    scheduled = schedule["is_rebalance_date"]
    if not pd.api.types.is_bool_dtype(scheduled) or scheduled.isna().any():
        raise WorkflowError("oos_positions.csv requires boolean is_rebalance_date values.")
    # Identically edited ledgers must still agree with the configured delay.
    raw = schedule["delayed_target_date"]
    targets = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
    present = raw.notna() & raw.ne("")
    expected = schedule.index.get_level_values("date").map(expected_dates)
    if (present & ~targets.eq(expected)).any():
        raise WorkflowError("oos_positions.csv delayed_target_date disagrees with the execution delay.")
    sources = targets.where(scheduled).groupby(level="symbol", sort=False).ffill()
    if not actual.eq(sources.reindex(actual.index)).all():
        raise WorkflowError("oos_trades.csv decision_date disagrees with the scheduled target.")
    if saved_weights is not None:
        weights = parse_numeric_series(
            schedule["delayed_target_weight"], column_name="delayed_target_weight",
            source="oos_positions.csv", error_factory=WorkflowError, require_finite=True,
        )
        if (weights.ne(0) & targets.isna()).any():
            raise WorkflowError("A nonzero delayed target is missing its delayed_target_date.")
        planned = weights.where(scheduled).groupby(level="symbol", sort=False).ffill()
        saved = pd.to_numeric(saved_weights, errors="coerce")
        if not np.allclose(saved, planned.reindex(actual.index), rtol=1e-9, atol=1e-12):
            raise WorkflowError("oos_trades.csv decision_target_weight disagrees with the scheduled target.")


def saved_cost_shocks(metadata: dict[str, Any], daily: pd.DataFrame) -> CostShocks | None:
    """Older reports can be repriced only when the short exposure is known."""
    saved = metadata.get("walk_forward", {})
    if not isinstance(saved, dict):
        raise WorkflowError("Invalid walk_forward report metadata.")
    if "cost_shocks_bps" not in saved:
        return CostShocks() if "short_exposure" in daily else None
    values = saved["cost_shocks_bps"]
    if not isinstance(values, dict) or values.keys() != asdict(CostShocks()).keys():
        raise WorkflowError("Invalid walk_forward cost_shocks_bps metadata.")
    return CostShocks(**values)


def _validate_daily_path(daily: pd.DataFrame, initial_nav: float) -> pd.DataFrame:
    numeric = [
        "fold_index", "selected_parameter_value", "gross_return", "net_return", "net_nav",
        "turnover", "trading_cost", "borrow_cost", "transaction_cost",
    ]
    require_columns(
        daily.columns, ["date", "parameter_name", "signal_column", *numeric],
        source="oos_daily.csv", error_factory=WorkflowError,
    )
    daily = daily.copy()
    dates = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing:
        raise WorkflowError("oos_daily.csv requires unique, increasing trading dates.")
    daily["date"] = dates
    for column in numeric:
        daily[column] = parse_numeric_series(
            daily[column], column_name=column, source="oos_daily.csv",
            error_factory=WorkflowError, require_finite=True,
        )
    if (daily[["turnover", "trading_cost", "borrow_cost"]] < 0).any().any():
        raise WorkflowError("oos_daily.csv contains negative turnover or costs.")
    if daily["net_return"].le(-1).any():
        raise WorkflowError("oos_daily.csv requires positive daily net growth.")
    if not np.allclose(
        daily["transaction_cost"], daily["trading_cost"] + daily["borrow_cost"],
        rtol=1e-9, atol=1e-12,
    ):
        raise WorkflowError("oos_daily.csv transaction_cost must equal trading_cost + borrow_cost.")
    if not np.allclose(
        daily["net_return"], daily["gross_return"] - daily["transaction_cost"],
        rtol=1e-9, atol=1e-12,
    ):
        raise WorkflowError("oos_daily.csv net_return must equal gross_return - transaction_cost.")
    if not np.allclose(
        daily["net_nav"], initial_nav * (1.0 + daily["net_return"]).cumprod(),
        rtol=1e-9, atol=1e-12,
    ):
        raise WorkflowError("oos_daily.csv net_nav disagrees with the continuous net return path.")
    return daily


def _validate_benchmark_path(
    daily: pd.DataFrame,
    folds: pd.DataFrame,
    overall: dict[str, Any],
    configuration: dict[str, Any] | None,
    initial_nav: float,
) -> dict[str, Any]:
    """Trust only the saved run's benchmark returns, never a different report's config."""
    fold_columns = [f"test_{key}" for key in BENCHMARK_METRICS]
    has_risk = "test_active_observations" in folds or any(key in overall for key in ACTIVE_RISK_METRICS)
    if has_risk:
        # Older benchmark runs lack this entire group. Reject partial newer exports.
        require_columns(
            overall.keys(), ACTIVE_RISK_METRICS,
            source="overall_summary", error_factory=WorkflowError,
        )
        fold_columns.extend(f"test_{key}" for key in ACTIVE_RISK_METRICS)
    if (
        not has_risk
        and not set(OOS_BENCHMARK_COLUMNS).intersection(daily)
        and not set(fold_columns).intersection(folds)
        and not set(BENCHMARK_METRICS).intersection(overall)
    ):
        # Older runs could include a full-sample benchmark config but no OOS path.
        return {"benchmark_unavailable": True} if configuration else {}
    if not isinstance(configuration, dict):
        raise WorkflowError("Missing benchmark configuration for the saved walk-forward path.")
    name = normalize_non_empty_string(
        configuration.get("name"), parameter_name="benchmark.name", error_factory=WorkflowError
    )
    require_columns(
        daily.columns, OOS_BENCHMARK_COLUMNS, source="oos_daily.csv", error_factory=WorkflowError
    )
    require_columns(
        folds.columns, fold_columns, source="results.csv", error_factory=WorkflowError
    )
    for column in OOS_BENCHMARK_COLUMNS:
        daily[column] = parse_numeric_series(
            daily[column], column_name=column, source="oos_daily.csv",
            error_factory=WorkflowError, require_finite=True,
        )
    expected = attach_oos_benchmark(
        daily[["date", "net_return"]], daily[["date", "benchmark_return"]], initial_nav=initial_nav
    )
    for column in OOS_BENCHMARK_COLUMNS:
        if not np.allclose(daily[column], expected[column], rtol=1e-9, atol=1e-12):
            raise WorkflowError(f"oos_daily.csv has inconsistent benchmark values in {column}.")
    relative = summarize_walk_forward_benchmark(daily)
    return {
        "benchmark_name": name,
        "ending_benchmark_nav": float(daily["benchmark_nav"].iloc[-1]),
        **{key: None if pd.isna(value) else value for key, value in relative.items()},
    }


def _validate_test_windows(
    daily: pd.DataFrame, folds: pd.DataFrame, test_periods: int
) -> pd.DataFrame:
    """Check dates, selection and realized accounting against the fold CSV."""
    decisions = pd.to_datetime(folds["train_end"], format="%Y-%m-%d", errors="coerce")
    if decisions.isna().any() or decisions.iloc[0] >= daily.iloc[0]["date"]:
        raise WorkflowError("Invalid walk-forward decision close in results.csv.")
    winners = folds["selected_parameter_value"]
    if (winners <= 0).any() or (winners % 1 != 0).any():
        raise WorkflowError("Walk-forward winners must be positive integers.")
    missing_metrics = []
    for index, fold in enumerate(folds.itertuples(index=False)):
        window = daily.iloc[index * test_periods : (index + 1) * test_periods]
        if (
            fold.fold_index != index + 1
            or window.iloc[0]["date"].date().isoformat() != fold.test_start
            or window.iloc[-1]["date"].date().isoformat() != fold.test_end
            or (index and fold.train_end != folds.iloc[index - 1]["test_end"])
        ):
            raise WorkflowError(f"Invalid walk-forward date range or order for fold {index + 1}.")
        for key in ("fold_index", "parameter_name", "signal_column", "selected_parameter_value"):
            if not window[key].eq(getattr(fold, key)).fillna(False).all():
                raise WorkflowError(f"oos_daily.csv disagrees with fold {index + 1} on {key}.")
        totals = {
            "test_cumulative_return": (1.0 + window["net_return"]).prod() - 1.0,
            "test_total_turnover": window["turnover"].sum(),
            "test_transaction_cost": window["transaction_cost"].sum(),
        }
        if "benchmark_return" in window:
            relative = summarize_walk_forward_benchmark(window)
            totals.update({f"test_{key}": value for key, value in relative.items()})
        missing = {}
        for column, value in totals.items():
            if column not in folds:
                missing[column] = value
            elif not np.isclose(
                getattr(fold, column), value, rtol=1e-9, atol=1e-12, equal_nan=True
            ):
                raise WorkflowError(f"Walk-forward fold {index + 1} disagrees on {column}.")
        if missing:
            missing_metrics.append(missing)
    # Older runs can lack fold turnover, costs or active risk. Use the checked
    # ledger for those columns and leave the saved source files untouched.
    if missing_metrics:
        return folds.join(pd.DataFrame(missing_metrics))
    return folds


def _parameter_switches(
    daily: pd.DataFrame, folds: pd.DataFrame, test_periods: int
) -> list[dict[str, Any]]:
    """Mark the new winner's first test return, independent of actual executions."""
    switches = []
    winners = folds["selected_parameter_value"]
    for index in range(1, len(folds)):
        if winners.iloc[index] == winners.iloc[index - 1]:
            continue
        fold = folds.iloc[index]
        first = daily.iloc[index * test_periods]
        switches.append({
            "fold_index": index + 1,
            "decision_date": fold["train_end"],
            "date": fold["test_start"],
            "previous_value": int(winners.iloc[index - 1]),
            "selected_parameter_value": int(winners.iloc[index]),
            "turnover": float(first["turnover"]),
            "transaction_cost": float(first["transaction_cost"]),
        })
    return switches
