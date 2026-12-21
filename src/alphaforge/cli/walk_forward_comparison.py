"""Compare verified walk-forward ledgers without opening the original market data."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from alphaforge.analytics import summarize_backtest
from alphaforge.analytics.performance import TRADING_DAYS_PER_YEAR
from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.fingerprints import differing_entries, digest as _digest
from alphaforge.cli.walk_forward_report import WalkForwardReport
from alphaforge.common.validation import normalize_finite_float, parse_numeric_series

BASE_CHECKS = (
    "data_version", "code_version", "environment", "universe", "oos_dates", "benchmark", "base_costs",
)
# All ranking metrics use descending order. A gap is signed, not an absolute error.
WALK_FORWARD_RANKS = {
    "summary_mean_realized_daily_return_gap": ("fold_windows",),
    "summary_combined_cost_return": ("cost_shocks",),
    "summary_combined_cost_delta": ("cost_shocks",),
    "summary_double_cost_return": (),
}
_FEE_FIELDS = (
    "transaction_cost_bps", "commission_bps", "slippage_bps", "market_impact_bps_per_turnover",
    "commission_bps_column", "slippage_bps_column", "liquidity_bucket_column",
    "slippage_bps_by_liquidity_bucket", "borrow_fee_bps_column",
)
_LABELS = {
    "data_sha256": "input data fingerprints",
    "code_sha256": "AlphaForge Python source fingerprints",
    "environment_sha256": "runtime environment fingerprints",
    "dependency_lock_sha256": "dependency locks",
    "universe_sha256": "universe fingerprints",
    "oos_initial_close": "initial decision close",
    "oos_dates_sha256": "daily test dates",
    "benchmark_returns_sha256": "daily benchmark returns",
    "cost_inputs_sha256": "per-symbol fee schedules",
    "fold_windows_sha256": "training or test boundaries",
    "ic_valid_folds": "folds with a defined test IC",
}


def _rate(value: Any, name: str) -> float:
    rate = normalize_finite_float(value, parameter_name=name, error_factory=WorkflowError)
    if rate < 0:
        raise WorkflowError(f"Invalid negative {name} in saved cost assumptions.")
    return rate


def _fee_conflicts(
    fees: dict[str, Any], positions: pd.DataFrame, rates: pd.DataFrame, daily: pd.DataFrame,
) -> list[str]:
    """Check the recorded rates against actual charges, independent of other runs' turnover."""
    turnover = positions["trade_weight"].astype(float).abs()
    costs = pd.DataFrame({
        "commission_cost": turnover * rates.get("commission_rate_bps", fees["commission_bps"]),
        "slippage_cost": turnover * rates.get("slippage_rate_bps", fees["slippage_bps"]),
        "market_impact_cost": turnover.pow(2) * fees["market_impact_bps_per_turnover"],
    }) / 10_000
    costs["trading_cost"] = costs.sum(axis=1)
    if "ending_weight" in positions:
        shorts = positions["ending_weight"].astype(float).clip(upper=0).abs()
        costs["borrow_cost"] = shorts * rates.get("borrow_fee_bps", 0) / 10_000 / TRADING_DAYS_PER_YEAR
    # The nonlinear impact charge applies to each symbol before aggregation.
    expected = costs.groupby(pd.to_datetime(positions["date"], format="%Y-%m-%d")).sum()
    observed = daily.set_index("date")
    conflicts = []
    for column in costs.columns.intersection(observed.columns):
        actual = parse_numeric_series(
            observed[column], column_name=column, source="oos_daily.csv",
            error_factory=WorkflowError, require_finite=True,
        )
        if not np.allclose(actual, expected[column], rtol=1e-9, atol=1e-12):
            conflicts.append(column)
    return conflicts


def _fee_assumptions(config: dict[str, Any], report: WalkForwardReport) -> dict[str, Any]:
    """Compare the effective fee model separately from how much each portfolio traded."""
    if not all(key in config for key in _FEE_FIELDS):
        return {}
    fees = {key: config[key] for key in _FEE_FIELDS}
    flat = fees.pop("transaction_cost_bps")
    for key in ("commission_bps", "slippage_bps", "market_impact_bps_per_turnover"):
        fees[key] = _rate(fees[key], key)
    buckets = fees["slippage_bps_by_liquidity_bucket"]
    if not isinstance(buckets, dict):
        raise WorkflowError("Invalid saved slippage_bps_by_liquidity_bucket.")
    fees["slippage_bps_by_liquidity_bucket"] = {
        bucket: _rate(rate, "bucket slippage") for bucket, rate in buckets.items()
    }
    # The daily engine books a single transaction rate entirely as commission.
    if flat is not None:
        if any(value for key, value in fees.items() if key != "borrow_fee_bps_column"):
            raise WorkflowError("Saved transaction_cost_bps conflicts with other trading costs.")
        fees["commission_bps"] = _rate(flat, "transaction_cost_bps")
    rate_columns = []
    if fees["commission_bps_column"]:
        rate_columns.append("commission_rate_bps")
    if fees["slippage_bps_column"] or fees["liquidity_bucket_column"]:
        rate_columns.append("slippage_rate_bps")
    if fees["borrow_fee_bps_column"]:
        rate_columns.append("borrow_fee_bps")

    positions = report.positions
    panel = pd.DataFrame()
    schedule = "constant"
    if rate_columns:
        schedule = None
        if positions is not None and set(rate_columns).issubset(positions):
            panel = positions[["date", "symbol", *rate_columns]].copy()
            panel["date"] = pd.to_datetime(panel["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
            panel["symbol"] = panel["symbol"].astype(str).str.strip()
            for column in rate_columns:
                rates = parse_numeric_series(
                    panel[column], column_name=column, source="oos_positions.csv",
                    error_factory=WorkflowError, require_finite=True,
                )
                if (rates < 0).any():
                    raise WorkflowError(f"Invalid negative {column} in oos_positions.csv.")
                panel[column] = rates.astype(float)
            schedule = _digest(panel.sort_values(["date", "symbol"]).values.tolist())
    result = {"base_costs": json.dumps(fees, sort_keys=True), "cost_inputs_sha256": schedule}
    if schedule is not None and positions is not None:
        conflicts = _fee_conflicts(fees, positions, panel, report.daily)
        result["fee_reconciliation"] = "mismatch" if conflicts else "matched"
        result["fee_conflicts"] = ",".join(conflicts)
    return result


def walk_forward_metrics(
    folds: pd.DataFrame, metadata: dict[str, Any], report: WalkForwardReport | None
) -> dict[str, Any]:
    """Keep missing legacy evidence distinct from an observed zero or an absent benchmark."""
    overall = metadata["overall_summary"]
    params = folds["selected_parameter_value"]
    observed_ic = folds["test_mean_ic"].dropna()
    if not observed_ic.map(math.isfinite).all():
        raise WorkflowError("test_mean_ic must contain finite values or blanks.")
    result = {
        "oos_start": folds.iloc[0]["test_start"],
        "oos_end": folds.iloc[-1]["test_end"],
        "oos_periods": overall.get("periods"),
        "train_periods": metadata.get("train_periods"),
        "test_periods": metadata.get("test_periods"),
        "ic_valid_folds": json.dumps(folds.loc[observed_ic.index, "fold_index"].astype(int).tolist()),
        "summary_parameter_switches": int(params.ne(params.shift()).iloc[1:].sum()),
        "summary_max_selection_frequency": params.value_counts(normalize=True).max(),
        "stability_available": False,
        "cost_sensitivity_available": False,
        "fee_reconciliation": "unavailable",
        "benchmark_status": "unavailable",
    }
    if report is None:
        return result
    daily, summary = report.daily, report.summary
    config = metadata["research_context"]["workflow_configuration"]
    dates = daily["date"].dt.strftime("%Y-%m-%d").tolist()
    # The first close-to-close interval includes the last training close.
    result.update({
        "oos_initial_close": folds.iloc[0]["train_end"],
        "oos_dates_sha256": _digest(dates),
        "fold_windows_sha256": _digest(
            folds[["train_start", "train_end", "test_start", "test_end"]].values.tolist()
        ),
        "summary_cumulative_return": summary["cumulative_return"],
        "summary_sharpe_ratio": summarize_backtest(daily)["sharpe_ratio"],
        "summary_total_turnover": summary["total_turnover"],
        "summary_total_transaction_cost": summary["total_transaction_cost"],
        **_fee_assumptions(config["backtest"], report),
    })
    diagnostics = config.get("diagnostics") or {}
    if not isinstance(diagnostics, dict):
        raise WorkflowError("Invalid diagnostics in the saved workflow configuration.")
    for key in ("forward_return_column", "ic_method", "min_observations"):
        result[key] = diagnostics.get(key)
    if "benchmark_name" in summary:
        result.update({
            "benchmark_status": "available",
            "benchmark_name": summary["benchmark_name"],
            "benchmark_returns_sha256": _digest(daily["benchmark_return"].astype(float).tolist()),
            "summary_benchmark_cumulative_return": summary["benchmark_cumulative_return"],
            "summary_excess_cumulative_return": summary["excess_cumulative_return"],
        })
    elif "benchmark" in config and config["benchmark"] is None:
        result["benchmark_status"] = "none"

    if report.stability is not None:
        candidates = report.stability.candidate_folds
        # Average the actual winners once per fold. Candidate means give rare winners too much weight.
        selected = candidates.loc[candidates["selected"]]
        gaps = selected["realized_daily_return_gap"]
        result.update({
            "stability_available": True,
            "summary_mean_train_daily_return": selected["train_daily_return"].mean(),
            "summary_mean_test_daily_return": selected["realized_test_daily_return"].mean(),
            "summary_mean_realized_daily_return_gap": gaps.mean(),
            "summary_below_train_fraction": gaps.lt(0).mean(),
        })
    if report.cost_sensitivity is not None:
        scenarios = report.cost_sensitivity.set_index("scenario")
        combined = scenarios.loc["combined"]
        result.update({
            "cost_sensitivity_available": True,
            "cost_shock_source": (
                "saved" if "cost_shocks_bps" in metadata.get("walk_forward", {}) else "default"
            ),
            "commission_add_bps": combined["commission_add_bps"],
            "slippage_add_bps": combined["slippage_add_bps"],
            "annual_borrow_add_bps": combined["annual_borrow_add_bps"],
            "summary_no_cost_return": scenarios.loc["no_cost", "cumulative_return"],
            "summary_double_cost_return": scenarios.loc["double_cost", "cumulative_return"],
            "summary_combined_cost_return": combined["cumulative_return"],
            "summary_combined_cost_delta": combined["return_delta"],
            "combined_cost_status": combined["status"],
        })
    return result


def _comparison_status(checks: dict[str, str]) -> str:
    if "scope" in checks:
        return "mixed_scope"
    if any(checks.get(k) == "mismatch" for k in BASE_CHECKS):
        return "not_comparable"
    if any(checks.get(k) == "unverified" for k in BASE_CHECKS):
        return "unverified"
    if any(value != "matched" for value in checks.values()):
        return "partial"
    return "comparable"


def compare_conditions(results: pd.DataFrame) -> dict[str, Any]:
    """Compare saved inputs for all runs and evaluation conditions for OOS portfolios."""
    checks: dict[str, str] = {}
    reasons: dict[str, str] = {}
    if results.empty or "command" not in results:
        return {"status": "not_applicable", "checks": {}, "reasons": {}}
    if len(results) == 1:
        return {"status": "single_run", "checks": {}, "reasons": {}}
    runs = results.loc[results["command"] == "walk-forward-signal"]
    if 0 < len(runs) < len(results):
        checks["scope"] = "mismatch"
        reasons["scope"] = "In-sample sweeps and out-of-sample portfolios have different scopes."

    def check(name: str, *columns: str, cohort: pd.DataFrame = runs) -> None:
        different = [c for c in columns if c in cohort and cohort[c].nunique() > 1]
        missing = [c for c in columns if c not in cohort or cohort[c].isna().any()]
        checks[name] = "matched"
        if different:
            checks[name] = "mismatch"
            reasons[name] = "Different " + ", ".join(_LABELS.get(c, c) for c in different)
        elif missing:
            checks[name] = "unverified"
            reasons[name] = "Missing " + ", ".join(_LABELS.get(c, c) for c in missing)

    check("data_version", "data_sha256", cohort=results)
    check("code_version", "code_sha256", cohort=results)
    environment = ["environment_sha256"]
    if "dependency_lock_sha256" in results and results["dependency_lock_sha256"].notna().any():
        environment.append("dependency_lock_sha256")
    check("environment", *environment, cohort=results)
    check("universe", "universe_sha256", cohort=results)
    if checks["data_version"] == "mismatch" and "data_sources" in results:
        sources = [json.loads(value) for value in results["data_sources"].dropna().unique()]
        changed = differing_entries(sources)
        if changed:
            reasons["data_version"] = "Different input files or settings: " + ", ".join(changed)
    if checks["code_version"] == "mismatch" and "code_changed_files" in results:
        names = json.loads(results["code_changed_files"].iloc[0])
        extra = f" (+{len(names) - 5} more)" if len(names) > 5 else ""
        reasons["code_version"] = "Different Python files: " + ", ".join(names[:5]) + extra
    if checks["environment"] == "mismatch" and "environment_versions" in results:
        changed = set()
        for column in ("environment_versions", "locked_packages"):
            if column in results:
                versions = [json.loads(v) for v in results[column].dropna().unique()]
                changed.update(differing_entries(versions))
        if changed:
            reasons["environment"] = "Different runtime components: " + ", ".join(sorted(changed))
    if checks["universe"] == "mismatch":
        differences = [
            label for key, label in (
                ("universe_rules_sha256", "screening rules"),
                ("universe_membership_sha256", "daily eligible symbols"),
            )
            if key in results and results[key].nunique() > 1
        ]
        if differences:
            reasons["universe"] = "Different " + ", ".join(differences)
    if len(runs) < 2:
        return {"status": _comparison_status(checks), "checks": checks, "reasons": reasons}

    check("oos_dates", "oos_initial_close", "oos_start", "oos_end", "oos_periods", "oos_dates_sha256")
    benchmark = runs.get("benchmark_status")
    if benchmark is not None and benchmark.eq("none").all():
        checks["benchmark"] = "matched"
    elif benchmark is None or not benchmark.eq("available").any():
        checks["benchmark"] = "unverified"
        reasons["benchmark"] = "An OOS benchmark path is unavailable."
    elif benchmark.eq("none").any():
        checks["benchmark"] = "mismatch"
        reasons["benchmark"] = "Only some runs use a benchmark."
    else:
        check("benchmark", "benchmark_name", "benchmark_returns_sha256")
        if (
            checks["oos_dates"] != "matched"
            and "benchmark_name" in runs
            and runs["benchmark_name"].nunique() == 1
        ):
            checks["benchmark"] = "unverified"
            reasons["benchmark"] = "Benchmark observations have different or unknown dates."

    check("base_costs", "base_costs", "cost_inputs_sha256")
    if "base_costs" in runs and runs["base_costs"].nunique() > 1:
        fees = [json.loads(value) for value in runs["base_costs"].dropna().unique()]
        different = [key for key in fees[0] if any(f[key] != fees[0][key] for f in fees[1:])]
        reasons["base_costs"] = "Different " + ", ".join(different)
    if "fee_conflicts" in runs and runs["fee_conflicts"].fillna("").ne("").any():
        checks["base_costs"] = "mismatch"
        warning = "Recorded rates disagree with ledger charges"
        reasons["base_costs"] = " | ".join(filter(None, [reasons.get("base_costs"), warning]))
    check("cost_shocks", "commission_add_bps", "slippage_add_bps", "annual_borrow_add_bps")
    check("fold_windows", "train_periods", "test_periods", "fold_windows_sha256")
    check("ic_definition", "forward_return_column", "ic_method", "min_observations", "ic_valid_folds")
    return {"status": _comparison_status(checks), "checks": checks, "reasons": reasons}


def ranking_issues(conditions: dict[str, Any], metrics: list[str]) -> list[str]:
    """Use only the assumptions relevant to each requested comparison."""
    required = list(BASE_CHECKS)
    if conditions["status"] == "mixed_scope":
        required.insert(0, "scope")
    for metric in metrics:
        if metric == "summary_mean_ic":
            required.extend(["fold_windows", "ic_definition"])
        required.extend(WALK_FORWARD_RANKS.get(metric, ()))
    return [key for key in dict.fromkeys(required) if key in conditions["reasons"]]


def require_comparable(
    results: pd.DataFrame, *, metrics: list[str] | None = None
) -> None:
    """Reject incompatible performance selection before applying a limit."""
    conditions = compare_conditions(results)
    if metrics is None:
        problems = list(conditions["reasons"])
        if conditions["status"] in ("single_run", "not_applicable"):
            raise WorkflowError("--require-comparable needs at least two runs of the same command.")
    else:
        problems = ranking_issues(conditions, metrics)
    if problems:
        details = " | ".join(f"{key}: {conditions['reasons'][key]}" for key in problems)
        raise WorkflowError(
            f"Runs are not comparable for this selection. {details}. "
            "Use explicit --run-id values without ranking to inspect the runs."
        )
    for metric in metrics or ():
        if metric not in results or results[metric].isna().any():
            raise WorkflowError(
                f"Ranking by {metric} needs a defined value for every selected run."
            )


def _number(value: Any, spec: str = "+.2%") -> str:
    return "N/A" if pd.isna(value) else format(value, spec)


def _bp(value: Any) -> str:
    return "N/A" if pd.isna(value) else f"{value * 10_000:+.2f}"


def _fee_label(value: Any) -> str:
    if pd.isna(value):
        return "unverified"
    fees = json.loads(value)
    commission = fees["commission_bps_column"] or fees["commission_bps"]
    slippage = fees["slippage_bps_column"] or fees["slippage_bps"]
    if fees["liquidity_bucket_column"]:
        slippage = f"{fees['liquidity_bucket_column']} {fees['slippage_bps_by_liquidity_bucket']}"
    return (
        f"commission {commission}, slippage {slippage}, "
        f"impact {fees['market_impact_bps_per_turnover']}, borrow {fees['borrow_fee_bps_column'] or 0}"
    )


def _fingerprint_table(results: pd.DataFrame) -> str:
    def short(value: Any) -> str:
        return "N/A" if pd.isna(value) else str(value)[:12]

    rows = []
    for index, row in results.iterrows():
        dirty = row.get("git_dirty")
        rows.append({
            "Run": f"R{index + 1}",
            "Data": short(row.get("data_sha256")),
            "Code": short(row.get("code_sha256")),
            "Environment": short(row.get("environment_sha256")),
            "Git commit": short(row.get("git_commit")),
            "Edited": "N/A" if pd.isna(dirty) else ("yes" if dirty else "no"),
            "Universe": short(row.get("universe_sha256")),
            "Days": _number(row.get("universe_date_count"), ".0f"),
            "Eligible symbols": _number(row.get("universe_eligible_symbols"), ".0f"),
            "Eligible rows": _number(row.get("universe_eligible_rows"), ".0f"),
        })
        if "dependency_lock_sha256" in results:
            rows[-1]["Lock"] = short(row.get("dependency_lock_sha256"))
    title = "Experiment Fingerprints | full sample, SHA-256 prefixes"
    lines = [title, pd.DataFrame(rows).to_string(index=False)]
    if "environment_versions" in results:
        environments = results.dropna(subset=["environment_versions"]).drop_duplicates(
            subset="environment_sha256"
        )
        for entry in environments.itertuples():
            versions = json.loads(entry.environment_versions)
            info = ", ".join(f"{k}={v}" for k, v in versions.items())
            lines.append(f"Environment {short(entry.environment_sha256)} | {info}")
    return "\n".join(lines)


def format_walk_forward_comparison(
    results: pd.DataFrame, tables: dict[str, pd.DataFrame]
) -> str:
    """Show machine-readable outputs in compact report units, with the same run order."""
    conditions = compare_conditions(results)
    has_oos = results["command"].eq("walk-forward-signal").any()
    scope = "Walk-Forward Comparability" if has_oos else "Sweep Comparability (fingerprints only)"
    lines = [f"{scope}: {conditions['status']}"]
    for check, status in conditions["checks"].items():
        reason = conditions["reasons"].get(check, "")
        lines.append(f"  {check}: {status}  {reason}".rstrip())
    if conditions["status"] == "single_run":
        lines.append("One run. No cross-run check.")
    elif conditions["reasons"]:
        lines.append("Read the affected metrics separately. Check the assumptions below.")

    lines.extend(["", _fingerprint_table(results)])
    if not has_oos:
        return "\n".join(lines)
    lines.append("")
    labels = {}
    overview = []
    for i, row in results.iterrows():
        if row["command"] != "walk-forward-signal":
            continue
        label = f"R{i + 1}"
        labels[row["run_id"]] = label
        benchmark = row["benchmark_status"]
        if benchmark == "available":
            benchmark = row["benchmark_name"]
        train = _number(row["train_periods"], ".0f")
        test = _number(row["test_periods"], ".0f")
        periods = _number(row["oos_periods"], ".0f")
        initial = row.get("oos_initial_close")
        lines.extend([
            f"{label}  {row['run_id']}",
            f"  OOS {row['oos_start']} to {row['oos_end']} ({periods} days) | "
            f"initial close {initial if pd.notna(initial) else 'unverified'} | benchmark {benchmark}",
            f"  Train/test days {train}/{test} | IC folds {len(json.loads(row['ic_valid_folds']))}",
            f"  Base costs (bp): {_fee_label(row.get('base_costs'))}",
        ])
        if row["fee_reconciliation"] == "mismatch":
            lines.append(f"  Recorded rates disagree with ledger charges: {row['fee_conflicts']}")
        elif row["fee_reconciliation"] == "unavailable":
            lines.append("  Insufficient position or fee data to reconcile charges.")
        if not row["stability_available"]:
            lines.append("  Parameter stability unavailable. Missing candidate evidence.")
        if not row["cost_sensitivity_available"]:
            lines.append("  Cost sensitivity unavailable. Missing daily fee or exposure data.")
        else:
            lines.append(
                f"  {row['cost_shock_source']} additions (bp): commission {row['commission_add_bps']}, "
                f"slippage {row['slippage_add_bps']}, borrow/year {row['annual_borrow_add_bps']}"
            )
        overview.append({
            "Run": label,
            "Switches": int(row["summary_parameter_switches"]),
            "Top share": _number(row["summary_max_selection_frequency"], ".1%"),
            "Train bp/day": _bp(row.get("summary_mean_train_daily_return")),
            "Test bp/day": _bp(row.get("summary_mean_test_daily_return")),
            "Gap bp/day": _bp(row.get("summary_mean_realized_daily_return_gap")),
            "Below train": _number(row.get("summary_below_train_fraction"), ".1%"),
            "Net": _number(row.get("summary_cumulative_return")),
            "Double cost": _number(row.get("summary_double_cost_return")),
            "Combined": _number(row.get("summary_combined_cost_return")),
            "Change bp": _bp(row.get("summary_combined_cost_delta")),
        })
    sections = [
        "\n".join(lines), "Selected portfolios\n" + pd.DataFrame(overview).to_string(index=False)
    ]
    if "parameter_stability" in tables:
        rows = [{
            "Run": labels[r.run_id], "Parameter": r.parameter_name, "Value": r.parameter_value,
            "Wins": f"{r.selection_count}/{r.fold_count}",
            "Frequency": _number(r.selection_frequency, ".1%"),
            "Avg rank": _number(r.mean_train_rank, ".2f"),
            "Train bp/day": _bp(r.mean_train_daily_return),
            "Fixed bp/day": _bp(r.mean_fixed_test_daily_return),
            "Gap bp/day": _bp(r.mean_daily_return_gap),
            "Fixed return": _number(r.fixed_oos_cumulative_return),
        } for r in tables["parameter_stability"].itertuples()]
        sections.append(
            "Parameter Stability | fixed portfolios\n" + pd.DataFrame(rows).to_string(index=False)
        )
    if "oos_cost_sensitivity" in tables:
        rows = [{
            "Run": labels[r.run_id], "Scenario": r.scenario, "Scale": r.cost_multiplier,
            "Comm +bp": str(r.commission_add_bps), "Slip +bp": str(r.slippage_add_bps),
            "Borrow +bp/yr": str(r.annual_borrow_add_bps),
            "Net": _number(r.cumulative_return), "Change bp": _bp(r.return_delta),
            "Cost bp": _number(r.total_transaction_cost * 10_000, ".2f"),
            "Sharpe": _number(r.sharpe_ratio, ".2f"), "Drawdown": _number(r.max_drawdown),
            "Status": r.status,
        } for r in tables["oos_cost_sensitivity"].itertuples()]
        sections.append("Cost Sensitivity | fixed trades\n" + pd.DataFrame(rows).to_string(index=False))
    return "\n\n".join(sections)
