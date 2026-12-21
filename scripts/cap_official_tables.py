"""Pair fold winners, common-date effects and fixed-rank exposures across price replays."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError

# marks is the common reference. Pair each change with its immediate input as well.
AGAINST = {
    "marks": "marks", "both": "marks", "hbi": "both", "mat": "both", "pair": "both",
    "stale_pair": "marks", "nominal": "marks", "total": "nominal", "cta": "both", "actions": "total",
}


def decisions(choices: pd.DataFrame, candidates: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    keys = ["year", "pool", "fold_index"]
    dates = ["train_start", "train_end", "test_start", "test_end"]
    base = choices.loc[choices.case.eq("marks"), keys + dates + ["selected_parameter_value"]]
    base = base.rename(columns={"selected_parameter_value": "original"})
    result = choices.merge(base, on=keys + dates, how="left", validate="many_to_one")
    result["against"] = result.case.map(AGAINST)
    other = choices[[*keys, "case", "selected_parameter_value"]].rename(
        columns={"case": "against", "selected_parameter_value": "previous"}
    )
    result = result.merge(other, on=keys + ["against"], how="left", validate="many_to_one")
    days = ["case", "year", "fold_index"]
    result = result.merge(folds[days + ["common_dates"]], on=days, how="left", validate="many_to_one")
    scores = candidates.pivot(index=["case", *keys], columns="parameter_value", values="train_cumulative_return")
    scores = scores[[5, 10, 20]].add_prefix("return_").reset_index()
    result = result.merge(scores, on=["case", *keys], how="left", validate="one_to_one")
    fields = ["original", "previous", "selected_parameter_value", "common_dates", "return_5", "return_10", "return_20"]
    if (
        len(result) != len(base) * len(AGAINST) or len(candidates) != 3 * len(result)
        or not np.isfinite(result[fields]).all().all()
    ):
        raise WorkflowError("Incomplete or unpaired training windows.")
    result["margin_20_minus_10"] = result.return_20 - result.return_10
    result["changed"] = result.selected_parameter_value.ne(result.original)
    result["step_changed"] = result.selected_parameter_value.ne(result.previous)
    return result


def exposure(missing: pd.DataFrame, limits: pd.DataFrame, gaps: pd.DataFrame, support: dict) -> pd.DataFrame:
    """Require every case to retain the audited gaps and reproduce both fixed-rank endpoints."""
    keys = ["year", "decision_date", "symbol"]
    rows = missing.merge(gaps, on=keys, how="left", validate="many_to_one")
    if (
        rows.reason.isna().any() or rows.duplicated(["case", *keys]).any()
        or not rows.groupby("case").size().eq(len(gaps)).all()
    ):
        raise WorkflowError("Unpaired missing outcomes.")
    scope = limits.set_index(["case", "period"])
    slopes = pd.concat([
        rows.assign(period=rows.year.astype(str), slope=rows.annual_coefficient),
        rows.assign(period="joint", slope=rows.joint_coefficient),
    ], ignore_index=True)
    left = slopes.slope * support["sensitivity_lower"]
    right = slopes.slope * support["sensitivity_upper"]
    for side, increment in [("low", np.minimum(left, right)), ("high", np.maximum(left, right))]:
        effect = increment.groupby([slopes.case, slopes.period]).sum()
        if not np.allclose(scope.known + effect.reindex(scope.index), scope[side], rtol=0, atol=1e-14):
            raise WorkflowError("Fixed-rank range differs from the signed missing-return coefficients.")
    return rows


def _ordered_sum(weights: pd.Series) -> float:
    """Preserve the reference reduction order across pandas groupby implementations."""
    total = correction = 0.
    for weight in weights:
        adjusted = weight - correction
        updated = total + adjusted
        correction = (updated - total) - adjusted
        total = updated
    return total


def carry_path(before: dict, restored: dict) -> pd.DataFrame:
    """Follow the 20-day candidate from both to mat without resetting its book between folds."""
    def candidate(book: dict, key: str) -> pd.DataFrame:
        table = book[key]
        return table.loc[table.pool.eq("sp500") & table.parameter_value.eq(20)]

    fields = ["target_weight", "executed_weight"]
    holdings = [candidate(book, "inventory").set_index(["date", "symbol"])[fields] for book in (before, restored)]
    if any(not h.index.is_unique or not np.isfinite(h).all().all() for h in holdings):
        raise WorkflowError("Invalid equity weights in the MAT intervention.")
    # The inventory is sparse. A missing security here has zero weight, not a missing price.
    changes = holdings[1].subtract(holdings[0], fill_value=0.).abs().sort_index()
    distance = changes.groupby("date").agg(_ordered_sum).add_suffix("_l1")
    columns = ["date", "turnover", "turnover_budget_remaining_after", "net_return"]
    left, right = (candidate(book, "training_daily")[columns] for book in (before, restored))
    if not left.date.reset_index(drop=True).equals(right.date.reset_index(drop=True)):
        raise WorkflowError("Unpaired training dates in the MAT intervention.")
    daily = left.merge(right, on="date", suffixes=("_both", "_mat"), validate="one_to_one")
    daily = daily.join(distance, on="date", validate="one_to_one")
    daily[distance.columns] = daily[distance.columns].fillna(0.)
    return daily


def fold_effects(daily: pd.DataFrame, folds: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Allocate each step's equal-year change, retaining folds with zero common dates."""
    keys = ["year", "fold_index", "decision_date"]
    other = daily[[*keys, "case", "interaction"]].rename(columns={"case": "against", "interaction": "prior"})
    rows = daily.assign(against=daily.case.map(AGAINST)).merge(
        other, how="left", on=["against", *keys], validate="many_to_one",
    )
    if not np.isfinite(rows[["interaction", "prior"]]).all().all():
        raise WorkflowError("A focal daily comparison is missing.")
    delta = rows.interaction - rows.prior
    frequency = rows.groupby(["case", "year"]).decision_date.transform("size")
    rows["contribution"] = delta / frequency / rows.year.nunique()
    rows["affected"] = delta.abs().gt(1e-14)
    group = ["case", "year", "fold_index"]
    effects = rows.groupby(group, as_index=False).agg(
        dates=("decision_date", "size"), affected=("affected", "sum"), contribution=("contribution", "sum"),
    )
    result = folds.merge(effects, how="left", on=group, validate="one_to_one")
    result["against"] = result.case.map(AGAINST)
    result[["dates", "affected"]] = result[["dates", "affected"]].fillna(0).astype(int)
    result["contribution"] = result.contribution.fillna(0.)
    sums = result.groupby("case").contribution.sum()
    joint = results.loc[results.period.eq("joint")].set_index("case").increment
    if (
        not result.dates.eq(result.common_dates).all() or len(rows) != result.dates.sum()
        or not np.allclose(sums.reindex(joint.index), joint, atol=1e-14, rtol=0)
    ):
        raise WorkflowError("Fold effects do not reproduce the joint difference.")
    return result.drop(columns="dates")


def results(tables: dict, plan) -> pd.DataFrame:
    target = plan.protocol["replication"]
    tests = tables["paired_blocks"]
    primary = tests.loc[
        tests.block.eq(plan.inference["simulation"]["primary_block"]) & tests.metric.eq(target["metric"])
        & tests.rule.eq(target["rule"]) & tests.contrast.eq(target["contrast"])
    ].copy()
    primary["against"] = primary.case.map(AGAINST)
    cases = pd.MultiIndex.from_product(
        [list(AGAINST), [str(y) for y in plan.protocol["study"]["years"]] + ["joint"]],
        names=["case", "period"],
    )
    primary = primary.set_index(["case", "period"]).reindex(cases).reset_index()
    previous = primary[["case", "period", "difference"]].rename(columns={"case": "against", "difference": "prior"})
    primary = primary.merge(previous, on=["against", "period"], how="left", validate="many_to_one")
    marks = primary.loc[primary.case.eq("marks")].set_index("period").difference
    primary["from_original"] = primary.difference - primary.period.map(marks)
    primary["increment"] = primary.difference - primary.prior

    decisions = tables["decisions"]
    counts = decisions.assign(
        period=decisions.year.astype(str), changed_days=decisions.common_dates * decisions.changed,
        step_days=decisions.common_dates * decisions.step_changed,
    )
    counts = pd.concat([counts, counts.assign(period="joint")], ignore_index=True)
    summary = counts.groupby(["case", "period"], as_index=False).agg(
        decisions=("pool", "size"), changed=("changed", "sum"), changed_pool_days=("changed_days", "sum"),
        step_changed=("step_changed", "sum"), step_pool_days=("step_days", "sum"),
    )
    primary = primary.merge(summary, on=["case", "period"], how="left", validate="one_to_one")
    path = tables["daily"]
    by_year = path.groupby(["case", "year"]).interaction.mean().unstack()
    by_year.columns = by_year.columns.astype(str)
    by_year["joint"] = by_year.mean(axis=1)
    if (
        not np.isfinite(primary[["difference", "p", "holm", "low", "high", "prior", "changed"]]).all().all()
        or not np.allclose(by_year.stack().reindex(cases), primary.difference, atol=1e-14, rtol=0)
    ):
        raise WorkflowError("Unpaired primary tests or incorrect weighting of the two years.")
    return primary
