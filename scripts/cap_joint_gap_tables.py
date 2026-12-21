"""Assemble aligned daily cells and evaluate the frozen annual and joint comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError

if __package__:
    from . import cap_vacancy_inference as inference
else:
    import cap_vacancy_inference as inference

KEYS = ["case", "decision_date"]


def check_support(
    prior: pd.DataFrame, gaps: pd.DataFrame, options: pd.DataFrame, dates: pd.DatetimeIndex, spec: dict,
) -> None:
    """Reject unmatched dates and multiple labels per day before any paired arithmetic."""
    coverage = spec["coverage"]
    cases = spec["study"]["cases"]
    if (
        prior.duplicated(KEYS).any() or gaps.duplicated(KEYS).any()
        or set(prior.case) != set(cases) or set(gaps.case) != set(cases)
        or prior[KEYS].isna().any().any() or gaps[[*KEYS, "symbol"]].isna().any().any()
        or not dates.is_monotonic_increasing or not dates.is_unique
        or not gaps.decision_date.isin(dates).all()
    ):
        raise WorkflowError("Incomplete or duplicated price cases and gap decisions.")
    options = options.loc[~options.extra]
    short = pd.DatetimeIndex(options.date.unique()).sort_values()
    if (
        len(options) != coverage["vacancy_options"] or len(short) != coverage["vacancy_dates"]
        or options.duplicated(["date", "option"]).any() or not short.isin(dates).all()
        or not options.groupby("date")[["priority", "all"]].sum().eq(1).all().all()
        or not options.groupby("date").fill.any().all()
    ):
        raise WorkflowError("Missing or ambiguous parent vacancy subsets.")
    identity = ["decision_date", "symbol", "entry_date", "end_date", "missing_entry", "missing_end"]
    reference = gaps.loc[gaps.case.eq(cases[0]), identity].sort_values("decision_date").reset_index(drop=True)
    on_short_dates = reference.loc[reference.decision_date.isin(short)]
    if (
        len(reference) != coverage["missing"]
        or reference.symbol.value_counts().to_dict() != coverage["missing_by_symbol"]
        or not (reference.missing_entry | reference.missing_end).all()
        or not (reference.entry_date.gt(reference.decision_date) & reference.end_date.gt(reference.entry_date)).all()
        or on_short_dates.decision_date.tolist() != [pd.Timestamp(coverage["overlap"])]
        or on_short_dates.symbol.tolist() != [coverage["overlap_missing"]]
    ):
        raise WorkflowError("Changed number, identity or overlap of missing endpoints.")
    for case in cases:
        daily = prior.loc[prior.case.eq(case)]
        missing = gaps.loc[gaps.case.eq(case), identity].sort_values("decision_date").reset_index(drop=True)
        if (
            not np.array_equal(daily.decision_date, dates) or not missing.equals(reference)
            or not np.array_equal(daily.loc[daily.vacancies.gt(0), "decision_date"], short)
            or daily.vacancies.sum() != coverage["vacant_seat_days"]
            or not daily.vacancies.eq(daily.mid + daily.small).all()
        ):
            raise WorkflowError("Unpaired calendars, vacant seats or endpoints across price cases.")


def _subsets(overlap: pd.DataFrame, scenario: str, scale: str) -> pd.DataFrame:
    rows = overlap.loc[overlap["values"].eq(scale)]
    return rows if scenario == "any" else rows.loc[rows[scenario]]


def daily_cells(
    prior: pd.DataFrame, endpoints: pd.DataFrame, overlap: pd.DataFrame, support: dict, limits: dict,
) -> pd.DataFrame:
    """Use the exact active cell on each date, including the direct crossover on the shared date."""
    prior = prior.set_index(KEYS)
    labels = endpoints.set_index(KEYS)
    ledger = prior[["fold_index", "large_lookback", "small_lookback", "mid", "small", "vacancies", "interaction"]].copy()
    ledger["missing"] = ledger.index.isin(labels.index)
    shared = ledger.index[ledger.missing & ledger.vacancies.gt(0)]
    if (
        not ledger.index.is_unique or not labels.index.is_unique or not labels.index.isin(ledger.index).all()
        or not shared.is_unique or not len(shared) or overlap.duplicated(KEYS + ["option", "values"]).any()
        or not np.allclose(ledger.loc[labels.index, "interaction"], labels.conditional_daily, atol=1e-14, rtol=0)
    ):
        raise WorkflowError("Unpaired endpoint controls or overlap subsets.")
    paired = overlap.set_index(KEYS)
    controls = labels.reindex(paired.index)
    if (
        not np.allclose(paired.observed, controls.conditional_daily, atol=1e-14, rtol=0)
        or not np.allclose(paired.endpoint_known, controls.known_daily, atol=1e-14, rtol=0)
        or not np.allclose(paired.endpoint_coefficient, controls.daily_coefficient, atol=1e-14, rtol=0)
        or not np.array_equal(paired.missing, controls.symbol)
        or not paired.index.isin(shared).all()
    ):
        raise WorkflowError("The joint replay does not recover both control cells.")
    for cell in ("vacancy", "combined", "cross"):
        columns = [f"{cell}_{end}" for end in ("low", "shared_low", "shared_high", "high")]
        values = overlap[columns].to_numpy()
        if not np.isfinite(values).all() or (np.diff(values, axis=1) < -1e-14).any():
            raise WorkflowError("Missing, reversed or inconsistent shared-score bounds.")
    lower, upper = support["sensitivity_lower"], support["sensitivity_upper"]
    payoffs = np.sort(np.outer(labels.daily_coefficient, [lower, upper]), axis=1)
    for col, end in enumerate(("low", "high")):
        ledger["endpoint_" + end] = ledger.interaction
        ledger.loc[labels.index, "endpoint_" + end] = labels.known_daily.to_numpy() + payoffs[:, col]

    for scenario in limits["scenarios"]:
        for scale in limits["values"]:
            selected = _subsets(overlap, scenario, scale)
            grouped = selected.groupby(KEYS)
            if not grouped.size().index.sort_values().equals(shared.sort_values()):
                raise WorkflowError("A shared date lacks a complete roster comparison.")
            stem = f"{scenario}_{scale}_"
            for end, operation in (("low", "min"), ("high", "max")):
                field = stem + end
                seats = prior[field]
                check = grouped["vacancy_" + end].agg(operation).reindex(shared)
                if not np.allclose(seats.loc[shared], check, atol=1e-14, rtol=0):
                    raise WorkflowError("Single-gap daily limits changed at the overlap.")
                combined = seats.where(~ledger.missing, ledger["endpoint_" + end])
                combined.loc[shared] = grouped["combined_" + end].agg(operation).reindex(shared).to_numpy()
                ledger["vacancy_" + field] = seats
                ledger["combined_" + field] = combined
            if (ledger["combined_" + stem + "low"] > ledger["combined_" + stem + "high"]).any():
                raise WorkflowError("Reversed combined limits.")
    priority = _subsets(overlap, "priority", "free").set_index(KEYS)
    for direction, value in (("negative", lower), ("positive", upper)):
        example = "bottom_to_top_" + direction
        ledger[example] = prior[example]
        ledger.loc[labels.index, example] = (labels.known_daily + labels.daily_coefficient * value).to_numpy()
        ledger.loc[shared, example] = priority.loc[shared, example].to_numpy()
        if not ledger[example].between(
            ledger.combined_priority_free_low - 1e-14, ledger.combined_priority_free_high + 1e-14,
        ).all():
            raise WorkflowError("The paired ordering is outside the combined free range.")
    if not np.isfinite(ledger.to_numpy(dtype=float)).all():
        raise WorkflowError("Nonfinite value in a daily comparison.")
    return ledger.reset_index()


def inference_bounds(plan, daily: pd.DataFrame, limits: dict) -> pd.DataFrame:
    """Use the original nonnegative within-year block weights on the combined paths."""
    scenarios = ["combined_" + s for s in limits["scenarios"]]
    result = inference.inference(plan, daily, {"scenarios": scenarios, "values": limits["values"]})
    result["scenario"] = result.scenario.str.removeprefix("combined_")
    return result


def contrasts(
    plan, daily: pd.DataFrame, overlap: pd.DataFrame, bounds: pd.DataFrame, prior: dict,
) -> pd.DataFrame:
    """Compare separately optimized endpoint shifts with the paired difference of differences."""
    primary = plan.inference["simulation"]["primary_block"]
    keys = ["case", "period", "scenario", "values"]
    old = prior["bounds"].loc[lambda x: x.block.eq(primary)].set_index(keys)
    endpoints = prior["sensitivity"].set_index(keys[:2])
    records = []
    for row in bounds.loc[bounds.block.eq(primary)].itertuples(index=False):
        key = (row.case, row.period, row.scenario, row.values)
        sample = daily.loc[daily.case.eq(row.case)]
        if row.period != "joint":
            sample = sample.loc[sample.decision_date.dt.year.eq(int(row.period))]
        # Both years contain the same number of common decisions. A single
        # shared date has weight 1/172 annually and 1/344 jointly.
        part = overlap.loc[overlap.case.eq(row.case) & overlap.decision_date.isin(sample.decision_date)]
        both = _subsets(part, row.scenario, row.values)
        if len(both) == 0 and (sample.vacancies.gt(0) & sample.missing).any():
            raise WorkflowError("Missing paired comparison on a shared date.")
        single = old.loc[key]
        control = endpoints.loc[key[:2]]
        record = dict(zip(keys, key))
        observed = sample.interaction.mean() * 1e4
        if not np.isclose(observed, control.conditional * 1e4, atol=1e-10, rtol=0):
            raise WorkflowError("Changed conditional interaction.")
        record.update({"dates": len(sample), "observed_bp": observed})
        for end, operation in (("low", "min"), ("high", "max")):
            field = f"{row.scenario}_{row.values}_{end}"
            vacancy = sample["vacancy_" + field].mean() * 1e4
            label = sample["endpoint_" + end].mean() * 1e4
            combined = getattr(row, end + "_bp")
            if not np.allclose(
                [vacancy, label, combined],
                [single[end + "_bp"], control[end] * 1e4, sample["combined_" + field].mean() * 1e4],
                rtol=0, atol=1e-10,
            ):
                raise WorkflowError("Single or combined period bounds do not reconcile.")
            naive = vacancy + label - observed
            record.update({
                f"vacancy_{end}_bp": vacancy, f"endpoint_{end}_bp": label, f"additive_{end}_bp": naive,
                f"combined_{end}_bp": combined, f"endpoint_error_{end}_bp": combined - naive,
            })
            for prefix in ("cross_", "cross_shared_"):
                delta = both[prefix + end].agg(operation) if len(both) else 0.
                record[prefix + end + "_bp"] = delta * 1e4 / len(sample)
        # Each active single-gap extremum can be paired with an extremal
        # incumbent return. The endpoint error must lie inside the cross range.
        for end in ("low", "high"):
            error = record[f"endpoint_error_{end}_bp"]
            if not record["cross_low_bp"] - 1e-10 <= error <= record["cross_high_bp"] + 1e-10:
                raise WorkflowError("Endpoint discrepancy is outside the paired interaction bounds.")
        records.append({**record, "max_lower_bp": row.max_lower_bp, "min_upper_bp": row.min_upper_bp,
                        "p_floor": row.p_floor})
    return pd.DataFrame(records)


def estimates(daily: pd.DataFrame, comparisons: pd.DataFrame) -> pd.DataFrame:
    """Report all-subset bounds and feasible priority examples at the common day weights."""
    broad = comparisons.loc[comparisons.scenario.eq("any")].set_index(["case", "period", "values"])
    records = []
    for (case, period), group in broad.groupby(level=[0, 1], sort=False):
        sample = daily.loc[daily.case.eq(case)]
        if period != "joint":
            sample = sample.loc[sample.decision_date.dt.year.eq(int(period))]
        match = group.droplevel([0, 1])
        vacancies = sample.vacancies.gt(0)
        overlap = vacancies & sample.missing
        row = {
            "case": case, "period": period, "dates": len(sample), "vacancies": sample.vacancies.sum(),
            "vacancy_dates": vacancies.sum(), "missing": sample.missing.sum(), "overlap": overlap.sum(),
            "affected": (vacancies | sample.missing).sum(), "observed_bp": match.at["claim", "observed_bp"],
            "endpoint_low_bp": match.at["claim", "endpoint_low_bp"],
            "endpoint_high_bp": match.at["claim", "endpoint_high_bp"],
        }
        for scale in ("claim", "free"):
            item = match.loc[scale]
            for field in ("vacancy", "combined", "cross", "cross_shared"):
                for end in ("low", "high"):
                    name = f"{field}_{end}_bp"
                    row[f"{scale}_{name}"] = item[name]
            for name in ("max_lower_bp", "min_upper_bp", "p_floor"):
                row[scale + "_" + name] = item[name]
        for example in ("bottom_to_top_negative", "bottom_to_top_positive"):
            row[example + "_bp"] = sample[example].mean() * 1e4
        row["formal_available"] = not (vacancies.any() or sample.missing.any())
        records.append(row)
    return pd.DataFrame(records)
