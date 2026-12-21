"""Summaries at the original date weights, separate from any hypothetical missing prices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError


def estimates(plan, tables: dict) -> pd.DataFrame:
    """Keep parent, neutral accounting, uncertainty and actual extra shortage in separate columns."""
    primary = plan.inference["simulation"]["primary_block"]
    target = plan.protocol["replication"]
    paired = tables["stress_tests"]
    focus = paired.loc[
        paired.block.eq(primary) & paired.metric.eq(target["metric"])
        & paired.contrast.eq(target["contrast"]) & paired.rule.eq(target["rule"])
    ].set_index(["case", "period", "mode"])
    bounds = tables["bounds"]
    broad = bounds.loc[bounds.block.eq(primary) & bounds.scenario.eq("any")].set_index(["case", "period", "values"])
    choices = tables["stress_choices"]
    columns = [f"return_{lag}" for lag in plan.pipeline["study"]["values"]]
    changed = np.abs(choices[columns].to_numpy() - choices[[s.replace("return", "stress") for s in columns]].to_numpy())
    choices = choices.assign(training_changed=(changed > 1e-14).any(axis=1))
    years = plan.protocol["study"]["years"]
    formal = not tables["coverage"].vacancies.any()
    if formal or not focus.index.is_unique or not broad.index.is_unique:
        raise WorkflowError("Expected a shortage and unique primary comparisons.")
    result = []
    for case, group in tables["daily"].groupby("case", sort=False):
        for period in [*years, "joint"]:
            # Each year has the same locked number of dates. The pooled
            # mean is also the equally weighted mean of the two years.
            sample = group if period == "joint" else group.loc[group.decision_date.dt.year.eq(period)]
            wins = choices.loc[choices.case.eq(case)]
            if period != "joint":
                wins = wins.loc[wins.year.eq(period)]
            key = (case, str(period))
            fixed, refit = (focus.loc[(*key, mode)] for mode in ("fixed_choices", "refitted"))
            claim, free = (broad.loc[(*key, value)] for value in ("claim", "free"))
            affected = sample.vacancies.gt(0)
            mean = sample.interaction.mean()
            expected = [
                fixed.difference_prior, fixed.difference, claim.low_bp, claim.high_bp, free.low_bp, free.high_bp,
            ]
            actual = [
                mean, sample.extra.mean(), sample.any_claim_low.mean() * 1e4, sample.any_claim_high.mean() * 1e4,
                sample.any_free_low.mean() * 1e4, sample.any_free_high.mean() * 1e4,
            ]
            if (
                len(sample) != fixed.origins or not np.allclose(expected, actual, rtol=0, atol=1e-12)
                or not np.isclose(mean + sample.membership_delta.mean() + sample.quota_delta.mean(),
                                  sample.priority_interior.mean(), rtol=0, atol=1e-14)
            ):
                raise WorkflowError("Annual or equal-year accounting failed to reconcile.")
            result.append({
                "case": case, "period": str(period), "dates": len(sample), "affected": affected.sum(),
                "mid": sample.mid.sum(), "small": sample.small.sum(),
                "observed_bp": mean * 1e4,
                "affected_bp": sample.loc[affected, "interaction"].sum() * 1e4 / len(sample),
                "complete_bp": sample.loc[~affected, "interaction"].sum() * 1e4 / len(sample),
                "membership_delta_bp": sample.membership_delta.mean() * 1e4,
                "quota_delta_bp": sample.quota_delta.mean() * 1e4,
                "interior_bp": sample.priority_interior.mean() * 1e4,
                "claim_low_bp": claim.low_bp, "claim_high_bp": claim.high_bp,
                "free_low_bp": free.low_bp, "free_high_bp": free.high_bp,
                "bottom_to_top_negative_bp": sample.bottom_to_top_negative.mean() * 1e4,
                "bottom_to_top_positive_bp": sample.bottom_to_top_positive.mean() * 1e4,
                "max_lower_bp": free.max_lower_bp, "min_upper_bp": free.min_upper_bp, "p_floor": free.p_floor,
                "extra_fixed_bp": fixed.difference * 1e4, "extra_refit_bp": refit.difference * 1e4,
                "training_changed": wins.training_changed.sum(), "choices_changed": wins.changed.sum(),
                "extra_p": refit.p, "extra_holm": refit.holm, "formal_available": formal,
            })
    return pd.DataFrame(result)


def affected_days(tables: dict, case: str = "marks") -> pd.DataFrame:
    """One row per decision, with both pools, the primary example and all-subset bounds."""
    ledger = tables["blocked"].loc[lambda rows: rows.common]
    daily = tables["daily"]
    sample = daily.loc[daily.case.eq(case)]
    frame = sample.loc[sample.vacancies.gt(0)].set_index("decision_date").rename_axis("date")
    days = frame[["case", "fold_index", "large_lookback", "small_lookback", "mid", "small", "vacancies"]].copy()
    for reason in ("unquoted", "new_history", "interrupted"):
        days[reason] = ledger.loc[ledger.reason.eq(reason)].groupby("date").symbol.agg(",".join)
    options = tables["options"].loc[lambda rows: rows.priority].set_index("date")
    if (
        not options.index.equals(days.index)
        or not ledger.groupby("date").allocated.sum().equals(days.vacancies)
        or not options.added.str.split(",").str.len().equals(days.vacancies)
    ):
        raise WorkflowError("Unreconciled priority names or duplicated vacancy dates.")
    days = days.join(options[["added", "rated_in", "base_width", "width", "changed_quotas",
                              "index_large_changed", "index_mid_changed", "index_small_changed"]])
    # Ordered, mutually exclusive reasons a hypothetical addition does
    # or does not reach the small-minus-large interaction.
    untouched = days.index_large_changed.eq(0) & days.index_small_changed.eq(0)
    days["priority_channel"] = np.select(
        [days.rated_in.eq(0), untouched & days.index_mid_changed.eq(0), untouched,
         days.small_lookback.eq(days.large_lookback)],
        ["unrated", "draws_unchanged", "mid_only", "same_lookback"], default="exposed",
    )
    insensitive = days.priority_channel.ne("exposed")
    for field in ("priority_free_low", "priority_free_high"):
        if (frame[field] - frame.interaction).abs().loc[insensitive].gt(1e-14).any():
            raise WorkflowError("An unexposed date changed the priority interaction.")
    changed = tables["quotas"]
    changed = changed.loc[changed.scenario.eq("priority") & changed.quota.ne(changed.before_quota)]
    days["quota_industry"] = changed.groupby("date").industry.agg(" | ".join)
    ranks = tables["ranks"]
    ranks = ranks.loc[ranks.case.eq(case) & ranks.scenario.eq("priority") & ranks.layer.eq("matched")]
    days = days.join(ranks.groupby("date")[["retained", "rank_forced", "rank_possible",
                                           "tail_forced", "tail_possible"]].sum())
    days["observed_bp"] = frame.interaction * 1e4
    days["joint_contribution_bp"] = days.observed_bp / len(sample)
    effects = tables["effects"].loc[lambda rows: rows.case.eq(case)]
    base = effects.loc[effects.layout.eq(0)].set_index("date")
    filled = options[["layout"]].reset_index().merge(effects, on=["date", "layout"], validate="one_to_one")
    for panel in ("small", "large"):
        days[panel + "_delta_bp"] = (filled.set_index("date")[panel] - base[panel]) * 1e4
    if not np.allclose(days.small_delta_bp - days.large_delta_bp,
                       (frame.priority_interior - frame.interaction) * 1e4, atol=1e-10, rtol=0):
        raise WorkflowError("The two panel changes do not reconcile to the interaction.")
    for field in ("membership_delta", "quota_delta", "priority_interior", "any_claim_low", "any_claim_high",
                  "any_free_low", "any_free_high", "extra"):
        days[field + "_bp"] = frame[field] * 1e4
    return days.reset_index()
