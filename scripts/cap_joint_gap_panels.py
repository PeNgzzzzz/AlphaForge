"""Rebuild the nine affected matches, crossing the two sources of missingness on their shared date."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_controls, cap_replication, cap_vacancies, joint_gaps
from alphaforge.common.errors import WorkflowError

if __package__:
    from . import cap_vacancy_replay as replay
else:
    import cap_vacancy_replay as replay


def _match(
    run: replay.Year, seats: pd.DataFrame, tiers: pd.Series, option: cap_vacancies.Roster,
    *, restore: bool,
) -> tuple[dict, pd.Series]:
    # The seat cap was applied to ALL incumbents, including those without
    # an endpoint. Restoring a label cannot reinstate a displaced seat.
    kept = seats.tier if restore else seats.loc[seats.outcome.notna(), "tier"]
    active = replay.panels._active(kept, run.market.classification, tiers, option)
    panels, quotas = cap_controls.match_panels(active, run.market.classification, run.keys)
    return panels, quotas.set_index("industry").quota


def _exposures(
    run: replay.Year, date: pd.Timestamp, gaps: pd.DataFrame, observed: dict, restored: dict,
) -> pd.DataFrame:
    """Reconcile the single-endpoint cell to the signed weights in the original audit."""
    expected = gaps.set_index("case")
    symbol = gaps.symbol.iloc[0]
    order = run.market.classification.index
    slot = order.get_indexer([symbol])[0]
    matches = sum(np.count_nonzero(panel == slot) for key, panel in restored.items()
                  if key.startswith(("index_", "size_")))
    small = np.count_nonzero(restored["index_small"] == slot)
    records = []
    for case, data in run.scores.items():
        day = data.loc[date]
        review = expected.loc[case]
        row = day.loc[symbol]
        if (
            day.index[day.outcome.isna()].tolist() != [symbol]
            or (row.entry_date, row.end_date, row.missing_entry, row.missing_end)
            != (review.entry_date, review.end_date, review.missing_entry, review.missing_end)
        ):
            raise WorkflowError("Changed missing endpoint or security.")
        rated = day.reindex(order)
        priced = rated.outcome.notna().to_numpy()
        values = rated.outcome.to_numpy()[priced]
        before = cap_replication.focal_weights(observed, rated)
        after = cap_replication.focal_weights(restored, rated)
        coefficient = after[slot] if slot >= 0 else 0.
        if (
            matches != review.matched_slots or before[~priced].any()
            or not np.allclose(
                [before[priced] @ values, after[priced] @ values, coefficient],
                [review.conditional_daily, review.known_daily, review.annual_coefficient * len(run.origins)],
                atol=1e-14, rtol=0,
            )
        ):
            raise WorkflowError("Original matched slots, signed weights or endpoint contrast changed.")
        records.append({"case": case, "decision_date": date, "symbol": symbol, "small_draws": small,
                        "daily_coefficient": coefficient})
    return pd.DataFrame(records)


def _focal(panels: dict) -> dict:
    return {key: panels[key] for key in ("index_small", "index_large")}


def _overlap(
    run: replay.Year, seats: pd.DataFrame, rosters: list, tiers: pd.Series, layouts: dict,
    inputs: dict, plan, coverage: dict,
) -> pd.DataFrame:
    """Cross each eligible roster with both endpoint masks before ranking."""
    day = pd.Timestamp(coverage["overlap"])
    options = inputs["options"].loc[lambda x: x.date.eq(day) & ~x.extra].set_index("option")
    proxies = inputs["proxy"].loc[lambda x: x.date.eq(day)].set_index("case")
    effects = inputs["effects"].loc[lambda x: x.date.eq(day)].set_index(["case", "layout"])
    paths = inputs["daily"].loc[lambda x: x.decision_date.eq(day)].set_index("case")
    order = run.market.classification.index
    entrant = proxies.symbol.iloc[0]
    if (
        len(options) != len(rosters) or not proxies.index.is_unique or not proxies.symbol.eq(entrant).all()
        or set(proxies.index) != set(run.scores) or entrant not in tiers.index
        or list(tiers.loc[tiers.index.isin(order[run.market.classification.band.ge(0)])].index) != [entrant]
    ):
        raise WorkflowError("Expected one rated blocked name and every overlap subset.")
    observed, endpoints = layouts["observed"], layouts["endpoints"]
    results = []
    for number, roster in enumerate(rosters):
        prior = options.loc[number]
        if (
            (prior.attempted, prior.added, prior.displaced) != tuple(
                ",".join(field) for field in (roster.attempted, roster.added, roster.displaced)
            ) or (prior.priority, prior.fill, prior["all"]) != (roster.priority, roster.fill, roster.all_blocked)
        ):
            raise WorkflowError("Changed overlap roster or priority order.")
        left, right = (observed, endpoints) if not number else (
            _match(run, seats, tiers, roster, restore=False), _match(run, seats, tiers, roster, restore=True),
        )
        cells = {
            "observed": _focal(observed[0]), "endpoints": _focal(endpoints[0]),
            "vacancies": _focal(left[0]), "combined": _focal(right[0]),
        }
        before, after = cells["vacancies"]["index_small"], cells["combined"]["index_small"]
        for case, data in run.scores.items():
            path, proxy = paths.loc[case], proxies.loc[case]
            records = joint_gaps.paired_bounds(
                cells, data.loc[day].reindex(order), missing=coverage["overlap_missing"], entrant=entrant,
                claim=proxy.proxy_return, lower=plan.support["sensitivity_lower"],
                upper=plan.support["sensitivity_upper"], same_path=path.large_lookback == path.small_lookback,
            )
            anchor = effects.loc[(case, prior.layout)]
            for result in records:
                scale = result["values"]
                if not np.allclose(
                    [result["vacancy_interior"], result["vacancy_low"], result["vacancy_high"]],
                    [anchor.interior, anchor[scale + "_low"], anchor[scale + "_high"]], atol=1e-14, rtol=0,
                ):
                    raise WorkflowError("Recomputed overlap differs from the vacancy-only panel.")
                results.append({
                    "case": case, "decision_date": day, "option": number, "priority": roster.priority,
                    "fill": roster.fill, "all": roster.all_blocked, "attempted": prior.attempted,
                    "added": prior.added, "displaced": prior.displaced, "missing": coverage["overlap_missing"],
                    "entrant": entrant, "claim": proxy.proxy_return, "vacancy_width": before.shape[1],
                    "combined_width": after.shape[1], "changed_quotas": left[1].ne(right[1]).sum(),
                    "changed_small": len(after) if before.shape != after.shape else (before != after).any(axis=1).sum(),
                    **result,
                })
    return pd.DataFrame(results)


def audit(plan, years: dict, inputs: dict, coverage: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recheck all matched exposures. Only one of these dates also has an empty seat."""
    gaps = inputs["missing_endpoints"]
    keys = ["case", "decision_date", "symbol"]
    exposures, overlap = [], []
    for year, run in years.items():
        missing = gaps.loc[gaps.decision_date.dt.year.eq(year)]
        for day, group in missing.groupby("decision_date"):
            seats = run.scores["marks"].loc[day, ["tier", "outcome"]]
            blocked = run.seats["blocked"].loc[lambda x: x.date.eq(day)]
            tiers = blocked.set_index("symbol").pool.map({name: i for i, name in enumerate(plan.indices)})
            rosters = [cap_vacancies.Roster((), (), (), False, False, False)]
            if len(blocked):
                if (
                    day != pd.Timestamp(coverage["overlap"]) or group.symbol.iloc[0] != coverage["overlap_missing"]
                    or sorted(blocked.symbol) != coverage["overlap_blocked"]
                ):
                    raise WorkflowError("Unexpected overlap of vacancies and missing outcomes.")
                cohort = seats.assign(pool=seats.tier.map(dict(enumerate(plan.indices))))
                rosters = cap_vacancies.alternatives(cohort.reset_index(), blocked, plan.indices)
            layouts = {
                key: _match(run, seats, tiers, rosters[0], restore=restore)
                for key, restore in (("observed", False), ("endpoints", True))
            }
            exposures.append(_exposures(run, day, group, layouts["observed"][0], layouts["endpoints"][0]))
            if len(blocked):
                overlap.append(_overlap(run, seats, rosters, tiers, layouts, inputs, plan, coverage))
    if len(overlap) != 1:
        raise WorkflowError("Expected exactly one shared decision.")
    cols = [*keys, "entry_date", "end_date", "missing_entry", "missing_end", "reason", "matched_slots",
            "annual_coefficient", "joint_coefficient", "conditional_daily", "known_daily"]
    endpoints = gaps[cols].merge(pd.concat(exposures), on=keys, how="left", validate="one_to_one")
    if endpoints.daily_coefficient.isna().any():
        raise WorkflowError("A missing observation was not replayed.")
    return endpoints, overlap[0]
