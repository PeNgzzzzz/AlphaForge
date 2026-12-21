"""Apply the historical quota and ranking rules to same-date roster sensitivities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_controls, cap_vacancies, vacancy_ranks
from alphaforge.common.errors import WorkflowError

PANELS = tuple(f"index_{tier}" for tier in cap_controls.TIERS)
PATHS = ("rolling", "sp600")


@dataclass(frozen=True)
class Layout:
    active: np.ndarray
    panels: dict[str, np.ndarray]
    quotas: pd.DataFrame


def _layout(active: np.ndarray, classification: pd.DataFrame, keys: np.ndarray) -> Layout:
    samples, quotas = cap_controls.match_panels(active, classification, keys)
    return Layout(active, {p: samples[p] for p in PANELS}, quotas.set_index("industry"))


def _old_quota(
    original: Layout, expanded: Layout, classification: pd.DataFrame, keys: np.ndarray,
) -> Layout:
    """Admit candidates with the original quotas, holding the priority stream fixed."""
    old, new = original.quotas.quota, expanded.quotas.quota
    if (old > new).any():
        raise WorkflowError("Closing holes without displacement cannot reduce a quota.")
    if old.equals(new):
        return expanded
    panels = {}
    sector = classification.industry.to_numpy()
    for tier, name in enumerate(PANELS):
        groups = []
        for industry, width in old[old.gt(0)].items():
            available = np.flatnonzero((sector == industry) & (expanded.active == tier))
            order = np.argsort(keys[:, available], axis=1, kind="stable")
            groups.append(available[order[:, :width]])
        panels[name] = np.sort(np.column_stack(groups), axis=1)
    return Layout(expanded.active, panels, expanded.quotas.assign(quota=old))


def _active(
    observed: pd.Series, classification: pd.DataFrame, tiers: pd.Series, roster: cap_vacancies.Roster,
) -> np.ndarray:
    kept = observed.drop(list(roster.displaced), errors="ignore")
    if roster.added:
        kept = pd.concat([kept, tiers.loc[list(roster.added)]], verify_integrity=True)
    active = kept.reindex(classification.index, fill_value=-1)
    # Later entrants and unrated opening identities cannot enter ANY matching stratum.
    return np.where(classification.band.ge(0), active, -1).astype(int)


def _changes(before: Layout, after: Layout) -> dict:
    counts = {
        "base_width": int(before.quotas.quota.sum()), "width": int(after.quotas.quota.sum()),
        "changed_quotas": int(after.quotas.quota.ne(before.quotas.quota).sum()),
    }
    for panel in PANELS:
        left, right = before.panels[panel], after.panels[panel]
        counts[panel + "_changed"] = len(left) if left.shape != right.shape else int((left != right).any(axis=1).sum())
    return counts


def layouts(
    seated: pd.DataFrame, blocked: pd.DataFrame, removed: pd.DataFrame, classification: pd.DataFrame,
    indices: dict, keys: np.ndarray,
) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    """Enumerate all assumed availabilities before reading any return level or signal."""
    pools = list(indices)
    tiers = blocked.set_index("symbol").pool.map(dict(zip(pools, range(len(pools)))))
    cohort = seated.assign(pool=seated.tier.map(dict(enumerate(pools))))
    options = cap_vacancies.alternatives(cohort.reset_index(), blocked, indices)
    if not removed.symbol.isin(seated.index).all():
        raise WorkflowError("Additional vacancy outside this cohort.")
    extra = cap_vacancies.Roster((), (), tuple(sorted(removed.symbol)), False, False, False)
    observed = seated.loc[seated.outcome.notna(), "tier"]
    groups, states, by_key, records = {}, {}, {}, []
    for i, roster in enumerate([*options, extra]):
        active = _active(observed, classification, tiers, roster)
        category = by_key.setdefault(active.tobytes(), len(by_key))
        if category not in groups:
            groups[category] = _layout(active, classification, keys)
        original, current = groups[0], groups[category]
        if roster.priority:
            states["priority"] = (roster, category)
        if roster.all_blocked:
            states["all"] = (roster, category)
        if roster is extra:
            states["extra"] = (roster, category)
        records.append({
            "option": i, "layout": category, "priority": roster.priority, "fill": roster.fill,
            "all": roster.all_blocked, "extra": roster is extra,
            "attempted": ",".join(roster.attempted), "added": ",".join(roster.added),
            "displaced": ",".join(roster.displaced),
            "rated_in": int(((original.active < 0) & (active >= 0)).sum()),
            "rated_out": int(((original.active >= 0) & (active < 0)).sum()),
            **_changes(original, current),
        })
    example = groups[states["priority"][1]]
    fixed = _old_quota(groups[0], example, classification, keys)
    groups[-1] = fixed
    quotas = []
    for name, (_, category) in states.items():
        old, new = groups[0].quotas, groups[category].quotas
        changed = old.ne(new).any(axis=1)
        quotas.append(old[changed].add_prefix("before_").join(new[changed]).reset_index().assign(scenario=name))
    return groups, states, pd.DataFrame(records), pd.concat(quotas, ignore_index=True)


def _change_rows(
    original: np.ndarray, current: np.ndarray, scores: np.ndarray, latent: np.ndarray, **fields,
) -> dict:
    if original.shape == current.shape and np.array_equal(original, current):
        return {
            **fields, "draws": len(current), "before": original.shape[1], "after": current.shape[1],
            "retained": current.size, "lost": 0, "gained": 0, "unknown": 0,
            "rank_forced": 0, "rank_possible": 0, "tail_forced": 0, "tail_possible": 0,
        }
    before = vacancy_ranks.rank_panel(original, scores, latent)
    after = vacancy_ranks.rank_panel(current, scores, latent)
    return {**fields, **vacancy_ranks.rank_changes(before, after)}


def churn(
    rows: pd.DataFrame, blocked: pd.DataFrame, indices: dict, classification: pd.DataFrame,
    groups: dict, states: dict,
) -> list[dict]:
    """Compare fully seated signal ranks first, then ranks within matched, observable draws."""
    records = []
    names = rows.index.union(pd.Index(blocked.symbol)).sort_values()
    pool = pd.concat([
        rows.tier.map(dict(enumerate(indices))), blocked.set_index("symbol").pool,
    ]).reindex(names)
    observed = names.isin(rows.index)
    scores = rows[list(PATHS)].reindex(names)
    rated = rows[list(PATHS)].reindex(classification.index)
    unknown = classification.index.isin(blocked.symbol)
    for scenario, (option, key) in states.items():
        retained = (observed | names.isin(option.added)) & ~names.isin(option.displaced)
        for tier, panel in zip(indices, PANELS):
            member = pool.eq(tier).to_numpy()
            before, after = (np.flatnonzero(mask & member)[None, :] for mask in (observed, retained))
            for rule in PATHS:
                fields = {"scenario": scenario, "pool": tier, "rule": rule}
                records.append(_change_rows(
                    before, after, scores[rule].to_numpy(), ~observed, layer="seats", **fields,
                ))
                records.append(_change_rows(
                    groups[0].panels[panel], groups[key].panels[panel],
                    rated[rule].to_numpy(), unknown, layer="matched", **fields,
                ))
    return records


def interactions(
    rows: pd.DataFrame, proxy: pd.Series, classification: pd.DataFrame,
    groups: dict, same_path: bool, support: dict, expected: float,
) -> list[dict]:
    """Decompose four spread cells. Mid caps can affect this contrast only through matching."""
    rated = rows.reindex(classification.index)
    latent = classification.index.isin(proxy.index)
    outcomes = rated.outcome.to_numpy(dtype=float, copy=True)
    outcomes[latent] = proxy.reindex(classification.index).to_numpy()[latent]
    cache, results = {}, []
    for key, layout in groups.items():
        cells = {}
        for panel in ("index_small", "index_large"):
            members = layout.panels[panel]
            if key != 0 and np.array_equal(members, groups[0].panels[panel]):
                cells[panel] = cache[panel]
                continue
            rankings = [vacancy_ranks.rank_panel(members, rated[rule].to_numpy(), latent) for rule in PATHS]
            cells[panel] = vacancy_ranks.panel_bounds(
                members, *rankings, outcomes, latent, same_path=same_path,
                lower=support["sensitivity_lower"], upper=support["sensitivity_upper"],
            )
            if key == 0:
                cache[panel] = cells[panel]
        small, large = cells["index_small"], cells["index_large"]
        row = {"layout": key, "small": small["interior"], "large": large["interior"],
               "interior": small["interior"] - large["interior"]}
        for scale in ("claim", "free"):
            row[scale + "_low"] = small[scale + "_low"] - large[scale + "_high"]
            row[scale + "_high"] = small[scale + "_high"] - large[scale + "_low"]
        for field in ("bottom_to_top_negative", "bottom_to_top_positive"):
            row[field] = small[field] - large[field]
        if key == 0 and not np.isclose(row["interior"], expected, atol=1e-14, rtol=0):
            raise WorkflowError("Reconstructed matched ranks disagree with the original interaction.")
        results.append(row)
    return results


def proxy_returns(
    blocked: pd.DataFrame, marks: pd.DataFrame, classification: pd.DataFrame, *, delay: int, horizon: int,
) -> pd.DataFrame:
    """Show only actual endpoints of rated blocked identities, outside the observed cohort."""
    names = classification.index[classification.band.ge(0)]
    rows = blocked.loc[blocked.common & blocked.symbol.isin(names), ["date", "pool", "symbol"]].copy()
    grid = marks.index
    start = grid.get_indexer(rows.date) + delay
    end = start + horizon
    columns = marks.columns.get_indexer(rows.symbol)
    if (
        delay < 1 or horizon < 1 or not grid.is_monotonic_increasing or not grid.is_unique
        or (start < delay).any() or (end >= len(grid)).any() or (columns < 0).any()
        or rows.duplicated(["date", "symbol"]).any()
    ):
        raise WorkflowError("Misdated or unknown security for the contract sensitivity.")
    prices = marks.to_numpy()
    pairs = prices[np.column_stack((start, end)), columns[:, None]]
    if not np.isfinite(pairs).all() or (pairs <= 0).any():
        raise WorkflowError("Unresolved claim endpoints cannot be assigned a return.")
    return rows.assign(entry_date=grid[start], end_date=grid[end], entry_value=pairs[:, 0],
                       end_value=pairs[:, 1], proxy_return=pairs[:, 1] / pairs[:, 0] - 1)
