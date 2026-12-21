"""An additional, same-date shortage in the lowest-priority occupied seats."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError

if __package__:
    from . import verify_cap_returns as returns
else:
    import verify_cap_returns as returns

parent = returns.parent


def mask_seats(pools: dict, removed: pd.DataFrame, origins: pd.DatetimeIndex) -> dict:
    """Withhold signals on known dates only. Keep prices for histories, orders and holdings."""
    if (
        removed.empty or removed.duplicated(["date", "symbol"]).any()
        or not removed.date.isin(origins).all() or not removed.pool.isin(pools).all()
    ):
        raise WorkflowError("Unexpected additional vacancy dates, symbols or pools.")
    result = {}
    for name, rows in removed.groupby("pool", sort=False):
        data, universe = pools[name]
        seats = universe.seats.copy()
        days = seats.index.get_indexer(data.date)
        names = seats.columns.get_indexer(data.symbol)
        if (
            (days < 0).any() or (names < 0).any() or data.duplicated(["date", "symbol"]).any()
            or not np.array_equal(seats.to_numpy()[days, names], data.is_universe_eligible)
        ):
            raise WorkflowError("Unexpected input rows or eligibility before withholding seats.")
        day = seats.index.get_indexer(rows.date)
        stock = seats.columns.get_indexer(rows.symbol)
        if (day < 0).any() or (stock < 0).any() or not seats.to_numpy()[day, stock].all():
            raise WorkflowError("An extra shortage cannot remove an unoccupied seat.")
        for i, j in zip(day, stock):
            seats.iat[i, j] = False
        flags = seats.to_numpy()[days, names]
        if data.is_universe_eligible.sum() - flags.sum() != len(rows):
            raise WorkflowError("Masked training cohort differs from the selected seats.")
        result[name] = data.assign(is_universe_eligible=flags), replace(universe, seats=seats)
    return result


def refit(
    plan: parent.Plan, market: parent.annual.AnnualMarket, origins: pd.DatetimeIndex,
    pools: dict, removed: pd.DataFrame, choices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replay affected candidate books from cash. Retain the verified unexposed training path."""
    modified = mask_seats(pools, removed, origins)
    _, _, books = parent._fit(plan, market, origins, modified)
    keys = ["pool", "fold_index", "train_start", "train_end", "test_start", "test_end"]
    fields = ["selected_parameter_value", "train_cumulative_return"]
    before = choices[[*keys, *fields, "common_dates", "return_5", "return_10", "return_20"]].copy()
    after = books["local_decisions"][[*keys, *fields]].copy()
    for frame in (before, after):
        for field in keys[2:]:
            frame[field] = pd.to_datetime(frame[field], format="%Y-%m-%d").astype("datetime64[ns]")
    winners = before.merge(after, on=keys, validate="one_to_one", how="left", suffixes=("_prior", ""))
    changed_pool = winners.pool.isin(modified)
    if not winners.selected_parameter_value.notna().equals(changed_pool) or len(after) != changed_pool.sum():
        raise WorkflowError("Stressed training cutoffs disagree with the frozen books.")
    for field in fields:
        winners[field] = winners[field].where(changed_pool, winners[field + "_prior"])
    winners["changed"] = winners.selected_parameter_value.ne(winners.selected_parameter_value_prior)
    scores = books["candidates"].pivot(
        index=["pool", "fold_index"], columns="parameter_value", values="train_cumulative_return",
    )
    index = pd.MultiIndex.from_frame(winners.loc[changed_pool, ["pool", "fold_index"]])
    for lag in plan.pipeline["study"]["values"]:
        field = f"return_{lag}"
        winners[f"stress_{lag}"] = winners[field].copy()
        winners.loc[changed_pool, f"stress_{lag}"] = scores.loc[index, lag].to_numpy()
    if not np.isfinite(winners.filter(regex=r"^(stress_|return_)")).all().all():
        raise WorkflowError("An extra shortage left a candidate without a score.")
    return winners, books["gap_checks"], books["settlements"]


def challenge(
    scored: pd.DataFrame, removed: pd.DataFrame, refitted: pd.DataFrame,
    market: parent.annual.AnnualMarket, indices: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate evaluation membership from the training choice on the same historical seats."""
    index = pd.MultiIndex.from_frame(removed[["date", "symbol"]])
    if (
        not index.is_unique or not scored.index.is_unique or not index.isin(scored.index).all()
        or not np.array_equal(scored.loc[index, "tier"], removed.pool.map(dict(zip(indices, range(len(indices))))))
    ):
        raise WorkflowError("Stress does not identify unique, original seats in the right pools.")
    fixed = scored.drop(index)
    dates = market.dates
    days = dates.get_indexer(fixed.index.get_level_values("decision_date"))
    grid = market.history.pivot(index="date", columns="symbol", values="close").reindex(dates)
    symbols = grid.columns.get_indexer(fixed.index.get_level_values("symbol"))
    paths = returns.lookbacks(dates, refitted, days + 1)
    values = grid.to_numpy()
    new = fixed.copy()
    for name, lag in paths.items():
        if (symbols < 0).any() or (days < lag).any():
            raise WorkflowError("Stressed score outside the locked trading grid.")
        new[name] = values[days, symbols] / values[days - lag, symbols] - 1
    if not np.isfinite(new[list(paths)]).all().all() or not fixed.fixed_20.equals(new.fixed_20):
        raise WorkflowError("Stressed seats lack valid unmodified quote histories.")
    return fixed, new


def responses(plan: parent.Plan, origins: pd.DatetimeIndex, scored: pd.DataFrame,
              classification: pd.DataFrame, keys: np.ndarray) -> dict[str, pd.DataFrame]:
    """Reuse the exact two matched families. Missing outcomes condition only the evaluation."""
    settings = plan.inference["study"]
    tables = parent.annual.matched_responses(origins, scored, classification, keys, settings)
    daily = tables["panel_daily"]
    paths = daily.loc[daily.rule.isin(parent.cap_attribution.PATHS.values())]
    effects = parent.cap_attribution.decompose(paths, metrics=settings["metrics"])
    return {"panel_daily": daily, "attribution_daily": effects["attribution_daily"],
            "industry_counts": tables["industry_counts"]}


def run(
    plan: parent.Plan, market: parent.annual.AnnualMarket, origins: pd.DatetimeIndex,
    pools: dict, removed: pd.DataFrame, choices: pd.DataFrame, scored: pd.DataFrame, keys: np.ndarray,
) -> tuple[dict, dict]:
    """Factor the evaluation change and any change in training, without counting aliases twice."""
    winners, gaps, ledger = refit(plan, market, origins, pools, removed, choices)
    fixed, refitted = challenge(scored, removed, winners, market, plan.indices)
    initial = responses(plan, origins, fixed, market.classification, keys)
    final = initial if refitted.equals(fixed) else responses(plan, origins, refitted, market.classification, keys)
    if not initial["industry_counts"].equals(final["industry_counts"]):
        raise WorkflowError("Training may change ranks, never matched industry quotas.")
    audit = {
        "stress_choices": winners, "stress_gaps": gaps, "stress_settlements": ledger,
        "stress_daily": initial["attribution_daily"].assign(
            refitted_interaction=final["attribution_daily"].interaction,
        ),
    }
    return {"fixed_choices": initial, "refitted": final}, audit


def paired(plan: parent.Plan, annual: dict, tests: dict, case: str) -> dict:
    """Re-estimate all test cells with the same streams and each original Holm family."""
    results = []
    same = all(tables["fixed_choices"] is tables["refitted"] for tables in annual.values())
    keys = ["period", "block", "rule", "metric", "contrast"]
    for mode in ("fixed_choices", "refitted"):
        if mode == "fixed_choices" or not same:
            paired = parent.paired_analysis(plan, {year: data[mode] for year, data in annual.items()})
        for family, original in tests.items():
            prior = original.loc[original.case.eq(case), [*keys, "difference", "p", "holm"]]
            table = paired[family].merge(prior, on=keys, suffixes=("", "_prior"), validate="one_to_one")
            if len(table) != len(prior) or len(table) != len(paired[family]):
                raise WorkflowError("Unpaired shortage stress or incomplete test family.")
            results.append(table.assign(family=family, mode=mode))
    return {"stress_tests": pd.concat(results, ignore_index=True)}
