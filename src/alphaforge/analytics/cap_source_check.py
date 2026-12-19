"""Historical data discrepancies and paired sensitivity summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.analytics import cap_controls, cap_replication
from alphaforge.analytics.performance import AnalyticsError


def compare_holdings(
    reports: pd.DataFrame, rows: pd.DataFrame, opening: pd.DataFrame,
    changes: pd.DataFrame, dates: pd.DatetimeIndex, decisions: pd.DataFrame, *,
    tiers: list[str], opening_date: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each fund with the effective roster. Never trade on the fund filing."""
    if (
        reports.empty or reports.duplicated(["as_of", "pool"]).any() or not reports.report.is_unique
        or not reports.pool.isin(tiers).all() or not rows.index.is_unique or rows.index.hasnans
        or set(rows.columns) != set(reports.report) or not rows.columns.is_unique
        or not reports.as_of.le(reports.period_end).all() or not reports.period_end.lt(reports.filed).all()
        or not dates.is_unique or not dates.is_monotonic_increasing or not decisions.index.is_unique
        or not opening.symbol.is_unique
    ):
        raise AnalyticsError("Invalid dated holdings or historical membership grid.")
    common = decisions.index.get_level_values("decision_date").unique()
    summaries, differences = [], []
    for report in reports.itertuples():
        fund = rows[report.report].dropna()
        if (
            len(fund) != report.rows or not fund.is_unique or not np.isfinite(fund).all()
            or fund.le(0).any() or fund.mod(1).ne(0).any()
        ):
            raise AnalyticsError(f"Invalid holding count or filing locator for {report.report}.")
        pool = report.pool.upper()
        events = changes.loc[changes.index_name.eq(pool)].sort_values("effective_date")
        day = report.as_of
        if day == opening_date:
            members = set(opening.loc[opening.index_name.eq(pool), "symbol"])
            lagged = pd.NaT
        else:
            last = dates.searchsorted(report.period_end, side="right") - 1
            if last < 0 or dates[last] != day:
                raise AnalyticsError("Holdings must refer to the last session in their report period.")
            status = events.loc[events.effective_date.le(day)].drop_duplicates("symbol", keep="last")
            members = set(status.loc[status.is_member, "symbol"])
            lagged = dates[last + 1] if last + 1 < len(dates) else pd.NaT
        held = set(fund.index)
        info = {"report": report.report, "pool": report.pool, "as_of": day}
        summaries.append({
            **info, "manager": report.manager, "filed": report.filed, "members": len(members),
            "fund_rows": len(held), "shared": len(members & held),
            "parent_only": len(members - held), "fund_only": len(held - members),
        })
        for symbol in sorted(members ^ held):
            extra = symbol in held
            future = events.loc[
                events.symbol.eq(symbol) & events.effective_date.gt(day) & events.is_member.eq(extra),
                "effective_date",
            ]
            effective = future.min()
            lead = dates.get_loc(effective) - dates.get_loc(day) if pd.notna(effective) and day in dates else None
            # A date in this column only describes the original seat on the
            # following decision. It cannot qualify a late-reported name.
            occupied = None
            if lagged in common:
                key = (lagged, symbol)
                occupied = key in decisions.index and decisions.at[key, "tier"] == tiers.index(report.pool)
            differences.append({
                **info, "symbol": symbol, "side": "fund_only" if extra else "parent_only",
                "filing_row": int(fund.at[symbol]) if extra else None, "next_change": effective,
                "lead_sessions": lead, "lagged_decision": lagged, "seated_on_common_decision": occupied,
            })
    return pd.DataFrame(summaries), pd.DataFrame(differences)


def bracket_changes(
    reports: pd.DataFrame, rows: pd.DataFrame, changes: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the nearest snapshots on the two sides of each published change."""
    if changes.duplicated(["index_name", "symbol", "effective_date"]).any():
        raise AnalyticsError("Duplicate change at a snapshot boundary.")
    records = []
    for index, events in changes.groupby("index_name"):
        funds = reports.loc[reports.pool.eq(index.lower())].set_index("as_of").report.sort_index()
        if funds.empty or not funds.index.is_unique:
            raise AnalyticsError("Need distinct fund snapshots for every pool.")
        for symbol, history in events.groupby("symbol"):
            for change in history.itertuples():
                effective = change.effective_date
                j = funds.index.searchsorted(effective)
                before = funds.index[j - 1] if j else pd.NaT
                after = funds.index[j] if j < len(funds) else pd.NaT
                present = rows.loc[symbol].notna() if symbol in rows.index else pd.Series(False, index=rows.columns)
                left = bool(present.at[funds.at[before]]) if j else None
                right = bool(present.at[funds.at[after]]) if j < len(funds) else None
                if left is None or right is None:
                    status = "open_interval"
                elif history.effective_date.between(before, after, inclusive="right").sum() != 1:
                    status = "multiple_changes"
                elif left != change.is_member and right == change.is_member:
                    status = "both_sides"
                elif left == right == change.is_member:
                    status = "already_aligned"
                else:
                    status = "unconfirmed"
                records.append({
                    "pool": index.lower(), "symbol": symbol, "effective_date": effective,
                    "admitted": change.is_member, "before": before, "after": after,
                    "held_before": left, "held_after": right, "status": status,
                })
    return pd.DataFrame(records).sort_values(["effective_date", "pool", "symbol"], ignore_index=True)


def ranked_exposure(
    selected: pd.DataFrame, scored: pd.DataFrame, classification: pd.DataFrame, priorities: np.ndarray,
) -> pd.DataFrame:
    """Measure direct contributions at the original ranks. Do not remove or replace names."""
    keys = ["decision_date", "symbol"]
    if (
        not scored.index.is_unique or selected.duplicated(keys).any()
        or not pd.MultiIndex.from_frame(selected[keys]).isin(scored.index).all()
    ):
        raise AnalyticsError("Unknown or duplicate decision seat.")
    days = scored.index.get_level_values("decision_date").nunique()
    rows = []
    for date, group in selected.groupby("decision_date"):
        daily = scored.loc[date]
        available = daily.loc[daily.outcome.notna()].reindex(classification.index)
        active = available.tier.fillna(-1).to_numpy(dtype=int)
        panels, _ = cap_controls.match_panels(active, classification, priorities)
        weights = cap_replication.focal_weights(panels, available)
        for name in group.symbol:
            # Later admissions can have a seat without an opening classification.
            index = classification.index.get_indexer([name])[0]
            coefficient = weights[index] / days if index >= 0 else 0.
            outcome = daily.at[name, "outcome"]
            rows.append({
                "symbol": name, "decision_date": date, "in_opening": index >= 0, "outcome": outcome,
                "annual_coefficient": coefficient, "annual_contribution": coefficient * outcome,
            })
    if not rows:
        return selected.assign(in_opening=False, outcome=np.nan, annual_coefficient=np.nan, annual_contribution=np.nan)
    return selected.merge(pd.DataFrame(rows), on=keys, validate="one_to_one")


def fund_marks(filings: pd.DataFrame) -> pd.DataFrame:
    """One value per series, security and report date, retaining the last amendment."""
    key = ["series_id", "report_date", "cusip"]
    if (
        filings.empty or filings[key].isna().any().any()
        or filings.duplicated([*key, "filing_date"]).any()
        or filings.duplicated(["accession_number", "holding_id"]).any()
        or not filings.report_date.lt(filings.filing_date).all()
        or not filings.sub_type.isin(["NPORT-P", "NPORT-P/A"]).all()
        or not np.isfinite(filings[["balance", "currency_value"]]).all().all()
        # One short reports both shares and dollars negative. Its price is positive.
        or filings.balance.eq(0).any() or not np.sign(filings.balance).eq(np.sign(filings.currency_value)).all()
    ):
        raise AnalyticsError("Invalid or ambiguous fund valuations.")
    records = filings.sort_values([*key, "filing_date"])
    if not records.loc[records.duplicated(key), "sub_type"].eq("NPORT-P/A").all():
        raise AnalyticsError("Duplicate original fund report.")
    latest = records.drop_duplicates(key, keep="last").reset_index(drop=True)
    return latest.assign(unit_value=(latest.currency_value / latest.balance).round(4))


def fixed_rank_range(
    original: pd.Series, missing: pd.DataFrame, marks: pd.DataFrame, *,
    lower: float, upper: float,
) -> dict:
    """Keep original ranks and quotas. Vary only price precision and unresolved returns."""
    keys = ["decision_date", "symbol"]
    columns = ["low", "return", "high"]
    if (
        missing.duplicated(keys).any() or marks.duplicated(keys).any()
        or not np.isfinite([lower, upper, original.known]).all() or lower >= upper
        or not np.isfinite(missing.annual_coefficient).all() or len(missing) != original.missing
        or not np.isfinite(marks[columns].to_numpy(dtype=float)).all()
        or not (marks.low.le(marks["return"]) & marks["return"].le(marks.high)).all()
    ):
        raise AnalyticsError("Invalid fixed-rank exposure or mark range.")
    if marks.empty:
        joined = missing.assign(**{key: np.nan for key in columns})
    else:
        joined = missing.merge(marks[keys + columns], on=keys, how="left", validate="one_to_one")
    observed = joined["return"].notna()
    if observed.sum() != len(marks):
        raise AnalyticsError("Mark is outside the original missing ranks.")
    coefficients = joined.annual_coefficient.to_numpy()
    contribution = coefficients[observed] * joined.loc[observed, "return"].to_numpy()
    rounding = joined.loc[observed, ["low", "high"]].to_numpy() * coefficients[observed, None]
    remaining = np.outer(coefficients[~observed], [lower, upper])
    left = original.known + rounding.min(axis=1).sum()
    right = original.known + rounding.max(axis=1).sum()
    return {
        "known_before": original.known, "restored": contribution.sum(),
        "known_after": original.known + contribution.sum(), "rounding_low": left, "rounding_high": right,
        "scenario_low": left + remaining.min(axis=1).sum(),
        "scenario_high": right + remaining.max(axis=1).sum(),
    }


def focal_comparison(tests: pd.DataFrame, *, target: dict, periods: list[str]) -> pd.DataFrame:
    """Report each intervention against the same reference in return units."""
    keys = ["period", "case"]
    selected = tests.loc[
        tests.rule.eq(target["rule"]) & tests.metric.eq(target["metric"])
        & tests.contrast.eq(target["contrast"])
    ].copy()
    scenarios = ["original", "closes", "marks", "both"]
    grid = pd.MultiIndex.from_product([periods, scenarios], names=keys)
    if selected.duplicated(keys).any() or len(selected) != len(grid):
        raise AnalyticsError("Expected one focal contrast per period and case.")
    selected = selected.set_index(keys).reindex(grid).reset_index()
    if not np.isfinite(selected[["difference", "p", "holm", "low", "high"]]).all().all():
        raise AnalyticsError("Incomplete focal comparison.")
    effects = selected.pivot(index="period", columns="case", values="difference")
    selected["change"] = selected.difference - selected.period.map(effects.original)
    remainder = (effects.both - effects.closes) - (effects.marks - effects.original)
    selected["nonadditivity"] = selected.period.map(remainder).where(selected.case.eq("both"))
    return selected
