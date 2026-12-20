"""Size and industry controls on a shared, historical cross-section."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.analytics import resampling
from alphaforge.analytics.performance import AnalyticsError

TIERS = ("large", "mid", "small")


def classify_opening(
    facts: pd.DataFrame, opening: pd.Series, *, first_decision: pd.Timestamp, controls: dict,
) -> pd.DataFrame:
    """Fix absolute capitalization bands once, without inspecting subsequent membership."""
    columns = {"symbol", "index_name", "industry", "as_of", "schedule_filed", "schedule_row",
               "fund_shares", "fund_value_usd", "status"}
    fields = ["cik", "accession", "shares_as_of", "shares_filed", "shares_outstanding", "share_multiplier"]
    if (
        not columns.union(fields) <= set(facts) or not facts.symbol.is_unique
        or not opening.index.is_unique or set(facts.symbol) != set(opening.index)
    ):
        raise AnalyticsError("Expected a unique classification for every opening security.")
    table = facts.set_index("symbol").sort_index()
    known = table.status.eq("rated")
    if (
        not table.index_name.eq(opening.reindex(table.index)).all()
        or table[sorted(columns - {"symbol"})].isna().any().any()
        or table.industry.str.strip().eq("").any()
        or table.duplicated(["index_name", "schedule_row"]).any()
        or not table.status.isin(["rated", "no_single_fact", "unit_anomaly", "prior_to_combination"]).all()
        or known.sum() != controls["rated"]
        or not table.loc[known, fields].notna().all().all()
        or table.loc[~known, fields].notna().any().any()
        or table.loc[known, "cik"].duplicated().any()
    ):
        raise AnalyticsError("Ambiguous opening industry, issuer or share disclosure.")
    as_of = pd.Timestamp(controls["as_of"])
    filed = pd.to_datetime(table.schedule_filed, format="%Y-%m-%d")
    shares = pd.to_datetime(table.loc[known, "shares_as_of"], format="%Y-%m-%d")
    reported = pd.to_datetime(table.loc[known, "shares_filed"], format="%Y-%m-%d")
    earliest_filing = pd.Timestamp(controls.get("minimum_filing_date", controls["minimum_fact_date"]))
    if (
        not table.as_of.eq(controls["as_of"]).all()
        or not ((filed > as_of) & (filed < first_decision)).all()
        or not shares.between(pd.Timestamp(controls["minimum_fact_date"]), as_of).all()
        or not reported.between(earliest_filing, as_of).all()
        or not shares.le(reported).all()
    ):
        raise AnalyticsError("Size inputs must be disclosed before the relevant cutoffs.")
    for name in ["fund_value_usd", "fund_shares", "schedule_row", "shares_outstanding", "share_multiplier"]:
        values = table[name] if name.startswith("fund_") or name == "schedule_row" else table.loc[known, name]
        if not np.isfinite(values).all() or (values <= 0).any():
            raise AnalyticsError("Invalid security value, shares or split factor.")
    # The holding gives a dollar price, not the issuer's market value.
    price = table.fund_value_usd / table.fund_shares
    table["cap_usd"] = price * table.shares_outstanding * table.share_multiplier
    if not np.isfinite(table.loc[known, "cap_usd"]).all():
        raise AnalyticsError("Invalid estimated market cap.")
    ascending = table.loc[known, "cap_usd"].sort_values(kind="stable").index
    table["band"] = -1
    table.loc[ascending, "band"] = 2 - 3 * np.arange(len(ascending)) // len(ascending)
    return table


def match_panels(
    active: np.ndarray, classification: pd.DataFrame, keys: np.ndarray,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Sample equal breadth and industry composition. No scores or labels enter selection."""
    if (
        not classification.index.is_unique or not classification.index.is_monotonic_increasing
        or active.shape != (len(classification),) or keys.ndim != 2 or not len(keys)
        or keys.shape[1] != len(active) or not np.isin(active, [-1, 0, 1, 2]).all()
    ):
        raise AnalyticsError("Misaligned security order, index labels or priorities.")
    industry = classification.industry.to_numpy()
    bands = classification.band.to_numpy()
    cap = classification.cap_usd.to_numpy(dtype=float)
    if (
        pd.isna(industry).any() or not np.isin(bands, [-1, 0, 1, 2]).all()
        or not np.array_equal(bands >= 0, np.isfinite(cap) & (cap > 0))
    ):
        raise AnalyticsError("Invalid industry or capitalization assignment.")
    included = (active >= 0) & (bands >= 0)
    pools = {f"{kind}_{tier}": included & (labels == i)
             for kind, labels in (("index", active), ("size", bands))
             for i, tier in enumerate(TIERS)}

    def pick(candidates: np.ndarray, count: int) -> np.ndarray:
        order = np.argsort(keys[:, candidates], axis=1, kind="stable")
        return candidates[order[:, :count]]

    parts: dict[str, list[np.ndarray]] = {}
    counts = []
    for group in np.unique(industry):
        choices = {name: np.flatnonzero(mask & (industry == group)) for name, mask in pools.items()}
        available = {name: len(values) for name, values in choices.items()}
        count = min(available.values()) // 2 * 2
        counts.append({"industry": group, "quota": count, **available})
        if count == 0:
            continue
        for name, candidates in choices.items():
            chosen = np.sort(pick(candidates, count), axis=1)
            parts.setdefault(name, []).append(chosen)
            if name.startswith("index_"):
                tier = name.removeprefix("index_")
                # Sort only the selected stocks within the same industry.
                order = np.argsort(cap[chosen], axis=1, kind="stable")
                halves = np.take_along_axis(chosen, order, axis=1)
                parts.setdefault(f"lower_{tier}", []).append(halves[:, :count // 2])
                parts.setdefault(f"upper_{tier}", []).append(halves[:, count // 2:])
    total = sum(row["quota"] for row in counts)
    if total < 10:
        raise AnalyticsError("Too few matched stocks for two five-group panels.")
    for tier in TIERS:
        members = np.flatnonzero(pools[f"index_{tier}"])
        parts[f"rated_{tier}"] = [members[None, :]]
        parts[f"equal_{tier}"] = [pick(members, total)]
    # All downstream score ties must break by ticker, not sampling order.
    panels = {name: np.sort(np.column_stack(items), axis=1) for name, items in parts.items()}
    return panels, pd.DataFrame(counts)


def contrasts() -> dict[str, tuple[str, str]]:
    """Orient every difference from the larger toward the smaller group."""
    pairs = {
        f"{panel}_{left}_minus_{right}": (f"{panel}_{left}", f"{panel}_{right}")
        for panel in ("index", "size")
        for left, right in (("mid", "large"), ("small", "mid"), ("small", "large"))
    }
    return {**pairs, **{f"within_{tier}": (f"lower_{tier}", f"upper_{tier}") for tier in TIERS}}


def paired_tests(
    daily: pd.DataFrame, starts: np.ndarray, *, block: int, inference: dict,
) -> pd.DataFrame:
    """Test the complete family of paired differences on identical decision dates."""
    records, paths = contrast_paths(daily, study=inference["study"])
    return summarize_pairs(records, paths, starts, block=block, inference=inference)


def contrast_paths(daily: pd.DataFrame, *, study: dict) -> tuple[list[dict], np.ndarray]:
    """Construct each daily difference before drawing a common time history."""
    pairs = contrasts()
    records, differences = [], []
    dates = pd.Index(daily.decision_date.unique())
    if len(dates) < 2 or not dates.is_monotonic_increasing or dates.hasnans:
        raise AnalyticsError("Expected ordered decision dates.")
    for rule in study["primary_rules"]:
        for metric in study["metrics"]:
            rows = daily.loc[daily.rule.eq(rule) & daily.metric.eq(metric)]
            if not pd.Index(rows.decision_date).equals(dates):
                raise AnalyticsError("Each comparison must cover the same dates exactly once.")
            for key, (left, right) in pairs.items():
                records.append({"rule": rule, "metric": metric, "contrast": key})
                differences.append((rows[left] - rows[right]).to_numpy())
    paths = np.column_stack(differences)
    if not np.isfinite(paths).all() or len(daily) != len(dates) * len(differences) // len(pairs):
        raise AnalyticsError("Incomplete or unexpected paired observations.")
    return records, paths


def summarize_pairs(
    records: list[dict], paths: np.ndarray, starts: np.ndarray, *, block: int, inference: dict,
) -> pd.DataFrame:
    """Apply one multiplicity adjustment to a complete, finite family."""
    if paths.ndim != 2 or paths.shape[1] != len(records) or len(paths) < 2 or not np.isfinite(paths).all():
        raise AnalyticsError("Expected one complete time series per paired test.")
    study = inference["study"]
    observed = paths.mean(axis=0)
    draws = resampling.circular_block_means(paths, starts, block)
    stats = resampling.summarize_draws(
        draws, observed, center=True, alpha=study["alpha"],
        tie_tolerance=inference["simulation"]["tie_tolerance"],
    )
    stats["holm"], stats["bh"] = resampling.adjust_pvalues(stats.p.to_numpy())
    first, second = np.array_split(paths, 2)
    return pd.DataFrame(records).assign(
        block=block, origins=len(paths), difference=observed,
        first_half=first.mean(axis=0), second_half=second.mean(axis=0),
    ).join(stats)


def validate_contrasts(sample: pd.DataFrame, *, alpha: float, require_halves: bool = False) -> None:
    """Check the evidence before any reductions that could skip a missing test."""
    fields = ["difference", "holm"]
    if require_halves:
        fields.extend(["first_half", "second_half"])
    if (
        not 0 < alpha < 1 or sample.empty or not set(fields) <= set(sample)
        or sample[fields].isna().any().any()
        or any(dtype.kind not in "iuf" for dtype in sample[fields].dtypes)
        or not np.isfinite(sample[fields]).all().all()
        or not sample.holm.between(0, 1).all()
    ):
        raise AnalyticsError("Expected finite contrasts and valid Holm probabilities.")


def assess_stability(primary: pd.DataFrame, *, alpha: float) -> pd.DataFrame:
    """Require monotonicity, within-index agreement, temporal replication and support."""
    validate_contrasts(primary, alpha=alpha, require_halves=True)
    if primary[["rule", "metric"]].isna().any().any():
        raise AnalyticsError("Missing rule or metric for a stability contrast.")
    rows = []
    for (rule, metric), group in primary.groupby(["rule", "metric"], sort=False):
        if len(group) != len(contrasts()) or set(group.contrast) != set(contrasts()):
            raise AnalyticsError("Expected all nine contrasts once per endpoint.")
        extremes = group.loc[group.contrast.isin(["index_small_minus_large", "size_small_minus_large"])]
        sign = np.sign(group.difference.to_numpy())
        direction = int(sign[0]) if (sign == sign[0]).all() else 0
        aligned = direction != 0
        # Report replication of the two outer contrasts independently of
        # the seven other signs. A reversal inside one index is a separate failure.
        outer = extremes[["difference", "first_half", "second_half"]].to_numpy()
        repeated = bool((outer > 0).all() or (outer < 0).all())
        supported = bool(extremes.holm.le(alpha).all())
        rows.append({
            "rule": rule, "metric": metric, "positive": int((sign > 0).sum()),
            "negative": int((sign < 0).sum()), "direction": direction,
            "same_direction_both_halves": repeated, "both_extremes_supported": supported,
            "stable": aligned and repeated and supported,
        })
    return pd.DataFrame(rows)
