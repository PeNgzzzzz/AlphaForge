"""Map frozen daily diagnostics to distinct hypotheses and slot-pair contributions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.portfolio.breadth import membership_slots
from alphaforge.research.momentum_diagnostics import MomentumDiagnostics


@dataclass(frozen=True)
class HypothesisPanel:
    tests: pd.DataFrame
    aliases: pd.DataFrame
    paths: np.ndarray
    contributions: np.ndarray
    slots: pd.DataFrame


def diagnostic_hashes(source: MomentumDiagnostics) -> dict[str, str]:
    names = ("calendar", "daily", "decay", "labels", "regimes", "scores", "yearly")
    return {**{name: table_digest(getattr(source, name)) for name in names}, "results": table_digest(source.summary)}


def _rank_vectors(values: np.ndarray) -> np.ndarray:
    """Unit-length centered midranks so the row dot product equals Spearman IC."""
    ranks = pd.DataFrame(values).rank(axis=1, method="average").to_numpy()
    centered = ranks - (values.shape[1] + 1) / 2
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if not np.isfinite(values).all() or (norms == 0).any():
        raise WorkflowError("The frozen inference sample requires complete nonconstant cross-sections.")
    return centered / norms


def _slot_inputs(source: MomentumDiagnostics) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Align one historical membership slot per name using only information at t."""
    scores = source.scores
    pool = scores.loc[scores.rule.eq(scores.rule.iloc[0])].pivot(
        index="decision_date", columns="symbol", values="score",
    ).notna().sort_index(axis=1)
    if not pool.index.equals(pd.DatetimeIndex(source.calendar.decision_date)):
        raise WorkflowError("Scores do not cover the original decision calendar.")
    slots = membership_slots(pool)
    size = slots.shape[1]
    if size % 5:
        raise WorkflowError("The decision pool must divide into five equal groups.")
    mapping = pd.DataFrame({
        "decision_date": pool.index.repeat(size), "slot": np.tile(np.arange(size), len(slots)),
        "symbol": pool.columns.to_numpy()[slots.ravel()],
    })
    keys = ["decision_date", "symbol"]
    index = pd.MultiIndex.from_frame(mapping[keys])

    def align(table: pd.DataFrame) -> pd.DataFrame:
        if len(table) != len(index) or table.duplicated(keys).any():
            raise WorkflowError("Expected one observation per decision and slot.")
        indexed = table.set_index(keys)
        if not index.isin(indexed.index).all():
            raise WorkflowError("Scores and outcomes must match the decision-date pool.")
        return indexed.reindex(index)

    signals = {}
    for rule, rows in scores.groupby("rule", sort=False):
        aligned = align(rows)
        groups = aligned["quantile"].to_numpy().reshape(slots.shape)
        if any(not np.all((groups == q).sum(axis=1) == size // 5) for q in range(1, 6)):
            raise WorkflowError("Frozen quintiles must have equal sizes every day.")
        signals[rule] = {
            "rank_ic": _rank_vectors(aligned.score.to_numpy().reshape(slots.shape)),
            "spread": ((groups == 5).astype(float) - (groups == 1)) / (size // 5),
        }
    return mapping, signals, align(source.labels)


def _daily_inputs(source: MomentumDiagnostics, signals: dict, labels: pd.DataFrame) -> dict:
    """Reconcile each origin and label before permitting any resampling."""
    calendar = source.calendar
    outcomes, daily = {}, {}
    for key, rows in source.daily.groupby(["rule", "delay", "horizon"], sort=False):
        rule, delay, horizon = key
        n = len(calendar) + 1 - delay - horizon
        if not np.array_equal(rows.decision_date, calendar.decision_date.iloc[:n]):
            raise WorkflowError("Daily outcomes must cover the exact available origin dates.")
        label = f"d{delay}_h{horizon}"
        if label not in outcomes:
            matrix = labels[label].to_numpy().reshape(len(calendar), -1)
            if not np.isnan(matrix[n:]).all():
                raise WorkflowError("Forward outcomes extend beyond the completed test interval.")
            outcomes[label] = {"rank_ic": _rank_vectors(matrix[:n]), "spread": matrix[:n]}
        for metric, score in signals[rule].items():
            left, right = score[:n], outcomes[label][metric]
            path = rows[metric].to_numpy()
            if not np.allclose((left * right).sum(axis=1), path, atol=1e-12, rtol=0):
                raise WorkflowError(f"Identity mapping does not reproduce daily {metric} for {key}.")
            daily[(*key, metric)] = (path, left, right)
    return daily


def _sample(
    calendar: pd.DataFrame, table: str, row, available: int,
) -> tuple[str, str, int, int, np.ndarray]:
    """Retain trading days between observations in weekly and market subsets."""
    common = calendar.common.to_numpy()
    span = int(common.sum())
    if not np.array_equal(common, np.arange(len(calendar)) < span) or span > available:
        raise WorkflowError("Expected one contiguous matched sample within each available span.")
    if table == "yearly":
        use = common & calendar.year.eq(row.year).to_numpy()
        positions = np.flatnonzero(use)
        if not len(positions) or (np.diff(positions) != 1).any():
            raise WorkflowError("Expected contiguous annual observations.")
        return "yearly", str(row.year), int(positions[0]), len(positions), use
    if table == "regimes":
        state = calendar.trend.eq(row.trend) & calendar.volatility.eq(row.volatility)
        return "regime", f"{row.trend}_{row.volatility}", 0, span, common & state.to_numpy()
    sample = row.sample if table == "results" else "common"
    if sample == "available":
        return sample, "all", 0, available, np.arange(len(calendar)) < available
    if sample == "weekly":
        return sample, "all", 0, span, common & calendar.weekly.to_numpy()
    if sample != "common":
        raise WorkflowError("Unexpected diagnostic sample.")
    return sample, "all", 0, span, common


def build_hypotheses(source: MomentumDiagnostics, settings: dict) -> HypothesisPanel:
    """Link all parent rows, counting repeated horizons on the same dates only once."""
    slots, signals, labels = _slot_inputs(source)
    daily = _daily_inputs(source, signals, labels)
    calendar = source.calendar
    tests, aliases, paths, matrices = [], [], [], []
    identifiers = {}
    for table, frame in [
        ("results", source.summary), ("decay", source.decay),
        ("regimes", source.regimes), ("yearly", source.yearly),
    ]:
        for number, row in enumerate(frame.itertuples(), start=1):
            key = row.rule, row.delay, row.horizon
            n = len(calendar) + 1 - row.delay - row.horizon
            sample, stratum, offset, span, use = _sample(calendar, table, row, n)
            selected = use[:n]
            if int(use.sum()) != row.origins or row.origins < 2:
                raise WorkflowError("Each frozen test requires its original dates and at least two origins.")
            for metric in settings["metrics"]:
                path, left, right = daily[(*key, metric)]
                observed = row.mean_rank_ic if metric == "rank_ic" else row.spread
                se = row.ic_hac_se if metric == "rank_ic" else row.spread_hac_se
                if not np.isclose(path[selected].mean(), observed, atol=1e-12, rtol=0):
                    raise WorkflowError("Observed test mean differs from its parent diagnostic.")
                identity = (*key, metric, use.tobytes())
                test_id = identifiers.setdefault(identity, len(identifiers) + 1)
                fields = {
                    "test_id": test_id, "rule": row.rule, "delay": row.delay, "horizon": row.horizon,
                    "metric": metric, "sample": sample, "stratum": stratum,
                }
                aliases.append({"source": table, "source_row": number, **fields})
                if test_id <= len(tests):
                    continue
                primary = (
                    sample == "common" and row.rule in settings["primary_rules"]
                    and row.delay == settings["primary_delay"] and row.horizon == settings["primary_horizon"]
                )
                tests.append({
                    **fields, "primary": primary, "offset": offset, "span": span,
                    "origins": row.origins, "observed": observed, "hac_se": se,
                })
                values = np.full(len(calendar), np.nan)
                values[use] = path[selected]
                paths.append(values)
                # C[i,j] is the mean contribution if score slot i gets slot j's
                # return history. The identity permutation must restore the mean.
                matrix = left[selected].T @ right[selected] / row.origins
                if not np.isclose(matrix.trace(), observed, atol=1e-12, rtol=0):
                    raise WorkflowError("Unpermuted slot contributions do not recover the parent mean.")
                matrices.append(matrix)
    if len(tests) != settings["family_size"]:
        raise WorkflowError("The diagnostic family size differs from the locked protocol.")
    return HypothesisPanel(
        pd.DataFrame(tests), pd.DataFrame(aliases), np.column_stack(paths), np.stack(matrices), slots,
    )
