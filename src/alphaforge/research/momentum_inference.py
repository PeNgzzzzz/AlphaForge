"""Apply one frozen inference plan to all previously reported momentum comparisons."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import pandas as pd

from alphaforge.analytics.resampling import (
    adjust_pvalues, circular_block_means, circular_mean_bounds, permuted_means, summarize_draws,
)
from alphaforge.common.errors import WorkflowError
from alphaforge.common.validation import normalize_positive_int
from alphaforge.research.momentum_diagnostics import MomentumDiagnostics
from alphaforge.research.momentum_hypotheses import HypothesisPanel, build_hypotheses, diagnostic_hashes


@dataclass(frozen=True)
class MomentumInference:
    summary: pd.DataFrame
    blocks: pd.DataFrame
    families: pd.DataFrame
    primary_draws: pd.DataFrame
    aliases: pd.DataFrame
    slots: pd.DataFrame
    checks: dict


def draw_starts(span: int, block: int, *, draws: int, seed: int) -> np.ndarray:
    """Use separate streams for unequal calendars, shared starts within a span."""
    for name, value in [("span", span), ("block", block), ("draws", draws), ("seed", seed)]:
        normalize_positive_int(value, parameter_name=name, error_factory=WorkflowError)
    if block > span or span > np.iinfo(np.uint16).max:
        raise WorkflowError("Block or calendar outside the frozen simulation format.")
    rng = np.random.Generator(np.random.PCG64([seed, 7, 0, span, block]))
    return rng.integers(span, size=(draws, math.ceil(span / block)), dtype=np.uint16).astype("<u2")


def draw_orders(size: int, *, draws: int, seed: int) -> np.ndarray:
    """Draw one persistent relabeling of outcome slots per simulation."""
    for name, value in [("size", size), ("draws", draws), ("seed", seed)]:
        normalize_positive_int(value, parameter_name=name, error_factory=WorkflowError)
    if size < 2 or size > np.iinfo(np.uint16).max:
        raise WorkflowError("Invalid slot count.")
    raw = np.random.PCG64([seed, 7, 1]).random_raw((draws, size))
    return np.argsort(raw, axis=1, kind="stable").astype("<u2")


def _evaluate(
    tests: pd.DataFrame, draws: np.ndarray, method: str, protocol: dict, saved: dict | None,
) -> pd.DataFrame:
    if saved is not None:
        for column, row in enumerate(tests.itertuples()):
            if row.primary:
                saved[f"{method}_{row.rule}_{row.metric}"] = draws[:, column].copy()
    stats = summarize_draws(
        draws, tests.observed.to_numpy(), center=method == "boot",
        alpha=protocol["study"]["alpha"], tie_tolerance=protocol["simulation"]["tie_tolerance"],
    )
    stats.index = tests.index
    return stats


def _adjust(parts: list[pd.DataFrame], tests: pd.DataFrame) -> pd.DataFrame:
    family = pd.concat(parts).sort_index()
    if not family.index.equals(tests.index):
        raise WorkflowError("Multiplicity correction requires the entire family once.")
    family["holm"], family["bh"] = adjust_pvalues(family.p.to_numpy())
    return family


def _bootstrap(
    panel: HypothesisPanel, protocol: dict, block: int, saved: dict | None,
) -> tuple[pd.DataFrame, str]:
    simulation = protocol["simulation"]
    digest = hashlib.sha256()
    parts = []
    for span, rows in panel.tests.groupby("span", sort=True):
        starts = draw_starts(
            int(span), block, draws=simulation["draws"], seed=simulation["seed"],
        )
        digest.update(starts.tobytes())
        for (offset, _, _), subset in rows.groupby(["offset", "sample", "stratum"], sort=False):
            # Bound memory while sharing the very same draws across batches.
            for start in range(0, len(subset), 16):
                batch = subset.iloc[start:start + 16]
                paths = panel.paths[offset:offset + span, batch.index]
                means = circular_block_means(paths, starts, block)
                stats = _evaluate(batch, means, "boot", protocol, saved)
                if np.isfinite(paths).all():
                    stats["support_min"], stats["support_max"] = circular_mean_bounds(paths, block)
                parts.append(stats)
    return _adjust(parts, panel.tests), digest.hexdigest()


def _permutation(
    panel: HypothesisPanel, orders: np.ndarray, protocol: dict, saved: dict,
) -> pd.DataFrame:
    parts = []
    for start in range(0, len(panel.tests), 32):
        batch = panel.tests.iloc[start:start + 32]
        means = permuted_means(panel.contributions[batch.index], orders)
        parts.append(_evaluate(batch, means, "perm", protocol, saved))
    return _adjust(parts, panel.tests)


def _counts(
    tests: pd.DataFrame, stats: pd.DataFrame, method: str, alpha: float,
) -> dict:
    row = {"method": method, "tests": len(tests), "min_valid_draws": int(stats.valid_draws.min())}
    for key in ("p", "holm", "bh"):
        rejected = stats[key].le(alpha)
        row[f"min_{key}"] = stats[key].min()
        row[f"reject_{key}"] = int(rejected.sum())
        row[f"negative_{key}"] = int((rejected & tests.observed.lt(0)).sum())
    return row


def run_momentum_inference(
    source: MomentumDiagnostics, protocol: dict, *, reference: dict,
) -> MomentumInference:
    """Verify the parent first. The four focal means stay in the global family."""
    study, simulation = protocol["study"], protocol["simulation"]
    if study["alternative"] != "two-sided" or study["metrics"] != ["rank_ic", "spread"]:
        raise WorkflowError("Expected two-sided tests of Rank IC and Q5-Q1.")
    hashes = diagnostic_hashes(source)
    if hashes != reference["source_tables_sha256"]:
        raise WorkflowError("Diagnostic tables differ from the frozen inference inputs.")
    panel = build_hypotheses(source, study)
    tests = panel.tests
    lengths = simulation["block_lengths"]
    primary = simulation["primary_block"]
    if primary not in lengths or len(lengths) != len(set(lengths)) or tests.primary.sum() != 4:
        raise WorkflowError("Invalid block plan or missing focal comparisons.")

    orders = draw_orders(
        panel.contributions.shape[1], draws=simulation["draws"], seed=simulation["seed"],
    )
    order_hash = hashlib.sha256(orders.tobytes()).hexdigest()
    if order_hash != reference["permutation_sha256"]:
        raise WorkflowError("Permutation stream differs from the frozen reference.")
    saved, start_hashes, blocks, counts = {}, {}, [], []
    for block in lengths:
        stats, digest = _bootstrap(panel, protocol, block, saved if block == primary else None)
        start_hashes[str(block)] = digest
        if digest != reference["bootstrap_starts_sha256"].get(str(block)):
            raise WorkflowError("Bootstrap starts differ from the frozen reference.")
        blocks.append(stats.assign(test_id=tests.test_id, block_length=block))
        counts.append(_counts(tests, stats, f"bootstrap_{block}", study["alpha"]))
        if block == primary:
            summary = tests.join(stats.add_prefix("boot_"))
    perm = _permutation(panel, orders, protocol, saved)
    counts.append(_counts(tests, perm, "permutation", study["alpha"]))
    return MomentumInference(
        summary.join(perm.add_prefix("perm_")), pd.concat(blocks, ignore_index=True),
        pd.DataFrame(counts), pd.DataFrame({"draw": np.arange(len(orders)), **saved}),
        panel.aliases, panel.slots, {
            "source_tables_sha256": hashes, "bootstrap_starts_sha256": start_hashes,
            "permutation_sha256": order_hash,
        },
    )
