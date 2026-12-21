"""Keep the new time interval isolated and compare like-for-like momentum tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.analytics.resampling import adjust_pvalues
from alphaforge.common.errors import WorkflowError
from alphaforge.research.pipeline import ExperimentInputs


def holdout_config(parent: dict, protocol: dict) -> dict:
    """Only the calendar and input paths may differ from the original walk-forward study."""
    period, settings = protocol["period"], protocol["study"]
    allowed = {"previous_benchmark_date", "input_start", "input_end", "sessions", "test_start", "test_end"}
    paths = protocol["paths"]
    if set(period) != allowed or set(paths) != {"memberships", "data", "benchmark"}:
        raise WorkflowError("The holdout may only replace the dates, session count and input paths.")
    # Include the extra SPY close and every training session in the exclusion check.
    if not (
        pd.Timestamp(parent["study"]["input_end"]) < pd.Timestamp(period["previous_benchmark_date"])
        < pd.Timestamp(period["input_start"]) < pd.Timestamp(period["test_start"])
        <= pd.Timestamp(period["test_end"]) <= pd.Timestamp(period["input_end"])
        < pd.Timestamp(settings["next_input_start"])
    ):
        raise WorkflowError("The entire holdout must fit between the two earlier datasets.")
    return {
        **parent, "study": {**parent["study"], **period},
        **{key: {**parent[key], "path": path} for key, path in paths.items()},
    }


def check_calendar(inputs: ExperimentInputs, study: dict, settings: dict, diagnostics: dict) -> None:
    """Verify the cold start, complete folds and matched origins before training."""
    eligible = inputs.dataset.pivot(index="date", columns="symbol", values="is_universe_eligible")
    dates = eligible.index
    train, test = study["train_periods"], study["test_periods"]
    folds = (len(dates) - train) // test
    end = train + folds * test
    # t is the close immediately before a test session. The longest label
    # starts one close later and must still end within the last complete fold.
    common = folds * test - max(max(diagnostics["horizons"]), diagnostics["max_age"])
    if (
        len(dates) != study["sessions"] or folds != settings["folds"] or common < 1
        or common != settings["common_origins"]
        or dates[0] != pd.Timestamp(study["input_start"]) or dates[-1] != pd.Timestamp(study["input_end"])
        or dates[train] != pd.Timestamp(study["test_start"]) or dates[end - 1] != pd.Timestamp(study["test_end"])
        or dates[train - 1] != pd.Timestamp(settings["first_decision"])
        or dates[train + common - 2] != pd.Timestamp(settings["last_common_decision"])
        or inputs.benchmark_data is None or not dates.equals(pd.DatetimeIndex(inputs.benchmark_data.date))
    ):
        raise WorkflowError("Unexpected holdout training, test, benchmark or matched calendar.")
    if (
        eligible.shape[1] != study["members_per_date"] or eligible.isna().any().any()
        or eligible.iloc[0].any() or not eligible.iloc[1:].all().all()
    ):
        raise WorkflowError("Expected the locked roster after one session of membership lag.")


def compare_periods(
    summary: pd.DataFrame, prior: pd.DataFrame, settings: dict, inference: dict,
) -> pd.DataFrame:
    """Keep every matched next-close endpoint. Correct p-values before selecting any rows."""
    size = len(summary)
    padding = inference["family_size"] - size
    if size != settings["family_size"] or padding < 0:
        raise WorkflowError("Expected the entire distinct holdout family.")
    full = summary.copy()
    for method in ("boot", "perm"):
        padded = np.concatenate([full[f"{method}_p"].to_numpy(), np.ones(padding)])
        full[f"{method}_holm_padded"] = adjust_pvalues(padded)[0][:size]

    keys = ["rule", "delay", "horizon", "metric"]
    current = full.loc[full["sample"].eq("common") & full.delay.eq(inference["primary_delay"])]
    if current.duplicated(keys).any() or prior.duplicated(keys).any():
        raise WorkflowError("Duplicate comparison keys.")
    paired = current.merge(prior, on=keys, suffixes=("", "_prior"), validate="one_to_one")
    if (
        len(paired) != len(prior) or len(paired) != len(current)
        or not paired.origins.eq(settings["common_origins"]).all()
        or not np.isfinite(paired[["observed", "observed_prior", "boot_holm"]]).all().all()
    ):
        raise WorkflowError("The two samples must cover the same matched next-close comparisons.")
    primary = paired.rule.isin(inference["primary_rules"]) & paired.horizon.eq(inference["primary_horizon"])
    secondary = paired.rule.eq(settings["secondary_rule"]) & paired.horizon.eq(settings["secondary_horizon"])
    if (
        not paired.primary.equals(primary) or primary.sum() != 4 or secondary.sum() != 2
        or (secondary & primary).any()
    ):
        raise WorkflowError("Missing or overlapping primary and secondary comparisons.")
    paired["role"] = np.select([primary, secondary], ["primary", "secondary"], default="context")
    paired["negative_repeat"] = paired.observed_prior.lt(0) & paired.observed.lt(0)
    paired["negative_supported"] = paired.negative_repeat & paired.boot_holm.le(inference["alpha"])
    return paired
