"""Trace changed choices using the existing daily spreads and hash-checked training books."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.data import cap_source_check as prices

if __package__:
    from . import prepare_cap_source_check as prepare
else:
    import prepare_cap_source_check as prepare

parent = prepare.parent
BOOKS = ("candidates", "training_daily", "inventory", "calendar")


def path_effects(
    decisions: pd.DataFrame, calendar: pd.DataFrame, panels: pd.DataFrame, daily: pd.DataFrame,
) -> pd.DataFrame:
    """Change the selected path first, on original prices. Attribute the remainder to repricing."""
    switches = decisions.selected_parameter_value.ne(decisions.selected_parameter_value_alternate)
    if not switches.equals(decisions.changed):
        raise WorkflowError("The change flags disagree with the selected lookbacks.")
    changed = decisions.loc[switches]
    if not (
        changed.pool.eq("sp500") & changed.selected_parameter_value_alternate.eq(20)
        & changed.selected_parameter_value.ne(20)
    ).all():
        raise WorkflowError("The original fixed 20-day panels cannot explain these choices.")

    # The first test close corresponds to a decision at the last training close.
    # Use the actual fold calendar, including truncated and empty final folds.
    keys = ["year", "pool", "fold_index"]
    common = calendar.loc[calendar.common & calendar.pool.eq("sp500")]
    schedule = common[[*keys, "decision_date", "date", "selected_parameter_value"]].merge(
        decisions, on=keys, how="left", validate="many_to_one", suffixes=("", "_original"),
    )
    valid = (
        schedule.selected_parameter_value.eq(schedule.selected_parameter_value_original)
        & schedule.date.between(schedule.test_start, schedule.test_end)
        & schedule.decision_date.ge(schedule.train_end) & schedule.decision_date.lt(schedule.date)
    )
    if not valid.all() or schedule.decision_date.duplicated().any():
        raise WorkflowError("Mismatched decision dates, test closes or original choices.")
    schedule = schedule.set_index("decision_date").sort_index()
    spread = panels.loc[panels.metric.eq("spread")]
    gaps = spread.assign(gap=spread.index_small - spread.index_large).pivot(
        index="decision_date", columns="rule", values="gap",
    )
    values = daily.pivot(index="decision_date", columns="case", values="interaction")
    if (
        not schedule.index.equals(values.index) or not schedule.index.equals(gaps.index)
        or not np.isfinite(values).all().all() or not np.isfinite(gaps).all().all()
        or not np.allclose(gaps.sp600 - gaps["rolling"], values.original, atol=1e-14, rtol=0)
    ):
        raise WorkflowError("The daily spread panels do not reproduce the original interaction.")
    selection = (gaps["rolling"] - gaps.fixed_20).where(schedule.changed, 0.)
    change = values.closes - values.original
    cols = ["year", "fold_index", "date", "selected_parameter_value", "selected_parameter_value_alternate"]
    return schedule[cols].assign(
        original=values.original, closes=values.closes, change=change, selection=selection,
        repricing=change - selection,
    ).reset_index()


def replay_books(plan: parent.Plan, study: dict, lock: dict, digests: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Recover the alternate ledger without rerunning the matching or adding a test."""
    path = prepare.CACHE / "quotes.csv"
    parent.prepare.require_file(path, lock["cache"][path.name])
    quotes = read_csv_round_trip(path)
    quotes["date"] = pd.to_datetime(quotes.date, format="%Y-%m-%d").astype("datetime64[ns]")
    rule = study["closes"]
    parts = {name: [] for name in BOOKS}
    for year in plan.protocol["study"]["years"]:
        market = parent.load_year(plan, year)
        revised, _ = prices.price_variant(
            market.history, quotes.loc[quotes.date.dt.year.eq(year)], market.dates,
            relative_tolerance=rule["relative_tolerance"], absolute_usd=rule["absolute_usd"],
        )
        fit = parent.train_year(plan, replace(market, history=revised), year)
        for name in parts:
            parts[name].append(fit.books[name].assign(year=year))
    books = {key: pd.concat(rows, ignore_index=True) for key, rows in parts.items()}
    expected = digests.loc[digests.table.isin(BOOKS)].pivot(index="table", columns="case", values="sha256")
    if not expected.closes.equals(expected.both) or parent.result_hashes(books) != expected.closes.to_dict():
        raise WorkflowError("Repriced training books disagree with the frozen runs.")
    return books


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    dest = args.artifact_dir
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    lock, study, plan = prepare.inputs()
    source = parse_artifact_json(prepare.REFERENCE.read_bytes())
    parent.prepare.require_file(prepare.LOCK, source["lock_sha256"])
    if source["study_id"] != lock["study_id"]:
        raise WorkflowError("Training trace and source check refer to different studies.")
    baseline = parse_artifact_json(parent.REFERENCE.read_bytes())
    inputs = {}
    for directory, ref, names in [
        (args.baseline_dir, baseline, ["calendar", "panel_daily"]),
        (args.study_dir, source, ["decisions", "daily", "digests"]),
    ]:
        for name in names:
            path = directory / f"{name}.csv"
            parent.prepare.require_file(path, ref["tables_sha256"][name])
            inputs[name] = read_csv_round_trip(path)

    result = path_effects(inputs["decisions"], inputs["calendar"], inputs["panel_daily"], inputs["daily"])
    books = replay_books(plan, study, lock, inputs["digests"])
    annual = result.groupby("year")[["change", "selection", "repricing"]].mean()
    annual.loc["joint"] = annual.mean()
    report = (
        "Retrospective accounting in bp. Alternative closes minus original, before OTC marks.\n"
        "First switch lookbacks on original prices. Then reprice at those lookbacks.\n"
        "The split depends on order. No additional significance tests.\n\n"
        + (annual * 10_000).to_string(float_format="{:+.6f}".format) + "\n"
    )
    write_artifact_bundle(
        dest, results=result, report_text=report, additional_tables=books,
        metadata={
            "command": "verify_cap_paths", "source_reference": source,
            "script_sha256": parent.prepare._sha256(Path(__file__)),
            "tables_sha256": parent.result_hashes({"results": result, **books}),
        },
    )
    print(report, end="")


if __name__ == "__main__":
    main()
