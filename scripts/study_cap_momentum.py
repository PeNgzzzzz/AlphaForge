"""Study market-cap dependence on the previously used, synchronized 2025 calendar."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from alphaforge.analytics import cap_controls, resampling, universe_controls
from alphaforge.cli import (
    cap_training, momentum_cap, momentum_comparison, momentum_diagnostics, momentum_hypotheses,
    momentum_inference, momentum_panel, momentum_universe, walk_forward,
)
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.cli.data_loading import load_benchmark_returns_from_config, load_market_data_from_config
from alphaforge.common.errors import WorkflowError
from alphaforge.experiments.fingerprints import experiment_fingerprints, input_stamps
from alphaforge.cli.pipeline import ExperimentInputs, build_dataset_from_market_data
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.cli.walk_forward_gap import _digest
from alphaforge.common.config import parse_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError
from alphaforge.data import cap_prices, exit_claims, load_memberships

if __package__:
    from . import prepare_cap_inputs as prepare
else:
    import prepare_cap_inputs as prepare

parent = prepare.parent
PROTOCOL = prepare.PROTOCOL
LOCK = prepare.LOCK
REFERENCE = PROTOCOL.with_name("cap_momentum_reference.json")
INDICES = {"large": "sp500", "mid": "sp400", "small": "sp600"}


@dataclass(frozen=True)
class CapPlan:
    protocol: dict
    lock: dict
    previous: parent.UniversePlan

    def config(self, key: str) -> dict:
        raw, pool = self.previous.config, self.protocol[key]
        return {
            **raw,
            "study": {**raw["study"], "id": self.lock["study_id"], "members_per_date": pool["seats"]},
            "universe": {**raw["universe"], "required_membership_indexes": [pool["index"]]},
            **{name: {**raw[name], "path": pool[name]} for name in ("memberships", "data")},
        }


def _locked_spec() -> CapPlan:
    protocol, lock = prepare.locked_inputs()
    prior = parent._locked_spec()
    if (
        protocol["study"]["id"] != lock["study_id"]
        or protocol["study"]["parent"] != prior.protocol["study"]["id"]
        or lock["bootstrap_starts_sha256"] != prior.lock["bootstrap_starts_sha256"]
    ):
        raise WorkflowError("Market-cap comparison does not match the parent study.")
    return CapPlan(protocol, lock, prior)


def _opening(plan: CapPlan) -> pd.DataFrame:
    prior, study = plan.previous, plan.protocol["study"]
    start = pd.Timestamp(prior.parent.protocol["study"]["membership_asof"])
    pools = [prior.paths["memberships"]] + [
        PROTOCOL.parent / plan.protocol[key]["memberships"] for key in ("sp400", "sp600")
    ]
    events = pd.concat([load_memberships(path) for path in pools])
    # A transfer must remove the old index on the day the new one starts.
    changes = events.assign(delta=events.is_member.astype(int) * 2 - 1)
    state = changes.pivot_table(
        index="effective_date", columns="symbol", values="delta", aggfunc="sum", fill_value=0,
    ).cumsum()
    if state.index.min() != start or not state.isin([0, 1]).all().all():
        raise WorkflowError("Overlapping or invalid historical index membership.")
    opening = events.loc[events.effective_date.eq(start)].set_index("symbol").index_name
    first = pd.Timestamp(prior.parent.protocol["study"]["first_decision"])
    return cap_controls.classify_opening(
        read_csv_round_trip(PROTOCOL.parent / study["classifications"]),
        opening, first_decision=first,
        controls={**plan.protocol["controls"], "minimum_filing_date": "2024-08-01"},
    )


def _project_roster(
    events: pd.DataFrame, settings: dict, start: pd.Timestamp, first: pd.Timestamp,
) -> tuple[pd.DataFrame, dict]:
    """Exclude only a documented departure before the first usable quote."""
    excluded = settings.get("opening_only", [])
    if (
        events.symbol.nunique() != settings["symbols"]
        or not events.index_name.eq(settings["index"]).all()
        or len(set(excluded)) != len(excluded)
    ):
        raise WorkflowError("Index name, exclusions or security count differ from the historical roster.")
    for name in excluded:
        rows = events.loc[events.symbol.eq(name)].sort_values("effective_date")
        if rows.effective_date.to_list() != [start, first] or rows.is_member.to_list() != [True, False]:
            raise WorkflowError("An opening-only name must leave on the first input session.")
    reduced = {**settings, **{key: settings[key] - len(excluded) for key in ("opening_members", "symbols")}}
    return events.loc[~events.symbol.isin(excluded)], reduced


def _tier(
    plan: CapPlan, key: str, large: momentum_diagnostics.MomentumDiagnostics,
    benchmark: pd.DataFrame, claims: pd.DataFrame,
) -> tuple[momentum_diagnostics.MomentumDiagnostics, ExperimentInputs, dict]:
    section = plan.protocol[key]
    config = plan.config(key)
    parsed = parse_pipeline_config(config, config_path=PROTOCOL)
    stamps = input_stamps(parsed, ["memberships"])
    start = plan.previous.parent.protocol["study"]["membership_asof"]
    events, settings = _project_roster(
        load_memberships(PROTOCOL.parent / section["memberships"]), section,
        pd.Timestamp(start), benchmark.date.iloc[0],
    )
    # Project before the as-of join. The opening and first-day departure
    # otherwise map to the same session for an entirely unquoted security.
    market = load_market_data_from_config(parsed)
    observed = load_benchmark_returns_from_config(parsed)
    dataset = build_dataset_from_market_data(market, config=parsed, memberships=events)
    inputs = ExperimentInputs(parsed, market, observed, dataset, experiment_fingerprints(parsed, dataset, stamps))
    expected = {
        "data": plan.lock["inputs_sha256"][key],
        "benchmark": plan.previous.parent.lock["inputs_sha256"]["benchmark"],
        "memberships": plan.lock["files_sha256"][Path(section["memberships"]).name],
    }
    loaded = inputs.fingerprints["data"]["sources"]
    if {name: row["sha256"] for name, row in loaded.items()} != expected or not inputs.benchmark_data.equals(benchmark):
        raise WorkflowError("Unexpected market data, membership or SPY benchmark.")
    universe = momentum_universe.decision_universe(
        inputs.dataset, events, settings=settings, opening=start, lookback=max(config["study"]["values"]),
    )
    local_claims = claims.loc[claims.symbol.isin(universe.quotes.columns)]
    source, evidence = cap_training.evaluate_index(
        inputs, universe, large, config["study"], plan.previous.parent.diagnostics, local_claims,
    )
    return source, inputs, {
        "coverage": universe.coverage, **evidence,
        "exit_exposure": momentum_comparison.exit_exposure(source, universe, local_claims),
    }


def _diagnostics(
    plan: CapPlan, prices: Path | None = None,
) -> tuple[dict, dict, dict, pd.DataFrame, str | None]:
    paths = prepare.derived_paths(plan.protocol)
    for name, path in paths.items():
        if not path.is_file() or parent.original._sha256(path) != plan.lock["inputs_sha256"][name]:
            raise WorkflowError(f"Missing or revised {path.name}. Rebuild the frozen cap inputs.")
    classification = _opening(plan)
    big, dow, snapshot = parent._inputs(plan.previous, prices)
    reference = parse_artifact_json(parent.REFERENCE.read_bytes())
    large, _, _, previous = parent._diagnostics(plan.previous, big, dow, reference)
    if momentum_hypotheses.diagnostic_hashes(large) != reference["source_tables_sha256"]:
        raise WorkflowError("The original S&P 500 replay changed.")
    sources, inputs = {"large": large}, {"large": big}
    data = {"large": {name: previous[name] for name in ("coverage", "candidates", "exit_exposure")}}
    claims = read_csv_round_trip(paths["claims"], parse_dates=["date"])
    for tier in ("mid", "small"):
        sources[tier], inputs[tier], data[tier] = _tier(plan, INDICES[tier], large, big.benchmark_data, claims)
    return sources, inputs, data, classification, snapshot


def _index_inference(plan: CapPlan, sources: dict, reference: dict) -> dict:
    """Keep a separate frozen test family per full index and lookback source."""
    results = []
    tables = {}
    for tier, key in INDICES.items():
        source = sources[tier]
        expected = reference[key]
        if expected["checks"] != source.checks:
            raise WorkflowError(f"Changed {key} historical seats, weekly ranks or training decisions.")
        result = momentum_inference.run_momentum_inference(
            source, plan.previous.inference, reference={
                **expected, "permutation_sha256": plan.lock["permutation_sha256"][key],
                "bootstrap_starts_sha256": plan.lock["bootstrap_starts_sha256"],
            },
        )
        lineage = {"index_name": key.upper(), "rolling_source": source.checks.get("rolling_source", key.upper())}
        results.append(result.summary.assign(**lineage))
        for name in ("blocks", "families", "slots", "aliases", "primary_draws"):
            tables.setdefault(name, []).append(getattr(result, name).assign(**lineage))
    return {
        "results": pd.concat(results, ignore_index=True),
        **{k: pd.concat(v, ignore_index=True) for k, v in tables.items()},
    }


def _analysis(plan: CapPlan, sources: dict, classification: pd.DataFrame, reference: dict) -> dict:
    tables = _index_inference(plan, sources, reference)
    compared = momentum_cap.compare_capitalizations(
        sources, classification, controls=plan.protocol["controls"],
        inference=plan.previous.inference, lock=plan.lock,
    )
    if _comparison_hashes(compared) != reference["comparison_sha256"]:
        raise WorkflowError("Matched panels or paired tests differ from the frozen replay.")
    return {**tables, **compared}


def _comparison_hashes(tables: dict) -> dict[str, str]:
    return {name: _digest(tables[name]) for name in (
        "panel_daily", "control_draws", "industry_counts", "contrasts", "stability",
    )}


def _overall(stability: pd.DataFrame) -> bool:
    return bool(
        len(stability) == 4 and stability.stable.all()
        and stability.direction.nunique() == 1 and stability.direction.iloc[0] in (-1, 1)
    )


def _report(tables: dict, plan: CapPlan) -> str:
    stability = tables["stability"]
    tests = tables["contrasts"]
    settings = plan.previous.inference["study"]
    totals = tables["industry_counts"].groupby("decision_date").quota.sum()
    lines = [
        f"{plan.lock['study_id']}   |   {len(totals)} synchronized decision dates in 2025",
        f"{totals.min()} to {totals.max()} matched stocks per group, "
        f"{plan.protocol['controls']['draws']:,} persistent samples.",
        "Five sessions from the next close. Spreads are gross, in basis points.",
        f"Stable gradients in {stability.stable.sum()}/4 endpoints. "
        f"Overall stability criterion met = {_overall(stability)}.",
        f"{tests.holm.le(settings['alpha']).sum()}/{len(tests)} paired tests pass Holm at 5%.",
        "",
        "Rule       Metric      S&P 500     Mid 400   Small 600     Panel",
    ]
    for (rule, metric), rows in tables["panels"].groupby(["rule", "metric"], sort=False):
        scale = 10000 if metric == "spread" else 1
        means = rows.set_index("panel")["mean"] * scale
        for panel in ("refit", "core", "rated", "equal", "index", "size", "lower", "upper"):
            if panel == "refit" and rule != "rolling":
                continue
            values = [means.get(f"{panel}_{tier}") for tier in INDICES]
            cells = "".join(f"{v:+12.5f}" if v is not None else f"{'n/a':>12}" for v in values)
            lines.append(f"{rule:10} {metric:8}" + cells + f"     {panel}")
    lines += [
        "", "Only refit uses local lookbacks. Other rolling panels use the S&P 500 decisions.",
        "An unavailable local refit is n/a. See training_audit.csv and local_decisions.csv for partial histories.",
        "Core uses all seats. Rated keeps opening firms with size data. Equal matches sample count.",
        "Index matches industries. Size uses large, middle and small dollar-cap thirds instead of indices.",
        "Lower and upper split each matched index by size within industries.",
        "", "Paired differences toward smaller stocks. Intervals are pointwise over dates.",
        "Rule       Metric    Contrast                   Difference         95% interval       Holm",
    ]
    for row in tests.itertuples():
        scale = 10000 if row.metric == "spread" else 1
        lines.append(
            f"{row.rule:10} {row.metric:9} {row.contrast:24} {row.difference * scale:+11.5f} "
            f"[{row.low * scale:+10.5f}, {row.high * scale:+10.5f}] {row.holm:8.5f}"
        )
    lines += [
        "", "Each full index has a separate 544-test family in results.csv. Check rolling_source for its path.",
        "The 36 paired tests use a 40-session circular bootstrap. See paired_blocks.csv for 20 and 60.",
        "The same dates and overlapping stocks enter multiple controls. Size is an opening estimate.",
    ]
    return "\n".join(lines) + "\n"


def _plot(tests: pd.DataFrame, path: Path) -> None:
    """Show all prespecified paired comparisons with time-series uncertainty."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    navy, slate, teal, ochre = "#102F45", "#435F72", "#00756F", "#AB501C"
    rows = [
        ("index_mid_minus_large", "Mid 400 − 500"),
        ("index_small_minus_mid", "Small 600 − Mid 400"),
        ("index_small_minus_large", "Small 600 − 500"),
        ("size_mid_minus_large", "Middle − large"),
        ("size_small_minus_mid", "Small − middle"),
        ("size_small_minus_large", "Small − large"),
        ("within_large", "S&P 500"),
        ("within_mid", "S&P MidCap 400"),
        ("within_small", "S&P SmallCap 600"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.4))
    fig.subplots_adjust(left=.222, right=.897, bottom=.185, top=.766, wspace=.39)
    fig.text(.04, .928, "Does momentum vary with market cap?", color=navy, size=21, weight="bold")
    fig.text(.04, .875, f"{tests.origins.iloc[0]} decisions in 2025     /     Five sessions from the next close"
             "     /     Equal industry mix and sample size", color=slate, size=11)
    rules = [("fixed_20", "Fixed 20 days", teal, "o"), ("rolling", "S&P 500 rolling lookback", ochre, "D")]
    for i, (_, label, color, marker) in enumerate(rules):
        fig.text(.04 + i * .16, .818, ("●  " if marker == "o" else "◆  ") + label, size=10.5, color=color)
    for ax, (metric, title, scale) in zip(axes, [
        ("rank_ic", "Difference in mean Rank IC", 1),
        ("spread", "Difference in gross Q5 − Q1 (bp)", 10000),
    ], strict=True):
        values = tests.loc[tests.metric.eq(metric)].set_index(["contrast", "rule"])
        ax.set_title(title, loc="left", color=navy, fontsize=11, weight="bold", pad=11)
        ax.set_ylim(-.6, 10.9)
        ax.axvline(0, color="#7893A4", lw=1.2)
        for i, (contrast, caption) in enumerate(rows):
            y = 9.6 - i - (i // 3) * .8
            if i % 3 == 0:
                ax.axhspan(y + .51, y + 1.22, color="#EDF3F6")
                if ax is axes[0]:
                    group = ["Historical index", "Estimated market cap", "Lower − upper half"][i // 3]
                    ax.text(-.645, y + .865, group, transform=ax.get_yaxis_transform(),
                            va="center", color=navy, fontsize=10.5, weight="bold")
            if ax is axes[0]:
                ax.text(-.065, y, caption, transform=ax.get_yaxis_transform(), ha="right",
                        va="center", color=slate, size=10.5)
            for j, (rule, _, color, marker) in enumerate(rules):
                row = values.loc[(contrast, rule)]
                height = y + (.19 if j == 0 else -.19)
                ax.plot([row.low * scale, row.high * scale], [height] * 2,
                        color=color, lw=1.8, solid_capstyle="round")
                estimate = row.difference * scale
                ax.plot(estimate, height, marker, ms=7, color=color, mec="white", mew=.85)
                number = f"{estimate:+.4f}" if scale == 1 else f"{estimate:+.2f}"
                ax.text(1.24, height, number, transform=ax.get_yaxis_transform(), ha="right",
                        va="center", color=color, size=9.5, family="monospace")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=6, labelsize=9, colors=slate)
        ax.grid(axis="x", color="#E1EAEE", linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.04, .094, "Positive differences favor smaller stocks. Bars show pointwise 95% intervals"
             " from paired 40-session block resampling.", color=navy, size=10.5)
    passes = int(tests.holm.le(.05).sum())
    fig.text(.04, .05, f"{passes} of {len(tests)} differences pass Holm at 5%. "
             "Dollar size uses year-end 2024 prices and disclosed shares. Halves are split within each industry.",
             color=slate, size=10)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _stack(sources: dict, data: dict) -> dict[str, pd.DataFrame]:
    """Keep original diagnostics auditable, including training and eligibility."""
    screens = ("coverage", "candidates", "exit_exposure", "training_audit", "local_decisions")
    fields = ("decisions", "calendar", "scores", "labels", "daily", "summary", "regimes", "yearly", "decay")
    stacked = {}
    for field in (*screens, *fields):
        parts = []
        for tier, name in INDICES.items():
            source = sources[tier]
            if field == "training_audit" and tier == "large":
                continue
            if field == "local_decisions" and tier == "large":
                rows = source.decisions
            else:
                rows = data[tier][field] if field in screens else getattr(source, field)
            if field not in screens:
                rows = rows.assign(rolling_source=source.checks.get("rolling_source", name.upper()))
            parts.append(rows.assign(index_name=name.upper()))
        stacked["diagnostics" if field == "summary" else field] = pd.concat(parts, ignore_index=True)
    return stacked


STUDY_MODULES = (
    prepare, parent, parent.original, parent.holdout, cap_prices, exit_claims, cap_controls, cap_training,
    universe_controls, walk_forward, momentum_universe, momentum_comparison, momentum_diagnostics,
    momentum_panel, momentum_hypotheses, momentum_inference, momentum_cap, resampling,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Parent S&P 500 and DJIA Parquet snapshot if needed.")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty output directory.")
    args = parser.parse_args()
    output = args.artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    plan = _locked_spec()
    reference = parse_artifact_json(REFERENCE.read_bytes())
    if (
        reference["lock_sha256"] != parent.original._sha256(LOCK)
        or reference["study_id"] != plan.lock["study_id"]
    ):
        raise WorkflowError("Replay reference belongs to a different market-cap study.")
    sources, inputs, data, classification, snapshot = _diagnostics(plan, args.prices)
    tables = _analysis(plan, sources, classification, reference)
    report = _report(tables, plan)
    for tier in ("mid", "small"):
        audit = data[tier]["training_audit"]
        stops = audit.loc[audit.first_missing.ne("")]
        if not stops.empty:
            first = stops.first_missing.min()
            symbols = ", ".join(sorted(stops.loc[stops.first_missing.eq(first), "symbol"].unique()))
            report += (
                f"{INDICES[tier].upper()} local fit covers {len(data[tier]['local_decisions'])} folds. "
                f"First missing price on {first} ({symbols}). Full rolling series uses S&P 500 choices.\n"
            )
    previous = plan.previous
    write_artifact_bundle(
        output, results=tables.pop("results"), report_text=report,
        metadata={
            "command": "study_cap_momentum", "protocol": plan.protocol, "lock": plan.lock,
            "replay_reference": reference, "parent_study": previous.protocol, "parent_lock": previous.lock,
            "diagnostic_protocol": previous.parent.diagnostics, "inference": previous.inference,
            "stable_gradient": _overall(tables["stability"]), "observed_parent_snapshot_sha256": snapshot,
            "script_sha256": parent.original._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): parent.original._sha256(Path(module.__file__))
                for module in STUDY_MODULES
            },
            "research_contexts": {
                INDICES[tier]: build_artifact_research_context(item.config, inputs=item)
                for tier, item in inputs.items()
            },
        },
        additional_tables={
            **tables, **_stack(sources, data),
            "input_audit": read_csv_round_trip(prepare.derived_paths(plan.protocol)["input_audit"]),
        },
    )
    _plot(tables["contrasts"], output / "cap_momentum.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
