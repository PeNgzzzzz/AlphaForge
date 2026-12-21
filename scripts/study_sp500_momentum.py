"""Compare the frozen DJIA signal with historical S&P 500 securities on the same 2025 dates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import pandas as pd

from alphaforge.analytics import resampling, universe_controls
from alphaforge.common.config import parse_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError, WorkflowError
from alphaforge.data import exit_claims, load_memberships
from alphaforge.experiments.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.research import (
    momentum_comparison, momentum_diagnostics, momentum_hypotheses, momentum_inference,
    momentum_panel, momentum_universe, out_of_sample, training, walk_forward,
)
from alphaforge.research.metadata import build_artifact_research_context
from alphaforge.research.pipeline import ExperimentInputs, load_experiment_inputs

if __package__:
    from . import study_momentum_holdout as holdout
else:
    import study_momentum_holdout as holdout

original = holdout.original
PROTOCOL = original.CONFIG.with_name("sp500_momentum.toml")
LOCK = PROTOCOL.with_suffix(".lock.json")
REFERENCE = PROTOCOL.with_name("sp500_momentum_reference.json")
# Post-hoc vendor audit. The Lennar adjustment uses Millrose's first regular-way close.
DELAYED_VALUATION = {"symbol": "LEN", "effective": "2025-01-21", "priced": "2025-02-07"}


@dataclass(frozen=True)
class UniversePlan:
    protocol: dict
    lock: dict
    parent: holdout.HoldoutPlan
    paths: dict[str, Path]

    @property
    def config(self) -> dict:
        raw, settings = self.parent.config, self.protocol["study"]
        return {
            **raw,
            "study": {**raw["study"], "id": settings["id"], "members_per_date": settings["seats"]},
            "universe": {**raw["universe"], "required_membership_indexes": [settings["index"]]},
            **{k: {**raw[k], "path": self.protocol["paths"][k]} for k in ("memberships", "data")},
        }

    @property
    def inference(self) -> dict:
        rules = self.parent.inference
        size = self.parent.protocol["study"]["family_size"]
        return {**rules, "study": {**rules["study"], "family_size": size}}


def _locked_spec() -> UniversePlan:
    lock = parse_artifact_json(LOCK.read_bytes())
    for path, key in [
        (PROTOCOL, "protocol_sha256"), (holdout.LOCK, "holdout_lock_sha256"),
        (holdout.REFERENCE, "holdout_reference_sha256"),
    ]:
        if original._sha256(path) != lock[key]:
            raise WorkflowError(f"{path.name} differs from the cross-universe lock.")
    parent = holdout._locked_spec()
    protocol = original.tomllib.loads(PROTOCOL.read_text(encoding="utf-8"))
    study = protocol["study"]
    if study["id"] != lock["study_id"] or study["parent"] != parent.protocol["study"]["id"]:
        raise WorkflowError("Unexpected cross-universe study or parent.")
    paths = {key: PROTOCOL.parent / path for key, path in protocol["paths"].items()}
    return UniversePlan(protocol, lock, parent, paths)


def _read_prices(plan: UniversePlan, prices: Path, dates: pd.DatetimeIndex) -> dict[str, bytes]:
    symbols = set(load_memberships(plan.paths["memberships"]).symbol)
    bars = pd.read_parquet(
        prices,
        columns=["date", "ticker", "open", "high", "low", "close", "volume",
                 "adj_close", "stock_splits", "source"],
        filters=[("ticker", "in", sorted(symbols)), ("date", ">=", dates[0]), ("date", "<=", dates[-1])],
    )
    quotes, claims = exit_claims.prepare_quotes_and_claims(
        bars.rename(columns={"ticker": "symbol"}), dates=dates, symbols=symbols,
        first_quotes=plan.protocol["first_quotes"], exits=read_csv_round_trip(plan.paths["exits"]),
    )
    return {
        key: table.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d").encode("utf-8")
        for key, table in (("data", quotes), ("claims", claims))
    }


def _inputs(
    plan: UniversePlan, prices: Path | None,
) -> tuple[ExperimentInputs, ExperimentInputs, str | None]:
    expected = plan.lock["inputs_sha256"]
    for key, path in plan.paths.items():
        if not path.exists() and prices is not None and key in ("data", "claims"):
            continue
        if not path.is_file():
            raise WorkflowError(f"Missing {path.name}. Supply --prices to prepare the locked slices.")
        if original._sha256(path) != expected[key]:
            raise WorkflowError(f"Changed cross-universe input: {path.name}.")
    dow, snapshot = holdout._inputs(plan.parent, prices)
    if prices is not None:
        tables = _read_prices(plan, prices, pd.DatetimeIndex(dow.benchmark_data.date))
        for key, data in tables.items():
            if hashlib.sha256(data).hexdigest() != expected[key]:
                raise WorkflowError(f"Revised S&P {key} in snapshot. Use the original vintage.")
        for key, data in tables.items():
            path = plan.paths[key]
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(data)

    inputs = load_experiment_inputs(parse_pipeline_config(plan.config, config_path=PROTOCOL))
    sources = inputs.fingerprints["data"]["sources"]
    frozen = {key: expected[key] for key in ("data", "memberships")}
    frozen["benchmark"] = plan.parent.lock["inputs_sha256"]["benchmark"]
    if {key: entry["sha256"] for key, entry in sources.items()} != frozen:
        raise WorkflowError("Loaded quote, benchmark or membership data differ from the lock.")
    if not inputs.benchmark_data.equals(dow.benchmark_data):
        raise WorkflowError("SPY returns must match the DJIA comparison.")
    return inputs, dow, snapshot


def _diagnostics(
    plan: UniversePlan, inputs: ExperimentInputs, dow: ExperimentInputs, reference: dict,
) -> tuple[momentum_diagnostics.MomentumDiagnostics, momentum_diagnostics.MomentumDiagnostics, dict, dict]:
    parent = plan.parent
    old_ref = parse_artifact_json(holdout.REFERENCE.read_bytes())
    prior = momentum_diagnostics.run_momentum_diagnostics(
        dow, parent.config["study"], parent.diagnostics, reference=old_ref,
    )
    if momentum_hypotheses.diagnostic_hashes(prior) != old_ref["source_tables_sha256"]:
        raise WorkflowError("DJIA replay differs from the frozen comparison.")
    events = load_memberships(plan.paths["memberships"])
    opening = parent.protocol["study"]["membership_asof"]
    universe = momentum_universe.decision_universe(
        inputs.dataset, events, settings=plan.protocol["study"], opening=opening,
        lookback=max(plan.config["study"]["values"]),
    )
    audit = momentum_universe.audit_delayed_valuation(
        inputs, universe, plan.config["study"], **DELAYED_VALUATION,
    )
    claims = read_csv_round_trip(plan.paths["claims"], parse_dates=["date"])
    source, candidates = momentum_universe.run_universe_diagnostics(
        inputs, universe, prior, plan.config["study"], parent.diagnostics, claims,
    )
    if any(reference[key] != value for key, value in source.checks.items()):
        raise WorkflowError("S&P eligibility, winners or weekly ranks differ from the frozen replay.")
    strata = universe_controls.size_strata(
        read_csv_round_trip(plan.paths["sizes"]),
        opening=pd.Index(events.loc[events.effective_date.eq(pd.Timestamp(opening)), "symbol"]),
        dow=pd.Index(sorted(dow.dataset.symbol.unique())), symbols=universe.quotes.columns,
        first_decision=source.calendar.decision_date.iloc[0], controls=plan.protocol["controls"],
    )
    panels = momentum_comparison.compare_panels(
        universe, source, prior, claims=claims, strata=strata, protocol=plan.protocol,
        inference=plan.inference, priority_hash=plan.lock["control_priorities_sha256"],
    )
    return source, prior, audit, {
        **panels, "coverage": universe.coverage, "candidates": candidates, "djia_decisions": prior.decisions,
    }


def _report(comparison: pd.DataFrame, panels: pd.DataFrame, plan: UniversePlan) -> str:
    settings = plan.parent.protocol["study"]
    focal = comparison[comparison.primary]
    lines = [
        f"{plan.lock['study_id']}   |   {settings['common_origins']} paired decision dates   |   "
        f"{settings['family_size']} distinct S&P tests",
        f"{focal.negative_repeat.sum()}/4 primary estimates negative in both universes. "
        f"{focal.negative_supported.sum()}/4 also pass the 40-session bootstrap Holm test.",
        "Next-close means. Gross spreads in basis points. Pointwise S&P intervals.",
        "",
        "Role       Rule       Days  Metric          DJIA     S&P 500       95% interval       Holm    Perm Holm",
    ]
    for row in comparison[comparison.role.ne("context")].itertuples():
        scale = 10000 if row.metric == "spread" else 1
        lines.append(
            f"{row.role:10} {row.rule:10} {row.horizon:4}  {row.metric:9} "
            f"{scale*row.djia:+10.5f} {scale*row.sp500:+10.5f} "
            f"[{scale*row.boot_low:+10.5f}, {scale*row.boot_high:+10.5f}] "
            f"{row.boot_holm:8.5f} {row.perm_holm:10.5f}"
        )
    lines += [
        "", "Five-session means. All intermediate panels use the DJIA lookback path.",
        "Rule       Metric           DJIA   Matched 30   Eligible 30    Random 30   Transferred   S&P refit",
    ]
    for (rule, metric), rows in panels.groupby(["rule", "metric"], sort=False):
        scale = 10000 if metric == "spread" else 1
        means = rows.set_index("panel")["mean"] * scale
        names = ("djia", "matched_30", "eligible_30", "random_30", "transferred", "sp500")
        lines.append(f"{rule:10} {metric:8}" + "".join(f"{means[name]:+12.5f}" for name in names))
    lines += [
        "", "The two large-cap pools overlap and share the same dates.",
        "SPY weights proxy for size. The paired differences are descriptive.",
        "See effects.csv for paired intervals and panels.csv for control ranges and exit checks.",
    ]
    return "\n".join(lines) + "\n"


def _plot(panels: pd.DataFrame, path: Path) -> None:
    """Distinguish dispersion across 30-stock panels from inference over dates."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    navy, slate, teal, ochre = "#12354C", "#486476", "#007970", "#AA531B"
    entries = [
        ("djia", "DJIA", navy), ("matched_30", "Size-matched 30", slate),
        ("eligible_30", "Random 30, size pool", slate), ("random_30", "Random 30, full pool", slate),
        ("transferred", "S&P, Dow lookback", teal), ("sp500", "S&P, own lookback", ochre),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.3))
    fig.subplots_adjust(left=.245, right=.885, bottom=.192, top=.79, wspace=.47)
    fig.text(.045, .916, "Momentum across the Dow and S&P 500", color=navy, size=20, weight="bold")
    origins = panels.loc[panels.panel.eq("sp500"), "origins"].iloc[0]
    fig.text(.045, .86, f"{origins} matched decisions in 2025     /     Five sessions from the next close"
             "     /     500 historical S&P seats", color=slate, size=11)
    for ax, (metric, title, scale) in zip(axes, [
        ("rank_ic", "Mean daily Rank IC", 1),
        ("spread", "Strongest minus weakest quintile (bp)", 10000),
    ], strict=True):
        rows = panels.loc[panels.metric.eq(metric)].set_index(["rule", "panel"])
        ax.set_title(title, loc="left", pad=13, weight="bold", color=navy, fontsize=11)
        ax.set_ylim(-.6, 11.6)
        ax.axhline(6, color="#CDDAE1", lw=1)
        ax.axvline(0, color="#89A2B2", lw=1.1)
        for rule, y, label in [("fixed_20", 11, "Fixed 20d"), ("rolling", 5, "Rolling")]:
            if ax is axes[0]:
                ax.text(-.77, y, label, transform=ax.get_yaxis_transform(), va="center",
                        color=navy, fontsize=10, weight="bold")
            group = entries if rule == "rolling" else [*entries[:4], ("sp500", "S&P, fixed 20d", teal)]
            for n, (name, caption, color) in enumerate(group):
                row = rows.loc[(rule, name)]
                if ax is axes[0]:
                    ax.text(-.05, y - n, caption, transform=ax.get_yaxis_transform(), ha="right",
                            va="center", color=color, size=10)
                if pd.notna(row.q05):
                    ax.plot([row.q05 * scale, row.q95 * scale], [y - n] * 2, color="#B0C9D6",
                            lw=5, solid_capstyle="round")
                value = row["mean"] * scale
                ax.plot(value, y - n, "o", ms=8, color=color, mec="white", mew=.9)
                number = f"{value:+.5f}" if scale == 1 else f"{value:+.2f}"
                ax.text(1.27, y - n, number, transform=ax.get_yaxis_transform(), ha="right",
                        va="center", color=color, size=10, family="monospace")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=6, labelsize=9, colors=slate)
        ax.grid(axis="x", color="#E6EEF1", linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.045, .092, "Dots show means. Bars span the 5th to 95th percentiles across 2,048 sampled"
             " 30-stock panels.", color=navy, size=10)
    fig.text(.045, .052, "The size pool uses December 2024 SPY weights and excludes Dow stocks and later"
             " entrants. Only the last row refits on S&P stocks.", color=slate, size=10)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Local Parquet snapshot for both locked slices.")
    parser.add_argument("--artifact-dir", type=Path, required=True, help="New or empty output directory.")
    args = parser.parse_args()
    output = args.artifact_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")
    plan = _locked_spec()
    reference = parse_artifact_json(REFERENCE.read_bytes())
    if (
        reference["universe_lock_sha256"] != original._sha256(LOCK)
        or reference["study_id"] != plan.lock["study_id"]
    ):
        raise WorkflowError("Replay reference belongs to a different cross-universe lock.")
    inputs, dow, snapshot = _inputs(plan, args.prices)
    source, prior, audit, tables = _diagnostics(plan, inputs, dow, reference)
    result = momentum_inference.run_momentum_inference(
        source, plan.inference,
        reference={**plan.lock, "source_tables_sha256": reference["source_tables_sha256"]},
    )
    comparison = momentum_comparison.compare_universes(
        result.summary, prior, plan.parent.protocol["study"], plan.parent.inference["study"],
    )
    report = _report(comparison, tables["panels"], plan)
    write_artifact_bundle(
        output, results=result.summary, report_text=report,
        metadata={
            "command": "study_sp500_momentum", "protocol": plan.protocol, "lock": plan.lock,
            "study": plan.config["study"], "replay_reference": reference,
            "parent_study": plan.parent.protocol, "parent_lock": plan.parent.lock,
            "diagnostic_protocol": plan.parent.diagnostics, "inference": plan.inference,
            "observed_snapshot_sha256": snapshot, "script_sha256": original._sha256(Path(__file__)),
            "module_sha256": {
                module.__name__.removeprefix("scripts."): original._sha256(Path(module.__file__))
                for module in (original, holdout, exit_claims, universe_controls, walk_forward, training, out_of_sample,
                               momentum_universe, momentum_comparison, momentum_diagnostics, momentum_panel,
                               momentum_hypotheses, momentum_inference, resampling, holdout.momentum_holdout)
            },
            "diagnostic_checks": source.checks, "checks": result.checks, "post_hoc_valuation_audit": audit,
            "research_context": build_artifact_research_context(inputs.config, inputs=inputs),
            "djia_context": build_artifact_research_context(dow.config, inputs=dow),
        },
        additional_tables={
            **tables, "comparison": comparison, "blocks": result.blocks, "families": result.families,
            "aliases": result.aliases, "primary_draws": result.primary_draws, "slots": result.slots,
            "decisions": source.decisions, "calendar": source.calendar, "scores": source.scores,
            "labels": source.labels, "daily": source.daily, "diagnostics": source.summary,
            "regimes": source.regimes, "yearly": source.yearly, "decay": source.decay,
        },
    )
    _plot(tables["panels"], output / "sp500_momentum.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
