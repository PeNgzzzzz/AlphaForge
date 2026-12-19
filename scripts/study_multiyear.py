"""Run the frozen 2021–2024 DJIA membership study on a local price snapshot."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from alphaforge.cli.artifacts import parse_artifact_json, write_artifact_bundle
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.pipeline import ExperimentInputs, load_experiment_inputs
from alphaforge.cli.research_metadata import build_artifact_research_context
from alphaforge.cli.walk_forward_baselines import WalkForwardBaselines, run_walk_forward_baselines
from alphaforge.common.config import parse_pipeline_config
from alphaforge.common.errors import AlphaForgeError
from alphaforge.data import load_memberships
from alphaforge.data.total_return_panel import prepare_total_return_panel

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/studies/djia_walk_forward.toml"
LOCK = CONFIG.with_suffix(".lock.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_prices(path: Path, memberships: Path, benchmark: str, study: dict) -> dict[str, bytes]:
    members = load_memberships(memberships)
    symbols = set(members["symbol"])
    cutoff = ("date", "<=", pd.Timestamp(study["input_end"]))
    bars = pd.read_parquet(
        path,
        columns=["date", "ticker", "open", "high", "low", "close", "volume", "adj_close", "source"],
        filters=[
            [("ticker", "in", sorted(symbols)), ("date", ">=", pd.Timestamp(study["input_start"])), cutoff],
            [("ticker", "==", benchmark),
             ("date", ">=", pd.Timestamp(study["previous_benchmark_date"])), cutoff],
        ],
    )
    if not bars["source"].isin(["yahoo", "tiingo"]).all():
        raise WorkflowError("Unexpected price source or carried quote in the frozen panel.")
    market, reference = prepare_total_return_panel(
        bars.rename(columns={"ticker": "symbol"}), symbols=symbols, benchmark=benchmark,
        start=study["input_start"], end=study["input_end"], sessions=study["sessions"],
        previous_benchmark_date=study["previous_benchmark_date"],
    )
    return {
        name: frame.to_csv(index=False, lineterminator="\n", date_format="%Y-%m-%d").encode("utf-8")
        for name, frame in (("data", market), ("benchmark", reference))
    }


def _frozen_inputs(prices: Path | None) -> tuple[ExperimentInputs, dict, dict, str | None]:
    """Verify the study and exact slice, allowing unrelated changes to the upstream file."""
    lock = parse_artifact_json(LOCK.read_bytes())
    settings = CONFIG.read_bytes()
    if hashlib.sha256(settings).hexdigest() != lock["config_sha256"]:
        raise WorkflowError("Study settings differ from the frozen configuration.")
    raw = tomllib.loads(settings.decode("utf-8"))
    study = raw["study"]
    if study["id"] != lock["study_id"]:
        raise WorkflowError("Study identifier differs from the study lock.")
    expected = lock["inputs_sha256"]
    paths = {role: CONFIG.parent / raw[role]["path"] for role in expected}
    if _sha256(paths["memberships"]) != expected["memberships"]:
        raise WorkflowError("Historical memberships differ from the study lock.")

    source_sha256 = None
    if prices is not None:
        source_sha256 = _sha256(prices)
        tables = _read_prices(prices, paths["memberships"], raw["benchmark"]["name"], study)
        for role, data in tables.items():
            if hashlib.sha256(data).hexdigest() != expected[role]:
                raise WorkflowError(f"Revised {role} in price snapshot. Use the original vintage.")
        for role, data in tables.items():
            if not paths[role].exists():
                paths[role].parent.mkdir(parents=True, exist_ok=True)
                with paths[role].open("xb") as stream:
                    stream.write(data)

    if not all(path.is_file() for path in paths.values()):
        raise WorkflowError("Missing prepared inputs. Supply --prices with the local Parquet snapshot.")
    config = parse_pipeline_config(raw, config_path=CONFIG)
    inputs = load_experiment_inputs(config)
    sources = inputs.fingerprints["data"]["sources"]
    if {key: entry["sha256"] for key, entry in sources.items()} != expected:
        raise WorkflowError("Loaded research inputs differ from the study lock.")
    eligible = inputs.dataset.groupby("date")["is_universe_eligible"].sum()
    if (
        len(eligible) != study["sessions"] or eligible.iloc[0] != 0
        or not eligible.iloc[1:].eq(study["members_per_date"]).all()
    ):
        raise WorkflowError("Unexpected lagged DJIA membership count.")
    return inputs, study, lock, source_sha256


def _report(result: WalkForwardBaselines, study: dict) -> str:
    totals = result.summary.set_index("portfolio")
    reference = f"fixed_{study['fixed_reference']}"
    net = totals["cumulative_return"]
    spy = totals.at["walk_forward", "benchmark_cumulative_return"]
    years = result.yearly.pivot(index="year", columns="portfolio", values="cumulative_return")
    years = years[totals.index].copy()
    years["SPY"] = result.yearly.groupby("year")["benchmark_cumulative_return"].first()
    wins = result.fold_results["selected_parameter_value"].value_counts()
    counts = ", ".join(f"{v}d {wins.get(v, 0)}" for v in study["values"])
    limited = result.oos_daily.groupby("portfolio")["turnover_budget_applied"].sum()
    overview = pd.DataFrame({
        "Net": net.map("{:+.2%}".format),
        "Annualized": totals["annualized_return"].map("{:+.2%}".format),
        "Sharpe": totals["sharpe_ratio"].map("{:.2f}".format),
        "Max drawdown": totals["max_drawdown"].map("{:.2%}".format),
        "Turnover": totals["total_turnover"].map("{:.2f}".format),
        "Cost (bp)": (totals["total_transaction_cost"] * 10000).map("{:.2f}".format),
        "Capped days": limited.reindex(totals.index),
    })
    return "\n".join([
        f"{study['id']}  |  {study['test_start']} to {study['test_end']}",
        f"{len(result.fold_results)} folds, {int(totals.iloc[0].periods)} OOS days, SPY {spy:+.2%}",
        f"Training wins  |  {counts}",
        "",
        overview.rename_axis(index=None).to_string(),
        "Capped days count sessions when the period turnover budget reduced trading.",
        "",
        "Walk-forward minus baseline, full-period net return in percentage points",
        f"Equal weight  {100 * (net['walk_forward'] - net['equal_weight']):+.2f} pp",
        f"{reference}      {100 * (net['walk_forward'] - net[reference]):+.2f} pp",
        "",
        "Calendar returns over completed folds only, with inventory carried across years",
        years.rename_axis(index=None, columns=None).to_string(float_format="{:+.2%}".format),
        "",
        "SPY is an external adjusted-return series. Simulated portfolios pay for actual turnover.",
        "The final incomplete window is excluded. Historical validation cannot establish persistence.",
    ]) + "\n"


def _plot_comparison(result: WalkForwardBaselines, study: dict, path: Path) -> None:
    """Show the two predeclared comparisons without choosing a baseline ex post."""
    from matplotlib import dates, pyplot as plt
    from matplotlib.ticker import PercentFormatter

    returns = result.oos_daily.pivot(index="date", columns="portfolio", values="net_return")
    nav = (1 + returns).cumprod()
    reference = study["fixed_reference"]
    styles = [
        ("walk_forward", "Walk-forward", "#0B4F6C"),
        ("equal_weight", "Equal weight", "#09816D"),
        (f"fixed_{reference}", f"Fixed {reference}d", "#B4611F"),
    ]
    figure, (growth, risk) = plt.subplots(
        2, 1, figsize=(10, 5.8), sharex=True, height_ratios=(1.7, 1),
    )
    figure.subplots_adjust(left=0.08, right=0.96, top=0.80, bottom=0.10, hspace=0.25)
    figure.text(0.08, 0.92, "Historical DJIA members   /   Out-of-sample portfolios",
                color="#16364C", fontsize=15, weight="bold")
    figure.text(0.08, 0.865, f"{study['test_start']} to {study['test_end']}    ·    "
                f"{len(nav):,} sessions    ·    After commission and slippage",
                color="#486581", fontsize=10)
    for name, label, color in styles:
        wealth = nav[name]
        drawdown = wealth / wealth.cummax().clip(lower=1) - 1
        growth.plot(wealth.index, wealth - 1, color=color, lw=1.35,
                    label=f"{label}  {wealth.iloc[-1] - 1:+.2%}")
        risk.plot(wealth.index, drawdown, color=color, lw=1.05)
    growth.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.15),
                  fontsize=9, columnspacing=1.3, borderaxespad=0)
    for axis, label in [(growth, "Cumulative net return"), (risk, "Drawdown")]:
        axis.set_title(label, loc="left", fontsize=11, weight="bold", color="#16364C")
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(color="#D9E2EC", lw=0.7)
        axis.axhline(0, lw=0.85, color="#8399AC")
        axis.tick_params(length=0, labelsize=9, colors="#486581", pad=6)
        axis.margins(x=0.004)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    risk.xaxis.set_major_locator(dates.MonthLocator(bymonth=(1, 7)))
    risk.xaxis.set_major_formatter(dates.DateFormatter("%b %Y"))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, help="Prepare the locked inputs from prices.parquet.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true", help="Validate inputs without a backtest.")
    mode.add_argument("--artifact-dir", type=Path, help="New or empty study output directory.")
    args = parser.parse_args()
    output = args.artifact_dir
    if output is not None and output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")

    inputs, study, lock, snapshot = _frozen_inputs(args.prices)
    if args.prepare_only:
        print(f"{study['id']} verified, {len(inputs.dataset)} stock rows, {study['sessions']} sessions")
        return

    settings = {key: study[key] for key in (
        "parameter_name", "values", "train_periods", "test_periods", "selection_metric",
    )}
    result = run_walk_forward_baselines(inputs.config, inputs=inputs, **settings)
    if (
        not result.summary["start"].eq(pd.Timestamp(study["test_start"])).all()
        or not result.summary["end"].eq(pd.Timestamp(study["test_end"])).all()
    ):
        raise WorkflowError("Unexpected test interval for this study.")
    report = _report(result, study)
    write_artifact_bundle(
        output, results=result.summary, report_text=report,
        metadata={
            "command": "study_multiyear", "study": study, "lock": lock,
            "observed_snapshot_sha256": snapshot, "script_sha256": _sha256(Path(__file__)),
            "research_context": build_artifact_research_context(inputs.config, inputs=inputs),
        },
        additional_tables={
            "yearly": result.yearly, "fold_results": result.fold_results,
            "training_scores": result.training_scores, "oos_daily": result.oos_daily,
            "oos_positions": result.oos_positions, "oos_trades": result.oos_trades,
            "universe": inputs.dataset[[
                "date", "symbol", "membership_djia", "universe_filter_date", "is_universe_eligible",
            ]],
        },
    )
    _plot_comparison(result, study, output / "comparison.png")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError) as exc:
        raise SystemExit(f"Study stopped. {exc}") from exc
