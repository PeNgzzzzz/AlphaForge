"""Reproduce the 2x2 fill timing study on the bundled US equities and SPY."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from alphaforge.common import load_pipeline_config
from alphaforge.experiments.artifacts import write_artifact_bundle
from alphaforge.research.metadata import build_artifact_research_context
from alphaforge.research.pipeline import load_experiment_inputs
from alphaforge.research.walk_forward_timing import FillTimingStudy, run_fill_timing_study

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("configs/alpha_vantage_us_equities_example.toml")
SETTINGS = dict(parameter_name="lookback", values=[5, 10, 20], train_periods=40, test_periods=6)
AXES = ["training_fill_timing", "oos_fill_timing"]


def _format_report(study: FillTimingStudy) -> str:
    summary = study.summary
    sample = summary.iloc[0]
    returns = summary.pivot(index=AXES[0], columns=AXES[1], values="cumulative_return")
    effects = study.effects
    selected = study.training_scores.loc[study.training_scores["selected"]]
    winners = selected.pivot(index="fold_index", columns=AXES[0], values="parameter_value")
    changes = winners["close"].ne(winners["next_close"]).sum()
    lines = [
        "Walk-forward fill timing on US equities",
        f"{sample.test_start.date()} to {sample.test_end.date()}  |  {int(sample.periods)} test days"
        f"  |  SPY {sample.benchmark_cumulative_return:+.4%}",
        f"Training metric  {selected['selection_metric'].iloc[0]}",
        "",
        "Compounded net returns and differences in percentage points (pp)",
        f"{'Training':<16}{'OOS close':>15}{'OOS next_close':>18}{'Delay (pp)':>15}",
    ]
    for rule in ("close", "next_close"):
        delay = effects[f"delay_with_{rule}_training"]
        lines.append(
            f"{rule:<16}{returns.at[rule, 'close']:>+15.4%}{returns.at[rule, 'next_close']:>+18.4%}"
            f"{100 * delay:>+15.4f}"
        )
    lines.extend([
        f"{'Reselection (pp)':<16}{100 * effects['reselection_with_close_oos']:>+15.4f}"
        f"{100 * effects['reselection_with_next_close_oos']:>+18.4f}",
        "",
        f"Interaction (difference between delay effects)  {100 * effects['interaction']:+.4f} pp",
        f"Changing both rules from close to next_close   {100 * effects['joint_change']:+.4f} pp",
        "",
        f"Winning lookbacks differ in {changes} of {len(winners)} folds",
        winners.rename_axis(index="Fold", columns=None).T.to_string(),
        "",
        "Rows keep each fold's decision fixed. Columns keep OOS execution fixed.",
        "Each two-step comparison already includes the interaction.",
        "All four paths reuse the same dates. Validate any rule chosen here on a new holdout.",
    ])
    return "\n".join(lines) + "\n"


def _path_table(study: FillTimingStudy, table: str) -> pd.DataFrame:
    frames = {key: getattr(result, table) for key, result in study.paths.items()}
    return pd.concat(frames, names=AXES).reset_index(level=AXES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir", type=Path, help="Save the report and ledgers in a new or empty directory.",
    )
    parser.add_argument(
        "--selection-metric", choices=["cumulative_return", "sharpe_ratio", "mean_ic"],
        default="cumulative_return",
    )
    args = parser.parse_args()
    output = args.artifact_dir
    if output is not None and output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--artifact-dir must be a new or empty directory.")

    config = load_pipeline_config(ROOT / CONFIG)
    inputs = load_experiment_inputs(config)
    settings = {**SETTINGS, "selection_metric": args.selection_metric}
    study = run_fill_timing_study(config, **settings, inputs=inputs)
    report = _format_report(study)
    print(report, end="")
    if output is not None:
        write_artifact_bundle(
            output,
            results=study.summary,
            report_text=report,
            metadata={
                "command": "study_fill_timing",
                "config": CONFIG.as_posix(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "base_research_context": build_artifact_research_context(config, inputs=inputs),
                "fill_timing_overrides": {axis: ["close", "next_close"] for axis in AXES},
                **settings,
            },
            additional_tables={
                "effects": study.effects.reset_index(),
                "training_scores": study.training_scores,
                **{
                    table: _path_table(study, table)
                    for table in ("fold_results", "oos_daily", "oos_positions", "oos_trades")
                },
            },
        )


if __name__ == "__main__":
    main()
