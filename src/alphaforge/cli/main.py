"""Command-line interface for AlphaForge."""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
import sys
from typing import Optional, Sequence

from alphaforge import __version__
from alphaforge.analytics import (
    AnalyticsError,
    CostShocks,
    FactorDiagnosticsError,
    ParameterSweepError,
    VisualizationError,
    format_parameter_sweep_results,
    WalkForwardError,
    format_walk_forward_report,
)
from alphaforge.backtest import BacktestError
from alphaforge.common import AlphaForgeConfig, ConfigError, load_pipeline_config
from alphaforge.experiments.artifacts import write_dataframe
from alphaforge.cli.comparison import (
    build_compare_artifact_metadata,
    format_run_index_table,
    list_indexed_runs,
    prepare_run_comparison,
    write_compare_artifact_bundle,
)
from alphaforge.cli.data_loading import load_market_data_from_config
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.experiment_snapshot import check_archive_destination, write_experiment_bundle
from alphaforge.cli.parameter_sweep import (
    build_sweep_artifact_metadata,
    run_signal_parameter_sweep,
)
from alphaforge.cli.pipeline import (
    ExperimentInputs,
    build_dataset_from_config,
    load_experiment_inputs,
    run_backtest_from_config,
)
from alphaforge.cli.report_package import (
    build_report_package,
    write_report_artifact_bundle,
    write_report_chart_bundle,
    write_walk_forward_artifact_bundle,
)
from alphaforge.cli.reports import describe_market_data
from alphaforge.cli.run_bundle import export_run, import_run
from alphaforge.cli.validation_report import build_validate_data_text
from alphaforge.cli.verify_run import format_verification_report, verify_run
from alphaforge.cli.walk_forward import (
    build_walk_forward_artifact_metadata_from_config as build_walk_forward_artifact_metadata,
    run_walk_forward_with_details,
)
from alphaforge.cli.walk_forward_comparison import WALK_FORWARD_RANKS
from alphaforge.data import DataValidationError
from alphaforge.portfolio import PortfolioConstructionError
from alphaforge.risk import RiskError


def _handle_validate_data(args: argparse.Namespace) -> int:
    """Run the validate-data CLI command."""
    config = load_pipeline_config(args.config)
    print(build_validate_data_text(config))
    return 0


def _handle_build_dataset(args: argparse.Namespace) -> int:
    """Run the build-dataset CLI command."""
    config = load_pipeline_config(args.config)
    dataset = build_dataset_from_config(config)

    if args.output is not None:
        output_path = write_dataframe(dataset, args.output)
        print(f"Saved dataset to {output_path}")
    else:
        print(dataset.to_string(index=False))
    return 0


def _handle_run_backtest(args: argparse.Namespace) -> int:
    """Run the run-backtest CLI command."""
    config = load_pipeline_config(args.config)
    backtest = run_backtest_from_config(config)

    if args.output is not None:
        output_path = write_dataframe(backtest, args.output)
        print(f"Saved backtest results to {output_path}")
    else:
        print(backtest.to_string(index=False))
    return 0


def _handle_report(args: argparse.Namespace) -> int:
    """Run the report CLI command."""
    if args.walk_forward_dir is not None and args.artifact_dir is None:
        raise WorkflowError("--walk-forward-dir requires --artifact-dir for HTML output.")
    config = load_pipeline_config(args.config)
    if args.artifact_dir is not None:
        artifact_paths = write_report_artifact_bundle(
            config,
            args.artifact_dir,
            config_path=args.config,
            walk_forward_dir=args.walk_forward_dir,
        )
        print(f"Saved report artifacts to {artifact_paths['artifact_dir']}")
        print(f"Saved report charts to {artifact_paths['chart_dir']}")
        print(f"Saved HTML report to {artifact_paths['html_path']}")
    else:
        _, report_text, _ = build_report_package(config, config_path=args.config)
        print(report_text)
    return 0


def _handle_plot_report(args: argparse.Namespace) -> int:
    """Run the plot-report CLI command."""
    config = load_pipeline_config(args.config)
    chart_paths = write_report_chart_bundle(
        config,
        args.output_dir,
        config_path=args.config,
    )
    print(f"Saved report charts to {chart_paths['chart_dir']}")
    print(f"Saved chart manifest to {chart_paths['manifest_path']}")
    return 0


def _experiment_inputs(args: argparse.Namespace, config: AlphaForgeConfig) -> ExperimentInputs | None:
    archive = args.snapshot_source or args.snapshot_inputs or args.lock_dependencies
    if args.artifact_dir is None and args.experiment_root is None:
        if archive:
            raise WorkflowError("Archiving requires --artifact-dir or --experiment-root.")
        return None
    if args.artifact_dir is not None:
        check_archive_destination(Path(args.artifact_dir), archive=archive)
    return load_experiment_inputs(config, lock_dependencies=archive)


def _print_archive_paths(paths: dict[str, Path]) -> None:
    if "snapshot_dir" in paths:
        print(f"Saved input snapshot to {paths['snapshot_dir']}")
    if "source_snapshot_dir" in paths:
        print(f"Saved source snapshot to {paths['source_snapshot_dir']}")
    if "dependency_lock_path" in paths:
        print(f"Saved dependency lock to {paths['dependency_lock_path']}")


def _handle_sweep_signal(args: argparse.Namespace) -> int:
    """Run the sweep-signal CLI command."""
    config = load_pipeline_config(args.config)
    inputs = _experiment_inputs(args, config)
    results = run_signal_parameter_sweep(
        config,
        parameter_name=args.parameter,
        values=args.values,
        inputs=inputs,
    )
    report_text = format_parameter_sweep_results(results)

    if inputs is None:
        if args.output is not None:
            output_path = write_dataframe(results, args.output)
            print(f"Saved sweep results to {output_path}")
        else:
            print(report_text)
        return 0

    metadata = build_sweep_artifact_metadata(
        config,
        config_path=args.config,
        parameter_name=args.parameter,
        values=args.values,
        results=results,
        inputs=inputs,
    )
    artifact_paths = write_experiment_bundle(
        args.artifact_dir, experiment_root=args.experiment_root, inputs=inputs,
        snapshot_inputs=args.snapshot_inputs, results=results, report_text=report_text,
        metadata=metadata, snapshot_source=args.snapshot_source,
    )
    if args.experiment_root is not None:
        print(f"Saved sweep experiment run to {artifact_paths['artifact_dir']}")
        print(f"Updated run index at {artifact_paths['index_path']}")
    else:
        print(f"Saved sweep artifacts to {artifact_paths['artifact_dir']}")
    _print_archive_paths(artifact_paths)
    return 0


def _handle_walk_forward_signal(args: argparse.Namespace) -> int:
    """Run the walk-forward-signal CLI command."""
    if args.cost_shocks_bps is not None and not (args.artifact_dir or args.experiment_root):
        raise WorkflowError("--cost-shocks-bps requires --artifact-dir or --experiment-root.")
    shocks = CostShocks(*args.cost_shocks_bps) if args.cost_shocks_bps is not None else CostShocks()
    config = load_pipeline_config(args.config)
    inputs = _experiment_inputs(args, config)
    result = run_walk_forward_with_details(
        config,
        parameter_name=args.parameter,
        values=args.values,
        train_periods=args.train_periods,
        test_periods=args.test_periods,
        selection_metric=args.selection_metric,
        include_stability=inputs is not None,
        inputs=inputs,
    )
    fold_results, overall_summary = result.fold_results, result.overall_summary
    report_text = format_walk_forward_report(
        fold_results, overall_summary, include_folds=args.output is None
    )

    if inputs is not None:
        metadata = build_walk_forward_artifact_metadata(
            config,
            config_path=args.config,
            parameter_name=args.parameter,
            values=args.values,
            train_periods=args.train_periods,
            test_periods=args.test_periods,
            selection_metric=args.selection_metric,
            fold_results=fold_results,
            overall_summary=overall_summary,
            inputs=inputs,
        )
        tables = {
            "oos_daily": result.oos_daily,
            "oos_positions": result.oos_positions,
            "oos_trades": result.oos_trades,
            "candidate_folds": result.stability.candidate_folds,
        }
        # Cost stresses only reprice the completed OOS ledger, after selection.
        paths = write_experiment_bundle(
            args.artifact_dir, experiment_root=args.experiment_root, inputs=inputs,
            snapshot_inputs=args.snapshot_inputs, results=fold_results, report_text=report_text,
            metadata=metadata, additional_tables=tables, snapshot_source=args.snapshot_source,
            bundle_writer=partial(write_walk_forward_artifact_bundle, cost_shocks=shocks),
        )
        if args.experiment_root is not None:
            print(f"Saved walk-forward experiment run to {paths['artifact_dir']}")
            print(f"Updated run index at {paths['index_path']}")
        else:
            print(f"Saved walk-forward artifacts to {paths['artifact_dir']}")
        _print_archive_paths(paths)
        print(f"Saved HTML report to {paths['html_path']}")
        for name, table in tables.items():
            path = paths[f"{name}_path"]
            unit = "row" if len(table) == 1 else "rows"
            print(f"Saved {path} ({len(table)} {unit})")
        print(f"Saved symbol attribution to {paths['oos_attribution_path']}")
        print(f"Saved cost sensitivity to {paths['oos_cost_sensitivity_path']}")
        print(f"Saved parameter stability to {paths['parameter_stability_path']}")
    elif args.output is not None:
        output_path = write_dataframe(fold_results, args.output)
        print(report_text)
        print(f"Saved walk-forward results to {output_path}")
    else:
        print(report_text)
    return 0


def _handle_export_run(args: argparse.Namespace) -> int:
    output = export_run(
        output=args.output, run_dir=args.run_dir,
        experiment_root=args.experiment_root, run_id=args.run_id,
    )
    print(f"Exported experiment bundle to {output}")
    return 0


def _handle_import_run(args: argparse.Namespace) -> int:
    paths = import_run(
        input_path=args.input, artifact_dir=args.artifact_dir,
        experiment_root=args.experiment_root, verify=args.verify,
    )
    print(f"Imported experiment to {paths['artifact_dir']}")
    if "index_path" in paths:
        print(f"Updated run index at {paths['index_path']}")
    if args.verify:
        print("Verification: verified (installed code)")
    return 0


def _handle_verify_run(args: argparse.Namespace) -> int:
    """Verify one saved experiment without updating its index."""
    result = verify_run(
        run_dir=args.run_dir, experiment_root=args.experiment_root, run_id=args.run_id,
        config_path=args.config, artifact_dir=args.artifact_dir,
        use_snapshot_source=args.use_snapshot_source,
    )
    print(format_verification_report(result))
    if args.artifact_dir is not None:
        print(f"Saved verification artifacts to {args.artifact_dir}")
    return 0 if result["status"] == "verified" else 1


def _handle_list_runs(args: argparse.Namespace) -> int:
    """Run the list-runs CLI command."""
    runs = list_indexed_runs(
        args.experiment_root,
        command_name=args.command_name,
        parameter_name=args.parameter,
        sort_by=args.sort_by,
        ascending=args.ascending,
        limit=args.limit,
    )
    print(format_run_index_table(runs, title="Indexed Runs"))
    return 0


def _handle_compare_runs(args: argparse.Namespace) -> int:
    """Run the compare-runs CLI command."""
    run_ids = _resolve_compare_run_ids(args)
    comparison = prepare_run_comparison(
        args.experiment_root,
        run_ids=run_ids,
        rank_by=args.rank_by,
        rank_weights=_parse_compare_rank_weights(args.rank_weight, rank_by=args.rank_by),
        sort_by_return=args.sort_by == "overall_cumulative_return",
        ascending=args.ascending,
        limit=args.limit,
        strict=args.require_comparable,
    )
    results = comparison.results

    if args.artifact_dir is not None:
        selection_mode = (
            "explicit_run_ids"
            if args.run_id is not None
            else (
                "ranked_filtered_index_query"
                if args.rank_by is not None
                else "filtered_index_query"
            )
        )
        metadata = build_compare_artifact_metadata(
            experiment_root=args.experiment_root,
            run_ids=results["run_id"].tolist(),
            selection_mode=selection_mode,
            command_name_filter=args.command_name,
            parameter_filter=args.parameter,
            rank_by=list(args.rank_by) if args.rank_by is not None else None,
            rank_weight=list(args.rank_weight) if args.rank_weight is not None else None,
            sort_by=args.sort_by if args.run_id is None else None,
            ascending=bool(args.ascending) if args.run_id is None else None,
            limit=args.limit if args.run_id is None else None,
            results=results,
        )
        metadata["require_comparable"] = args.require_comparable
        if comparison.selection_checks is not None:
            metadata["selection_comparability"] = comparison.selection_checks
        artifact_paths = write_compare_artifact_bundle(
            args.artifact_dir,
            results=results,
            report_text=comparison.report_text,
            metadata=metadata,
            additional_tables=comparison.additional_tables,
        )
        print(f"Saved compare artifacts to {artifact_paths['artifact_dir']}")
        print(f"Saved compare charts to {artifact_paths['chart_dir']}")
        pool = comparison.selection_checks
        if pool and pool["run_count"] > len(results) and pool["status"] != "not_applicable":
            print(f"Before limit: {pool['run_count']} runs, {pool['status']}")
            for name, reason in pool["reasons"].items():
                print(f"  {name}: {reason}")
        conditions = metadata["comparison_summary"]["comparability"]
        if conditions["status"] != "not_applicable":
            label = "Walk-forward" if results["command"].eq("walk-forward-signal").any() else "Sweep"
            print(f"{label} comparability: {conditions['status']}")
            for name, reason in conditions["reasons"].items():
                print(f"  {name}: {reason}")
    else:
        print(comparison.report_text)
    return 0


def _resolve_compare_run_ids(args: argparse.Namespace) -> list[str]:
    """Keep all performance-ranked candidates until their assumptions have been checked."""
    if args.run_id is not None:
        if (
            args.command_name is not None
            or args.parameter is not None
            or args.rank_by is not None
            or args.rank_weight is not None
            or args.limit is not None
            or args.ascending
            or args.sort_by != "created_at"
        ):
            raise WorkflowError(
                "compare-runs cannot combine explicit --run-id values with automatic selection options."
            )
        return list(args.run_id)

    if args.limit is None:
        raise WorkflowError(
            "compare-runs without --run-id requires --limit to keep automatic selection explicit."
        )

    if args.rank_by is not None and (args.sort_by != "created_at" or args.ascending):
        raise WorkflowError("compare-runs cannot combine --rank-by with --sort-by or --ascending.")

    performance_order = args.rank_by is not None or args.sort_by == "overall_cumulative_return"
    selected_runs = list_indexed_runs(
        args.experiment_root,
        command_name=args.command_name,
        parameter_name=args.parameter,
        sort_by=args.sort_by,
        ascending=args.ascending,
        limit=None if performance_order else args.limit,
    )
    return selected_runs["run_id"].astype(str).tolist()


def _parse_compare_rank_weights(
    rank_weight_args: list[str] | None,
    *,
    rank_by: list[str] | None,
) -> Optional[dict[str, float]]:
    """Parse CLI compare rank weights from `metric=value` strings."""
    if rank_weight_args is None:
        return None
    if rank_by is None:
        raise WorkflowError("compare-runs --rank-weight requires --rank-by.")

    parsed: dict[str, float] = {}
    for item in rank_weight_args:
        if "=" not in item:
            raise WorkflowError(
                "compare-runs --rank-weight values must use the form metric=value."
            )
        metric, value_text = item.split("=", 1)
        metric = metric.strip()
        value_text = value_text.strip()
        if metric == "" or value_text == "":
            raise WorkflowError(
                "compare-runs --rank-weight values must use the form metric=value."
            )
        if metric in parsed:
            raise WorkflowError(
                f"compare-runs --rank-weight received duplicate metric {metric}."
            )
        try:
            value = float(value_text)
        except ValueError as exc:
            raise WorkflowError(
                f"compare-runs --rank-weight value for {metric} must be numeric."
            ) from exc
        if not math.isfinite(value) or value <= 0:
            raise WorkflowError(
                "compare-runs --rank-weight values must be positive finite numbers."
            )
        parsed[metric] = value

    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="alphaforge",
        description="AlphaForge is a modular quant research and development workbench.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    validate_parser = subparsers.add_parser(
        "validate-data",
        help="Load and validate market data from a pipeline config.",
    )
    validate_parser.add_argument("--config", required=True, help="Path to a TOML config.")
    validate_parser.set_defaults(handler=_handle_validate_data)

    dataset_parser = subparsers.add_parser(
        "build-dataset",
        help="Build a research dataset from a pipeline config.",
    )
    dataset_parser.add_argument("--config", required=True, help="Path to a TOML config.")
    dataset_parser.add_argument(
        "--output",
        help="Optional CSV output path for the built dataset.",
    )
    dataset_parser.set_defaults(handler=_handle_build_dataset)

    backtest_parser = subparsers.add_parser(
        "run-backtest",
        help="Run the configured backtest pipeline.",
    )
    backtest_parser.add_argument("--config", required=True, help="Path to a TOML config.")
    backtest_parser.add_argument(
        "--output",
        help="Optional CSV output path for daily backtest results.",
    )
    backtest_parser.set_defaults(handler=_handle_run_backtest)

    report_parser = subparsers.add_parser(
        "report",
        help="Run the full configured pipeline and print a text report.",
    )
    report_parser.add_argument("--config", required=True, help="Path to a TOML config.")
    report_parser.add_argument(
        "--artifact-dir",
        help="Write the HTML report, charts, results.csv, report.txt and metadata.json.",
    )
    report_parser.add_argument(
        "--walk-forward-dir",
        help="Add a saved walk-forward-signal run to the HTML report. Requires --artifact-dir.",
    )
    report_parser.set_defaults(handler=_handle_report)

    plot_report_parser = subparsers.add_parser(
        "plot-report",
        help="Run the full configured pipeline and write static report charts.",
    )
    plot_report_parser.add_argument(
        "--config",
        required=True,
        help="Path to a TOML config.",
    )
    plot_report_parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory path for PNG charts and manifest.json.",
    )
    plot_report_parser.set_defaults(handler=_handle_plot_report)

    sweep_parser = subparsers.add_parser(
        "sweep-signal",
        help="Run a simple signal parameter sweep from a pipeline config.",
    )
    sweep_parser.add_argument("--config", required=True, help="Path to a TOML config.")
    sweep_parser.add_argument(
        "--parameter",
        required=True,
        choices=["lookback", "short_window", "long_window"],
        help="Signal parameter to sweep.",
    )
    sweep_parser.add_argument(
        "--values",
        required=True,
        nargs="+",
        type=int,
        help="One or more positive integer candidate values.",
    )
    sweep_output_group = sweep_parser.add_mutually_exclusive_group()
    sweep_output_group.add_argument(
        "--output",
        help="Optional CSV output path for sweep results.",
    )
    sweep_output_group.add_argument(
        "--artifact-dir",
        help="Optional artifact directory for results.csv, report.txt, and metadata.json.",
    )
    sweep_output_group.add_argument(
        "--experiment-root",
        help="Optional experiment root that creates timestamped run directories and updates runs.csv.",
    )
    sweep_parser.set_defaults(handler=_handle_sweep_signal)

    walk_forward_parser = subparsers.add_parser(
        "walk-forward-signal",
        help="Run a conservative walk-forward signal parameter selection workflow.",
    )
    walk_forward_parser.add_argument(
        "--config",
        required=True,
        help="Path to a TOML config.",
    )
    walk_forward_parser.add_argument(
        "--parameter",
        required=True,
        choices=["lookback", "short_window", "long_window"],
        help="Signal parameter to select walk-forward candidates from.",
    )
    walk_forward_parser.add_argument(
        "--values",
        required=True,
        nargs="+",
        type=int,
        help="One or more positive integer candidate values.",
    )
    walk_forward_parser.add_argument(
        "--train-periods",
        required=True,
        type=int,
        help="Number of unique dates in each train fold.",
    )
    walk_forward_parser.add_argument(
        "--test-periods",
        required=True,
        type=int,
        help="Number of unique dates in each test fold.",
    )
    walk_forward_parser.add_argument(
        "--selection-metric",
        default="cumulative_return",
        choices=["cumulative_return", "sharpe_ratio", "mean_ic"],
        help="Train-fold metric used to select the winning candidate.",
    )
    walk_forward_parser.add_argument(
        "--cost-shocks-bps",
        nargs=3,
        type=float,
        metavar=("COMMISSION", "SLIPPAGE", "ANNUAL_BORROW"),
        help=(
            "Extra basis points for the cost sensitivity table, default 1 5 100. "
            "Requires --artifact-dir or --experiment-root. Leaves signal selection unchanged."
        ),
    )
    walk_forward_output_group = walk_forward_parser.add_mutually_exclusive_group()
    walk_forward_output_group.add_argument(
        "--output",
        help="Optional CSV output path for walk-forward fold results.",
    )
    walk_forward_output_group.add_argument(
        "--artifact-dir",
        help=(
            "Write fold results, HTML and text reports, charts, metadata, oos_daily.csv, "
            "oos_positions.csv, oos_trades.csv, oos_attribution.csv, oos_cost_sensitivity.csv, "
            "candidate_folds.csv and parameter_stability.csv. "
            "A configured benchmark adds "
            "same-period NAV, excess return and relative drawdown."
        ),
    )
    walk_forward_output_group.add_argument(
        "--experiment-root",
        help=(
            "Write the same tables and reports to a timestamped run and update runs.csv "
            "and registry.json."
        ),
    )
    walk_forward_parser.set_defaults(handler=_handle_walk_forward_signal)

    for experiment in (sweep_parser, walk_forward_parser):
        experiment.add_argument(
            "--snapshot-source", action="store_true",
            help="Save package Python sources for export-run. Implies --snapshot-inputs.",
        )
        experiment.add_argument(
            "--snapshot-inputs", action="store_true",
            help="Copy the active files and include requirements.lock. Requires a directory output.",
        )
        experiment.add_argument(
            "--lock-dependencies", action="store_true",
            help="Write requirements.lock only alongside the results. Implied by --snapshot-inputs.",
        )

    verify_parser = subparsers.add_parser(
        "verify-run",
        help="Replay a saved sweep or walk-forward experiment and verify its results and versions.",
    )
    export_parser = subparsers.add_parser(
        "export-run", help="Export one complete --snapshot-source run to a new ZIP file.",
    )
    for reader in (verify_parser, export_parser):
        source = reader.add_mutually_exclusive_group(required=True)
        source.add_argument("--run-dir", help="Directory containing metadata.json and results.csv.")
        source.add_argument(
            "--experiment-root", help="Experiment root containing runs.csv. Use with --run-id.",
        )
        reader.add_argument("--run-id", help="One run in the selected experiment root.")
    export_parser.add_argument("--output", required=True, help="New ZIP path outside the source run.")
    export_parser.set_defaults(handler=_handle_export_run)

    import_parser = subparsers.add_parser(
        "import-run", help="Validate and restore a ZIP without executing bundled Python code.",
    )
    import_parser.add_argument("--input", required=True, help="ZIP created by export-run.")
    target = import_parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--artifact-dir", help="New or empty standalone run directory.")
    target.add_argument("--experiment-root", help="Index the restored run under its original ID.")
    import_parser.add_argument(
        "--verify", action="store_true",
        help="Require a verified replay using installed code before publishing the run.",
    )
    import_parser.set_defaults(handler=_handle_import_run)

    verify_parser.add_argument(
        "--use-snapshot-source", action="store_true",
        help="Execute the run's Python sources in a subprocess. Only use with trusted runs.",
    )
    verify_parser.add_argument(
        "--config",
        help="Equivalent TOML to override input paths. Defaults to a snapshot when present.",
    )
    verify_parser.add_argument(
        "--artifact-dir", help="Empty directory for verification.json, report.txt and replay CSVs.",
    )
    verify_parser.set_defaults(handler=_handle_verify_run)

    list_runs_parser = subparsers.add_parser(
        "list-runs",
        help="List indexed experiment runs from an experiment root.",
    )
    list_runs_parser.add_argument(
        "--experiment-root",
        required=True,
        help="Path to an experiment root containing runs.csv.",
    )
    list_runs_parser.add_argument(
        "--command-name",
        choices=["sweep-signal", "walk-forward-signal"],
        help="Optional command filter.",
    )
    list_runs_parser.add_argument(
        "--parameter",
        choices=["lookback", "short_window", "long_window"],
        help="Optional parameter filter.",
    )
    list_runs_parser.add_argument(
        "--sort-by",
        default="created_at",
        choices=["created_at", "command", "parameter", "row_count", "overall_cumulative_return"],
        help="Run index column used for sorting.",
    )
    list_runs_parser.add_argument(
        "--ascending",
        action="store_true",
        help="Sort in ascending order instead of descending.",
    )
    list_runs_parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of runs to display.",
    )
    list_runs_parser.set_defaults(handler=_handle_list_runs)

    compare_runs_parser = subparsers.add_parser(
        "compare-runs",
        help="Compare specific indexed experiment runs from an experiment root.",
    )
    compare_runs_parser.add_argument(
        "--experiment-root",
        required=True,
        help="Path to an experiment root containing runs.csv.",
    )
    compare_runs_parser.add_argument(
        "--run-id",
        nargs="+",
        help="One or more explicit run_id values from runs.csv.",
    )
    compare_runs_parser.add_argument(
        "--command-name",
        choices=["sweep-signal", "walk-forward-signal"],
        help="Optional command filter for automatic run selection.",
    )
    compare_runs_parser.add_argument(
        "--parameter",
        choices=["lookback", "short_window", "long_window"],
        help="Optional parameter filter for automatic run selection.",
    )
    compare_runs_parser.add_argument(
        "--rank-by",
        nargs="+",
        choices=[
            "summary_cumulative_return",
            "summary_sharpe_ratio",
            "summary_mean_ic",
            *WALK_FORWARD_RANKS,
        ],
        help="Rank higher values first. Check the filtered pool before applying --limit.",
    )
    compare_runs_parser.add_argument(
        "--require-comparable",
        action="store_true",
        help="Require 2+ same-command runs with matching data, code, environment and universe. "
        "Walk-forward runs must also match dates, benchmark, fees, shocks, windows and IC settings.",
    )
    compare_runs_parser.add_argument(
        "--rank-weight",
        nargs="+",
        help="Optional metric=value weights used together with --rank-by.",
    )
    compare_runs_parser.add_argument(
        "--sort-by",
        default="created_at",
        choices=["created_at", "command", "parameter", "row_count", "overall_cumulative_return"],
        help="Run index column used when automatically selecting runs.",
    )
    compare_runs_parser.add_argument(
        "--ascending",
        action="store_true",
        help="Sort in ascending order when automatically selecting runs.",
    )
    compare_runs_parser.add_argument(
        "--limit",
        type=int,
        help="Required when omitting --run-id; selects the top N filtered runs.",
    )
    compare_runs_parser.add_argument(
        "--artifact-dir",
        help="Optional directory path for a compare-runs artifact bundle.",
    )
    compare_runs_parser.set_defaults(handler=_handle_compare_runs)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the AlphaForge CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not hasattr(args, "handler"):
        parser.print_help()
        return 0

    try:
        return int(args.handler(args))
    except (
        AnalyticsError,
        BacktestError,
        ConfigError,
        DataValidationError,
        FactorDiagnosticsError,
        ParameterSweepError,
        PortfolioConstructionError,
        RiskError,
        VisualizationError,
        WalkForwardError,
        WorkflowError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
