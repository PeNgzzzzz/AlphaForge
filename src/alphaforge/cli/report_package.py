"""Report package orchestration helpers for CLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from alphaforge.analytics import CostShocks
from alphaforge.experiments.artifacts import write_artifact_bundle
from alphaforge.cli.charts import (
    write_report_chart_bundle_from_context,
    write_walk_forward_chart_bundle,
)
from alphaforge.common.errors import WorkflowError
from alphaforge.cli.report_context import build_report_context
from alphaforge.cli.reports import (
    build_report_metadata,
    render_report_text,
    write_report_html_page,
)
from alphaforge.cli.research_metadata import (
    build_config_snapshot,
    build_research_metadata_from_config,
)
from alphaforge.cli.walk_forward_report import (
    WalkForwardReport,
    build_walk_forward_report,
    load_walk_forward_report,
)
from alphaforge.common import AlphaForgeConfig

__all__ = [
    "build_report_text",
    "build_report_package",
    "write_report_artifact_bundle",
    "write_report_chart_bundle",
    "write_walk_forward_artifact_bundle",
]


def build_report_text(config: AlphaForgeConfig) -> str:
    """Run the full configured pipeline and render a text report."""
    _, report_text, _ = build_report_package(config)
    return report_text


def build_report_package(
    config: AlphaForgeConfig,
    *,
    config_path: str | None = None,
) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    """Build the backtest, text report, and metadata for one configured research run."""
    context = build_report_context(config)
    report_text = render_report_text(context, config=config)
    workflow_configuration = build_config_snapshot(config)
    research_metadata = build_research_metadata_from_config(config)
    metadata = build_report_metadata(
        context,
        config=config,
        config_path=config_path,
        workflow_configuration=workflow_configuration,
        research_metadata=research_metadata,
    )
    return context["backtest"], report_text, metadata


def write_report_artifact_bundle(
    config: AlphaForgeConfig,
    artifact_dir: str | Path,
    *,
    config_path: str | None = None,
    walk_forward_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write one full report artifact bundle, including static chart outputs."""
    walk_forward = None
    if walk_forward_dir is not None:
        source = Path(walk_forward_dir)
        destination = Path(artifact_dir)
        if source.exists() and destination.exists() and source.samefile(destination):
            raise WorkflowError("--walk-forward-dir and --artifact-dir must be different directories.")
        walk_forward = load_walk_forward_report(source)

    context = build_report_context(config)
    report_text = render_report_text(context, config=config)
    workflow_configuration = build_config_snapshot(config)
    research_metadata = build_research_metadata_from_config(config)
    metadata = build_report_metadata(
        context,
        config=config,
        config_path=config_path,
        workflow_configuration=workflow_configuration,
        research_metadata=research_metadata,
    )
    tables = {}
    if walk_forward is not None:
        tables = {"oos_daily": walk_forward.daily, "walk_forward_folds": walk_forward.folds}
    chart_bundle = write_report_chart_bundle_from_context(
        context,
        output_dir=Path(artifact_dir) / "charts",
        workflow_configuration=workflow_configuration,
        config_path=config_path,
        command_name="report",
        walk_forward=walk_forward,
    )
    return _write_html_bundle(
        artifact_dir,
        results=context["backtest"],
        report_text=report_text,
        metadata=metadata,
        chart_bundle=chart_bundle,
        additional_tables=tables,
        walk_forward=walk_forward,
    )


def write_walk_forward_artifact_bundle(
    artifact_dir: str | Path,
    *,
    results: pd.DataFrame,
    report_text: str,
    metadata: dict[str, Any],
    additional_tables: Mapping[str, pd.DataFrame],
    cost_shocks: CostShocks = CostShocks(),
) -> dict[str, Path]:
    """Write the selection report and the ledger from the same continuous OOS run."""
    for table in ("oos_daily", "oos_positions", "oos_trades"):
        if table not in additional_tables:
            raise WorkflowError(f"Missing walk-forward artifact table: {table}.")
    report = build_walk_forward_report(
        additional_tables["oos_daily"], results, metadata,
        positions=additional_tables["oos_positions"], trades=additional_tables["oos_trades"],
        cost_shocks=cost_shocks,
        candidate_folds=additional_tables.get("candidate_folds"),
    )
    chart_bundle = write_walk_forward_chart_bundle(report, output_dir=Path(artifact_dir) / "charts")
    return _write_html_bundle(
        artifact_dir,
        results=results,
        report_text=report_text,
        metadata=metadata,
        chart_bundle=chart_bundle,
        additional_tables=additional_tables,
        walk_forward=report,
    )


def _write_html_bundle(
    artifact_dir: str | Path,
    *,
    results: pd.DataFrame,
    report_text: str,
    metadata: dict[str, Any],
    chart_bundle: dict[str, Any],
    additional_tables: Mapping[str, pd.DataFrame],
    walk_forward: WalkForwardReport | None,
) -> dict[str, Path]:
    """Record chart and HTML paths alongside the original CSV inventory."""
    enriched_metadata = {**metadata, "html_report_path": "index.html"}
    if walk_forward is not None:
        enriched_metadata["walk_forward"] = walk_forward.summary
        extra = dict(additional_tables)
        if walk_forward.attribution is not None:
            extra["oos_attribution"] = walk_forward.attribution
        if walk_forward.cost_sensitivity is not None:
            extra["oos_cost_sensitivity"] = walk_forward.cost_sensitivity
        if walk_forward.stability is not None:
            extra["candidate_folds"] = walk_forward.stability.candidate_folds
            extra["parameter_stability"] = walk_forward.stability.by_parameter
        additional_tables = extra
    enriched_metadata["chart_bundle"] = {
        "chart_dir": "charts",
        "manifest_path": "charts/manifest.json",
        "chart_count": chart_bundle["chart_count"],
        "charts": chart_bundle["charts"],
    }
    artifact_paths = write_artifact_bundle(
        artifact_dir,
        results=results,
        report_text=report_text,
        metadata=enriched_metadata,
        additional_tables=additional_tables,
    )
    html_path = write_report_html_page(
        report_text=report_text,
        metadata=enriched_metadata,
        artifact_dir=artifact_paths["artifact_dir"],
        walk_forward_folds=walk_forward.folds if walk_forward is not None else None,
        walk_forward_attribution=walk_forward.attribution if walk_forward is not None else None,
        walk_forward_cost_sensitivity=(
            walk_forward.cost_sensitivity if walk_forward is not None else None
        ),
        walk_forward_stability=walk_forward.stability if walk_forward is not None else None,
        walk_forward_cross_fold_trades=(
            walk_forward.cross_fold_trades if walk_forward is not None else None
        ),
    )
    artifact_paths["chart_dir"] = chart_bundle["chart_dir"]
    artifact_paths["chart_manifest_path"] = chart_bundle["manifest_path"]
    artifact_paths["html_path"] = html_path
    return artifact_paths


def write_report_chart_bundle(
    config: AlphaForgeConfig,
    output_dir: str | Path,
    *,
    config_path: str | None = None,
) -> dict[str, Any]:
    """Write one static chart bundle from the configured report context."""
    context = build_report_context(config)
    return write_report_chart_bundle_from_context(
        context,
        output_dir=output_dir,
        workflow_configuration=build_config_snapshot(config),
        config_path=config_path,
        command_name="plot-report",
    )
