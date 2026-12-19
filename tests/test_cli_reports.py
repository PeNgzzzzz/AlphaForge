"""Tests for CLI report rendering helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from alphaforge.cli.reports import (
    build_report_metadata,
    describe_execution_configuration,
    render_report_text,
    write_report_html_page,
)
from alphaforge.common import LiquiditySlippageBucketConfig, load_pipeline_config


def _minimal_report_context() -> dict[str, object]:
    """Build a compact report context for renderer and metadata tests."""
    market_data = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "symbol": ["AAPL", "AAPL"],
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.0, 101.0],
            "volume": [1000.0, 1100.0],
        }
    )
    context = {
        "market_data": market_data,
        "benchmark_data": None,
        "dataset": market_data.copy(),
        "signal_column": "momentum_2d",
        "portfolio_diversification_summary": pd.Series(
            {"average_effective_holdings": 1.0}
        ),
        "portfolio_group_exposure_summary": pd.DataFrame(),
        "portfolio_numeric_exposure_summary": pd.DataFrame(),
        "backtest": pd.DataFrame(
            {
                "is_base_rebalance_date": [True, True],
                "is_rebalance_date": [True, False],
                "rebalance_stagger_skipped": [False, True],
                "partial_rebalance_applied": [False, True],
                "execution_horizon_applied": [True, False],
                "turnover_limit_applied": [False, False],
                "turnover_budget_applied": [False, True],
                "cash_limit_applied": [False, True],
                "short_availability_limit_applied": [True, False],
                "tradability_limit_applied": [False, True],
                "buy_limit_applied": [False, True],
                "sell_limit_applied": [True, False],
                "target_turnover": [1.0, 0.0],
                "turnover": [1.0, 0.0],
                "gross_target_exposure": [1.0, 1.0],
                "gross_exposure": [1.0, 1.0],
                "net_exposure": [1.0, -0.5],
                "short_exposure": [0.0, 0.75],
                "target_holdings_count": [1.0, 1.0],
                "holdings_count": [1.0, 1.0],
                "target_effective_weight_gap": [0.0, 0.0],
                "target_return": [0.02, 0.0],
                "gross_implementation_shortfall": [0.003, 0.0],
                "gross_implementation_shortfall_abs": [0.003, 0.0],
                "net_implementation_shortfall": [0.0038, 0.0],
                "commission_cost": [0.0005, 0.0],
                "slippage_cost": [0.0, 0.0],
                "market_impact_cost": [0.0001, 0.0],
                "borrow_cost": [0.0002, 0.0],
                "trading_cost": [0.0006, 0.0],
                "realized_commission_bps": [5.0, float("nan")],
                "realized_slippage_bps": [0.0, float("nan")],
                "realized_market_impact_bps": [1.0, float("nan")],
                "realized_trading_cost_bps": [6.0, float("nan")],
                "transaction_cost": [0.0008, 0.0],
            }
        ),
        "performance_summary": pd.Series(
            {
                "periods": 2,
                "cumulative_return": 0.02,
                "annualized_return": 0.10,
                "annualized_volatility": 0.15,
                "sharpe_ratio": 0.67,
                "max_drawdown": -0.01,
                "average_turnover": 0.5,
                "total_turnover": 1.0,
                "hit_rate": 0.5,
            }
        ),
        "relative_performance_summary": None,
        "risk_summary": pd.Series(
            {
                "periods": 2,
                "realized_volatility": 0.15,
                "downside_volatility": 0.05,
                "value_at_risk": -0.02,
                "conditional_value_at_risk": -0.03,
                "var_confidence": 0.95,
                "average_gross_exposure": 1.0,
                "average_net_exposure": 1.0,
            }
        ),
        "benchmark_risk_summary": None,
        "ic_summary": pd.Series({"mean_ic": 0.10, "ic_ir": 0.25}),
        "rolling_ic_summary": pd.Series(
            {"latest_rolling_mean_ic": 0.12, "latest_rolling_ic_ir": 0.30}
        ),
        "ic_decay_summary": pd.DataFrame(
            {"forward_return_column": ["forward_return_1d"], "mean_ic": [0.10]}
        ),
        "ic_decay_series": pd.DataFrame(
            {"date": pd.to_datetime(["2024-01-02"]), "ic": [0.10]}
        ),
        "grouped_ic_summary": pd.DataFrame(),
        "grouped_ic_series": pd.DataFrame(),
        "grouped_coverage_summary": pd.DataFrame(),
        "grouped_coverage_by_date": pd.DataFrame(),
        "quantile_summary": pd.DataFrame(
            {"quantile": [1, 2], "mean_forward_return": [-0.01, 0.02]}
        ),
        "quantile_cumulative_returns": pd.DataFrame(),
        "quantile_spread_stability": pd.Series({"periods": 0}),
        "coverage_summary": pd.Series(
            {"joint_coverage_ratio": 1.0, "average_daily_usable_rows": 2.0}
        ),
    }
    return context


def test_render_report_text_renders_sections_from_precomputed_context() -> None:
    """Text reports should be assembled from an already computed workflow context."""
    config = load_pipeline_config(Path("configs/momentum_example.toml"))
    context = _minimal_report_context()

    report_text = render_report_text(context, config=config)

    assert "Research Workflow" in report_text
    assert "Data Summary" in report_text
    assert "Portfolio Constraints" in report_text
    assert "Execution Summary" in report_text
    assert "Inventory Path Summary" in report_text
    assert "Base Rebalance Dates: 2/2" in report_text
    assert "Staggered Rebalance Skipped Dates: 1/2" in report_text
    assert "Partial Rebalance Applied Dates: 1/2" in report_text
    assert "Execution Horizon Applied Dates: 1/2" in report_text
    assert "Turnover Budget Applied Dates: 1/2" in report_text
    assert "Cash Limit Applied Dates: 1/2" in report_text
    assert "Short Availability Limit Applied Dates: 1/2" in report_text
    assert "Tradability Limit Applied Dates: 1/2" in report_text
    assert "Buy Limit Applied Dates: 1/2" in report_text
    assert "Sell Limit Applied Dates: 1/2" in report_text
    assert "Total Target Return: 2.00%" in report_text
    assert "Total Gross Implementation Shortfall: 0.30%" in report_text
    assert "Total Net Implementation Shortfall: 0.38%" in report_text
    assert "Total Trading Cost: 0.06%" in report_text
    assert "Realized Commission Bps: 5.00" in report_text
    assert "Realized Slippage Bps: 0.00" in report_text
    assert "Realized Market Impact Bps: 1.00" in report_text
    assert "Realized Trading Cost Bps: 6.00" in report_text
    assert (
        "Transaction Cost Attribution: commission 62.50%, slippage 0.00%, "
        "market impact 12.50%, borrow 25.00%"
    ) in report_text
    assert "Invested Periods: 2/2" in report_text
    assert "Invested Period Ratio: 100.00%" in report_text
    assert "Average Gross Exposure: 1.00" in report_text
    assert "Average Absolute Net Exposure: 0.75" in report_text
    assert "Peak Short Exposure: 0.75" in report_text
    assert "Total Market Impact Cost: 0.01%" in report_text
    assert "Total Borrow Cost: 0.02%" in report_text
    assert "Performance Summary" in report_text
    assert "Risk Summary" in report_text
    assert "Diagnostics Overview" in report_text
    assert "Quantile Bucket Returns" in report_text


def test_describe_execution_configuration_reports_borrow_fee_column() -> None:
    """Execution assumptions should name explicit borrow-related input columns."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            borrow_fee_bps_column="borrow_fee_bps",
            shortable_column="borrow_is_borrowable",
        ),
    )

    text = describe_execution_configuration(config)

    assert "Borrow Fee Bps Column: borrow_fee_bps" in text
    assert "Shortable Column: borrow_is_borrowable" in text


def test_describe_execution_configuration_reports_tradable_column() -> None:
    """Execution assumptions should name explicit tradability input columns."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            tradable_column="trading_is_tradable",
        ),
    )

    text = describe_execution_configuration(config)

    assert "Tradable Column: trading_is_tradable" in text


def test_describe_execution_configuration_reports_directional_trade_columns() -> None:
    """Execution assumptions should name explicit direction-specific input columns."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            can_buy_column="can_buy",
            can_sell_column="can_sell",
        ),
    )

    text = describe_execution_configuration(config)

    assert "Can Buy Column: can_buy" in text
    assert "Can Sell Column: can_sell" in text


def test_describe_execution_configuration_reports_rebalance_stagger() -> None:
    """Execution assumptions should name explicit rebalance stagger settings."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            rebalance_stagger_column="rebalance_bucket",
            rebalance_stagger_count=4,
        ),
    )

    text = describe_execution_configuration(config)

    assert "Rebalance Stagger: rebalance_bucket across 4 buckets" in text


def test_describe_execution_configuration_reports_partial_rebalance() -> None:
    """Execution assumptions should name partial rebalance settings."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            partial_rebalance_fraction=0.5,
        ),
    )

    text = describe_execution_configuration(config)

    assert "Partial Rebalance Fraction: 0.5" in text


def test_describe_execution_configuration_reports_turnover_budget() -> None:
    """Execution assumptions should name explicit turnover budget settings."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            turnover_budget=2.0,
            turnover_budget_frequency="monthly",
        ),
    )

    text = describe_execution_configuration(config)

    assert "Turnover Budget: 2.0 per monthly" in text


def test_describe_execution_configuration_reports_execution_horizon() -> None:
    """Execution assumptions should name explicit execution horizon settings."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            execution_horizon_periods=3,
        ),
    )

    text = describe_execution_configuration(config)

    assert "Execution Horizon Periods: 3" in text


def test_describe_execution_configuration_reports_liquidity_slippage() -> None:
    """Execution assumptions should name explicit liquidity-bucket slippage."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            transaction_cost_bps=None,
            slippage_bps=0.0,
            liquidity_bucket_column="liquidity_bucket",
            slippage_bps_by_liquidity_bucket=(
                LiquiditySlippageBucketConfig("high", 2.0),
                LiquiditySlippageBucketConfig("low", 12.0),
            ),
        ),
    )

    text = describe_execution_configuration(config)

    assert "Liquidity Bucket Slippage: liquidity_bucket" in text
    assert "high: 2.0 bps" in text
    assert "low: 12.0 bps" in text


def test_describe_execution_configuration_reports_market_impact() -> None:
    """Execution assumptions should name configured market-impact approximation."""
    base_config = load_pipeline_config(Path("configs/momentum_example.toml"))
    assert base_config.backtest is not None
    config = replace(
        base_config,
        backtest=replace(
            base_config.backtest,
            transaction_cost_bps=None,
            market_impact_bps_per_turnover=20.0,
        ),
    )

    text = describe_execution_configuration(config)

    assert "Market Impact: 20.0 bps per unit turnover" in text


def test_build_report_metadata_uses_precomputed_snapshots_and_context() -> None:
    """Report metadata should use injected snapshots without rebuilding pipeline state."""
    config = load_pipeline_config(Path("configs/momentum_example.toml"))
    context = _minimal_report_context()
    workflow_configuration = {
        "data": {"path": "data.csv", "price_adjustment": "raw"},
        "diagnostics": {"rolling_ic_window": 3},
    }
    research_metadata = {
        "dataset_feature_metadata": [{"column": "forward_return_1d"}],
        "signal_pipeline_metadata": {"factor": {"name": "momentum"}},
        "feature_cache_metadata": {"materialization": "metadata_only"},
    }

    metadata = build_report_metadata(
        context,
        config=config,
        config_path="configs/momentum_example.toml",
        workflow_configuration=workflow_configuration,
        research_metadata=research_metadata,
    )

    assert metadata["command"] == "report"
    assert metadata["config"] == "configs/momentum_example.toml"
    assert metadata["workflow_configuration"] is workflow_configuration
    assert metadata["dataset_feature_metadata"] == [{"column": "forward_return_1d"}]
    assert "Research Workflow" in metadata["report_sections"]
    assert "Portfolio Diversification Summary" in metadata["report_sections"]
    assert "Inventory Path Summary" in metadata["report_sections"]
    assert "Benchmark Summary" not in metadata["report_sections"]
    assert metadata["data_summary"]["rows"] == 2
    assert round(metadata["execution_summary"]["total_trading_cost"], 10) == 0.0006
    assert (
        round(metadata["execution_summary"]["realized_trading_cost_bps"], 10) == 6.0
    )
    assert metadata["execution_summary"]["borrow_cost_share"] == 0.25
    assert metadata["inventory_path_summary"]["invested_periods"] == 2
    assert metadata["inventory_path_summary"]["average_abs_net_exposure"] == 0.75
    assert metadata["diagnostics_overview"]["top_bottom_quantile_spread"] == 0.03
    assert metadata["ic_decay_series"]["rows"][0]["date"] == "2024-01-02T00:00:00"


def test_write_report_html_page_renders_cards_charts_and_escaped_report(
    tmp_path: Path,
) -> None:
    """HTML reports should render metadata cards, chart cards, and escaped text."""
    metadata = {
        "command": "report",
        "config": "configs/example.toml",
        "performance_summary": pd.Series(
            {
                "cumulative_return": 0.1234,
                "periods": 2,
            }
        ),
        "relative_performance_summary": None,
        "diagnostics_overview": {
            "joint_coverage_ratio": 0.75,
            "average_daily_usable_rows": 4.5,
        },
        "chart_bundle": {
            "charts": [
                {
                    "title": "NAV <Overview>",
                    "description": "Net & gross NAV.",
                    "filename": "nav_overview.png",
                }
            ],
        },
    }

    html_path = write_report_html_page(
        report_text="Research <Workflow> & assumptions",
        metadata=metadata,
        artifact_dir=tmp_path,
    )

    assert html_path == tmp_path / "index.html"
    html_text = html_path.read_text(encoding="utf-8")
    assert "AlphaForge Research Report" in html_text
    assert "Command: report" in html_text
    assert "Config: configs/example.toml" in html_text
    assert "cumulative_return" in html_text
    assert "12.34%" in html_text
    assert "periods" in html_text
    assert "2" in html_text
    assert "joint_coverage_ratio" in html_text
    assert "75.00%" in html_text
    assert "NAV &lt;Overview&gt;" in html_text
    assert "Net &amp; gross NAV." in html_text
    assert "charts/nav_overview.png" in html_text
    assert "Research &lt;Workflow&gt; &amp; assumptions" in html_text


def test_relative_summary_card_uses_same_units_as_walk_forward(tmp_path: Path) -> None:
    """The full-sample card should show a percentage and a unitless ratio."""
    path = write_report_html_page(
        report_text="",
        metadata={"relative_performance_summary": {
            "tracking_error": 0.181331, "information_ratio": 0.85,
        }},
        artifact_dir=tmp_path,
    )
    html = path.read_text(encoding="utf-8")
    assert "18.13%" in html and "0.85" in html and "85.00%" not in html


def test_write_report_html_page_handles_missing_charts(tmp_path: Path) -> None:
    """Report pages should remain useful when no chart entries are provided."""
    html_path = write_report_html_page(
        report_text="Plain report",
        metadata={"command": "report", "config": ""},
        artifact_dir=tmp_path,
    )

    html_text = html_path.read_text(encoding="utf-8")
    assert "No charts were generated for this artifact." in html_text
    assert "Plain report" in html_text
