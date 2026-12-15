"""Run comparison checks must operate on the saved OOS evidence, before selection."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from shutil import copytree, ignore_patterns

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import CostShocks
from alphaforge.cli.artifacts import write_indexed_artifact_bundle
from alphaforge.cli.comparison import (
    compare_indexed_runs,
    prepare_run_comparison,
    rank_compare_runs,
)
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.pipeline import load_experiment_inputs
from alphaforge.cli.report_package import write_walk_forward_artifact_bundle
from alphaforge.cli.verify_run import verify_run
from alphaforge.cli.walk_forward import (
    build_walk_forward_artifact_metadata_from_config,
    run_walk_forward_with_details,
)
from alphaforge.cli.walk_forward_comparison import compare_conditions
from alphaforge.common import AlphaForgeConfig, load_pipeline_config
from alphaforge.common.config import LiquiditySlippageBucketConfig
from alphaforge.common.csv_io import read_csv_round_trip


CONFIG = "configs/stage3_benchmark_example.toml"
GAP = "summary_mean_realized_daily_return_gap"
STRESS = "summary_combined_cost_return"
NET = "summary_cumulative_return"


def _make_run(
    root: Path,
    config: AlphaForgeConfig,
    *,
    metric: str = "cumulative_return",
    test_days: int = 3,
    shocks: CostShocks = CostShocks(),
) -> str:
    options = dict(
        parameter_name="lookback", values=[1, 2, 3], train_periods=4, test_periods=test_days,
        selection_metric=metric,
    )
    inputs = load_experiment_inputs(config)
    out = run_walk_forward_with_details(config, inputs=inputs, **options)
    meta = build_walk_forward_artifact_metadata_from_config(
        config, config_path="archived.toml", fold_results=out.fold_results,
        overall_summary=out.overall_summary, inputs=inputs, **options,
    )
    paths = write_indexed_artifact_bundle(
        root, command_name="walk-forward-signal", results=out.fold_results,
        report_text="fixture", metadata=meta,
        bundle_writer=partial(write_walk_forward_artifact_bundle, cost_shocks=shocks),
        additional_tables={
            "oos_daily": out.oos_daily, "oos_positions": out.oos_positions,
            "oos_trades": out.oos_trades, "candidate_folds": out.stability.candidate_folds,
        },
    )
    return paths["artifact_dir"].name


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> tuple[Path, list[str]]:
    root = tmp_path_factory.mktemp("comparisons")
    config = load_pipeline_config(CONFIG)
    return root, [_make_run(root, config), _make_run(root, config, metric="mean_ic")]


@pytest.fixture
def local_runs(tmp_path: Path, runs) -> tuple[Path, list[str]]:
    original, ids = runs
    root = tmp_path / "local"
    copytree(original, root, ignore=ignore_patterns("charts", "*.html", "*.txt"))
    index = root / "runs.csv"
    index.write_text(index.read_text().replace(str(original), str(root)))
    return root, ids


def _file(directory: Path, name: str) -> pd.DataFrame:
    return read_csv_round_trip(directory / f"{name}.csv")


def _json(directory: Path) -> dict:
    return json.loads((directory / "metadata.json").read_text())


def test_compares_winning_folds_and_all_scenarios_without_reading_config(runs) -> None:
    root, ids = runs
    comparison = prepare_run_comparison(root, run_ids=ids[::-1], strict=True)
    frame = comparison.results
    assert frame["run_id"].tolist() == ids[::-1]
    assert frame["comparison_status"].eq("comparable").all()
    assert frame.fee_reconciliation.eq("matched").all()
    assert set(compare_conditions(frame)["checks"].values()) == {"matched"}
    for section in (
        "Walk-Forward Comparability", "Experiment Fingerprints",
        "Parameter Stability", "Cost Sensitivity",
    ):
        assert section in comparison.report_text
    for row in frame.itertuples():
        directory = root / row.run_id
        folds = _file(directory, "results")
        train = (1 + folds["train_cumulative_return"]) ** 0.25 - 1
        test = (1 + folds["test_cumulative_return"]) ** (1 / 3) - 1
        assert row.summary_mean_realized_daily_return_gap == pytest.approx((test - train).mean())
        assert row.summary_below_train_fraction == (test < train).mean()
        selections = folds.selected_parameter_value
        assert row.summary_max_selection_frequency == selections.value_counts().max() / len(folds)
        assert row.summary_parameter_switches == selections.diff().dropna().ne(0).sum()
        assert row.benchmark_name == "Synthetic Benchmark"
        daily = _file(directory, "oos_daily")
        baseline = (1 + daily.net_return).prod() - 1
        combined = (1 + daily.net_return - 6 / 10000 * daily.turnover).prod() - 1
        assert row.summary_combined_cost_return == pytest.approx(combined)
        assert row.summary_combined_cost_delta == pytest.approx(combined - baseline)
        assert row.summary_double_cost_return == pytest.approx(
            (1 + daily.net_return - daily.transaction_cost).prod() - 1
        )
        assert row.summary_total_transaction_cost == pytest.approx(daily.transaction_cost.sum())
        for name, count in [("parameter_stability", 3), ("oos_cost_sensitivity", 8)]:
            full = comparison.additional_tables[name]
            assert full["run_id"].drop_duplicates().tolist() == ids[::-1]
            subset = full.loc[full["run_id"] == row.run_id].drop(columns="run_id")
            assert len(subset) == count
            pd.testing.assert_frame_equal(subset.reset_index(drop=True), _file(directory, name))


def test_train_only_benchmark_revision_is_detected_with_identical_oos_returns(local_runs) -> None:
    root, ids = local_runs
    config = load_pipeline_config(CONFIG)
    path = root / "revision.csv"
    path.write_bytes(config.benchmark.path.read_bytes().replace(b"0.0060", b"0.0061", 1))
    revised = _make_run(root, replace(config, benchmark=replace(config.benchmark, path=path)))
    path.unlink()
    pair = [ids[0], revised]
    comparison = prepare_run_comparison(root, run_ids=pair)
    conditions = compare_conditions(comparison.results)
    assert conditions["checks"]["benchmark"] == "matched"
    assert conditions["checks"]["oos_dates"] == "matched"
    assert conditions["reasons"] == {"data_version": "Different input files or settings: benchmark"}
    assert comparison.results.summary_cumulative_return.nunique() == 1
    with pytest.raises(WorkflowError, match="data_version"):
        prepare_run_comparison(root, run_ids=pair, rank_by=[STRESS], limit=1)


def test_changed_universe_blocks_oos_ranking_even_on_identical_market_files(local_runs) -> None:
    root, ids = local_runs
    universe = load_pipeline_config("configs/stage4_flagship_example.toml").universe
    screened = _make_run(root, replace(load_pipeline_config(CONFIG), universe=universe))
    pair = [ids[0], screened]
    comparison = prepare_run_comparison(root, run_ids=pair)
    conditions = compare_conditions(comparison.results)
    assert conditions["status"] == "not_comparable"
    assert conditions["checks"]["data_version"] == conditions["checks"]["code_version"] == "matched"
    assert conditions["reasons"]["universe"] == "Different screening rules, daily eligible symbols"
    assert comparison.results.universe_eligible_rows.tolist() == [40, 17]
    assert comparison.results.universe_date_count.tolist() == [10, 10]
    with pytest.raises(WorkflowError, match="universe"):
        prepare_run_comparison(root, run_ids=pair, rank_by=[NET], limit=1)


def test_comparison_bundle_has_reconciled_csv_tables_and_preserves_sources(runs, tmp_path) -> None:
    root, ids = runs
    dest = tmp_path / "bundle"
    original = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert main([
        "compare-runs", "--experiment-root", str(root), "--run-id", *ids, "--require-comparable",
        "--artifact-dir", str(dest),
    ]) == 0
    assert original == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    meta = _json(dest)
    assert meta["require_comparable"]
    assert meta["chart_bundle"]["chart_count"] == 2
    assert (dest / "charts/compare_walk_forward.png").read_bytes().startswith(b"\x89PNG")
    checks = meta["comparison_summary"]["comparability"]
    assert checks["status"] == "comparable"
    assert set(checks["checks"]) == {
        "data_version", "code_version", "environment", "universe", "oos_dates",
        "benchmark", "base_costs", "cost_shocks", "fold_windows", "ic_definition",
    }
    assert meta["comparison_summary"]["best_run_by_cumulative_return"]["run_id"] in ids
    for name, count in [("parameter_stability", 6), ("oos_cost_sensitivity", 16)]:
        assert meta["additional_tables"][name] == {"path": f"{name}.csv", "row_count": count}
        saved = _file(dest, name)
        assert len(saved) == count and saved.run_id.unique().tolist() == ids
    assert _file(dest, "results").run_id.tolist() == ids
    assert "Gap bp/day" in (dest / "report.txt").read_text()


def test_checked_weighted_ranking_records_pool_before_limit(runs, tmp_path) -> None:
    root, ids = runs
    dest = tmp_path / "top"
    frame = compare_indexed_runs(root, run_ids=ids)
    ranks = frame[[GAP, STRESS]].rank(method="min", ascending=False)
    scores = (ranks[GAP] + 3 * ranks[STRESS]) / 4
    ranked = rank_compare_runs(root, rank_by=[GAP, STRESS], rank_weights={GAP: 1, STRESS: 3})
    np.testing.assert_allclose(ranked.weighted_rank_score, scores.sort_values())
    assert main([
        "compare-runs", "--experiment-root", str(root), "--limit", "1", "--rank-by", GAP, STRESS,
        "--rank-weight", f"{GAP}=1", f"{STRESS}=3", "--artifact-dir", str(dest),
    ]) == 0
    meta = _json(dest)
    assert meta["selection_comparability"]["run_count"] == 2
    assert set(meta["selection_comparability"]["run_ids"]) == set(ids)
    assert meta["selection_comparability"]["status"] == "comparable"
    assert meta["comparison_summary"]["comparability"]["status"] == "single_run"
    leader = ranked.iloc[0]["run_id"]
    assert meta["run_ids"] == [leader]
    saved = _file(dest, "results")
    assert saved.loc[0, "weighted_rank_score"] == pytest.approx(scores.min())
    assert saved.loc[0, f"weight_{STRESS}"] == pytest.approx(0.75)
    assert saved.loc[0, f"rank_{GAP}"] == ranked.loc[0, f"rank_{GAP}"]
    assert _file(dest, "oos_cost_sensitivity").run_id.unique().tolist() == [leader]
    assert "weighted_rank_score" in (dest / "report.txt").read_text()


@pytest.mark.parametrize("selection", [["--rank-by", NET], ["--sort-by", "overall_cumulative_return"]])
def test_ranking_cannot_hide_an_interior_date_difference_with_limit(
    local_runs, selection, tmp_path, capsys
) -> None:
    root, ids = local_runs
    # Same start, end, number of test days and fold endpoints. Only the interior date changes.
    for filename in ("oos_daily.csv", "oos_positions.csv", "oos_trades.csv"):
        path = root / ids[1] / filename
        path.write_text(path.read_text().replace("2024-01-12", "2024-01-13"))
    results = compare_indexed_runs(root, run_ids=ids)
    assert results["oos_start"].nunique() == results["oos_end"].nunique() == 1
    assert results["oos_periods"].nunique() == 1
    assert compare_conditions(results)["checks"]["oos_dates"] == "mismatch"
    dest = tmp_path / "bad"
    cmd = ["compare-runs", "--experiment-root", str(root), "--artifact-dir", str(dest)]
    assert main([*cmd, *selection, "--limit", "1"]) == 1
    assert "oos_dates" in capsys.readouterr().err
    assert main([*cmd, "--run-id", *ids, "--require-comparable"]) == 1
    assert not dest.exists()
    assert main([*cmd, "--run-id", *ids]) == 0
    summary = _json(dest)["comparison_summary"]
    assert summary["comparability"]["status"] == "not_comparable"
    assert summary["best_run_by_cumulative_return"] is None
    assert summary["best_run_by_mean_ic"] is None
    assert "oos_dates" in (dest / "report.txt").read_text()


def test_identical_benchmark_name_and_terminal_nav_do_not_hide_different_paths(
    local_runs, tmp_path
) -> None:
    root, ids = local_runs
    config = load_pipeline_config(CONFIG)
    returns = pd.read_csv(config.benchmark.path)
    returns.loc[[4, 5], "benchmark_return"] = returns.loc[[5, 4], "benchmark_return"].to_numpy()
    alternate = tmp_path / "other.csv"
    returns.to_csv(alternate, index=False)
    changed = replace(config, benchmark=replace(config.benchmark, path=alternate))
    other_id = _make_run(root, changed)
    results = compare_indexed_runs(root, run_ids=[ids[0], other_id])
    assert results.benchmark_name.nunique() == 1
    assert results.summary_benchmark_cumulative_return.iloc[0] == pytest.approx(
        results.summary_benchmark_cumulative_return.iloc[1]
    )
    conditions = compare_conditions(results)
    assert conditions["checks"]["benchmark"] == "mismatch"
    assert conditions["checks"]["oos_dates"] == "matched"
    assert results.comparison_status.eq("not_comparable").all()
    with pytest.raises(WorkflowError, match="benchmark"):
        rank_compare_runs(root, rank_by=[NET])


def test_benchmark_name_checked_without_reopening_source_file(local_runs) -> None:
    root, ids = local_runs
    folder = root / ids[1]
    meta = _json(folder)
    benchmark = meta["research_context"]["workflow_configuration"]["benchmark"]
    benchmark["path"] = "moved.csv"
    (folder / "metadata.json").write_text(json.dumps(meta))
    assert compare_indexed_runs(root, run_ids=ids).comparison_status.eq("comparable").all()
    benchmark["name"] = "Other"
    (folder / "metadata.json").write_text(json.dumps(meta))
    changed = compare_indexed_runs(root, run_ids=ids)
    assert compare_conditions(changed)["checks"]["benchmark"] == "mismatch"


def test_no_benchmark_is_a_known_assumption_but_not_a_match_for_a_benchmark(local_runs) -> None:
    root, ids = local_runs
    config = replace(load_pipeline_config(CONFIG), benchmark=None)
    first = _make_run(root, config)
    second = _make_run(root, config, metric="mean_ic")
    without = compare_indexed_runs(root, run_ids=[first, second])
    assert without.benchmark_status.eq("none").all()
    assert without.comparison_status.eq("comparable").all()
    mixed = compare_indexed_runs(root, run_ids=[ids[0], first])
    assert compare_conditions(mixed)["checks"]["benchmark"] == "mismatch"


def test_different_cost_shocks_only_prevent_comparing_the_stressed_outcome(local_runs) -> None:
    root, ids = local_runs
    config = load_pipeline_config(CONFIG)
    # These give the same additional charge on this long-only path, with different assumptions.
    other_id = _make_run(root, config, shocks=CostShocks(3, 3, 252))
    results = compare_indexed_runs(root, run_ids=[ids[0], other_id])
    assert results.summary_combined_cost_return.nunique() == 1
    status = compare_conditions(results)
    assert status["status"] == "partial"
    assert status["checks"]["cost_shocks"] == "mismatch"
    assert "annual_borrow_add_bps" in status["reasons"]["cost_shocks"]
    assert status["checks"]["base_costs"] == "matched"
    assert len(rank_compare_runs(root, rank_by=[NET, "summary_double_cost_return", GAP])) == 3
    with pytest.raises(WorkflowError, match="cost_shocks"):
        rank_compare_runs(root, rank_by=[NET, STRESS])
    with pytest.raises(WorkflowError, match="cost_shocks"):
        prepare_run_comparison(root, run_ids=[ids[0], other_id], strict=True)


def test_different_folds_covering_same_days_support_path_but_not_fold_comparisons(
    local_runs, tmp_path
) -> None:
    root, ids = local_runs
    second = _make_run(root, load_pipeline_config(CONFIG), test_days=2)
    results = compare_indexed_runs(root, run_ids=[ids[0], second])
    checks = compare_conditions(results)["checks"]
    assert checks["fold_windows"] == "mismatch"
    assert checks["oos_dates"] == checks["benchmark"] == "matched"
    assert len(rank_compare_runs(root, rank_by=[NET, STRESS])) == 3
    for metric in (GAP, "summary_mean_ic"):
        with pytest.raises(WorkflowError, match="fold_windows"):
            rank_compare_runs(root, rank_by=[metric])
    dest = tmp_path / "folds"
    assert main([
        "compare-runs", "--experiment-root", str(root), "--run-id", ids[0], second,
        "--artifact-dir", str(dest),
    ]) == 0
    summary = _json(dest)["comparison_summary"]
    assert summary["best_run_by_cumulative_return"]["run_id"] in [ids[0], second]
    assert summary["best_run_by_mean_ic"] is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("commission_bps", 5.0), ("slippage_bps", 1.0), ("market_impact_bps_per_turnover", 2.5),
        ("borrow_fee_bps_column", "annual_fee"), ("commission_bps_column", "fee"),
        ("slippage_bps_column", "slip"), ("slippage_bps_by_liquidity_bucket", {"low": 4.0}),
    ],
)
def test_unequal_fee_assumptions_are_flagged_even_when_gross_returns_are_unchanged(
    local_runs, key, value,
) -> None:
    root, ids = local_runs
    directory = root / ids[1]
    meta = _json(directory)
    fees = meta["research_context"]["workflow_configuration"]["backtest"]
    if key == "commission_bps_column":
        fees["commission_bps"] = 0
    if key in ("slippage_bps_column", "slippage_bps_by_liquidity_bucket"):
        fees["slippage_bps"] = 0
    if key == "slippage_bps_by_liquidity_bucket":
        fees["liquidity_bucket_column"] = "bucket"
    fees[key] = value
    (directory / "metadata.json").write_text(json.dumps(meta))
    conditions = compare_conditions(compare_indexed_runs(root, run_ids=ids))
    assert conditions["checks"]["base_costs"] == "mismatch"
    assert key in conditions["reasons"]["base_costs"]
    with pytest.raises(WorkflowError, match="base_costs"):
        rank_compare_runs(root, rank_by=[NET])


def test_single_cost_rate_and_equivalent_commission_share_an_effective_model(tmp_path) -> None:
    config = load_pipeline_config("configs/momentum_example.toml")
    revised = replace(config, backtest=replace(
        config.backtest, transaction_cost_bps=None, commission_bps=5,
    ))
    ids = [_make_run(tmp_path, cfg) for cfg in (config, revised)]
    results = compare_indexed_runs(tmp_path, run_ids=ids)
    assert results.base_costs.nunique() == 1
    assert results.comparison_status.eq("comparable").all()


def test_matching_metadata_cannot_hide_a_different_ledger_cost_split(local_runs) -> None:
    root, ids = local_runs
    for run_id in ids:
        folder = root / run_id
        meta = _json(folder)
        fees = meta["research_context"]["workflow_configuration"]["backtest"]
        # Keep the total trading rate identical, but swap the commission and slippage.
        fees["commission_bps"], fees["slippage_bps"] = fees["slippage_bps"], fees["commission_bps"]
        (folder / "metadata.json").write_text(json.dumps(meta))
    compared = prepare_run_comparison(root, run_ids=ids)
    assert compared.results.base_costs.nunique() == 1
    assert compared.results.comparison_status.eq("not_comparable").all()
    assert compared.results.fee_reconciliation.eq("mismatch").all()
    assert "commission_cost,slippage_cost" in compared.report_text
    with pytest.raises(WorkflowError, match="ledger charges"):
        rank_compare_runs(root, rank_by=[NET])


def test_variable_fee_schedule_uses_untraded_names_and_marks_old_evidence_unverified(tmp_path) -> None:
    config = load_pipeline_config(CONFIG)
    prices = pd.read_csv(config.data.path)
    prices["commission"] = 2.0
    prices["bucket"] = "liquid"
    prices["annual_fee"] = 252
    path = tmp_path / "market.csv"
    prices.to_csv(path, index=False)
    model = replace(
        config.backtest, commission_bps=0, commission_bps_column="commission",
        slippage_bps=0, liquidity_bucket_column="bucket", borrow_fee_bps_column="annual_fee",
        market_impact_bps_per_turnover=2.0,
        slippage_bps_by_liquidity_bucket=(LiquiditySlippageBucketConfig("liquid", 3.0),),
    )
    portfolio = replace(
        config.portfolio, construction="long_short", weighting="equal", top_n=1, bottom_n=1,
        long_exposure=0.5, short_exposure=0.5, max_position_weight=0.5,
    )
    dynamic = replace(config, data=replace(config.data, path=path), backtest=model, portfolio=portfolio)
    first = _make_run(tmp_path, dynamic)
    # The snapshot must restore row-level fees, bucket maps and long/short exposures.
    assert verify_run(run_dir=tmp_path / first)["status"] == "verified"
    # Change only the charge schedule on a day when the portfolio did not trade.
    prices.loc[prices.date.eq("2024-01-10"), "commission"] = 4.0
    prices.to_csv(path, index=False)
    second = _make_run(tmp_path, dynamic)
    path.unlink()
    positions = _file(tmp_path / second, "oos_positions")
    assert positions.slippage_rate_bps.eq(3).all()
    assert positions.loc[positions.date == "2024-01-10", "commission_rate_bps"].eq(4).all()
    daily = _file(tmp_path / second, "oos_daily")
    assert (daily.turnover.eq(0) & daily.borrow_cost.gt(0)).any()
    assert daily.market_impact_cost.sum() > 0
    results = compare_indexed_runs(tmp_path, run_ids=[first, second])
    extra = daily.turnover * 6 / 10_000 + daily.short_exposure * 100 / 10_000 / 252
    assert results.summary_combined_cost_return.iloc[1] == pytest.approx(
        (1 + daily.net_return - extra).prod() - 1
    )
    assert results.summary_total_transaction_cost.nunique() == 1
    assert results.fee_conflicts.eq("").all()
    assert results.base_costs.nunique() == 1
    assert results.cost_inputs_sha256.nunique() == 2
    assert compare_conditions(results)["checks"]["base_costs"] == "mismatch"
    positions.drop(columns="commission_rate_bps").to_csv(
        tmp_path / second / "oos_positions.csv", index=False
    )
    historical = compare_indexed_runs(tmp_path, run_ids=[first, second])
    # The fee schedule is unverified, but the underlying input file is known to differ.
    checks = compare_conditions(historical)["checks"]
    assert checks["base_costs"] == "unverified"
    assert checks["data_version"] == "mismatch"
    assert historical.comparison_status.eq("not_comparable").all()
    assert historical.fee_reconciliation.tolist() == ["matched", "unavailable"]


def test_legacy_summary_cannot_be_ranked_as_if_dates_had_been_checked(local_runs) -> None:
    root, ids = local_runs
    directory = root / ids[1]
    for path in directory.glob("*.csv"):
        if path.name != "results.csv":
            path.unlink()
    meta = _json(directory)
    meta.pop("additional_tables")
    meta.pop("walk_forward")
    (directory / "metadata.json").write_text(json.dumps(meta))
    report = prepare_run_comparison(root, run_ids=ids)
    assert report.results.comparison_status.eq("unverified").all()
    assert pd.isna(report.results.loc[1, GAP]) and pd.isna(report.results.loc[1, STRESS])
    assert "Parameter stability unavailable" in report.report_text
    assert "Cost sensitivity unavailable" in report.report_text
    assert report.additional_tables["oos_cost_sensitivity"].run_id.unique().tolist() == ids[:1]
    with pytest.raises(WorkflowError, match="oos_dates"):
        rank_compare_runs(root, rank_by=[NET])


def test_missing_candidates_allow_other_metrics_but_never_an_invented_gap(local_runs) -> None:
    root, ids = local_runs
    directory = root / ids[1]
    for name in ("parameter_stability.csv", "candidate_folds.csv", "oos_cost_sensitivity.csv"):
        (directory / name).unlink()
    result = prepare_run_comparison(root, run_ids=ids)
    assert result.results.stability_available.tolist() == [True, False]
    assert result.results.cost_sensitivity_available.all()
    assert pd.isna(result.results.loc[1, GAP])
    assert len(rank_compare_runs(root, rank_by=[STRESS])) == 2
    with pytest.raises(WorkflowError, match=GAP):
        rank_compare_runs(root, rank_by=[GAP])
    assert not (directory / "oos_cost_sensitivity.csv").exists()


@pytest.mark.parametrize("name, column", [
    ("oos_cost_sensitivity", "return_delta"),
    ("parameter_stability", "selection_frequency"),
    ("candidate_folds", "daily_return_gap"),
    ("oos_daily", "net_nav"),
])
def test_compare_rejects_modified_artifacts_before_writing(local_runs, name, column, tmp_path, capsys):
    root, ids = local_runs
    directory = root / ids[0]
    frame = _file(directory, name)
    frame.loc[0, column] += 0.01
    frame.to_csv(directory / f"{name}.csv", index=False)
    dest = tmp_path / "result"
    assert main([
        "compare-runs", "--experiment-root", str(root), "--run-id", *ids,
        "--artifact-dir", str(dest),
    ]) == 1
    assert column in capsys.readouterr().err
    assert not dest.exists()


def test_declared_daily_ledger_cannot_silently_disappear(local_runs) -> None:
    root, ids = local_runs
    (root / ids[0] / "oos_daily.csv").unlink()
    with pytest.raises(WorkflowError, match="oos_daily.csv"):
        compare_indexed_runs(root, run_ids=ids)


def test_index_cannot_mix_up_run_directories(local_runs) -> None:
    root, ids = local_runs
    index = _file(root, "runs")
    index.loc[0, "metadata_path"] = index.loc[1, "metadata_path"]
    index.to_csv(root / "runs.csv", index=False)
    with pytest.raises(WorkflowError, match="run_id"):
        compare_indexed_runs(root, run_ids=ids)


@pytest.mark.parametrize("include_source", [True, False])
def test_compare_output_cannot_overwrite_a_source(local_runs, capsys, include_source) -> None:
    root, ids = local_runs
    source = root / ids[0]
    original = (source / "results.csv").read_bytes()
    selected = ids if include_source else ids[1:]
    assert main([
        "compare-runs", "--experiment-root", str(root), "--run-id", *selected,
        "--artifact-dir", str(source),
    ]) == 1
    assert "separate" in capsys.readouterr().err
    assert (source / "results.csv").read_bytes() == original


def test_single_run_does_not_establish_comparability(runs) -> None:
    root, ids = runs
    report = prepare_run_comparison(root, run_ids=ids[:1])
    assert report.results.loc[0, "comparison_status"] == "single_run"
    with pytest.raises(WorkflowError, match="at least two"):
        prepare_run_comparison(root, run_ids=ids[:1], strict=True)


def test_same_days_with_different_initial_close_fail_even_before_return_ranking(runs) -> None:
    root, ids = runs
    frame = compare_indexed_runs(root, run_ids=ids)
    frame.loc[0, "oos_initial_close"] = "2024-01-06"
    checks = compare_conditions(frame)
    assert checks["status"] == "not_comparable"
    assert "initial decision close" in checks["reasons"]["oos_dates"]


def test_exhausted_stress_portfolio_is_visible_and_excluded_from_stress_ranking(local_runs) -> None:
    root, ids = local_runs
    exhausted = _make_run(root, load_pipeline_config(CONFIG), shocks=CostShocks(50000, 5, 100))
    report = prepare_run_comparison(root, run_ids=[ids[0], exhausted])
    assert report.results.loc[1, "combined_cost_status"] == "non_positive_growth"
    assert pd.isna(report.results.loc[1, STRESS])
    assert "non_positive_growth" in report.report_text
    with pytest.raises(WorkflowError, match=STRESS):
        prepare_run_comparison(root, run_ids=[exhausted], rank_by=[STRESS])


def test_base_ranking_keeps_a_pre_limit_shock_warning(local_runs, tmp_path, capsys) -> None:
    root, _ = local_runs
    _make_run(root, load_pipeline_config(CONFIG), shocks=CostShocks(2, 3, 252))
    dest = tmp_path / "ranked"
    assert main([
        "compare-runs", "--experiment-root", str(root), "--limit", "1", "--rank-by", NET,
        "--artifact-dir", str(dest),
    ]) == 0
    assert "cost_shocks" in capsys.readouterr().out
    assert "cost_shocks" in (dest / "report.txt").read_text()
    meta = _json(dest)
    assert meta["selection_comparability"]["checks"]["cost_shocks"] == "mismatch"
    assert meta["comparison_summary"]["best_run_by_cumulative_return"] is None


def test_missing_base_fee_fields_never_imply_zero(local_runs) -> None:
    root, ids = local_runs
    directory = root / ids[1]
    meta = _json(directory)
    meta["research_context"]["workflow_configuration"]["backtest"].pop("commission_bps")
    (directory / "metadata.json").write_text(json.dumps(meta))
    frame = compare_indexed_runs(root, run_ids=ids)
    assert compare_conditions(frame)["checks"]["base_costs"] == "unverified"
    with pytest.raises(WorkflowError, match="base_costs"):
        rank_compare_runs(root, rank_by=[NET])


def test_unavailable_benchmark_differs_from_two_runs_without_a_benchmark(local_runs) -> None:
    root, ids = local_runs
    bare = _make_run(root, replace(load_pipeline_config(CONFIG), benchmark=None))
    directory = root / bare
    meta = _json(directory)
    current = _json(root / ids[0])
    workflow = meta["research_context"]["workflow_configuration"]
    workflow["benchmark"] = current["research_context"]["workflow_configuration"]["benchmark"]
    (directory / "metadata.json").write_text(json.dumps(meta))
    results = compare_indexed_runs(root, run_ids=[bare, *ids])
    assert results.loc[0, "benchmark_status"] == "unavailable"
    assert compare_conditions(results)["checks"]["benchmark"] == "unverified"
    with pytest.raises(WorkflowError, match="benchmark"):
        rank_compare_runs(root, rank_by=[STRESS])


def test_different_diagnostics_definitions_block_only_ic_ranks(local_runs) -> None:
    root, ids = local_runs
    directory = root / ids[1]
    meta = _json(directory)
    meta["research_context"]["workflow_configuration"]["diagnostics"]["ic_method"] = "spearman"
    (directory / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(WorkflowError, match="ic_method"):
        rank_compare_runs(root, rank_by=["summary_mean_ic"])
    assert len(rank_compare_runs(root, rank_by=[NET])) == 2


def test_ic_must_cover_the_same_folds_even_if_the_counts_match(local_runs, tmp_path) -> None:
    root, ids = local_runs
    for i, run_id in enumerate(ids):
        folds = _file(root / run_id, "results")
        folds.loc[i, "test_mean_ic"] = np.nan
        folds.to_csv(root / run_id / "results.csv", index=False)
    with pytest.raises(WorkflowError, match="folds with a defined test IC"):
        rank_compare_runs(root, rank_by=["summary_mean_ic"])
    dest = tmp_path / "different_ic_folds"
    assert main([
        "compare-runs", "--experiment-root", str(root), "--rank-by", NET, "--limit", "2",
        "--artifact-dir", str(dest),
    ]) == 0
    summary = _json(dest)["comparison_summary"]
    assert summary["best_run_by_mean_ic"] is None
    assert summary["best_run_by_cumulative_return"]["run_id"] in ids
    assert set(_file(dest, "results").ic_valid_folds) == {"[1]", "[2]"}


def test_no_completed_test_labels_produce_no_ic_winner(local_runs) -> None:
    root, ids = local_runs
    for run_id in ids:
        folds = _file(root / run_id, "results")
        folds["test_mean_ic"] = np.nan
        folds.to_csv(root / run_id / "results.csv", index=False)
    with pytest.raises(WorkflowError, match="summary_mean_ic needs a defined value"):
        rank_compare_runs(root, rank_by=["summary_mean_ic"])
    assert len(rank_compare_runs(root, rank_by=[NET])) == 2


def test_missing_benchmark_cannot_mask_another_known_benchmark_difference(runs) -> None:
    root, ids = runs
    results = compare_indexed_runs(root, run_ids=ids)
    legacy = results.iloc[:1].copy()
    legacy["benchmark_status"] = "unavailable"
    legacy = legacy.drop(columns=["benchmark_name", "benchmark_returns_sha256"])
    results.loc[1, "benchmark_name"] = "Another benchmark"
    checks = compare_conditions(pd.concat([legacy, results], ignore_index=True))
    assert checks["status"] == "not_comparable"
    assert checks["checks"]["benchmark"] == "mismatch"


def test_old_repricing_defaults_are_explicit_without_modifying_the_run(local_runs) -> None:
    root, ids = local_runs
    folder = root / ids[0]
    meta = _json(folder)
    meta["walk_forward"].pop("cost_shocks_bps")
    (folder / "metadata.json").write_text(json.dumps(meta))
    (folder / "oos_cost_sensitivity.csv").unlink()
    report = prepare_run_comparison(root, run_ids=ids, strict=True)
    assert report.results.cost_shock_source.tolist() == ["default", "saved"]
    assert "default additions" in report.report_text
    assert not (folder / "oos_cost_sensitivity.csv").exists()


def test_reusing_an_output_cannot_leave_stale_candidate_rows(local_runs, tmp_path, capsys) -> None:
    root, ids = local_runs
    destination = tmp_path / "compare"
    args = [
        "compare-runs", "--experiment-root", str(root), "--run-id", *ids,
        "--artifact-dir", str(destination),
    ]
    assert main(args) == 0
    assert main(args) == 0
    for run_id in ids:
        for name in ("candidate_folds.csv", "parameter_stability.csv"):
            (root / run_id / name).unlink()
    before = {p: p.read_bytes() for p in destination.rglob("*") if p.is_file()}
    assert main(args) == 1
    assert "outdated parameter_stability.csv" in capsys.readouterr().err
    assert all(p.read_bytes() == value for p, value in before.items())
