"""Replay the archived inputs and compare each reported result without touching the source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from shutil import copytree, ignore_patterns

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli import experiment_fingerprints as fingerprints
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.main import main
from alphaforge.cli.research_metadata import build_config_snapshot, restore_config_snapshot
from alphaforge.cli.verification_tables import compare_table
from alphaforge.cli.verify_run import verify_run
from alphaforge.common import load_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip

MOMENTUM = Path("configs/momentum_example.toml")
STAGE4 = Path("configs/stage4_flagship_example.toml")
WALK = [
    "walk-forward-signal", "--parameter", "lookback", "--values", "1", "2", "3",
    "--train-periods", "4", "--test-periods", "3", "--cost-shocks-bps", "2", "3", "252",
]


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _hashes(path: Path) -> dict[Path, str]:
    return {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.rglob("*") if f.is_file()}


@pytest.fixture(scope="module")
def indexed_run(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("verify-indexed")
    assert main([*WALK, "--config", str(STAGE4), "--experiment-root", str(root)]) == 0
    return root / _read(root / "registry.json")["runs"][0]["run_id"]


@pytest.fixture
def run(tmp_path, indexed_run) -> Path:
    return copytree(indexed_run, tmp_path / "source", ignore=ignore_patterns("charts", "*.html"))


def _sweep(tmp_path: Path) -> tuple[Path, Path, Path]:
    config = tmp_path / "sweep.toml"
    prices = tmp_path / "prices.csv"
    prices.write_bytes(load_pipeline_config(MOMENTUM).data.path.read_bytes())
    config.write_text(
        MOMENTUM.read_text().replace("../data/raw/example_strategies_ohlcv.csv", prices.name)
    )
    directory = tmp_path / "sweep"
    assert main([
        "sweep-signal", "--parameter", "lookback", "--values", "1", "2",
        "--config", str(config), "--artifact-dir", str(directory),
    ]) == 0
    return directory, config, prices


def test_all_bundled_configs_round_trip_through_saved_json() -> None:
    for path in sorted(Path("configs").glob("*.toml")):
        config = load_pipeline_config(path)
        saved = json.loads(json.dumps(build_config_snapshot(config), sort_keys=True))
        assert restore_config_snapshot(saved) == config, path


def test_indexed_verification_is_read_only_and_replays_all_tables(indexed_run, tmp_path, capsys):
    root = indexed_run.parent
    original = _hashes(root)
    dest = tmp_path / "validation"
    assert main([
        "verify-run", "--experiment-root", str(root), "--run-id", indexed_run.name,
        "--artifact-dir", str(dest),
    ]) == 0
    assert _hashes(root) == original
    report = _read(dest / "verification.json")
    assert report["status"] == "verified"
    assert report["results_status"] == report["configuration"] == "matched"
    assert report["run_id"] == indexed_run.name
    assert set(report["fingerprints"]) == {"data", "code", "environment", "universe"}
    assert all(v["status"] == "matched" for v in report["fingerprints"].values())
    assert report["cumulative_return"]["saved"] == report["cumulative_return"]["replayed"]
    assert report["tables"]["oos_positions"]["saved_rows"] == 24
    assert report["tables"]["oos_trades"]["replayed_rows"] > 0
    tables = {p.stem for p in indexed_run.glob("*.csv")}
    assert set(report["tables"]) == tables and len(tables) == 8
    for name, check in report["tables"].items():
        assert check["status"] == "matched" and check["different_cells"] == 0
        saved = indexed_run / f"{name}.csv"
        assert (dest / "replay" / saved.name).read_bytes() == saved.read_bytes()
    assert "Verification: verified" in capsys.readouterr().out
    assert "oos_trades.csv: matched" in (dest / "report.txt").read_text()


def test_sweep_replays_frozen_config_and_reports_scope_without_borrowing_ledgers(tmp_path, capsys):
    run, config, prices = _sweep(tmp_path)
    config.write_text("not valid TOML")
    directory = tmp_path / "checks"
    assert main(["verify-run", "--run-dir", str(run), "--artifact-dir", str(directory)]) == 0
    assert "candidates only" in capsys.readouterr().out
    report = _read(directory / "verification.json")
    assert list(report["tables"]) == ["results"]
    assert report["tables"]["results"]["saved_rows"] == 2
    # An equivalent config can relocate inputs. It cannot silently change a fee.
    moved = prices.rename(tmp_path / "new.csv")
    config.write_text(
        MOMENTUM.read_text().replace("../data/raw/example_strategies_ohlcv.csv", moved.name)
    )
    with pytest.raises(WorkflowError, match="--config"):
        verify_run(run_dir=run)
    assert verify_run(run_dir=run, config_path=config)["status"] == "verified"
    config.write_text(config.read_text().replace("5.0", "12.0"))
    with pytest.raises(WorkflowError, match="backtest.transaction_cost_bps"):
        verify_run(run_dir=run, config_path=config)


def test_changed_inputs_can_reproduce_returns_without_verifying_provenance(tmp_path, monkeypatch):
    run, _, prices = _sweep(tmp_path)
    prices.write_bytes(prices.read_bytes().replace(b"30000000", b"30000001", 1))
    monkeypatch.setattr(fingerprints.platform, "python_version", lambda: "3.20.0")
    report = verify_run(run_dir=run)
    assert report["status"] == "mismatch"
    assert report["results_status"] == "matched"
    assert report["fingerprints"]["data"]["changed"] == ["data"]
    assert report["fingerprints"]["environment"]["changed"] == ["python"]
    assert report["fingerprints"]["code"]["status"] == "matched"


def test_legacy_replay_never_backfills_environment(tmp_path):
    run, _, _ = _sweep(tmp_path)
    path = run / "metadata.json"
    metadata = _read(path)
    saved = metadata["research_context"]["experiment_fingerprints"]
    del saved["environment"]
    saved["schema_version"] = 1
    path.write_text(json.dumps(metadata))
    before = _hashes(run)
    report = verify_run(run_dir=run)
    assert report["status"] == report["fingerprints"]["environment"]["status"] == "unverified"
    assert report["results_status"] == "matched"
    assert main(["verify-run", "--run-dir", str(run)]) == 1
    assert _hashes(run) == before


def test_public_showcase_inputs_are_portable_and_resolve_in_the_checkout():
    root = Path("artifacts")
    paths = [
        root / "stage4_charts/manifest.json",
        root / "stage4_report/charts/manifest.json",
        root / "stage4_report/metadata.json",
        root / "showcase_runs/20260422T162250793801Z-sweep-signal-lookback/metadata.json",
        root / "showcase_runs/20260422T162251814870Z-walk-forward-signal-lookback/metadata.json",
    ]
    for path in paths:
        saved = _read(path)
        config = saved.get("research_context", saved)["workflow_configuration"]
        for section in config.values():
            if isinstance(section, dict) and "path" in section:
                source = Path(section["path"])
                assert not source.is_absolute() and ".." not in source.parts, path
                assert source.is_file(), path


def test_historical_sweep_matches_candidates_without_certifying_unknown_versions():
    root = Path("artifacts/showcase_runs")
    report = verify_run(
        experiment_root=root, run_id="20260422T162250793801Z-sweep-signal-lookback",
        config_path=MOMENTUM,
    )
    assert report["status"] == "unverified"
    assert report["results_status"] == "matched"
    assert report["tables"]["results"]["saved_rows"] == 3
    assert all(item["status"] == "unverified" for item in report["fingerprints"].values())


def test_historical_folds_still_expose_first_entry_cost_despite_missing_columns(tmp_path):
    root = Path("artifacts/showcase_runs")
    original = _hashes(root)
    target = tmp_path / "audit"
    report = verify_run(
        experiment_root=root, run_id="20260422T162251814870Z-walk-forward-signal-lookback",
        config_path=MOMENTUM, artifact_dir=target,
    )
    assert report["status"] == report["results_status"] == "mismatch"
    folds = report["tables"]["results"]
    assert "test_transaction_cost" in folds["missing_columns"]
    assert folds["columns"]["test_cumulative_return"] == 1
    assert report["tables"]["oos_trades"]["status"] == "unverified"
    daily = read_csv_round_trip(target / "replay/oos_daily.csv")
    assert daily.turnover.tolist() == [1, 0, 0, 0, 0, 0]
    assert daily.transaction_cost.sum() == pytest.approx(0.0005)
    returns = report["cumulative_return"]
    assert returns["saved"] == pytest.approx((1 + daily.gross_return).prod() - 1)
    assert returns["replayed"] == pytest.approx((1 + daily.net_return).prod() - 1)
    assert returns["replayed"] < returns["saved"]
    assert _hashes(root) == original


def test_mismatched_cells_identify_the_session_symbol_and_trade_without_changing_totals(
    run, tmp_path, capsys,
) -> None:
    # Independent CSV edits deliberately leave the saved cumulative return untouched.
    for name, field in [
        ("oos_daily", "net_return"),
        ("oos_positions", "post_return_weight"),
        ("oos_trades", "trade_weight"),
        ("oos_cost_sensitivity", "return_delta"),
    ]:
        path = run / f"{name}.csv"
        frame = read_csv_round_trip(path)
        frame.loc[0, field] += 0.01
        frame.loc[1, field] -= 0.01
        frame.to_csv(path, index=False)
    original = _hashes(run)
    dest = tmp_path / "validation"
    assert main(["verify-run", "--run-dir", str(run), "--artifact-dir", str(dest)]) == 1
    assert _hashes(run) == original
    report = _read(dest / "verification.json")
    assert report["status"] == report["results_status"] == "mismatch"
    assert report["summary"]["status"] == "matched"
    checks = report["tables"]
    assert checks["oos_daily"]["columns"] == {"net_return": 2}
    assert checks["oos_positions"]["columns"] == {"post_return_weight": 2}
    assert checks["oos_trades"]["columns"] == {"trade_weight": 2}
    assert checks["oos_cost_sensitivity"]["columns"] == {"return_delta": 2}
    assert checks["results"]["status"] == "matched"
    example = checks["oos_trades"]["examples"][0]
    assert set(example["key"]) == {"date", "symbol"}
    assert float(example["saved"]) - float(example["replayed"]) == pytest.approx(0.01)
    assert "oos_trades.csv: mismatch" in capsys.readouterr().out


def test_saved_selection_and_summaries_are_not_inputs_to_replay(run):
    path = run / "metadata.json"
    meta = _read(path)
    meta["overall_summary"]["cumulative_return"] += 0.05
    meta["walk_forward"]["ending_net_nav"] += 0.01
    meta["selected_parameter_values"] = [99]
    path.write_text(json.dumps(meta))
    report = verify_run(run_dir=run)
    assert report["status"] == "mismatch"
    assert set(report["summary"]["different_fields"]) == {
        "overall_summary.cumulative_return", "walk_forward.ending_net_nav", "selected_parameter_values",
    }
    assert all(check["status"] == "matched" for check in report["tables"].values())


def test_declared_missing_file_fails_and_undeclared_legacy_ledger_is_unverified(run):
    (run / "oos_positions.csv").unlink()
    (run / "oos_trades.csv").unlink()
    path = run / "metadata.json"
    meta = _read(path)
    del meta["additional_tables"]["oos_positions"]
    path.write_text(json.dumps(meta))
    report = verify_run(run_dir=run)
    assert report["status"] == "mismatch"
    assert report["tables"]["oos_positions"]["status"] == "unverified"
    assert report["tables"]["oos_trades"]["status"] == "mismatch"


@pytest.mark.parametrize("extension", ["csv", "parquet"])
def test_replay_preserves_blank_decisions_zero_trades_and_text_tickers(tmp_path, extension):
    # Exclude every symbol. Even a cash-only run exports the complete position panel.
    source = STAGE4.read_text().replace("min_price = 95.0", "min_price = 9999999.0")
    original = load_pipeline_config(STAGE4)
    prices = tmp_path / f"prices.{extension}"
    market = pd.read_csv(original.data.path)
    market["symbol"] = market["symbol"].replace({"AAPL": "000001", "MSFT": "NA"})
    if extension == "csv":
        market.to_csv(prices, index=False)
    else:
        market.to_parquet(prices, index=False)
    source = source.replace("../data/raw/example_strategies_ohlcv.csv", prices.name)
    source = source.replace(
        "../data/raw/example_benchmark_returns.csv", original.benchmark.path.as_posix(),
    )
    path = tmp_path / "empty.toml"
    path.write_text(source)
    directory = tmp_path / "cash"
    assert main([*WALK, "--config", str(path), "--artifact-dir", str(directory)]) == 0
    path.unlink()
    report = verify_run(run_dir=directory)
    assert report["status"] == "verified"
    assert report["tables"]["oos_trades"]["saved_rows"] == 0
    assert report["tables"]["oos_positions"]["saved_rows"] == 24
    assert report["cumulative_return"]["replayed"] == 0


def _positions() -> pd.DataFrame:
    return pd.DataFrame({
        "date": [pd.Timestamp("2024-01-02")] * 2,
        "symbol": ["000001", "NA"],
        "post_return_weight": [0.25, 0.75],
        "delayed_target_date": [pd.NaT, pd.Timestamp("2024-01-01")],
        "borrow_fee_bps": [np.nan, 3.0],
        "is_rebalance_date": [True, False],
    })


def test_keyed_comparison_accepts_reordering_and_tiny_roundoff(tmp_path):
    expected = _positions()
    actual = expected.iloc[::-1, ::-1].copy()
    actual["post_return_weight"] += 1e-12
    path = tmp_path / "oos_positions.csv"
    actual.to_csv(path, index=False)
    report = compare_table(path, expected, command="walk-forward-signal")
    assert report["status"] == "matched"
    assert report["keys"] == ["date", "symbol"]


@pytest.mark.parametrize("line", ["2024-01-02,000001", "2024-01-02,000001,\x00extra"])
def test_truncated_or_corrupted_empty_cells_are_not_verified_as_missing(tmp_path, line):
    path = tmp_path / "oos_positions.csv"
    expected = _positions().loc[:0, ["date", "symbol", "borrow_fee_bps"]]
    path.write_text(f"date,symbol,borrow_fee_bps\n{line}\n")
    report = compare_table(path, expected, command="walk-forward-signal")
    assert report["status"] == "mismatch"


@pytest.mark.parametrize("mutation,reason", [
    ("duplicate", "Duplicate key"), ("missing", "Row keys differ"), ("extra", "Row keys differ"),
    ("ticker", "Row keys differ"), ("schema", "CSV schema differs"), ("empty", "Unreadable"),
    ("count", "Row count"),
])
def test_detail_comparison_detects_key_schema_and_manifest_errors(tmp_path, mutation, reason):
    expected = _positions()
    frames = {
        "duplicate": expected.iloc[[0, 0]],
        "missing": expected.iloc[:1],
        # Copy the first holding without inferring a date dtype from an all-NaT slice.
        "extra": expected.iloc[[0, 1, 0]].assign(symbol=[*expected["symbol"], "B"]),
        "ticker": expected.assign(symbol=["1", "NA"]),
        "schema": expected.drop(columns="delayed_target_date"),
        "empty": pd.DataFrame(),
        "count": expected,
    }
    path = tmp_path / "oos_positions.csv"
    frames[mutation].to_csv(path, index=False)
    report = compare_table(
        path, expected, command="walk-forward-signal", declared_rows=3 if mutation == "count" else None,
    )
    assert report["status"] == "mismatch" and reason in report["reason"]


def test_missing_row_does_not_hide_a_weight_change_for_a_different_symbol(tmp_path):
    path = tmp_path / "oos_positions.csv"
    expected = _positions()
    expected.iloc[1:].assign(post_return_weight=0.50).to_csv(path, index=False)
    report = compare_table(path, expected, command="walk-forward-signal", declared_rows=2)
    assert report["status"] == "mismatch"
    assert "000001" in report["missing_keys"][0]
    assert report["columns"] == {"post_return_weight": 1}
    assert report["examples"][0]["key"]["symbol"] == "NA"


@pytest.mark.parametrize("field,value", [
    ("post_return_weight", "0.25001"), ("post_return_weight", "inf"),
    ("post_return_weight", ""), ("borrow_fee_bps", "NaN"), ("borrow_fee_bps", "0"),
    ("delayed_target_date", "2023-12-29"), ("is_rebalance_date", "False"),
])
def test_numerical_errors_and_missingness_are_not_silently_coerced(tmp_path, field, value):
    expected = _positions()
    path = tmp_path / "oos_positions.csv"
    actual = expected.astype("string")
    actual.loc[0, field] = value
    actual.to_csv(path, index=False)
    report = compare_table(path, expected, command="walk-forward-signal")
    assert report["status"] == "mismatch"
    assert report["columns"] == {field: 1}
    assert report["examples"][0]["key"] == {"date": "2024-01-02", "symbol": "000001"}


def test_rejects_unsafe_destinations_and_invalid_run_references(run, tmp_path, capsys):
    original = _hashes(run)
    for dest in (run, run / "nested", tmp_path):
        assert main(["verify-run", "--run-dir", str(run), "--artifact-dir", str(dest)]) == 1
        assert "verification directory" in capsys.readouterr().err
    assert _hashes(run) == original
    assert main(["verify-run", "--run-dir", str(run), "--run-id", "another"]) == 1
    assert main(["verify-run", "--experiment-root", str(tmp_path)]) == 1


def test_invalid_metadata_and_wrong_command_fail_before_saving(run, tmp_path, capsys):
    dest = tmp_path / "checks"
    path = run / "metadata.json"
    original = _read(path)
    for update, message in (
        ({"command": "compare-runs"}, "supports sweep-signal"),
        ({"train_periods": 0}, "train_periods"),
        ({"values": [1, 1]}, "unique"),
        ({"values": "1,2"}, "candidate values"),
        ({"walk_forward": {"cost_shocks_bps": {}}}, "cost_shocks_bps"),
    ):
        path.write_text(json.dumps({**original, **update}))
        assert main(["verify-run", "--run-dir", str(run), "--artifact-dir", str(dest)]) == 1
        assert message in capsys.readouterr().err
        assert not dest.exists()


def test_verify_moved_index_and_reject_mixed_paths_or_ids(indexed_run, tmp_path):
    root = copytree(indexed_run.parent, tmp_path / "moved")
    args = ["verify-run", "--experiment-root", str(root), "--run-id"]
    assert main([*args, indexed_run.name]) == 0
    assert main([*args, "missing"]) == 1
    index = pd.read_csv(root / "runs.csv")
    index.assign(values="2,3").to_csv(root / "runs.csv", index=False)
    assert main([*args, indexed_run.name]) == 1
    index.assign(overall_cumulative_return=0.25).to_csv(root / "runs.csv", index=False)
    report = verify_run(experiment_root=root, run_id=indexed_run.name)
    assert report["status"] == "mismatch"
    assert report["summary"]["different_fields"] == ["runs.csv.overall_cumulative_return"]
    index.assign(results_path="elsewhere/results.csv").to_csv(root / "runs.csv", index=False)
    assert main([*args, indexed_run.name]) == 1
    pd.concat([index, index]).to_csv(root / "runs.csv", index=False)
    assert main([*args, indexed_run.name]) == 1


def test_sweep_verifies_candidate_returns_and_a_new_code_version_independently(tmp_path, monkeypatch):
    directory, _, _ = _sweep(tmp_path)
    path = directory / "results.csv"
    results = pd.read_csv(path)
    results.loc[1, "cumulative_return"] += 0.01
    results.to_csv(path, index=False)
    new_package = tmp_path / "local"
    new_package.mkdir()
    (new_package / "__init__.py").write_text("# local source\n")
    monkeypatch.setattr(fingerprints, "PACKAGE_ROOT", new_package)
    report = verify_run(run_dir=directory)
    assert report["status"] == "mismatch"
    assert "__init__.py" in report["fingerprints"]["code"]["changed"]
    assert report["tables"]["results"]["columns"] == {"cumulative_return": 1}
    example = report["tables"]["results"]["examples"][0]
    assert float(example["key"]["parameter_value"]) == 2.0


def test_missing_snapshot_requires_explicit_config_and_cannot_be_certified(tmp_path):
    run, config, _ = _sweep(tmp_path)
    path = run / "metadata.json"
    metadata = _read(path)
    del metadata["research_context"]["workflow_configuration"]
    path.write_text(json.dumps(metadata))
    with pytest.raises(WorkflowError, match="--config"):
        verify_run(run_dir=run)
    report = verify_run(run_dir=run, config_path=config)
    assert report["status"] == report["configuration"] == "unverified"
    assert report["results_status"] == "matched"


def test_trend_sweep_and_one_sided_factor_bound_round_trip(tmp_path):
    source = Path("configs/trend_example.toml").read_text()
    source = source.replace("../data/raw/", Path("data/raw").resolve().as_posix() + "/")
    source = source.replace(
        "[portfolio]", '[portfolio]\nfactor_exposure_bounds = [{ column = "close", max = 100.0 }]',
    )
    config = tmp_path / "trend.toml"
    config.write_text(source)
    root = tmp_path / "root"
    assert main([
        "sweep-signal", "--config", str(config), "--parameter", "short_window", "--values", "1",
        "--experiment-root", str(root),
    ]) == 0
    run_id = _read(root / "registry.json")["runs"][0]["run_id"]
    config.unlink()
    assert verify_run(experiment_root=root, run_id=run_id)["status"] == "verified"


def test_revised_last_close_changes_returns_and_preserves_the_source(indexed_run, tmp_path) -> None:
    config = load_pipeline_config(STAGE4)
    market = pd.read_csv(config.data.path)
    last = market.date == market.date.max()
    market.loc[last, "close"] *= 1.02
    market.loc[last, "high"] = market.loc[last, ["close", "high"]].max(axis=1)
    market.to_csv(tmp_path / "revised.csv", index=False)
    template = STAGE4.read_text().replace("../data/raw/example_strategies_ohlcv.csv", "revised.csv")
    template = template.replace("../data/raw/example_benchmark_returns.csv", str(config.benchmark.path))
    path = tmp_path / "revised.toml"
    path.write_text(template)
    original = _hashes(indexed_run)
    destination = tmp_path / "verification"
    report = verify_run(run_dir=indexed_run, config_path=path, artifact_dir=destination)
    assert _hashes(indexed_run) == original
    assert report["status"] == report["results_status"] == "mismatch"
    assert report["fingerprints"]["data"]["changed"] == ["data"]
    assert report["fingerprints"]["universe"]["status"] == "matched"
    assert report["tables"]["oos_daily"]["columns"]["net_return"] == 1
    assert report["tables"]["oos_positions"]["columns"]["asset_return"] == 4
    assert report["tables"]["oos_trades"]["status"] == "matched"
    daily = pd.read_csv(destination / "replay/oos_daily.csv")
    returns = report["cumulative_return"]
    assert returns["replayed"] == pytest.approx((1 + daily.net_return).prod() - 1.0)
    assert returns["replayed"] > returns["saved"]
