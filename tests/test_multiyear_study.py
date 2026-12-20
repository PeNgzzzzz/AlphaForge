"""Offline checks for the frozen DJIA study and its standalone evidence bundle."""

from __future__ import annotations

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.data import load_memberships
from alphaforge.features import build_research_dataset

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("study_multiyear", ROOT / "scripts/study_multiyear.py")
runner = module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
MEMBERS = ROOT / "data/raw/djia_memberships_2020_2024.csv"


def test_frozen_protocol_and_membership_changes_use_the_previous_session() -> None:
    lock = json.loads(runner.LOCK.read_text(encoding="utf-8"))
    assert hashlib.sha256(runner.CONFIG.read_bytes()).hexdigest() == lock["config_sha256"]
    assert hashlib.sha256(MEMBERS.read_bytes()).hexdigest() == lock["inputs_sha256"]["memberships"]
    config = runner.tomllib.loads(runner.CONFIG.read_text(encoding="utf-8"))
    study = config["study"]
    assert study["id"] == lock["study_id"] == "djia_2021_2024_v1"
    assert study["values"] == [5, 10, 20] and study["fixed_reference"] == 20
    assert divmod(study["sessions"] - study["train_periods"], study["test_periods"]) == (167, 3)
    assert config["backtest"]["fill_timing"] == "next_close"
    members = load_memberships(MEMBERS)
    dates = pd.to_datetime([
        "2024-02-22", "2024-02-23", "2024-02-26", "2024-02-27",
        "2024-11-07", "2024-11-08", "2024-11-11",
    ])
    index = pd.MultiIndex.from_product([dates, members.symbol.unique()], names=["date", "symbol"])
    bars = index.to_frame(index=False).assign(open=100, high=100, low=100, close=100, volume=1000)
    panel = build_research_dataset(
        bars, memberships=members, universe_lag=config["universe"]["lag"],
        universe_required_membership_indexes=config["universe"]["required_membership_indexes"],
    )
    eligible = panel.pivot(index="date", columns="symbol", values="is_universe_eligible")
    assert eligible.shape == (7, 33)
    assert eligible.sum(axis=1).tolist() == [0] + [30] * 6
    for removed, added, effective, eligible_from in [
        ("WBA", "AMZN", "2024-02-26", "2024-02-27"),
        ("INTC", "NVDA", "2024-11-08", "2024-11-11"),
        ("DOW", "SHW", "2024-11-08", "2024-11-11"),
    ]:
        assert eligible.loc[effective, [removed, added]].tolist() == [True, False]
        assert eligible.loc[eligible_from, [removed, added]].tolist() == [False, True]


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use all historical symbols on 19 synthetic sessions around the February change."""
    config = tmp_path / "configs/studies/fixture.toml"
    config.parent.mkdir(parents=True)
    settings = runner.CONFIG.read_text(encoding="utf-8")
    for old, new in [
        ("djia_2021_2024_v1", "fixture"), ("2020-11-04", "2024-02-12"),
        ("2024-12-31", "2024-03-08"), ("2020-11-03", "2024-02-09"),
        ("sessions = 1045", "sessions = 19"), ("train_periods = 40", "train_periods = 6"),
        ("test_periods = 6", "test_periods = 4"), ("2021-01-04", "2024-02-21"),
        ("2024-12-26", "2024-03-07"),
    ]:
        settings = settings.replace(old, new)
    config.write_text(settings, encoding="utf-8")
    members = tmp_path / MEMBERS.relative_to(ROOT)
    members.parent.mkdir(parents=True)
    shutil.copyfile(MEMBERS, members)
    dates = pd.bdate_range("2024-02-09", "2024-03-08").drop(pd.Timestamp("2024-02-19"))
    symbols = [*load_memberships(members).symbol.unique(), "SPY"]
    prices = pd.MultiIndex.from_product([symbols, dates], names=["ticker", "date"]).to_frame(index=False)
    close = 100.0 + prices.groupby("ticker").cumcount()
    prices = prices.assign(
        close=close, adj_close=close, open=close, high=close, low=close, volume=1000, source="yahoo",
    )
    prices.loc[prices.ticker.eq("WBA"), "source"] = "tiingo"
    path = tmp_path / "prices.parquet"
    prices.to_parquet(path, index=False)
    study = runner.tomllib.loads(settings)["study"]
    tables = runner._read_prices(path, members, "SPY", study)
    lock = {
        "study_id": study["id"], "config_sha256": runner._sha256(config),
        "source_snapshot_sha256": runner._sha256(path),
        "inputs_sha256": {
            "memberships": runner._sha256(members),
            **{role: hashlib.sha256(data).hexdigest() for role, data in tables.items()},
        },
    }
    lock_path = config.with_suffix(".lock.json")
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(runner, "CONFIG", config)
    monkeypatch.setattr(runner, "LOCK", lock_path)
    return path


def test_prepare_and_replay_without_network(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["study_multiyear", *args])
        runner.main()

    with pytest.raises(WorkflowError, match="--prices"):
        run("--prepare-only")
    run("--prepare-only", "--prices", str(snapshot))
    assert "627 stock rows" in capsys.readouterr().out
    output = tmp_path / "study"
    run("--artifact-dir", str(output))
    assert capsys.readouterr().out == (output / "report.txt").read_text(encoding="utf-8")
    assert (output / "comparison.png").read_bytes().startswith(b"\x89PNG")
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["observed_snapshot_sha256"] is None
    assert metadata["lock"]["study_id"] == "fixture"
    sources = metadata["research_context"]["experiment_fingerprints"]["data"]["sources"]
    assert {role: row["sha256"] for role, row in sources.items()} == metadata["lock"]["inputs_sha256"]
    tables = {path.stem: read_csv_round_trip(path) for path in output.glob("*.csv")}
    assert set(tables) == {
        "results", "yearly", "fold_results", "training_scores", "universe",
        "oos_daily", "oos_positions", "oos_trades",
    }
    for name, spec in metadata["additional_tables"].items():
        assert len(tables[name]) == spec["row_count"]
    assert tables["results"].periods.tolist() == [12] * 5
    assert tables["results"].benchmark_cumulative_return.tolist() == pytest.approx([118 / 106 - 1] * 5)
    assert tables["results"].set_index("portfolio").at["fixed_20", "total_turnover"] == 0
    assert tables["oos_trades"].portfolio.drop_duplicates().tolist() == [
        "walk_forward", "equal_weight", "fixed_5", "fixed_10",
    ]
    assert tables["oos_daily"].portfolio.eq("fixed_20").sum() == 12
    assert tables["oos_positions"].portfolio.eq("fixed_20").sum() == 12 * 33
    assert tables["training_scores"].groupby("fold_index").selected.sum().tolist() == [1, 1, 1]
    assert tables["fold_results"].train_end.lt(tables["fold_results"].test_start).all()
    assert len(tables["oos_positions"]) == 5 * 12 * 33
    assert len(tables["oos_daily"]) == 5 * 12
    assert tables["oos_daily"].date.max() == "2024-03-07"
    assert "forward_return_1d" not in tables["oos_positions"]
    with pytest.raises(SystemExit, match="2"):
        run("--artifact-dir", str(output))


@pytest.mark.parametrize("role", ["data", "benchmark", "carried"])
def test_revised_quotes_or_stale_patches_cannot_create_a_partial_snapshot(
    snapshot: Path, role: str,
) -> None:
    bars = pd.read_parquet(snapshot)
    symbol = "SPY" if role == "benchmark" else "WBA"
    mask = bars.ticker.eq(symbol) & bars.date.eq("2024-02-29")
    if role == "carried":
        bars.loc[mask, "source"] = "carry_forward"
        message = "carried quote"
    else:
        bars.loc[mask, "adj_close"] += 0.1
        message = f"Revised {role}"
    bars.to_parquet(snapshot, index=False)
    with pytest.raises(WorkflowError, match=message):
        runner._frozen_inputs(snapshot)
    assert not (snapshot.parent / "artifacts").exists()


def test_settings_memberships_and_prepared_inputs_are_each_locked(snapshot: Path) -> None:
    # Unrelated tickers can change in the release without changing the study slice.
    bars = pd.read_parquet(snapshot)
    extra = bars.iloc[:1].assign(ticker="OTHER")
    pd.concat([bars, extra]).to_parquet(snapshot, index=False)
    _, _, lock, source = runner._frozen_inputs(snapshot)
    assert source == runner._sha256(snapshot) != lock["source_snapshot_sha256"]
    cached = snapshot.parent / "artifacts/multiyear_inputs/djia_daily.csv"
    changed = cached.read_bytes() + b"\n"
    cached.write_bytes(changed)
    with pytest.raises(WorkflowError, match="Loaded research inputs"):
        runner._frozen_inputs(snapshot)
    assert cached.read_bytes() == changed
    (snapshot.parent / MEMBERS.relative_to(ROOT)).write_bytes(b"changed membership")
    with pytest.raises(WorkflowError, match="Historical memberships"):
        runner._frozen_inputs(None)
    runner.CONFIG.write_bytes(b"changed strategy")
    with pytest.raises(WorkflowError, match="Study settings"):
        runner._frozen_inputs(None)
