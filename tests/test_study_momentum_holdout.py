"""Offline contract, data isolation and publication tests for the DJIA time holdout."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_diagnostics import run_momentum_diagnostics
from alphaforge.cli.momentum_holdout import check_calendar
from alphaforge.cli.momentum_hypotheses import diagnostic_hashes
from alphaforge.cli.momentum_inference import draw_starts
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.data import load_memberships


ROOT = Path(__file__).resolve().parents[1]
ROSTER = ROOT / "data/raw/djia_memberships_2025.csv"
CLOSED = [
    "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
    "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27",
]
DATES = pd.bdate_range("2025-01-02", "2025-12-05").difference(pd.to_datetime(CLOSED))


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        import study_momentum_holdout

        yield study_momentum_holdout


def test_real_lock_freezes_the_gap_roster_and_every_parent_rule(runner) -> None:
    plan = runner._locked_spec()
    settings, period = plan.protocol["study"], plan.protocol["period"]
    lock_hash = runner.original._sha256(runner.LOCK)
    assert lock_hash == "9c9511bd22fa84a921fe49fc182e46f60438ff5316bfd41c563dac2b9659c6e1"
    replay = json.loads(runner.REFERENCE.read_bytes())
    assert replay["holdout_lock_sha256"] == lock_hash
    assert "source_tables_sha256" not in plan.lock and len(replay["source_tables_sha256"]) == 8
    original = runner.original.tomllib.loads(runner.original.CONFIG.read_text(encoding="utf-8"))
    assert plan.config["study"] == {**original["study"], **period}
    for key, section in original.items():
        if key in plan.protocol["paths"]:
            assert plan.config[key] == {**section, "path": plan.protocol["paths"][key]}
        elif key != "study":
            assert plan.config[key] == section
    assert plan.inference["study"]["family_size"] == 704 and settings["family_size"] == 544
    assert period["previous_benchmark_date"] == str(DATES[0].date()) > original["study"]["input_end"]
    assert period["sessions"] == len(DATES) - 1 == 232
    assert period["input_end"] == str(DATES[-1].date())
    for name in ("spy_benchmark_returns", "us_equities_daily_ohlcv"):
        example = ROOT / f"data/raw/alpha_vantage_{name}.csv"
        assert pd.read_csv(example, usecols=["date"]).date.min() == settings["next_input_start"] > period["input_end"]
    pool = load_memberships(ROSTER)
    assert runner.original._sha256(ROSTER) == plan.lock["inputs_sha256"]["memberships"]
    events = load_memberships(ROOT / "data/raw/djia_memberships_2020_2024.csv")
    latest = events.sort_values("effective_date").drop_duplicates("symbol", keep="last")
    assert latest.effective_date.max() < DATES[0]
    assert set(pool.symbol) == set(latest[latest.is_member].symbol)
    assert len(pool) == 30 and pool.is_member.all() and pool.effective_date.eq(DATES[0]).all()
    assert {"NVDA", "SHW", "AMZN", "HON"} <= set(pool.symbol)
    assert not {"WBA", "INTC", "DOW", "SOLS"}.intersection(pool.symbol)


def test_lock_chain_rejects_changes_before_training(runner, tmp_path: Path, monkeypatch) -> None:
    for owner, key in [
        (runner, "PROTOCOL"), (runner, "PRIOR"), (runner.earlier, "LOCK"), (runner.original, "CONFIG"),
    ]:
        changed = tmp_path / "modified"
        changed.write_bytes(getattr(owner, key).read_bytes() + b"\n")
        with monkeypatch.context() as patch:
            patch.setattr(owner, key, changed)
            with pytest.raises(WorkflowError):
                runner._locked_spec()
    changed.write_text(json.dumps({"holdout_lock_sha256": "wrong"}), encoding="utf-8")
    monkeypatch.setattr(runner, "REFERENCE", changed)
    output = tmp_path / "study"
    monkeypatch.setattr(sys, "argv", ["holdout", "--artifact-dir", str(output)])
    with pytest.raises(WorkflowError, match="Replay reference"):
        runner.main()
    assert not output.exists()


@pytest.fixture
def snapshot(runner, tmp_path: Path):
    """Use the actual exchange calendar and deliberately invalid rows outside the lock."""
    plan = runner._locked_spec()
    pool = load_memberships(ROSTER)
    days = pd.DatetimeIndex(["2024-12-31", *DATES, "2025-12-08"])
    symbols = [*pool.symbol, "SPY"]
    bars = pd.MultiIndex.from_product([days, symbols], names=["date", "ticker"]).to_frame(index=False)
    close = np.random.default_rng(217).uniform(90, 130, len(bars))
    # Alternate persistent low and high volatility sequences in both trend directions.
    returns = np.resize([.002] * 35 + [-.004] * 35 + [.04, -.06] * 18 + [.07, -.035] * 18, len(days))
    close[bars.ticker.eq("SPY")] = 100 * np.cumprod(1 + returns)
    bars = bars.assign(open=close, high=close, low=close, close=close, adj_close=close, volume=1000, source="yahoo")
    outside = ~bars.date.isin(DATES) | (bars.date.eq(DATES[0]) & bars.ticker.ne("SPY"))
    bars.loc[outside, "source"] = "carried-patch"
    path = tmp_path / "prices.parquet"
    bars.to_parquet(path, index=False)
    tables = runner.original._read_prices(path, ROSTER, "SPY", plan.config["study"])
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in tables.items()}
    paths = {key: str(tmp_path / f"{key}.csv") for key in tables}
    config = {**plan.config, **{key: {**plan.config[key], "path": p} for key, p in paths.items()}}
    protocol = {**plan.protocol, "paths": {**plan.protocol["paths"], **paths}}
    lock = {**plan.lock, "inputs_sha256": {**plan.lock["inputs_sha256"], **hashes}}
    return replace(plan, protocol=protocol, config=config, lock=lock), path


def test_cache_is_separate_and_a_revision_cannot_silently_replace_it(runner, snapshot, tmp_path: Path) -> None:
    plan, path = snapshot
    with pytest.raises(WorkflowError, match="Missing holdout inputs"):
        runner._inputs(plan, None)
    inputs, digest = runner._inputs(plan, path)
    assert digest == runner.original._sha256(path)
    assert inputs.dataset.shape[0] == 232 * 30
    offline, digest = runner._inputs(plan, None)
    assert digest is None
    pd.testing.assert_frame_equal(inputs.dataset, offline.dataset, check_exact=True)
    bars = pd.read_parquet(path)
    for symbol, date, role in [("SPY", DATES[0], "benchmark"), ("HON", DATES[-1], "data")]:
        revised = bars.copy()
        revised.loc[revised.ticker.eq(symbol) & revised.date.eq(date), "adj_close"] *= 1.01
        revised.to_parquet(path, index=False)
        with pytest.raises(WorkflowError, match=f"Revised holdout {role}"):
            runner._inputs(plan, path)
    # A changed cached file also fails offline. Never write over it.
    runner._inputs(plan, None)
    cached = tmp_path / "data.csv"
    cached.write_bytes(b"changed")
    with pytest.raises(WorkflowError, match="data file differs"):
        runner._inputs(plan, None)
    assert cached.read_bytes() == b"changed"


def test_rejects_roster_and_lag_or_calendar_drift(runner, snapshot, tmp_path: Path) -> None:
    plan, path = snapshot
    alternate = tmp_path / "pool.csv"
    alternate.write_bytes(ROSTER.read_bytes().replace(b"HON,", b"SOLS,"))
    protocol = {**plan.protocol, "paths": {**plan.protocol["paths"], "memberships": str(alternate)}}
    with pytest.raises(WorkflowError, match="memberships file differs"):
        runner._inputs(replace(plan, protocol=protocol), path)
    inputs, _ = runner._inputs(plan, path)
    args = plan.config["study"], plan.protocol["study"], plan.diagnostics["study"]
    with pytest.raises(WorkflowError, match="calendar"):
        check_calendar(replace(inputs, benchmark_data=inputs.benchmark_data.iloc[1:]), *args)
    bad = inputs.dataset.copy()
    bad.loc[bad.date.eq(DATES[1]), "is_universe_eligible"] = True
    with pytest.raises(WorkflowError, match="membership lag"):
        check_calendar(replace(inputs, dataset=bad), *args)
    with pytest.raises(WorkflowError, match="calendar"):
        check_calendar(inputs, args[0], {**args[1], "last_common_decision": "2025-11-06"}, args[2])


def test_full_offline_replay_uses_new_winners_and_never_crosses_the_holdout_end(
    runner, snapshot, tmp_path: Path, monkeypatch, capsys,
) -> None:
    plan, path = snapshot
    inputs, _ = runner._inputs(plan, path)
    source = run_momentum_diagnostics(inputs, plan.config["study"], plan.diagnostics)
    # Small deterministic simulation on synthetic prices. All 544 hypotheses stay in scope.
    simulation = {**plan.inference["simulation"], "draws": 99}
    seed = simulation["seed"]
    spans = sorted({193 - d - h for d in (0, 1) for h in (1, 3, 5, 10, 20)})
    starts = {}
    for block in simulation["block_lengths"]:
        digest = hashlib.sha256()
        for span in spans:
            digest.update(draw_starts(span, block, draws=99, seed=seed).tobytes())
        starts[str(block)] = digest.hexdigest()
    keys = np.random.PCG64([seed, 7, 1]).random_raw((99, 30))
    orders = np.argsort(keys, axis=1, kind="stable").astype("<u2")
    lock = {
        **plan.lock, "bootstrap_starts_sha256": starts,
        "permutation_sha256": hashlib.sha256(orders.tobytes()).hexdigest(),
    }
    plan = replace(plan, lock=lock, inference={**plan.inference, "simulation": simulation})
    monkeypatch.setattr(runner, "_locked_spec", lambda: plan)
    reference = {
        **source.checks, "study_id": plan.protocol["study"]["id"],
        "holdout_lock_sha256": runner.original._sha256(runner.LOCK),
        "source_tables_sha256": diagnostic_hashes(source),
    }
    replay = tmp_path / "reference.json"
    replay.write_text(json.dumps(reference), encoding="utf-8")
    monkeypatch.setattr(runner, "REFERENCE", replay)
    output = tmp_path / "study"
    command = ["holdout", "--artifact-dir", str(output)]
    monkeypatch.setattr(sys, "argv", [*command, "--test-end", "2025-12-12"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", command)
    runner.main()
    assert (output / "report.txt").read_text(encoding="utf-8") == capsys.readouterr().out
    assert (output / "momentum_holdout.png").read_bytes().startswith(b"\x89PNG")
    meta = json.loads((output / "metadata.json").read_bytes())
    assert meta["study"]["id"] == "djia_momentum_holdout_2025_v1"
    assert meta["parent_study_id"] == "djia_2021_2024_v1"
    assert meta["diagnostic_checks"] == source.checks and meta["replay_reference"] == reference
    assert meta["observed_snapshot_sha256"] is None
    assert meta["checks"]["source_tables_sha256"] == diagnostic_hashes(source)
    for entry in meta["additional_tables"].values():
        assert len(read_csv_round_trip(output / entry["path"])) == entry["row_count"]
    decisions = read_csv_round_trip(output / "decisions.csv")
    pd.testing.assert_frame_equal(decisions, source.decisions, check_exact=True)
    assert len(decisions) == 32 and decisions.train_start.iloc[0] == "2025-01-03"
    assert (decisions.train_end < decisions.test_start).all()
    assert decisions.test_end.iloc[-1] == "2025-12-05"
    calendar = read_csv_round_trip(output / "calendar.csv")
    assert calendar.decision_date.tolist() == DATES[40:-1].strftime("%Y-%m-%d").tolist()
    assert calendar.common.sum() == 172 and (calendar.market_asof < calendar.decision_date).all()
    assert calendar.selected_parameter_value.tolist() == decisions.selected_parameter_value.repeat(6).tolist()
    daily = read_csv_round_trip(output / "daily.csv")
    assert daily.end_date.max() == "2025-12-05"
    assert daily.query("delay == 1 and horizon == 20").decision_date.max() == "2025-11-05"
    comparison = read_csv_round_trip(output / "comparison.csv")
    assert len(comparison) == 40 and comparison.primary.sum() == 4 and comparison.origins.eq(172).all()
    assert comparison.origins_prior.eq(982).all() and comparison.delay.eq(1).all()
    aliases = read_csv_round_trip(output / "aliases.csv")
    assert len(aliases) == 608 and aliases.test_id.nunique() == 544
    year = aliases.loc[aliases.source.eq("yearly")]
    common = aliases.loc[aliases.source.eq("results") & aliases["sample"].eq("common")]
    assert len(year) == 40 and set(year.test_id) == set(common.loc[common.delay.eq(1), "test_id"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()
