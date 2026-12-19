"""Lock, inputs and offline cross-universe experiment on a synthetic price vintage."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import universe_controls
from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_hypotheses import diagnostic_hashes
from alphaforge.cli.momentum_inference import draw_orders, draw_starts
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.data import load_memberships


ROOT = Path(__file__).resolve().parents[1]
CLOSED = [
    "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
    "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27",
]
DATES = pd.bdate_range("2025-01-02", "2025-12-05").difference(pd.to_datetime(CLOSED))


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        import study_sp500_momentum

        yield study_sp500_momentum


def test_pre_outcome_lock_preserves_djia_rules_rosters_and_simulations(runner):
    plan = runner._locked_spec()
    digest = runner.original._sha256(runner.LOCK)
    assert digest == "8d9d6f102848287187eb80761f70257734204b53ac0e54a262db12a6b1c86498"
    replay = json.loads(runner.REFERENCE.read_bytes())
    assert replay["universe_lock_sha256"] == digest
    assert "source_tables_sha256" not in plan.lock and len(replay["source_tables_sha256"]) == 8
    assert plan.lock["bootstrap_starts_sha256"] == plan.parent.lock["bootstrap_starts_sha256"]
    assert plan.inference["simulation"] == plan.parent.inference["simulation"]
    assert plan.inference["study"] == {**plan.parent.inference["study"], "family_size": 544}
    raw = plan.parent.config
    expected = {**raw, "study": {**raw["study"], "id": plan.lock["study_id"], "members_per_date": 500}}
    expected["universe"] = {**raw["universe"], "required_membership_indexes": ["SP500"]}
    for key in ("data", "memberships"):
        expected[key] = {**raw[key], "path": plan.protocol["paths"][key]}
    assert plan.config == expected
    for key in ("sizes", "memberships", "exits"):
        assert runner.original._sha256(plan.paths[key]) == plan.lock["inputs_sha256"][key]
    events = load_memberships(plan.paths["memberships"])
    opening = events[events.effective_date.eq(DATES[0])]
    assert len(opening) == 503 and opening.is_member.all()
    assert len(events) == 533 and events.symbol.nunique() == 518 and (~events.is_member).sum() == 15
    assert events.effective_date.isin(DATES).all() and events.index_name.eq("SP500").all()
    members = events.assign(change=np.where(events.is_member, 1, -1)).groupby("effective_date").change.sum()
    assert members.reindex(DATES, fill_value=0).cumsum().value_counts().to_dict() == {503: 231, 504: 2}
    changes = events[events.effective_date.gt(DATES[0])].set_index("symbol")
    assert changes.at["COIN", "effective_date"] == pd.Timestamp("2025-05-19")
    assert changes.at["SNDK", "effective_date"] == pd.Timestamp("2025-11-28")
    assert set(changes.loc[~changes.is_member].index) >= set(read_csv_round_trip(plan.paths["exits"]).symbol)
    symbols = pd.Index(sorted(events.symbol.unique()))
    dow = load_memberships(ROOT / "data/raw/djia_memberships_2025.csv")
    strata = universe_controls.size_strata(
        read_csv_round_trip(plan.paths["sizes"]), opening=pd.Index(opening.symbol), dow=pd.Index(dow.symbol),
        symbols=symbols, first_decision=DATES[40], controls=plan.protocol["controls"],
    )
    assert (strata < 0).sum() == 30 and (strata == 0).sum() == 15 and (strata == 1).sum() == 29
    priorities = universe_controls.priority_keys(
        symbols, draws=plan.protocol["controls"]["draws"], seed=plan.inference["simulation"]["seed"],
    )
    assert hashlib.sha256(priorities.tobytes()).hexdigest() == plan.lock["control_priorities_sha256"]


def test_reject_drift_in_earlier_studies_new_protocol_or_reference(runner, tmp_path, monkeypatch):
    for owner, key in [
        (runner, "PROTOCOL"), (runner.holdout, "LOCK"), (runner.holdout, "REFERENCE"),
        (runner.original, "CONFIG"),
    ]:
        changed = tmp_path / "changed"
        changed.write_bytes(getattr(owner, key).read_bytes() + b"\n")
        with monkeypatch.context() as patch:
            patch.setattr(owner, key, changed)
            with pytest.raises(WorkflowError):
                runner._locked_spec()
    changed.write_text(json.dumps({"universe_lock_sha256": "stale"}), encoding="utf-8")
    monkeypatch.setattr(runner, "REFERENCE", changed)
    target = tmp_path / "unused"
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(target)])
    with pytest.raises(WorkflowError, match="Replay reference"):
        runner.main()
    assert not target.exists()


def _hashes(tables):
    return {key: hashlib.sha256(value).hexdigest() for key, value in tables.items()}


@pytest.fixture
def synthetic(runner, tmp_path):
    plan = runner._locked_spec()
    parent = plan.parent
    roster = ROOT / "data/raw/djia_memberships_2025.csv"
    dow = list(load_memberships(roster).symbol)
    # One non-Dow cash acquisition, with a one-session lag to the replacement.
    initial = dow + [f"T{i:02d}" for i in range(35)]
    names = [*initial, "T35"]
    paths = {key: tmp_path / f"{key}.csv" for key in plan.paths}
    pd.DataFrame({
        "symbol": initial + ["T00", "T35"], "index_name": "SP500",
        "effective_date": [DATES[0]] * 65 + [DATES[89]] * 2, "is_member": [True] * 65 + [False, True],
    }).to_csv(paths["memberships"], index=False)
    pd.DataFrame({
        "symbol": initial, "as_of": "2024-12-31", "filed": "2025-02-27",
        "schedule_position": range(1, 66), "size_rank": range(65, 0, -1),
    }).to_csv(paths["sizes"], index=False)
    paths["exits"].write_text(
        f"symbol,first_unquoted,cash,successor,shares,max_contingent\nT00,{DATES[90].date()},35,,0,3\n",
        encoding="utf-8",
    )
    bars = pd.MultiIndex.from_product([DATES, [*names, "SPY"]], names=["date", "ticker"]).to_frame(index=False)
    bars = bars.loc[~(bars.ticker.eq("T00") & bars.date.ge(DATES[90]))].copy()
    close = np.random.default_rng(73).uniform(90, 130, len(bars))
    close[bars.ticker.eq("T00")] = 150 * .985 ** np.arange(90)
    market = np.resize([.002] * 35 + [-.004] * 35 + [.04, -.06] * 18 + [.07, -.035] * 18, len(DATES))
    close[bars.ticker.eq("SPY")] = 100 * np.cumprod(1 + market)
    bars = bars.assign(open=close, high=close, low=close, close=close, adj_close=close,
                       volume=1000, source="yahoo", stock_splits=0)
    path = tmp_path / "prices.parquet"
    bars.to_parquet(path, index=False)
    old_paths = {key: str(tmp_path / f"dow_{key}.csv") for key in ("data", "benchmark")}
    prior = runner.original._read_prices(path, roster, "SPY", parent.config["study"])
    parent = replace(
        parent, protocol={**parent.protocol, "paths": {**parent.protocol["paths"], **old_paths}},
        config={**parent.config, **{k: {**parent.config[k], "path": v} for k, v in old_paths.items()}},
        lock={**parent.lock, "inputs_sha256": {**parent.lock["inputs_sha256"], **_hashes(prior)}},
    )
    protocol = {
        **plan.protocol, "paths": {key: str(p) for key, p in paths.items()}, "first_quotes": {},
        "study": {**plan.protocol["study"], "opening_members": 65, "symbols": 66, "seats": 65},
        "controls": {**plan.protocol["controls"], "deciles": 1, "matched_counts": [30], "draws": 8},
    }
    plan = replace(plan, paths=paths, parent=parent, protocol=protocol)
    tables = runner._read_prices(plan, path, DATES[1:])
    hashes = {key: runner.original._sha256(p) for key, p in paths.items() if key not in tables}
    return replace(plan, lock={**plan.lock, "inputs_sha256": {**hashes, **_hashes(tables)}}), path


def test_changed_quotes_and_claims_cannot_replace_frozen_cache(runner, synthetic):
    plan, path = synthetic
    with pytest.raises(WorkflowError, match="Missing"):
        runner._inputs(plan, None)
    inputs, _, snapshot = runner._inputs(plan, path)
    assert snapshot == runner.original._sha256(path)
    offline, _, snapshot = runner._inputs(plan, None)
    assert snapshot is None
    pd.testing.assert_frame_equal(inputs.dataset, offline.dataset, check_exact=True)
    raw = pd.read_parquet(path)
    raw.loc[raw.ticker.eq("T18") & raw.date.eq(DATES[40]), "adj_close"] *= 1.01
    raw.to_parquet(path, index=False)
    with pytest.raises(WorkflowError, match="Revised S&P"):
        runner._inputs(plan, path)
    for key in ("claims", "sizes", "memberships", "exits", "data"):
        cached = plan.paths[key]
        saved = cached.read_bytes()
        cached.write_bytes(b"changed")
        with pytest.raises(WorkflowError, match="Changed"):
            runner._inputs(plan, None)
        assert cached.read_bytes() == b"changed"
        cached.write_bytes(saved)


def test_delayed_price_cannot_change_even_one_training_target(runner, synthetic):
    plan, raw = synthetic
    inputs, _, _ = runner._inputs(plan, raw)
    module = runner.momentum_universe
    study = plan.config["study"]
    events = load_memberships(plan.paths["memberships"])
    terms = {**runner.DELAYED_VALUATION, "symbol": "T00"}

    def audit(data, **overrides):
        universe = module.decision_universe(
            data, events, settings=plan.protocol["study"],
            opening=plan.parent.protocol["study"]["membership_asof"], lookback=20,
        )
        return module.audit_delayed_valuation(
            replace(inputs, dataset=data), universe, study, **{**terms, **overrides},
        )

    assert audit(inputs.dataset)["targets_unchanged"]
    with pytest.raises(WorkflowError, match="first training cutoff"):
        audit(inputs.dataset, priced=str(DATES[41].date()))
    for day in (DATES[8], pd.Timestamp(terms["effective"])):
        # Catch both an earlier target that could carry into the event and a
        # target selected because of the backdated value itself.
        changed = inputs.dataset.copy()
        changed.loc[changed.symbol.eq("T00") & changed.date.eq(day), ["high", "close"]] = 1000.0
        with pytest.raises(WorkflowError, match="training holdings"):
            audit(changed)


def _short_simulation(plan, symbols):
    # Keep all comparisons, shrink only the synthetic simulation count.
    simulation = {**plan.inference["simulation"], "draws": 99}
    seed = simulation["seed"]
    spans = sorted({193 - d - h for d in (0, 1) for h in (1, 3, 5, 10, 20)})
    hashes = {}
    for block in simulation["block_lengths"]:
        stream = b"".join(draw_starts(span, block, draws=99, seed=seed).tobytes() for span in spans)
        hashes[str(block)] = hashlib.sha256(stream).hexdigest()
    orders = draw_orders(65, draws=99, seed=seed)
    keys = universe_controls.priority_keys(symbols, draws=8, seed=seed)
    lock = {
        **plan.lock, "bootstrap_starts_sha256": hashes,
        "permutation_sha256": hashlib.sha256(orders.tobytes()).hexdigest(),
        "control_priorities_sha256": hashlib.sha256(keys.tobytes()).hexdigest(),
    }
    parent = replace(plan.parent, inference={**plan.parent.inference, "simulation": simulation})
    return replace(plan, parent=parent, lock=lock)


def test_offline_publication_preserves_the_exit_cohort_and_separates_refitting(
    runner, synthetic, tmp_path, monkeypatch, capsys,
):
    plan, raw = synthetic
    inputs, dow, _ = runner._inputs(plan, raw)
    parent = plan.parent
    prior = runner.momentum_diagnostics.run_momentum_diagnostics(dow, parent.config["study"], parent.diagnostics)
    universe = runner.momentum_universe.decision_universe(
        inputs.dataset, load_memberships(plan.paths["memberships"]), settings=plan.protocol["study"],
        opening=parent.protocol["study"]["membership_asof"], lookback=20,
    )
    source, _ = runner.momentum_universe.run_universe_diagnostics(
        inputs, universe, prior, plan.config["study"], parent.diagnostics,
        read_csv_round_trip(plan.paths["claims"], parse_dates=["date"]),
    )
    # Pin only the synthetic reference. Real studies have no override switches.
    plan = _short_simulation(plan, universe.quotes.columns)
    monkeypatch.setattr(runner, "DELAYED_VALUATION", {**runner.DELAYED_VALUATION, "symbol": "T00"})
    monkeypatch.setattr(runner, "_locked_spec", lambda: plan)
    for module, diagnostic in [(runner, source), (runner.holdout, prior)]:
        ref = tmp_path / f"{module.__name__}.json"
        ref.write_text(json.dumps({
            "study_id": plan.lock["study_id"], "universe_lock_sha256": runner.original._sha256(runner.LOCK),
            **diagnostic.checks, "source_tables_sha256": diagnostic_hashes(diagnostic),
        }), encoding="utf-8")
        monkeypatch.setattr(module, "REFERENCE", ref)
    output = tmp_path / "study"
    command = ["study", "--artifact-dir", str(output)]
    monkeypatch.setattr(sys, "argv", [*command, "--seats", "60"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", command)
    runner.main()
    assert (output / "report.txt").read_text(encoding="utf-8") == capsys.readouterr().out
    assert (output / "sp500_momentum.png").read_bytes().startswith(b"\x89PNG")
    meta = json.loads((output / "metadata.json").read_bytes())
    assert meta["observed_snapshot_sha256"] is None and meta["diagnostic_checks"] == source.checks
    assert meta["post_hoc_valuation_audit"]["targets_unchanged"] is True

    def table(key):
        return read_csv_round_trip(output / f"{key}.csv")

    for key, entry in meta["additional_tables"].items():
        assert len(table(key)) == entry["row_count"]
    assert len(table("results")) == 544 and len(table("aliases")) == 608
    assert len(table("candidates")) == 96 and table("comparison").primary.sum() == 4
    assert table("daily").end_date.max() == "2025-12-05"
    assert len(table("control_draws")) == 3 * 2 * 8
    slots = table("slots").pivot(index="decision_date", columns="slot", values="symbol")
    old = slots.loc[str(DATES[89].date())]
    new = slots.loc[str(DATES[90].date())]
    assert (old != new).sum() == 1 and new[old.eq("T00")].item() == "T35"
    labels = table("labels")
    cash = labels[labels.symbol.eq("T00")]
    assert cash.decision_date.max() == str(DATES[89].date()) and cash.iloc[-1].d1_h5 == 0
    assert cash.iloc[-2].d1_h5 == pytest.approx(35 / (150 * .985 ** 89) - 1, abs=1e-6)
    assert len(table("scores")) == 4 * 192 * 65
    effects = table("effects")
    assert len(effects) == 24
    fixed = effects[effects.rule.eq("fixed_20") & effects.effect.eq("refit")]
    assert fixed[["difference", "low", "high"]].eq(0).all().all()
    for _, rows in effects.groupby(["rule", "metric"]):
        total = rows.effect.eq("total")
        assert rows.loc[total, "difference"].item() == pytest.approx(rows.loc[~total, "difference"].sum())
    paths = table("panel_daily")
    assert len(paths) == 4 * 172 and paths.quoted_starts.isna().sum() == 4
    assert (paths.sp500 != paths.upper_claim).any()
    assert (paths[paths.rule.eq("rolling")].sp500 != paths[paths.rule.eq("rolling")].transferred).any()
    with pytest.raises(SystemExit, match="2"):
        runner.main()
