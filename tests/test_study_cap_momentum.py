"""Offline checks of historical inputs, pre-outcome locks and study publication."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics.universe_controls import priority_keys
from alphaforge.backtest import BacktestError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import WorkflowError
from alphaforge.data import load_memberships, validate_ohlcv
from alphaforge.experiments.fingerprints import table_digest
from alphaforge.research import cap_training, load_experiment_inputs
from alphaforge.research.momentum_hypotheses import diagnostic_hashes
from alphaforge.research.momentum_inference import draw_orders, draw_starts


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
        import study_cap_momentum

        yield study_cap_momentum


def test_lock_adds_only_new_pools_and_controls_and_preserves_the_original_design(runner):
    plan = runner._locked_spec()
    sha = runner.parent.original._sha256
    assert sha(runner.PROTOCOL) == "adf6b6f4cb5cd8bb6bbbdf5bd3327b341a128833ed3e8e415bd9e65207d9c421"
    assert sha(runner.LOCK) == "8626c782b8b534ec82cad837701c425739659eb9d5682856e31efebb39296278"
    assert sha(runner.parent.LOCK) == "8d9d6f102848287187eb80761f70257734204b53ac0e54a262db12a6b1c86498"
    assert plan.lock["permutation_sha256"]["sp500"] == plan.previous.lock["permutation_sha256"]
    reference = json.loads(runner.REFERENCE.read_bytes())
    assert reference["lock_sha256"] == sha(runner.LOCK) and "comparison_sha256" not in plan.lock
    assert reference["sp500"]["source_tables_sha256"] == json.loads(
        runner.parent.REFERENCE.read_bytes()
    )["source_tables_sha256"]
    controls = plan.protocol["controls"]
    assert controls["draws"] == 2048 and controls["family_size"] == 36
    opening = runner._opening(plan)
    assert len(opening) == 1506 and opening.industry.nunique() == 73
    assert opening.shares_filed.dropna().between("2024-08-01", "2024-12-31").all()
    assert opening.groupby("index_name").cap_usd.count().to_dict() == {"SP500": 459, "SP400": 358, "SP600": 544}
    assert opening.band.value_counts().to_dict() == {-1: 145, 0: 453, 1: 454, 2: 454}
    assert (opening.loc[opening.index_name.eq("SP400"), "band"] == 0).sum() == 43
    sim = plan.previous.inference["simulation"]
    keys = priority_keys(opening.index, draws=controls["draws"], seed=sim["seed"])
    assert hashlib.sha256(keys.tobytes()).hexdigest() == plan.lock["priorities_sha256"]
    for length in sim["block_lengths"]:
        starts = draw_starts(172, length, draws=sim["draws"], seed=sim["seed"])
        assert hashlib.sha256(starts.tobytes()).hexdigest() == plan.lock["paired_starts_sha256"][str(length)]
    for key in ("sp400", "sp600"):
        raw = plan.previous.config
        section = plan.protocol[key]
        expected = {
            **raw,
            "study": {**raw["study"], "id": plan.lock["study_id"], "members_per_date": int(key[2:])},
            "universe": {**raw["universe"], "required_membership_indexes": [key.upper()]},
            **{name: {**raw[name], "path": section[name]} for name in ("data", "memberships")},
        }
        assert plan.config(key) == expected


@pytest.mark.parametrize(("key", "count", "changes"), [("sp400", 401, 25), ("sp600", 602, 52)])
def test_actual_historical_membership_and_opening_only_removal(runner, key, count, changes):
    pool = runner._locked_spec().protocol[key]
    path = runner.PROTOCOL.parent / pool["memberships"]
    events = load_memberships(path)
    assert events.effective_date.isin(DATES).all() and len(events) == count + 2 * changes
    assert events.is_member.eq(False).sum() == changes
    changed = read_csv_round_trip(path, parse_dates=["effective_date"])
    assert changed.loc[changed.effective_date.gt(DATES[0]), "announcement"].str.startswith("https://").all()
    delta = events.assign(change=np.where(events.is_member, 1, -1)).groupby("effective_date").change.sum()
    assert delta.cumsum().eq(count).all()
    quotes, settings = runner._project_roster(events, pool, DATES[0], DATES[1])
    assert quotes.symbol.nunique() == settings["symbols"]
    if key == "sp600":
        assert "IBTX" not in set(quotes.symbol) and settings["symbols"] == 653
        assert quotes[quotes.symbol.eq("SNDK")].effective_date.to_list() == list(pd.to_datetime([
            "2025-02-25", "2025-11-28",
        ]))
        with pytest.raises(WorkflowError, match="first input"):
            runner._project_roster(events, pool, DATES[0], DATES[2])
    else:
        assert len(quotes) == len(events) and settings["symbols"] == 426


def test_reject_cross_index_overlap_before_sampling(runner, monkeypatch):
    plan = runner._locked_spec()
    sp500 = load_memberships(plan.previous.paths["memberships"])
    ticker = sp500.loc[sp500.effective_date.eq(DATES[0]), "symbol"].iloc[0]

    def corrupt(path):
        events = load_memberships(path)
        if events.index_name.iloc[0] == "SP400":
            name = events.loc[events.effective_date.eq(DATES[0]), "symbol"].iloc[0]
            events["symbol"] = events.symbol.replace({name: ticker})
        return events

    monkeypatch.setattr(runner, "load_memberships", corrupt)
    with pytest.raises(WorkflowError, match="Overlapping"):
        runner._opening(plan)


@pytest.mark.parametrize("field", ["PROTOCOL", "PRICES", "CASH", "SUPPLEMENTS"])
def test_refuse_input_drift_before_retrieval(runner, tmp_path, monkeypatch, field):
    prepare = runner.prepare
    path = getattr(prepare, field)
    changed = tmp_path / path.name
    changed.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(prepare, field, changed)
    with pytest.raises(WorkflowError, match="specification"):
        prepare._prepare(tmp_path, fetch=True, supplement=None)
    with pytest.raises(WorkflowError, match="specification"):
        runner._locked_spec()


def test_never_replace_a_mismatched_slice(runner, tmp_path):
    prepare = runner.prepare
    expected = {"slice": hashlib.sha256(b"correct").hexdigest()}
    target = tmp_path / "quotes.csv"
    paths = {"slice": target}
    with pytest.raises(WorkflowError, match="Revised"):
        prepare._install(paths, {"slice": b"different"}, expected)
    assert not target.exists()
    prepare._install(paths, {"slice": b"correct"}, expected)
    target.write_bytes(b"edited")
    with pytest.raises(WorkflowError, match="Refusing"):
        prepare._install(paths, {"slice": b"correct"}, expected)
    assert target.read_bytes() == b"edited"


def test_archive_stays_offline_by_default(runner, tmp_path, monkeypatch):
    prepare = runner.prepare
    plan = prepare.parent._locked_spec()
    benchmark = tmp_path / "calendar.csv"
    benchmark.write_text("date,benchmark_return\n2025-01-03,0.01\n", encoding="utf-8")
    original = plan.parent
    anchor = replace(
        original, protocol={"paths": {"benchmark": str(benchmark)}},
        lock={"inputs_sha256": {"benchmark": prepare.parent.original._sha256(benchmark)}},
    )
    monkeypatch.setattr(prepare.parent, "_locked_spec", lambda: replace(plan, parent=anchor))
    monkeypatch.setattr(prepare, "_dolt_query", lambda _: pytest.fail("no online lookup"))
    with pytest.raises(WorkflowError, match="Missing"):
        prepare._prepare(tmp_path, fetch=False, supplement=None)


def test_archive_retries_a_provider_timeout_and_rejects_row_limit_or_wrong_query(runner, monkeypatch):
    prepare = runner.prepare
    queries = []

    def run(args, **kwargs):
        request = unquote(args[-1]).split("?q=")[-1]
        queries.append(request)
        return SimpleNamespace(stdout=json.dumps({
            "sql_query": request, "query_execution_status": "Error" if len(queries) == 1 else "Success",
            "query_execution_message": "context deadline exceeded",
            "rows": [{"date": "2025-01-03", "act_symbol": "A"}],
        }))

    monkeypatch.setattr(prepare.subprocess, "run", run)
    monkeypatch.setattr(prepare.time, "sleep", lambda _: None)
    assert len(prepare._dolt_table("ohlcv", ["A"], ["2025-01-03"], "commit")) == 1
    assert len(queries) == 2 and queries[1] == queries[0] and "as of 'commit'" in queries[0]
    for sql in ["changed", "requested"]:
        data = {"sql_query": sql, "query_execution_status": "RowLimit", "rows": []}
        monkeypatch.setattr(prepare.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=json.dumps(data)))
        with pytest.raises(WorkflowError):
            prepare._dolt_query("requested")


def test_reject_unbound_reference_nonempty_output_or_override(runner, tmp_path, monkeypatch):
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"lock_sha256": "changed"}), encoding="utf-8")
    monkeypatch.setattr(runner, "REFERENCE", ref)
    out = tmp_path / "output"
    args = ["study", "--artifact-dir", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(WorkflowError, match="Replay reference"):
        runner.main()
    monkeypatch.setattr(sys, "argv", [*args, "--draws", "3"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        runner.main()


def test_overall_claim_needs_four_stable_endpoints_with_the_same_sign(runner):
    table = pd.DataFrame({"stable": [True] * 4, "direction": [-1] * 4})
    assert runner._overall(table)
    assert not runner._overall(table.iloc[:3])
    assert not runner._overall(table.assign(direction=[-1, -1, -1, 1]))
    assert not runner._overall(table.assign(stable=[True, True, False, True]))


def test_training_hashes_normalize_only_the_unused_ic_without_changing_output():
    table = pd.DataFrame({"train_mean_ic": [.003], "train_cumulative_return": [.003]})
    baseline = cap_training.training_hashes({"candidates": table})
    next_value = np.nextafter(.003, 1.)
    varied = table.assign(train_mean_ic=next_value)
    assert cap_training.training_hashes({"candidates": varied}) == baseline
    assert varied.train_mean_ic.item() == next_value
    for name in table:
        value = next_value if name == "train_cumulative_return" else .003001
        assert cap_training.training_hashes({"candidates": table.assign(**{name: value})}) != baseline


@pytest.mark.parametrize("requirement", ["held symbols", "targets from 2025-01-03"])
def test_training_audit_requires_a_terminal_gap_and_reproduces_the_exact_exposure(monkeypatch, requirement):
    weighted = pd.DataFrame({"symbol": ["X", "X", "Y"], "date": DATES[1:4]})
    inputs = SimpleNamespace(config=None)
    candidate = {"parameter_value": 10, "weighted": weighted}
    detail = f"{DATES[3].date()}: missing prices for {requirement}: X."

    def check(frame, *, config, return_panel=False):
        if not return_panel:
            raise BacktestError(detail)
        assert frame.date.max() == DATES[2]
        return None, frame.assign(target_weight=[.4, 0.], post_return_weight=[0., 1e-14])

    monkeypatch.setattr(cap_training, "run_backtest_with_config", check)
    row = cap_training._availability(candidate, inputs, DATES[3])
    assert row["through"] == str(DATES[2].date())
    assert row["weight"] == (1e-14 if requirement == "held symbols" else .4)
    restored = pd.concat([weighted, pd.DataFrame({"symbol": ["X"], "date": DATES[4:5]})])
    with pytest.raises(BacktestError):
        cap_training._availability({**candidate, "weighted": restored}, inputs, DATES[4])
    detail = "unexpected price error"
    with pytest.raises(BacktestError, match="unexpected"):
        cap_training._availability(candidate, inputs, DATES[3])


def _demo(runner, plan, tmp_path, *, interrupt_both=False):
    """Use a synthetic 30-stock anchor, two smaller panels and two mid-test exits."""
    parent = plan.previous.parent
    sha = runner.parent.original._sha256
    config = parent.config
    market = np.resize([.002] * 35 + [-.004] * 35 + [.04, -.06] * 18 + [.07, -.035] * 18, len(DATES) - 1)
    benchmark = tmp_path / "benchmark.csv"
    pd.DataFrame({"date": DATES[1:], "benchmark_return": market}).to_csv(benchmark, index=False)
    rng = np.random.default_rng(23)

    def prices(symbols, path, *, exit_first=False):
        frame = pd.MultiIndex.from_product([DATES[1:], symbols], names=["date", "symbol"]).to_frame(index=False)
        if exit_first:
            target = frame.symbol.eq(symbols[0])
            frame = frame.loc[~(target & frame.date.ge(DATES[90]))].copy()
        levels = rng.uniform(80, 120, len(frame))
        # For settlement tests both acquired names are held. In the parent
        # fixture only M00 interrupts local training.
        growth = 1.1 if symbols[0] == "M00" or (interrupt_both and symbols[0] == "S00") else .985
        levels[frame.symbol.eq(symbols[0])] = 120 * growth ** np.arange(frame.symbol.eq(symbols[0]).sum())
        frame.assign(open=levels, high=levels, low=levels, close=levels, volume=100).to_csv(path, index=False)

    anchor_events = load_memberships(runner.PROTOCOL.parent / config["memberships"]["path"])
    anchor = anchor_events.symbol.tolist()
    path = tmp_path / "anchor.csv"
    prices(anchor, path)
    config = {
        **config, "data": {"path": str(path)},
        "benchmark": {**config["benchmark"], "path": str(benchmark)},
    }
    inputs = {"large": load_experiment_inputs(runner.parse_pipeline_config(config, config_path=runner.PROTOCOL))}
    sources = {"large": runner.momentum_diagnostics.run_momentum_diagnostics(
        inputs["large"], config["study"], parent.diagnostics,
    )}
    # Supply dated coverage for the anchor on the same sessions as both smaller pools.
    universe = runner.momentum_universe.decision_universe(
        inputs["large"].dataset, anchor_events, opening=parent.protocol["study"]["membership_asof"],
        settings={"index": "DJIA", "symbols": len(anchor), "opening_members": len(anchor),
                  "seats": len(anchor), "priority_prefix": "DJIA"},
        lookback=max(config["study"]["values"]),
    )
    data = {"large": {
        "coverage": universe.coverage, "candidates": pd.DataFrame({"synthetic": [True]}),
        "exit_exposure": pd.DataFrame({"synthetic": [True]}),
    }}
    sim = {**parent.inference["simulation"], "draws": 39}
    prior = replace(
        parent, config=config, inference={**parent.inference, "simulation": sim},
        lock={**parent.lock, "inputs_sha256": {"benchmark": sha(benchmark)}},
    )
    audit = tmp_path / "price_audit.csv"
    audit.write_text("symbol,source\nM00,dolt\n", encoding="utf-8")
    controls = {**plan.protocol["controls"], "draws": 4}
    protocol = {**plan.protocol, "controls": controls, "study": {**plan.protocol["study"], "input_audit": str(audit)}}
    lock = {"study_id": "demo", "inputs_sha256": {}, "files_sha256": {}}
    plan = replace(plan, protocol=protocol, lock=lock, previous=replace(plan.previous, parent=prior))
    names = anchor.copy()
    counts = {"sp500": len(anchor), "sp400": 20, "sp600": 25}
    for tier, key in [("mid", "sp400"), ("small", "sp600")]:
        size = counts[key]
        symbols = [f"{tier[0].upper()}{i:02d}" for i in range(size + 1)]
        names.extend(symbols[:-1])
        roster, path = tmp_path / f"{key}_events.csv", tmp_path / f"{key}.csv"
        events = pd.DataFrame({
            "symbol": [*symbols[:-1], symbols[0], symbols[-1]], "index_name": key.upper(),
            "effective_date": [DATES[0]] * size + [DATES[89]] * 2,
            "is_member": [True] * size + [False, True],
        })
        if key == "sp600":
            events = pd.concat([events, pd.DataFrame({
                "symbol": "ABSENT", "index_name": "SP600", "effective_date": DATES[:2],
                "is_member": [True, False],
            })])
        events.to_csv(roster, index=False)
        prices(symbols, path, exit_first=True)
        protocol[key] = {
            "seats": size, "symbols": len(symbols), "opening_members": size, "priority_prefix": key,
            "memberships": str(roster), "data": str(path), "index": key.upper(),
        }
        if key == "sp600":
            protocol[key].update(opening_only=["ABSENT"], opening_members=size + 1, symbols=size + 2)
        lock["inputs_sha256"][key], lock["files_sha256"][roster.name] = sha(path), sha(roster)
        claims = pd.DataFrame({"date": DATES[90:], "symbol": symbols[0], "base": 30., "upper": 30.})
        sources[tier], inputs[tier], data[tier] = runner._tier(
            plan, key, sources["large"], inputs["large"].benchmark_data, claims,
        )

    classification = pd.DataFrame({
        "symbol": names, "industry": "Banks", "band": np.arange(len(names)) % 3,
        "cap_usd": np.arange(len(names), 0, -1),
    }).set_index("symbol").sort_index()
    seed, draws = sim["seed"], sim["draws"]

    def digest(array):
        return hashlib.sha256(array.tobytes()).hexdigest()

    lock["priorities_sha256"] = digest(priority_keys(classification.index, draws=controls["draws"], seed=seed))
    lock["permutation_sha256"] = {k: digest(draw_orders(n, seed=seed, draws=draws)) for k, n in counts.items()}
    spans = sorted({193 - delay - horizon for delay in (0, 1) for horizon in (1, 3, 5, 10, 20)})
    for block in sim["block_lengths"]:
        starts = [draw_starts(span, block, draws=draws, seed=seed) for span in spans]
        lock.setdefault("paired_starts_sha256", {})[str(block)] = digest(starts[0])
        stream = b"".join(array.tobytes() for array in starts)
        lock.setdefault("bootstrap_starts_sha256", {})[str(block)] = hashlib.sha256(stream).hexdigest()
    return plan, sources, inputs, data, classification


def test_offline_synthetic_replay_keeps_exit_labels_and_publishes_the_full_family(
    runner, tmp_path, monkeypatch, capsys,
):
    plan, sources, inputs, data, table = _demo(runner, runner._locked_spec(), tmp_path)
    paired = runner.momentum_cap.compare_capitalizations(
        sources, table, controls=plan.protocol["controls"], inference=plan.previous.inference, lock=plan.lock,
    )
    ref = {
        "study_id": "demo", "lock_sha256": runner.parent.original._sha256(runner.LOCK),
        "comparison_sha256": runner._comparison_hashes(paired),
    }
    for tier, key in runner.INDICES.items():
        ref[key] = {"checks": sources[tier].checks, "source_tables_sha256": diagnostic_hashes(sources[tier])}
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(ref), encoding="utf-8")
    output = tmp_path / "demo"
    monkeypatch.setattr(runner, "REFERENCE", path)
    monkeypatch.setattr(runner, "_locked_spec", lambda: plan)
    monkeypatch.setattr(runner, "_diagnostics", lambda *_: (sources, inputs, data, table, None))
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(output)])
    runner.main()
    assert (output / "report.txt").read_text(encoding="utf-8") == capsys.readouterr().out
    assert (output / "cap_momentum.png").read_bytes().startswith(b"\x89PNG")
    metadata = json.loads((output / "metadata.json").read_bytes())

    def read(name):
        return read_csv_round_trip(output / f"{name}.csv")

    for key, info in metadata["additional_tables"].items():
        assert len(read(key)) == info["row_count"]
    assert read("results").groupby("index_name").size().to_dict() == {"SP500": 544, "SP400": 544, "SP600": 544}
    coverage = read("coverage")
    assert coverage.index_name.unique().tolist() == ["SP500", "SP400", "SP600"]
    for _, rows in coverage.groupby("index_name"):
        assert rows.date.tolist() == DATES[1:].strftime("%Y-%m-%d").tolist()
    assert len(read("industry_counts")) == 172 and len(read("control_draws")) == 4 * 15 * 2
    assert len(read("contrasts")) == 36 and len(read("paired_blocks")) == 108
    assert metadata["stable_gradient"] == runner._overall(read("stability"))
    local = read("local_decisions")
    assert 0 < len(local.query("index_name == 'SP400'")) < 32
    assert len(local.query("index_name == 'SP600'")) == 32
    assert read("training_audit").query("index_name == 'SP400'").symbol.eq("M00").all()
    assert read("results").query("index_name == 'SP400'").rolling_source.eq("SP500").all()
    assert read("results").query("index_name == 'SP600'").rolling_source.eq("SP600").all()
    assert "refit_mid" not in set(read("panels").panel)
    assert "refit_small" in set(read("panels").panel)
    assert "ABSENT" not in set(read("scores").symbol)
    pd.testing.assert_series_equal(sources["mid"].calendar.selected_parameter_value,
                                   sources["large"].calendar.selected_parameter_value)
    labels = read("labels")
    for name in ("M00", "S00"):
        cash = labels[labels.symbol.eq(name)]
        assert cash.decision_date.max() == str(DATES[89].date())
        assert cash.iloc[-1].d1_h5 == 0
    with pytest.raises(WorkflowError, match="weekly ranks"):
        runner._analysis(plan, sources, table, {**ref, "sp500": {"checks": {}}})


def test_settled_replay_publishes_local_paths_for_all_folds_and_keeps_parent_controls(
    runner, tmp_path, monkeypatch, capsys,
):
    import study_cap_settlement as settled

    setup = settled._locked_spec()
    prior, previous, inputs, data, classification = _demo(
        runner, setup.prior, tmp_path, interrupt_both=True,
    )
    original = runner.momentum_cap.compare_capitalizations(
        previous, classification, controls=prior.protocol["controls"],
        inference=prior.previous.inference, lock=prior.lock,
    )
    original["labels"] = runner._stack(previous, data)["labels"]
    lock = {
        **setup.lock,
        "complete_prefix": {runner.INDICES[t]: len(data[t]["local_decisions"]) for t in ("mid", "small")},
        "parent_checks_sha256": {k: table_digest(original[k]) for k in setup.lock["parent_checks_sha256"]},
    }
    assert all(0 < folds < 32 for folds in lock["complete_prefix"].values())
    plan = replace(setup, prior=prior, lock=lock)

    def checks(sources):
        return {
            key: {"checks": sources[t].checks, "source_tables_sha256": diagnostic_hashes(sources[t])}
            for t, key in runner.INDICES.items()
        }

    parent_ref = tmp_path / "prior.json"
    parent_ref.write_text(json.dumps(checks(previous)), encoding="utf-8")
    monkeypatch.setattr(runner, "REFERENCE", parent_ref)
    claims = tmp_path / "claims.csv"
    pd.concat([pd.DataFrame({"date": DATES[90:], "symbol": name, "base": 30., "upper": 30.})
               for name in ("M00", "S00")]).to_csv(claims, index=False)
    prior.protocol["study"]["claims"] = str(claims)
    successor = pd.DataFrame({
        "date": inputs["large"].benchmark_data.date, "symbol": "OUT",
        "open": 15., "high": 15., "low": 15., "close": 15., "volume": 100,
    })
    quotes = validate_ohlcv(pd.concat([inputs["mid"].market_data, inputs["small"].market_data, successor]))
    quotes["raw_close"] = quotes.close
    terms = pd.DataFrame({
        "symbol": ["M00", "S00"], "first_unquoted": DATES[90],
        "cash": [30., 0.], "successor": [None, "OUT"], "shares": [0., 2.],
    })
    monkeypatch.setattr(settled, "_market", lambda *_: (quotes, terms))
    sources, evidence = settled._refit(plan, previous, inputs, data)
    tables = settled._analysis(plan, sources, classification)
    ref = {
        **checks(sources), "lock_sha256": settled.original._sha256(settled.LOCK),
        "study_id": lock["study_id"], "comparison_sha256": settled._comparison_hashes({**evidence, **tables}),
    }
    path, output = tmp_path / "ref.json", tmp_path / "settled"
    path.write_text(json.dumps(ref), encoding="utf-8")
    monkeypatch.setattr(settled, "REFERENCE", path)
    monkeypatch.setattr(settled, "_locked_spec", lambda: plan)
    monkeypatch.setattr(runner, "_diagnostics", lambda *_: (previous, inputs, data, classification, None))
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(output)])
    settled.main()

    def read(name):
        return read_csv_round_trip(output / f"{name}.csv")

    assert (output / "report.txt").read_text(encoding="utf-8") == capsys.readouterr().out
    assert (output / "cap_settlement.png").read_bytes().startswith(b"\x89PNG")
    metadata = json.loads((output / "metadata.json").read_bytes())
    for key, info in metadata["additional_tables"].items():
        assert len(read(key)) == info["row_count"]
    results = read("results")
    assert results.rolling_source.equals(results.index_name)
    assert len(results) == 3 * 544 and len(read("matrix")) == 18
    assert len(read("decisions")) == 96 and len(read("fold_comparison")) == 32
    assert len(read("parent_contrasts")) == 36 and len(read("contrasts")) == 54
    assert len(read("paired_blocks")) == 162 and len(read("attribution_daily")) == 1032
    assert len(read("training_daily")) == 6 * 226
    events = read("settlements")
    assert len(events) == 6 and events.post_return_weight.eq(0).all()
    assert events.cash_received_weight.gt(0).any() and events.stock_delivered_weight.gt(0).any()
    assert "OUT" not in set(read("scores").symbol) | set(read("labels").symbol)
    credited = read("inventory").query("symbol == 'OUT'")
    assert credited.target_weight.eq(0).all() and credited.stock_received_weight.gt(0).any()
    assert credited.turnover_contribution.gt(0).any()
