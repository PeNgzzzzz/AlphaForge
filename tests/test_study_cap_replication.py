"""Lock lineage, admission timing and a small two-year offline replay."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics import cap_replication as analysis
from alphaforge.analytics import universe_controls
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import WorkflowError
from alphaforge.data.market_data import validate_traded_closes
from alphaforge.research import cap_replication as annual
from alphaforge.research.momentum_inference import draw_starts


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import study_cap_replication
        yield study_cap_replication


def test_new_windows_precede_every_previous_input_and_anchor_matches_prior_digest(runner):
    plan = runner.load_plan()
    template = runner._toml("djia_walk_forward")
    for name, path in [
        ("data", runner.CACHE / "market.csv"), ("benchmark", runner.CACHE / "market.csv"),
        ("memberships", runner.RAW / "changes.csv"),
    ]:
        assert (runner.CONFIG / plan.pipeline[name]["path"]).resolve() == path
        template[name]["path"] = plan.pipeline[name]["path"]
    assert plan.pipeline == template
    study = plan.protocol["study"]
    assert study["years"] == [2018, 2019] and study["discovery"] == 2025
    assert study["first_prior_price"] == "2020-11-03"
    assert plan.protocol["periods"]["2018"]["last"] < plan.protocol["periods"]["2019"]["opening"]
    assert plan.protocol["periods"]["2019"]["last"] < study["first_prior_price"]
    assert plan.support["parent_sha256"] == "0c871a6190f77593ee3c39e83c5853523f3bbd05c07bc1aa8ead64baffdc15d0"
    expected = "627613b333d58335608d3fd2631e70504064fb8a8682f1ad1422d4c984207406"
    assert runner.prepare._sha256(runner.prepare.LOCK) == expected
    assert plan.protocol["replication"]["family_size"] == 54 and plan.controls["family_size"] == 36
    assert "tables_sha256" not in plan.lock
    reference = json.loads(runner.REFERENCE.read_bytes())
    assert reference["lock_sha256"] == runner.prepare._sha256(runner.prepare.LOCK)
    assert {"support", "gap_checks", "missing_endpoints", "replication"} <= reference["tables_sha256"].keys()
    prior = runner.discovery_table()
    focal = prior.query("metric == 'spread' and contrast == 'index_small_minus_large' and rule == 'interaction'")
    assert len(prior) == 54 and focal.holm.item() == .0135
    with pytest.raises(WorkflowError, match="outside"):
        runner.load_year(plan, 2025)


def test_locked_historical_evidence_has_distinct_securities_and_dated_terms(runner):
    rows = read_csv_round_trip(runner.RAW / "securities.csv")
    assert not rows.duplicated(["year", "permno"]).any()
    assert not rows.duplicated(["year", "symbol"]).any()
    assert rows.loc[rows.role.ne("opening_only"), "price_matches"].gt(0).all()
    names = rows.loc[rows.year.eq(2019)].set_index("symbol")
    assert names.loc["FOX", "permno"] != names.loc["FOX-NEW", "permno"]
    opening = runner._roster_file("opening", "schedule_filed", "shares_filed")
    assert opening.groupby("year").size().tolist() == [1505, 1506]
    rated = opening.loc[opening.status.eq("rated")]
    assert rated.groupby("year").size().tolist() == [1376, 1381]
    assert (rated.shares_filed.dt.year == rated.year - 1).all()
    assert rated.shares_filed.dt.month.between(8, 12).all()
    terms = runner._roster_file("exits", "first_unquoted")
    gaps = runner._roster_file("gaps", "first_missing")
    assert terms.groupby(terms.first_unquoted.dt.year).size().tolist() == [51, 52]
    assert terms.cash.eq(0).sum() == 19 and terms.shares.eq(0).sum() == 65
    assert terms.source.str.startswith("https://").all() and len(gaps) == 7
    assert set(gaps.symbol).isdisjoint(terms.symbol)


@pytest.mark.parametrize("problem", ["output", "year", "override", "reference", "cache"])
def test_drift_or_overwrite_stops_before_training(runner, problem, tmp_path, monkeypatch):
    output = tmp_path / "replay"
    command = ["study", "--artifact-dir", str(output)]
    if problem == "output":
        output.mkdir()
        (output / "keep").write_text("original")
    if problem in ("year", "override"):
        command += ["--years", "2025"] if problem == "year" else ["--lookback", "10"]
    if problem == "reference":
        path = tmp_path / "different.json"
        path.write_text('{"lock_sha256": "different"}')
        monkeypatch.setattr(runner, "REFERENCE", path)
    if problem == "cache":
        monkeypatch.setattr(runner, "CACHE", tmp_path)
    monkeypatch.setattr(sys, "argv", command)
    monkeypatch.setattr(runner, "_fit", lambda *args: pytest.fail("Unexpected training"))
    with pytest.raises(SystemExit if problem in ("year", "output", "override") else WorkflowError):
        runner.main()
    if output.exists():
        assert problem == "output" and (output / "keep").read_text() == "original"


def test_local_projection_uses_security_year_and_preserves_midpoint_evidence(runner, tmp_path):
    path = tmp_path / "archive.zip"
    securities = pd.DataFrame({"year": [2018, 2018], "permno": [10001, 10002], "role": ["index", "opening_only"]})
    periods = {"2018": {"base": "2018-01-02", "last": "2018-01-03"}}
    with ZipFile(path, "w") as archive:
        archive.writestr("crsp_data_dump_daily.csv", (
            "PERMNO,date,SHRCD,EXCHCD,PRC,RET,other\n"
            "10001,2018-01-02,1,2,5.0,C,x\n10001,2018-01-03,1,2,-5.1,.01,x\n"
            "10001,2018-01-04,1,2,6.0,.01,x\n10001,2019-01-02,1,2,6.1,.01,x\n"
            "10002,2018-01-02,1,2,8.0,.01,x\n"
        ))
    assert runner.prepare.archive_slice(path, securities, periods) == (
        b"permno,date,price,daily_return\n10001,2018-01-02,5.0,C\n10001,2018-01-03,-5.1,.01\n"
    )


def test_distinct_joint_starts_have_the_preanalysis_hashes(runner):
    plan = runner.load_plan()
    for block in (20, 40, 60):
        streams = plan.lock["streams"]
        assert streams["2018"]["joint_starts"][str(block)] != streams["2019"]["joint_starts"][str(block)]
        for year in plan.protocol["study"]["years"]:
            starts = analysis.joint_starts(172, block, year, plan.inference["simulation"])
            assert hashlib.sha256(starts.tobytes()).hexdigest() == streams[str(year)]["joint_starts"][str(block)]


def _market(year, width):
    dates = pd.bdate_range(f"{year}-01-03", periods=43, name="date").astype("datetime64[ns]")
    base, sessions = dates[0], dates[1:]
    symbols = [f"{group}{i:02}" for group in "ABC" for i in range(width)]
    tiers = np.repeat(np.arange(3), width)
    memberships = pd.DataFrame({
        "symbol": symbols, "index_name": np.repeat(["SP500", "SP400", "SP600"], width),
        "effective_date": base, "is_member": True,
    })
    classification = pd.DataFrame({
        "band": tiers, "cap_usd": np.arange(len(symbols), 0, -1), "industry": "Example",
    }, index=pd.Index(symbols, name="symbol"))
    rng = np.random.default_rng(year)
    prices = []
    for i, symbol in enumerate(symbols):
        keep = np.ones(len(sessions), dtype=bool)
        if symbol == "A13":
            keep[26:] = False
        if symbol == "C00":
            keep[30] = False
        changes = rng.uniform(-.01, .01, size=len(sessions)) + (i % width) * .002
        if symbol == "C00":
            changes[:] = -.04
        levels = (1 + changes).cumprod() * 100
        prices.append(pd.DataFrame({
            "date": sessions[keep], "symbol": symbol, "close": levels[keep].round(6),
            "raw_close": levels[keep] / 10, "level": levels[keep],
        }))
    history = validate_traded_closes(pd.concat(prices, ignore_index=True), source="example")
    terms = pd.DataFrame([{
        "symbol": "A13", "successor": "B03", "cash": 2., "shares": 1.,
        "first_unquoted": sessions[26], "max_contingent": 0.,
    }])
    gaps = pd.DataFrame({"symbol": ["C00"], "first_missing": [sessions[30]], "through": [sessions[30]]})
    benchmark = pd.DataFrame({"date": sessions, "benchmark_return": 0.})
    return annual.AnnualMarket(sessions, benchmark, memberships, history, terms, gaps, classification)


def _short_study(runner):
    plan = runner.load_plan()
    years = plan.protocol["study"]["years"]
    markets = {year: _market(year, 14) for year in years}
    simulation = {**plan.inference["simulation"], "draws": 19, "block_lengths": [4], "primary_block": 4}
    stream = draw_starts(10, 4, draws=19, seed=simulation["seed"])
    specs, streams = {}, {}
    for year, market in markets.items():
        grid = market.dates
        specs[str(year)] = {
            "base": market.memberships.effective_date.min(), "decision": grid[23], "last_common": grid[32],
            "schedule_filed": grid[22],
        }
        keys = universe_controls.priority_keys(market.classification.index, draws=3, seed=simulation["seed"])
        joint = analysis.joint_starts(10, 4, year, simulation)
        streams[str(year)] = {
            "joint_starts": {"4": hashlib.sha256(joint.tobytes()).hexdigest()},
            "priorities": hashlib.sha256(keys.tobytes()).hexdigest(),
        }
    schedule = {**plan.protocol["study"], "sessions": 42, "folds": 3, "common_dates": 10}
    training = {**plan.pipeline["study"], "train_periods": 24}
    # The config parser checks file paths even for these in-memory markets.
    # Use the bundled examples so the synthetic runs never need local archives.
    pipeline = {**plan.pipeline, "study": training}
    pipeline["data"] = {**pipeline["data"], "path": "../../data/raw/sample_daily_ohlcv.csv"}
    pipeline["benchmark"] = {**pipeline["benchmark"], "path": "../../data/raw/example_benchmark_returns.csv"}
    return replace(
        plan, protocol={**plan.protocol, "study": schedule, "periods": specs}, maximum_horizon=8,
        annual_starts={"4": hashlib.sha256(stream.tobytes()).hexdigest()},
        controls={**plan.controls, "draws": 3}, lock={**plan.lock, "streams": streams},
        inference={**plan.inference, "simulation": simulation}, pipeline=pipeline,
        indices={name: {**settings, "seats": 14} for name, settings in plan.indices.items()},
    ), markets


def test_no_backfilled_seats_or_compressed_quote_gaps_and_no_early_classification(runner):
    plan, markets = _short_study(runner)
    market = markets[2018]
    origins, pools, coverage, cohort = runner.audit_year(plan, market, 2018)
    assert len(origins) == 10 and len(coverage) == 3 * len(market.dates)
    seats = pools["sp600"][1].seats.C00
    assert seats.iloc[29] and not seats.iloc[30:].any()
    assert cohort.loc[(market.dates[29], "C00"), "missing_entry"]
    assert cohort.loc[(market.dates[24], "C00"), "missing_end"]
    assert not cohort.loc[(market.dates[25], "A13"), "missing_entry"]
    period = plan.protocol["periods"]["2018"]
    with pytest.raises(WorkflowError, match="calendar"):
        annual.common_origins(
            market.dates, {**period, "schedule_filed": origins[0]}, train=24, maximum_horizon=8, delay=1,
        )


def test_both_years_from_cash_through_paired_inference_and_publication(runner, monkeypatch, tmp_path):
    plan, markets = _short_study(runner)
    monkeypatch.setattr(runner, "load_year", lambda plan, year: markets[year])
    runs = {year: runner.analyze_year(plan, year) for year in markets}
    for year, data in runs.items():
        assert len(data["gap_checks"]) == 3
        assert data["missing_endpoints"].symbol.to_list() == ["C00", "C00"]
        assert len(data["fold_comparison"]) == 3 and data["fold_comparison"].common_dates.sum() == 10
        assert data["event_coverage"].candidate_rows.item() == 3
        assert data["settlements"].stock_delivered_weight.gt(0).any()
        for pool, rows in data["training_daily"].groupby("pool"):
            net = rows.pivot(index="date", columns="parameter_value", values="net_return")
            assert net.shape == (36, 3) and net.index.year.min() == net.index.year.max() == year
            assert net.iloc[0].eq(0.).all()
            for fold in data["fold_comparison"].itertuples():
                score = (1 + net.loc[fold.train_start:fold.train_end]).prod() - 1
                assert score.idxmax() == getattr(fold, pool)
        assert data["evaluation"].groupby("decision_date").size().nunique() > 1
    prior = runner.discovery_table()
    tables = runner.combine(plan, runs, prior)
    assert len(tables["paired_blocks"]) == 3 * 54 and len(tables["parent_paired_blocks"]) == 3 * 36
    assert not tables["replication"].formal_available.any()
    assert tables["replication"].focal.sum() == 1
    focus = tables["results"].query("focal").set_index("period").difference
    assert focus["joint"] == pytest.approx((focus["2018"] + focus["2019"]) / 2)
    with pytest.raises(WorkflowError, match="locked"):
        runner.paired_analysis(plan, {2018: runs[2018], 2025: runs[2019]})
    with pytest.raises(WorkflowError, match="boundary"):
        runner.paired_analysis(plan, {2019: runs[2018], 2018: runs[2019]})

    reference = {
        "study_id": plan.lock["study_id"], "lock_sha256": runner.prepare._sha256(runner.prepare.LOCK),
        "tables_sha256": runner.result_hashes(tables),
    }
    destination = tmp_path / "out"
    ref = tmp_path / "reference.json"
    monkeypatch.setattr(runner, "REFERENCE", ref)
    monkeypatch.setattr(runner, "load_plan", lambda: plan)
    monkeypatch.setattr(runner, "analyze_year", lambda plan, year: runs[year])
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(destination)])
    modified = {**reference["tables_sha256"], "missing_endpoints": "removed"}
    ref.write_text(json.dumps({**reference, "tables_sha256": modified}))
    with pytest.raises(WorkflowError, match="missing_endpoints"):
        runner.main()
    assert not destination.exists()
    ref.write_text(json.dumps(reference))
    runner.main()
    assert {path.stem for path in destination.glob("*.csv")} == set(tables)
    assert (destination / "cap_replication.png").read_bytes().startswith(b"\x89PNG")
    assert "Formal replication unavailable" in (destination / "report.txt").read_text()
    metadata = json.loads((destination / "metadata.json").read_bytes())
    assert metadata["replay_reference"] == reference
    hashes = metadata["module_sha256"]
    assert not any(name.startswith("alphaforge.cli.") for name in hashes)
    for name in (
        "research.training", "research.walk_forward", "research.out_of_sample", "research.settled_training",
        "backtest.constraints", "backtest.costs", "backtest.engine", "backtest.positions",
        "backtest.schedule", "backtest.settlements", "backtest.validation",
    ):
        source = Path("src/alphaforge", *name.split(".")).with_suffix(".py")
        assert hashes[f"alphaforge.{name}"] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_identical_source_cases_reproduce_the_complete_parent_family(runner, monkeypatch):
    import study_cap_source_check as sources

    plan, markets = _short_study(runner)
    monkeypatch.setattr(runner, "load_year", lambda plan, year: markets[year])
    runs = {year: runner.analyze_year(plan, year) for year in markets}
    reference = runner.result_hashes(runner.combine(plan, runs, runner.discovery_table()))
    unchanged = {key: runs for key in sources.CASES}
    comparison = sources.compare_cases(plan, unchanged, reference)
    assert len(comparison["paired_blocks"]) == 4 * 3 * 54
    assert len(comparison["parent_paired_blocks"]) == 4 * 3 * 36
    assert len(comparison["results"]) == 12 and comparison["results"].change.eq(0).all()
    assert comparison["results"].nonadditivity.dropna().eq(0).all()
    assert not comparison["decisions"].changed.any()
    assert not comparison["replication"].formal_available.any()
    assert set(comparison["results"].period) == {"2018", "2019", "joint"}
    with pytest.raises(WorkflowError, match="original replication"):
        sources.compare_cases(plan, unchanged, {**reference, "training_daily": "changed"})


def test_unchanged_price_replays_preserve_both_families_and_settlement_weights(runner, monkeypatch):
    import study_cap_official as study

    plan, markets = _short_study(runner)
    monkeypatch.setattr(runner, "load_year", lambda plan, year: markets[year])
    runs = {year: runner.analyze_year(plan, year) for year in markets}
    parent = runner.combine(plan, runs, runner.discovery_table())
    hashes = runner.result_hashes(parent)
    anchor = pd.DataFrame({"case": "marks", "table": list(hashes), "sha256": list(hashes.values())})
    one = study.replay.combined(plan, "marks", runs, anchor)
    with pytest.raises(WorkflowError, match="control marks"):
        study.replay.combined(plan, "marks", runs, anchor.assign(sha256="changed"))
    cases = [{k: t.assign(case=case) for k, t in one.items()} for case in study.summary.AGAINST]
    gaps = parent["missing_endpoints"][["year", "decision_date", "symbol"]].assign(reason="sample")
    results = study.assemble(plan, cases, [{"gaps": gaps}], parent["event_coverage"][["symbol"]])
    assert len(results["paired_blocks"]) == 10 * 3 * 54
    assert len(results["parent_paired_blocks"]) == 10 * 3 * 36
    assert results["results"].increment.eq(0).all()
    assert results["fold_effects"].contribution.eq(0).all()
    assert results["decisions"].changed.eq(False).all()
    assert results["settlements"].contribution_error.abs().max() < 1e-14


def test_vacancy_analysis_from_two_cash_restarts_through_both_paired_families(runner, monkeypatch):
    import cap_vacancy_replay as replay

    plan, markets = _short_study(runner)
    # Put the exit in the mid cap tier, with a simultaneous SmallCap halt.
    for year, market in markets.items():
        moved = market.memberships.index_name.replace({"SP500": "SP400", "SP400": "SP500"})
        markets[year] = replace(market, memberships=market.memberships.assign(index_name=moved))
    monkeypatch.setattr(runner, "load_year", lambda plan, year: markets[year])
    runs = {year: runner.analyze_year(plan, year) for year in markets}
    hashes = runner.result_hashes(runner.combine(plan, runs, runner.discovery_table()))
    anchor = pd.DataFrame({"case": "marks", "table": list(hashes), "sha256": list(hashes.values())})
    prior = replay.prices.combined(plan, "marks", runs, anchor)
    module = replay.inputs
    monkeypatch.setattr(module, "CASES", ("marks",))
    monkeypatch.setattr(module.official.summary, "AGAINST", {"marks": "marks"})
    monkeypatch.setattr(replay.prices, "scenarios", lambda *args: ({"marks": args[4].history}, {}))
    monkeypatch.setattr(module, "fund_check", lambda *args: pd.DataFrame())
    monkeypatch.setattr(replay.evidence, "audit", lambda *args: {})
    spec = {
        "coverage": {
            "all_vacancies": 56, "common_vacancies": 20, "common_days_with_vacancies": 14,
            "common_pool_days_with_vacancies": 20, "common_unquoted": 16, "common_short": 4, "common_surplus": 0,
        },
        "stress": {"removed": 20}, "limits": runner._toml("cap_vacancies")["limits"],
    }
    choices = module.official.summary.decisions(prior["local_decisions"], prior["candidates"], prior["fold_comparison"])
    inputs = module.Inputs(
        plan=plan, spec=spec, prices={}, rules={}, checks={}, sources={}, otc=pd.Series(dtype=float),
        choices=choices, daily=prior["daily"], funds=pd.DataFrame(),
        digests=anchor.pivot(index="case", columns="table", values="sha256"),
        tests={k: prior[k] for k in ("paired_blocks", "parent_paired_blocks")},
    )
    result = replay.run(inputs)
    daily = result["daily"]
    assert len(daily) == 20 and daily.group.eq("both").sum() == 6
    assert daily.columns[-3:].tolist() == ["case", "large_lookback", "small_lookback"]
    assert len(result["removed"]) == len(result["proxy"]) == daily.vacancies.sum() == 20
    assert result["contributions"].joint_bp.sum() == pytest.approx(daily.interaction.mean() * 1e4)
    assert result["bounds"].groupby("period").size().to_dict() == {"2018": 8, "2019": 8, "joint": 8}
    expected = {"paired_blocks": 54, "parent_paired_blocks": 36}
    for _, group in result["stress_tests"].groupby(["mode", "period"]):
        assert group.groupby("family").size().to_dict() == expected
    assert len(result["stress_choices"]) == 18
    assert not result["stress_settlements"].empty and result["stress_settlements"].symbol.eq("A13").all()
    damaged = daily.copy()
    damaged.loc[0, "extra"] += .01
    with pytest.raises(WorkflowError, match="independent"):
        replay.validate_daily(plan, {**result, "daily": damaged})
    with pytest.raises(WorkflowError, match="complete aligned"):
        replay.inference.inference(plan, daily.iloc[:-1], spec["limits"])
    changed = replace(plan, lock={"streams": {"2018": {"joint_starts": {"4": "wrong"}}}})
    with pytest.raises(WorkflowError, match="joint stream"):
        replay.inference.inference(changed, daily, spec["limits"])


def test_default_full_seat_requirement_survives_the_optional_vacancy_diagnostic():
    base, *dates = pd.date_range("2018-01-02", periods=4)
    events = pd.DataFrame({
        "symbol": ["A", "B"], "effective_date": base, "index_name": "SP400", "is_member": True,
    })
    data = pd.DataFrame({
        "symbol": ["A"] * 3 + ["B"] * 2, "close": 100., "date": dates + dates[:2],
        "is_universe_eligible": [False, True, True, False, True],
    })
    settings = {"symbols": 2, "index": "SP400", "opening_members": 2, "seats": 2, "priority_prefix": "test"}
    kwargs = dict(settings=settings, opening=base, lookback=1)
    with pytest.raises(WorkflowError, match="Insufficient"):
        annual.momentum_universe.decision_universe(data, events, **kwargs)
    checked = annual.momentum_universe.decision_universe(data, events, allow_vacancies=True, **kwargs)
    assert checked.coverage.selected.tolist() == [0, 2, 1]


@pytest.mark.parametrize("issue", ["different_date", "unknown_winner", "order", "missing_fold", "none"])
def test_each_path_uses_one_lookback_on_every_seat_before_inspecting_labels(issue):
    dates = pd.bdate_range("2019-03-04", periods=2)
    keys = pd.MultiIndex.from_tuples([
        (dates[0], "A"), (dates[0], "B"), (dates[1], "C"),
    ], names=["decision_date", "symbol"])
    cohort = pd.DataFrame({"tier": [0, 1, 2], "outcome": [np.nan, .1, -.1]}, index=keys)
    scores = pd.DataFrame({5: [1, 2, 3], 10: [4, 5, 6], 20: [7, 8, 9]}, index=keys)
    calendars = {
        name: pd.DataFrame({
            "date": dates + pd.Timedelta(1, unit="D"), "decision_date": dates, "fold_index": [1, 2],
            "selected_parameter_value": values, "common": True,
        })
        for name, values in {"sp500": [5, 20], "sp400": [10, 5], "sp600": [20, 10]}.items()
    }
    if issue == "different_date":
        calendars["sp400"].loc[0, "decision_date"] = dates[-1]
    if issue == "unknown_winner":
        calendars["sp600"].loc[0, "selected_parameter_value"] = 7
    if issue == "order":
        scores = scores.iloc[::-1]
    if issue == "missing_fold":
        calendars["sp500"]["fold_index"] = 1
    if issue != "none":
        with pytest.raises(WorkflowError):
            annual.transport(dates, cohort, calendars, scores, reference=20, folds=2)
        return
    scored = annual.transport(dates, cohort, calendars, scores, reference=20, folds=2)
    assert scored["rolling"].tolist() == [1, 2, 9]
    assert scored.sp400.tolist() == [4, 5, 3] and scored.sp600.tolist() == [7, 8, 6]
    assert scored.fixed_20.tolist() == [7, 8, 9] and pd.isna(scored.outcome.iloc[0])
    other = annual.transport(dates, cohort.assign(outcome=2.), calendars, scores, reference=20, folds=2)
    pd.testing.assert_frame_equal(other.drop(columns="outcome"), scored.drop(columns="outcome"))
