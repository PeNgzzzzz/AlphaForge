"""Synthetic end-to-end coverage of the frozen inference study."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_diagnostics import MomentumDiagnostics, run_momentum_diagnostics
from alphaforge.cli.momentum_hypotheses import HypothesisPanel, build_hypotheses, diagnostic_hashes
from alphaforge.cli.momentum_inference import (
    MomentumInference, draw_orders, draw_starts, run_momentum_inference,
)
from alphaforge.cli.pipeline import ExperimentInputs, load_experiment_inputs
from alphaforge.common.csv_io import read_csv_round_trip

ROOT = Path(__file__).resolve().parents[1]
DATES = pd.bdate_range("2023-11-09", periods=74)
STUDY = {
    "id": "fixture", "members_per_date": 10, "fixed_reference": 20, "parameter_name": "lookback",
    "values": [5, 10, 20], "train_periods": 24, "test_periods": 6,
    "selection_metric": "cumulative_return", "test_start": str(DATES[24].date()),
    "test_end": str(DATES[71].date()),
}
PARENT = {
    "study": {
        "id": "signal_fixture", "parent": "fixture", "horizons": [1, 3, 5],
        "primary_horizon": 5, "quantiles": 5, "max_age": 5, "hac_lags": 5,
    },
    "market": {"window": 2, "high_volatility": 0.20},
}
PROTOCOL = {
    "study": {
        "id": "inference_fixture", "parent": "signal_fixture", "primary_rules": ["fixed_20", "rolling"],
        "primary_delay": 1, "primary_horizon": 5, "metrics": ["rank_ic", "spread"],
        "alternative": "two-sided", "alpha": 0.05, "family_size": 312,
    },
    "simulation": {
        "draws": 99, "seed": 77, "block_lengths": [3, 4, 5], "primary_block": 4,
        "tie_tolerance": 1e-12,
    },
}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory, djia_config) -> ExperimentInputs:
    root = tmp_path_factory.mktemp("inference")
    symbols = list("ABCDEFGHIJK")
    index = pd.MultiIndex.from_product([DATES, symbols], names=["date", "symbol"])
    prices = np.random.default_rng(51).uniform(90, 120, size=(len(DATES), len(symbols)))
    prices[:, 1] = prices[:, 0]  # Ties in both scores and forward outcomes.
    close = prices.ravel()
    index.to_frame(index=False).assign(
        open=close, high=close, low=close, close=close, volume=1000,
    ).to_csv(root / "prices.csv", index=False)
    pd.DataFrame({
        "symbol": symbols + ["D", "K"], "index_name": "DJIA",
        "effective_date": [DATES[0]] * 11 + [DATES[42]] * 2,
        "is_member": [True] * 10 + [False, False, True],
    }).to_csv(root / "members.csv", index=False)
    pd.DataFrame({
        "date": DATES, "benchmark_return": np.resize([.002, .003, -.006, -.005, .035, -.06], len(DATES)),
    }).to_csv(root / "spy.csv", index=False)
    config = djia_config(
        root / "prices.csv", memberships=root / "members.csv", benchmark=root / "spy.csv",
    )
    return load_experiment_inputs(config)


@pytest.fixture(scope="module")
def source(inputs: ExperimentInputs) -> MomentumDiagnostics:
    return run_momentum_diagnostics(inputs, STUDY, PARENT)


@pytest.fixture(scope="module")
def panel(source: MomentumDiagnostics) -> HypothesisPanel:
    return build_hypotheses(source, PROTOCOL["study"])


@pytest.fixture(scope="module")
def reference(source: MomentumDiagnostics) -> dict:
    hashes = {}
    years = source.calendar.loc[source.calendar.common].groupby("year").size()
    spans = sorted(set(years.tolist() + list(range(43, 49))))
    for block in (3, 4, 5):
        digest = hashlib.sha256()
        for span in spans:
            generator = np.random.Generator(np.random.PCG64([77, 7, 0, span, block]))
            starts = generator.integers(span, size=(99, (span + block - 1) // block), dtype=np.uint16)
            digest.update(starts.astype("<u2").tobytes())
        hashes[str(block)] = digest.hexdigest()
    raw = np.random.PCG64([77, 7, 1]).random_raw((99, 10))
    permutations = np.argsort(raw, axis=1, kind="stable").astype("<u2")
    return {
        "source_tables_sha256": diagnostic_hashes(source), "bootstrap_starts_sha256": hashes,
        "permutation_sha256": hashlib.sha256(permutations.tobytes()).hexdigest(),
    }


@pytest.fixture(scope="module")
def result(source: MomentumDiagnostics, reference: dict) -> MomentumInference:
    output = run_momentum_inference(source, PROTOCOL, reference=reference)
    assert diagnostic_hashes(source) == reference["source_tables_sha256"]
    return output


def test_complete_family_retains_aliases_without_charging_twice(
    source: MomentumDiagnostics, result: MomentumInference,
) -> None:
    table, links = result.summary, result.aliases
    assert len(table) == table.test_id.nunique() == 312
    assert len(links) == 336 and len(result.blocks) == 3 * len(table)
    assert result.families.tests.eq(312).all() and table.primary.sum() == 4
    assert table[table.primary].origins.eq(43).all()
    assert len(result.primary_draws) == 99 and result.primary_draws.shape[1] == 9
    for name, frame in [
        ("results", source.summary), ("decay", source.decay),
        ("regimes", source.regimes), ("yearly", source.yearly),
    ]:
        rows = links[links.source.eq(name)]
        assert rows.groupby("metric").source_row.nunique().eq(len(frame)).all()
    aliased = links.query("rule == 'rolling' and metric == 'spread' and delay == 1")
    one = aliased.query("horizon == 1 and sample == 'common'")
    assert set(one.source) == {"results", "decay"} and one.test_id.nunique() == 1
    five = aliased.query("horizon == 5 and sample in ['available', 'common']")
    assert len(five) == 2 and five.test_id.nunique() == 1
    assert table.query("sample == 'yearly'").span.eq(table.query("sample == 'yearly'").origins).all()


def test_permuted_primary_draws_match_direct_stock_reassignment_with_ties(
    source: MomentumDiagnostics, result: MomentumInference,
) -> None:
    slots = result.slots.pivot(index="decision_date", columns="slot", values="symbol")
    assert slots.loc[DATES[42], 3] == "D" and slots.loc[DATES[43], 3] == "K"
    assert slots[4].eq("E").all()
    orders = draw_orders(10, draws=3, seed=77)
    scores = source.scores.query("rule == 'rolling'").set_index(["decision_date", "symbol"])
    labels = source.labels.set_index(["decision_date", "symbol"]).d1_h5
    for draw, order in enumerate(orders):
        ics, spreads = [], []
        for date in source.calendar.loc[source.calendar.common, "decision_date"]:
            names = slots.loc[date].tolist()
            rank = scores.loc[date].loc[names]
            outcomes = labels.loc[date].loc[names].iloc[order].reset_index(drop=True)
            score = rank.score.reset_index(drop=True)
            group = rank["quantile"].reset_index(drop=True)
            ics.append(score.rank().corr(outcomes.rank()))
            spreads.append(outcomes[group.eq(5)].mean() - outcomes[group.eq(1)].mean())
        saved = result.primary_draws.iloc[draw]
        assert saved.perm_rolling_rank_ic == pytest.approx(np.mean(ics), abs=1e-14)
        assert saved.perm_rolling_spread == pytest.approx(np.mean(spreads), abs=1e-14)


def test_resampled_dates_match_paired_paths_and_do_not_compress_regime_gaps(
    panel: HypothesisPanel, result: MomentumInference,
) -> None:
    starts = draw_starts(43, 4, draws=99, seed=77)
    dates = ((starts[:, :, None] + np.arange(4)) % 43).reshape(99, -1)[:, :43]
    focus = panel.tests[panel.tests.primary]
    for index, row in focus.iterrows():
        explicit = panel.paths[dates, index].mean(axis=1)
        column = f"boot_{row.rule}_{row.metric}"
        np.testing.assert_allclose(result.primary_draws[column], explicit, atol=1e-14, rtol=0)
    sparse = panel.tests.query("sample in ['weekly', 'regime'] and delay == 1 and horizon == 5")
    for index, row in sparse.iterrows():
        path = panel.paths[dates, index]
        valid = np.isfinite(path).any(axis=1)
        means = np.nanmean(path[valid], axis=1)
        saved = result.summary.loc[index]
        assert saved.boot_valid_draws == len(means) and saved.boot_empty_draws == 99 - len(means)
        assert saved.boot_low == pytest.approx(np.quantile(means, .025))
        assert saved.boot_high == pytest.approx(np.quantile(means, .975))
        assert np.isnan(saved.boot_support_min) and np.isnan(saved.boot_support_max)


def test_multiple_testing_includes_nonprimary_rows_and_each_length_separately(
    result: MomentumInference,
) -> None:
    main = result.summary
    for group in [main.rename(columns=lambda x: x.removeprefix("perm_")),
                  *(part for _, part in result.blocks.groupby("block_length"))]:
        raw = group.p.to_numpy()
        np.testing.assert_allclose((1 + group.exceedances) / (1 + group.valid_draws), raw)
        # Test the step-down and step-up formulas directly, without cumulative scans.
        ordered = sorted(raw)
        for i in [0, 9, len(raw) - 1]:
            holm = max((len(raw) - j) * p for j, p in enumerate(ordered) if p <= raw[i])
            bh = min(len(raw) * p / (j + 1) for j, p in enumerate(ordered) if p >= raw[i])
            assert group.holm.iloc[i] == pytest.approx(min(1, holm))
            assert group.bh.iloc[i] == pytest.approx(min(1, bh))
    saved = result.blocks[result.blocks.block_length.eq(4)]
    np.testing.assert_array_equal(saved.p, main.boot_p)
    np.testing.assert_array_equal(saved.holm, main.boot_holm)
    np.testing.assert_array_equal(saved.bh, main.boot_bh)


def test_random_streams_share_draw_prefixes_and_distinguish_block_plans() -> None:
    a = draw_starts(55, 10, draws=17, seed=12)
    b = draw_starts(55, 11, draws=17, seed=12)
    np.testing.assert_array_equal(a[:5], draw_starts(55, 10, draws=5, seed=12))
    assert not np.array_equal(a[:, :5], b)
    orders = draw_orders(30, draws=30, seed=21)
    np.testing.assert_array_equal(orders[:3], draw_orders(30, draws=3, seed=21))
    assert not np.array_equal(orders, draw_orders(30, draws=30, seed=22))
    with pytest.raises(WorkflowError):
        draw_starts(5, 6, draws=5, seed=7)
    with pytest.raises(WorkflowError):
        draw_orders(5, draws=True, seed=1)


def test_source_drift_missing_origins_and_wrong_permutations_fail_closed(
    source: MomentumDiagnostics, reference: dict,
) -> None:
    bad = replace(source, labels=source.labels.iloc[1:].copy())
    with pytest.raises(WorkflowError, match="Diagnostic tables"):
        run_momentum_inference(bad, PROTOCOL, reference=reference)
    with pytest.raises(WorkflowError, match="slot"):
        build_hypotheses(bad, PROTOCOL["study"])
    daily = source.daily.copy()
    daily.loc[0, "rank_ic"] += 0.05
    with pytest.raises(WorkflowError, match="Identity mapping"):
        build_hypotheses(replace(source, daily=daily), PROTOCOL["study"])
    with pytest.raises(WorkflowError, match="family size"):
        build_hypotheses(source, {**PROTOCOL["study"], "family_size": 336})
    trial = {**PROTOCOL, "study": {**PROTOCOL["study"], "alternative": "less"}}
    with pytest.raises(WorkflowError, match="two-sided"):
        run_momentum_inference(source, trial, reference=reference)
    with pytest.raises(WorkflowError, match="Permutation stream"):
        run_momentum_inference(source, PROTOCOL, reference={**reference, "permutation_sha256": "bad"})
    with pytest.raises(WorkflowError, match="Bootstrap starts"):
        run_momentum_inference(source, PROTOCOL, reference={**reference, "bootstrap_starts_sha256": {}})


def test_locked_real_protocol_pins_parent_and_all_random_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import study_momentum_inference as runner

    protocol, lock, parent, _, _ = runner._locked_spec()
    assert protocol["study"]["family_size"] == 704
    assert protocol["study"]["primary_horizon"] == parent["study"]["primary_horizon"] == 5
    assert protocol["simulation"] == {
        "draws": 99999, "seed": 20261217, "block_lengths": [20, 40, 60],
        "primary_block": 40, "tie_tolerance": 1e-12,
    }
    assert set(lock["bootstrap_starts_sha256"]) == {"20", "40", "60"}
    assert set(lock["source_tables_sha256"]) == {
        "calendar", "scores", "labels", "daily", "results", "decay", "regimes", "yearly",
    }
    changed = tmp_path / "changed"
    changed.write_bytes(runner.PROTOCOL.read_bytes().replace(b"99999", b"99998"))
    for target, field, message in [
        (runner, "PROTOCOL", "protocol"), (runner.diagnostics, "LOCK", "parent diagnostics"),
        (runner.diagnostics, "PROTOCOL", "Momentum protocol"), (runner.original, "LOCK", "original study"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(target, field, changed)
            with pytest.raises(WorkflowError, match=message):
                runner._locked_spec()


def test_locked_publication_has_replayable_tables_and_never_overwrites(
    inputs: ExperimentInputs, source: MomentumDiagnostics, result: MomentumInference,
    reference: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import study_momentum_inference as runner

    out = tmp_path / "inference"
    monkeypatch.setattr(runner, "_locked_spec", lambda: (PROTOCOL, reference, PARENT, {}, source.checks))
    monkeypatch.setattr(runner.original, "_frozen_inputs", lambda _: (inputs, STUDY, {}, None))
    argv = ["study_momentum_inference", "--artifact-dir", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--block-length", "2"])
    with pytest.raises(SystemExit, match="2"):
        runner.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    report = (out / "report.txt").read_text(encoding="utf-8")
    assert report == capsys.readouterr().out
    assert "312 distinct tests" in report and "Holm" in report
    assert (out / "momentum_inference.png").read_bytes().startswith(b"\x89PNG")
    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["checks"] == reference and metadata["diagnostic_checks"] == source.checks
    assert metadata["protocol"] == PROTOCOL and metadata["diagnostic_protocol"] == PARENT
    assert set(metadata["additional_tables"]) == {
        "calendar", "slots", "blocks", "families", "aliases", "primary_draws",
    }
    for name, entry in metadata["additional_tables"].items():
        assert len(read_csv_round_trip(out / f"{name}.csv")) == entry["row_count"]
    saved = read_csv_round_trip(out / "results.csv", dtype={"stratum": str})
    pd.testing.assert_frame_equal(result.summary, saved, check_exact=True)
    with pytest.raises(SystemExit, match="2"):
        runner.main()
