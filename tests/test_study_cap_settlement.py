"""Freeze settlement behavior, data lineage, cutoffs and study publication."""

import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from alphaforge.cli import settled_training
from alphaforge.cli.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

ROOT = Path(__file__).resolve().parents[1]
DATES = pd.bdate_range("2025-06-02", periods=7)


@pytest.fixture(scope="module")
def runner():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        import study_cap_settlement

        yield study_cap_settlement


def test_lock_precedes_the_new_reference_and_preserves_every_parent_input(runner):
    plan = runner._locked_spec()
    sha = runner.original._sha256
    assert sha(runner.PROTOCOL) == "1714c3b7a93d1d2ef2f95288f1a82f0beae811a2e1ac6f012a2a8a7f4e56da42"
    assert sha(runner.LOCK) == "0cb793c01f28703e7f9d942401ffc9aec438196aa7c3e77fc4f716e5e36c5a57"
    assert plan.lock["complete_prefix"] == {"sp400": 13, "sp600": 17}
    assert plan.protocol["comparison"]["family_size"] == 2 * (2 * 9 + 3 * 3)
    assert plan.prior.protocol["controls"]["family_size"] == 36
    assert plan.prior.previous.inference["study"]["family_size"] == 544
    assert "comparison_sha256" not in plan.lock
    previous = json.loads(runner.parent.REFERENCE.read_bytes())
    reference = json.loads(runner.REFERENCE.read_bytes())
    assert reference["lock_sha256"] == sha(runner.LOCK)
    assert reference["sp500"] == previous["sp500"]
    for name in ("sp400", "sp600"):
        checks = reference[name]["checks"]
        assert "rolling_source" not in checks
        assert checks["weekly_ranks_sha256"]["fixed"] == previous[name]["checks"]["weekly_ranks_sha256"]["fixed"]
        for field in ("coverage_sha256", "seat_mask_sha256"):
            assert checks[field] == previous[name]["checks"][field]
        assert previous[name]["source_tables_sha256"]["labels"] == reference[name]["source_tables_sha256"]["labels"]
        assert set(checks["local_sha256"]) == {
            "training_daily", "settlements", "inventory", "candidates", "local_decisions",
        }
    terms = read_csv_round_trip(runner.PROTOCOL.parent / plan.protocol["settlement"]["terms"])
    assert len(terms) == 29 and terms.symbol.is_unique
    assert terms.shares.eq(0).sum() == 18 and terms.cash.eq(0).sum() == 9
    assert (terms.cash.gt(0) & terms.shares.gt(0)).sum() == 2


@pytest.mark.parametrize("dependency", ["protocol", "parent", "raw", "reference", "output", "override"])
def test_drift_or_unsafe_output_stops_before_replay(runner, monkeypatch, tmp_path, dependency):
    plan = runner._locked_spec()
    path = tmp_path / "modified"
    path.write_text("{}", encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(output)])
    if dependency == "raw":
        monkeypatch.setattr(runner, "RAW", tmp_path)
        with pytest.raises(WorkflowError, match="Missing or altered"):
            runner._market(plan, DATES)
        return
    if dependency == "protocol":
        monkeypatch.setattr(runner, "PROTOCOL", path)
    if dependency == "parent":
        monkeypatch.setattr(runner.parent, "REFERENCE", path)
    if dependency == "reference":
        path.write_text(json.dumps({"lock_sha256": "drift"}), encoding="utf-8")
        monkeypatch.setattr(runner, "REFERENCE", path)
    if dependency == "output":
        output.mkdir()
        (output / "keep").write_text("original", encoding="utf-8")
    if dependency == "override":
        monkeypatch.setattr(sys, "argv", sys.argv + ["--lookback", "20"])
    monkeypatch.setattr(runner.parent, "_diagnostics", lambda *_: pytest.fail("Unexpected replay"))
    with pytest.raises(SystemExit if dependency in ("output", "override") else WorkflowError):
        runner.main()
    if output.exists():
        assert dependency == "output" and (output / "keep").read_text() == "original"


def _book():
    def prices(name, dates):
        return pd.DataFrame({
            "symbol": name, "date": dates, "open": 100., "high": 100., "low": 100.,
            "close": 100., "raw_close": 20., "volume": 500.,
        })

    quotes = pd.concat([
        prices("A", DATES[:3]), prices("B", DATES), prices("C", DATES), prices("D", DATES[:6]),
    ], ignore_index=True)
    weighted = quotes.loc[quotes.symbol.ne("C")].drop(columns="raw_close").assign(portfolio_weight=0.)
    terms = pd.DataFrame({
        "symbol": ["A", "D"], "first_unquoted": [DATES[3], DATES[6]], "cash": [2., 30.],
        "shares": [1., 0.], "successor": ["C", None],
    })
    return quotes, weighted, terms


@pytest.mark.parametrize("target", [0., 1e-14])
def test_append_external_quotes_only_after_selection_and_never_beyond_cutoff(target):
    quotes, weights, terms = _book()
    weights.loc[0, "portfolio_weight"] = target
    frame, current = settled_training.execution_frame(weights, quotes, terms, DATES[5])
    assert current.symbol.tolist() == ["A"]
    other = frame.loc[frame.symbol.eq("C")]
    assert other.date.tolist() == list(DATES[3:6] if target else DATES[3:4])
    assert other.portfolio_weight.eq(0).all()
    assert frame.date.max() == DATES[5]
    prefix, none = settled_training.execution_frame(weights, quotes, terms, DATES[2])
    assert none.empty
    pd.testing.assert_frame_equal(prefix, frame.loc[frame.date.le(DATES[2])].reset_index(drop=True))
    # A later training cutoff cannot change the known price history.
    quotes.loc[quotes.date.gt(DATES[5]), "close"] = 999.
    repeated, _ = settled_training.execution_frame(weights, quotes, terms, DATES[5])
    pd.testing.assert_frame_equal(frame, repeated, check_exact=True)
    quotes.loc[0, "close"] = 999.
    with pytest.raises(WorkflowError, match="reproduce"):
        settled_training.execution_frame(weights, quotes, terms, DATES[5])


def test_event_reconciliation_needs_each_candidate_and_the_correct_nominal_ratio(runner):
    quotes, _, terms = _book()
    priced = runner._settlement_prices(terms, quotes, DATES[5])
    assert priced.in_training.tolist() == [True, False]
    assert priced.gross_multiplier.tolist() == [1.1, 1.5]
    assert priced.last_date.tolist() == [DATES[2], DATES[5]]
    events = pd.DataFrame({
        "symbol": "A", "date": DATES[3], "first_unquoted": DATES[3], "parameter_value": [5, 10, 20],
        "post_return_weight": 0., "asset_return": .1,
    })
    runner._check_events({"terms": priced, "settlements": events}, [5, 10, 20])
    for changed in (
        events.iloc[:-1], events.assign(parameter_value=5), events.assign(post_return_weight=1e-14),
        events.assign(asset_return=.2), events.assign(first_unquoted=DATES[2]),
    ):
        with pytest.raises(WorkflowError, match="event replay"):
            runner._check_events({"terms": priced, "settlements": changed}, [5, 10, 20])
    with pytest.raises(WorkflowError, match="successor"):
        runner._settlement_prices(terms, quotes.loc[quotes.symbol.ne("C")], DATES[5])
