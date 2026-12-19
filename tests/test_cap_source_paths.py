"""Decompose the close comparison in the order fixed for the retrospective audit."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError


@pytest.fixture(scope="module")
def paths():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import verify_cap_paths
        yield verify_cap_paths


def _panels():
    days = ["2019-03-04", "2019-03-05", "2019-03-06", "2019-03-07"]
    choices = pd.DataFrame({
        "year": 2019, "pool": "sp500", "fold_index": [1, 2, 3],
        "changed": [True, False, False], "selected_parameter_value": [10, 5, 5],
        "selected_parameter_value_alternate": [20, 5, 5], "train_end": days[:-1],
        "test_start": days[1:], "test_end": days[1:],
    })
    calendar = choices[["year", "pool", "fold_index", "selected_parameter_value"]].assign(
        common=[True, True, False], date=days[1:], decision_date=days[:-1],
    )
    panels = pd.DataFrame({
        "decision_date": [days[0]] * 3 + [days[1]] * 3,
        "rule": ["fixed_20", "rolling", "sp600"] * 2, "metric": "spread",
        "index_large": 0.02, "index_small": [.05, .03, .07, .09, .05, .08],
    })
    daily = pd.DataFrame({
        "decision_date": [days[0], days[1]] * 2, "case": ["original"] * 2 + ["closes"] * 2,
        "interaction": [.04, .03, .025, .01],
    })
    return choices, calendar, panels, daily


def test_window_effect_uses_decision_date_and_prices_second(paths):
    choices, calendar, panels, daily = _panels()
    outcome = paths.path_effects(choices, calendar.iloc[::-1], panels.iloc[::-1], daily)
    assert outcome.decision_date.tolist() == ["2019-03-04", "2019-03-05"]
    assert outcome.selection.tolist() == pytest.approx([-.02, 0.])
    assert outcome.repricing.tolist() == pytest.approx([.005, -.02])
    assert (outcome.selection + outcome.repricing).tolist() == pytest.approx(outcome.change.tolist())


@pytest.mark.parametrize("error", [
    "other_winner", "other_pool", "flag", "wrong_session", "missing_day", "wrong_sign",
])
def test_path_audit_rejects_unsupported_or_misaligned_lookback_comparisons(paths, error):
    choices, calendar, panels, daily = _panels()
    if error == "other_winner":
        choices.loc[0, "selected_parameter_value_alternate"] = 5
    elif error == "other_pool":
        choices.loc[0, "pool"] = "sp600"
    elif error == "flag":
        choices.loc[0, "changed"] = False
    elif error == "wrong_session":
        calendar.loc[0, "date"] = "2019-03-06"
    elif error == "missing_day":
        daily = daily.iloc[1:]
    else:
        daily.loc[0, "interaction"] *= -1
    with pytest.raises(WorkflowError):
        paths.path_effects(choices, calendar, panels, daily)


def test_training_trace_checks_both_published_digests(paths, monkeypatch, tmp_path):
    parent = paths.parent
    monkeypatch.setattr(paths.prepare, "CACHE", tmp_path)
    quotes = tmp_path / "quotes.csv"
    quotes.write_text("date,symbol,dollars,volume\n2019-03-04,A,20,100\n")
    lock = {"cache": {"quotes.csv": parent.prepare._sha256(quotes)}}
    plan = SimpleNamespace(protocol={"study": {"years": [2019]}})
    study = {"closes": {"relative_tolerance": .01, "absolute_usd": .01}}
    books = {key: pd.DataFrame({"example": [1.]}) for key in paths.BOOKS}
    dates = pd.DatetimeIndex(["2019-03-04"]).astype("datetime64[ns]")
    history = pd.DataFrame({"date": dates, "symbol": "A", "level": 100., "close": 100., "raw_close": 20.})
    empty = pd.DataFrame()
    market = parent.annual.AnnualMarket(dates, empty, empty, history, empty, empty, empty)
    monkeypatch.setattr(parent, "load_year", lambda *_: market)
    monkeypatch.setattr(parent, "train_year", lambda *_: SimpleNamespace(books=books))
    digests = parent.result_hashes({k: t.assign(year=2019) for k, t in books.items()})
    table = pd.DataFrame([
        {"case": case, "table": name, "sha256": digest}
        for case in ("closes", "both") for name, digest in digests.items()
    ])
    actual = paths.replay_books(plan, study, lock, table)
    assert parent.result_hashes(actual) == digests
    table.loc[table.case.eq("both"), "sha256"] = "different"
    with pytest.raises(WorkflowError, match="training books"):
        paths.replay_books(plan, study, lock, table)
