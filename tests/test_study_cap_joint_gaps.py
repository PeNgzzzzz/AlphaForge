"""Offline joint-gap regressions using the small published tables and frozen protocols."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alphaforge.analytics.cap_vacancies import Roster
from alphaforge.cli.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip as read


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


@pytest.fixture(scope="module")
def study():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(ROOT / "scripts"))
        import study_cap_joint_gaps
        yield study_cap_joint_gaps


def _table(name):
    table = read(ARTIFACTS / f"showcase_cap_joint_{name}.csv", na_filter=False)
    for field in ("decision_date", "entry_date", "end_date"):
        if field in table:
            table[field] = pd.to_datetime(table[field], format="%Y-%m-%d")
    return table


@pytest.fixture(scope="module")
def original(study):
    """Recover the original vacancy limits from its 404 subsets, independently of the new daily table."""
    _, spec, _ = study.protocol()
    spec = deepcopy(spec)
    spec["study"]["cases"] = ["marks"]
    plan = study.parent.load_plan()
    days = _table("days")
    options = read(ARTIFACTS / "showcase_cap_vacancy_subsets.csv", parse_dates=["date"], na_filter=False)
    endpoints = _table("endpoints").loc[lambda r: r.case.eq("marks")]
    overlap = _table("overlap").loc[lambda r: r.case.eq("marks")]
    prior = days[["case", "decision_date", "fold_index", "large_lookback", "small_lookback", "mid", "small",
                  "vacancies", "interaction"]].set_index("decision_date")
    anchor = options.loc[options.option.eq(0)].set_index("date").interior
    for scenario in spec["comparison"]["scenarios"]:
        subset = options if scenario == "any" else options.loc[options[scenario]]
        for value in spec["comparison"]["values"]:
            for side, op in (("low", "min"), ("high", "max")):
                extreme = subset.groupby("date")[value + "_" + side].agg(op)
                change = (extreme - anchor).reindex(prior.index, fill_value=0.)
                prior[f"{scenario}_{value}_{side}"] = prior.interaction + change
    for field in ("bottom_to_top_negative", "bottom_to_top_positive"):
        delta = options.loc[options.priority].set_index("date")[field] - anchor
        prior[field] = prior.interaction + delta.reindex(prior.index, fill_value=0.)
    return plan, spec, prior.reset_index(), endpoints, overlap, options.assign(extra=False)


def test_public_extracts_and_locked_lineage(study):
    lock, spec, prior = study.protocol()
    reference = study.verified_reference(lock)
    assert prior["study_id"] == spec["study"]["parent"]
    for table, name in (("results", "gaps"), ("days", "days"), ("endpoints", "endpoints"), ("overlap", "overlap")):
        content = (ARTIFACTS / f"showcase_cap_joint_{name}.csv").read_bytes()
        assert hashlib.sha256(content).hexdigest() == reference["tables_sha256"][table]
    results, labels, overlap = map(_table, ("gaps", "endpoints", "overlap"))
    assert len(results) == 30 and not results.formal_available.any()
    assert labels.groupby("case").size().eq(9).all()
    assert overlap.groupby(["case", "values"]).size().eq(4).all()
    assert results.loc[results.period.eq("2018"), "claim_combined_low_bp"].gt(0).all()
    assert results.loc[results.period.eq("2019"), "claim_combined_high_bp"].lt(0).all()
    joint = results.loc[results.period.eq("joint")]
    for side in ("low", "high"):
        assert (np.sign(joint.observed_bp) == np.sign(joint[f"claim_combined_{side}_bp"])).all()
    assert joint.free_combined_low_bp.lt(0).all() and joint.free_combined_high_bp.gt(0).all()
    assert joint.free_p_floor.min() > .05


def test_all_344_decisions_and_shared_date_use_direct_crossover(study, original):
    plan, spec, prior, labels, overlap, options = original
    study.summary.check_support(prior, labels, options, pd.DatetimeIndex(prior.decision_date), spec)
    ledger = study.summary.daily_cells(prior, labels, overlap, plan.support, spec["comparison"])
    published = _table("days")
    pd.testing.assert_frame_equal(ledger[published.columns], published, check_exact=True)
    short = ledger.vacancies.gt(0)
    assert ledger.vacancies.sum() == 157 and short.sum() == 105
    assert ledger.missing.sum() == 9 and (short | ledger.missing).sum() == 113
    assert ledger.loc[short & ledger.missing, "decision_date"].tolist() == [pd.Timestamp("2019-10-28")]
    assert ledger.groupby(ledger.decision_date.dt.year).size().tolist() == [172, 172]
    assert labels.loc[labels.daily_coefficient.ne(0), "decision_date"].tolist() == [pd.Timestamp("2019-10-21")]
    for value in ("claim", "free"):
        rows = overlap.loc[overlap["values"].eq(value)]
        for side, method in (("low", "min"), ("high", "max")):
            combined = ledger[f"combined_any_{value}_{side}"]
            vacancy = ledger[f"vacancy_any_{value}_{side}"]
            label = ledger[f"endpoint_{side}"]
            np.testing.assert_array_equal(combined[~ledger.missing], vacancy[~ledger.missing])
            np.testing.assert_array_equal(combined[~short], label[~short])
            assert combined[short & ledger.missing].item() == rows["combined_" + side].agg(method)
            additive = vacancy + label - ledger.interaction
            assert abs((combined - additive)[short & ledger.missing].item()) > 1e-6
        assert rows.loc[rows.priority, ["cross_low", "cross_high"]].eq(0).all().all()
        together = rows.loc[rows["all"]].iloc[0]
        assert together.displaced == "EBS" and together.together_draws > 0 and together.changed_quotas == 0
        assert together.cross_low < together.cross_shared_low <= together.cross_shared_high < together.cross_high


def test_same_dates_and_original_streams_recover_the_joint_test(study, original):
    plan, _, _, _, _, _ = original
    days = _table("days")
    bounds = study.summary.inference_bounds(plan, days, {"scenarios": ["any"], "values": ["claim", "free"]})
    primary = bounds.loc[bounds.block.eq(40)].set_index(["period", "values"])
    assert len(bounds) == 18
    assert (bounds.max_lower_bp < 0).all() and (bounds.min_upper_bp > 0).all()
    results = _table("gaps").loc[lambda r: r.case.eq("marks")].set_index("period")
    for (period, scale), row in primary.iterrows():
        for end in ("low", "high"):
            assert row[end + "_bp"] == pytest.approx(results.at[period, f"{scale}_combined_{end}_bp"], abs=1e-12)
        assert row.p_floor == results.at[period, scale + "_p_floor"]
    assert results.at["joint", "bottom_to_top_negative_bp"] < 0 < results.at["joint", "bottom_to_top_positive_bp"]


def test_combined_comparisons_preserve_both_parent_studies_and_measure_the_cross_term(study, original):
    plan, _, _, labels, overlap, _ = original
    days = _table("days")
    controls = read(ARTIFACTS / "showcase_cap_official.csv").loc[lambda d: d.case.eq("marks")]
    seats = read(ARTIFACTS / "showcase_cap_vacancies.csv").loc[lambda d: d.case.eq("marks")]
    old, sensitivity = [], []
    for item in controls.itertuples():
        key = {"case": item.case, "period": item.period}
        rows = labels if item.period == "joint" else labels.loc[labels.decision_date.dt.year.eq(int(item.period))]
        known = item.difference + (rows.known_daily - rows.conditional_daily).sum() / item.origins
        radius = rows.daily_coefficient.abs().sum() / item.origins
        sensitivity.append({**key, "conditional": item.difference, "low": known - radius, "high": known + radius})
        previous = seats.loc[seats.period.eq(item.period)].iloc[0]
        for scale in ("claim", "free"):
            old.append({**key, "block": 40, "scenario": "any", "values": scale,
                        "low_bp": previous[scale + "_low_bp"], "high_bp": previous[scale + "_high_bp"]})
    parents = {"bounds": pd.DataFrame(old), "sensitivity": pd.DataFrame(sensitivity)}
    bounds = study.summary.inference_bounds(plan, days, {"scenarios": ["any"], "values": ["claim", "free"]})
    summary = study.summary.contrasts(plan, days, overlap, bounds, parents)
    recovered = study.summary.estimates(days, summary)
    expected = _table("gaps").loc[lambda d: d.case.eq("marks")]
    pd.testing.assert_frame_equal(recovered, expected, atol=1e-12, rtol=0)
    for scale in ("claim", "free"):
        yearly = summary.loc[summary["values"].eq(scale)].set_index("period")
        assert yearly.at["2018", "cross_low_bp"] == yearly.at["2018", "cross_high_bp"] == 0.
        assert yearly.at["2019", "cross_low_bp"] == pytest.approx(2 * yearly.at["joint", "cross_low_bp"])
        assert yearly.at["joint", "cross_low_bp"] < 0 < yearly.at["joint", "endpoint_error_low_bp"]
    with pytest.raises(WorkflowError, match="shared date"):
        study.summary.contrasts(plan, days, overlap.iloc[:0], bounds, parents)


@pytest.mark.parametrize("fault", ["duplicate", "missing", "different_symbol", "shifted", "missing_case", "timing",
                                   "no_overlap", "duplicate_option", "lost_seat", "lost_option"])
def test_broken_crosswalk_fails_before_aggregation(study, original, fault):
    _, rules, daily, labels, _, options = original
    spec, prior, gaps, options = deepcopy(rules), daily.copy(), labels.copy(), options.copy()
    dates = pd.DatetimeIndex(daily.decision_date)
    if fault == "duplicate":
        gaps = pd.concat([gaps, gaps.iloc[[-1]]])
    elif fault == "missing":
        gaps = gaps.iloc[:-1]
    elif fault == "different_symbol":
        gaps.loc[gaps.index[0], "symbol"] = "AMAG"
    elif fault == "shifted":
        prior.loc[0, "decision_date"] = pd.Timestamp("2018-02-28")
    elif fault == "timing":
        gaps["entry_date"] = gaps.decision_date
    elif fault == "missing_case":
        spec["study"]["cases"].append("both")
    elif fault == "no_overlap":
        gaps.loc[gaps.decision_date.eq("2019-10-28"), "decision_date"] = dates[15]
    elif fault == "duplicate_option":
        options.loc[1, "option"] = 0
    elif fault == "lost_seat":
        prior.loc[prior.vacancies.gt(0), "vacancies"] = 0
    else:
        options = options.iloc[:-1]
    with pytest.raises(WorkflowError):
        study.summary.check_support(prior, gaps, options, dates, spec)


@pytest.mark.parametrize("fault", ["stale_endpoint", "single_gap", "unpaired", "lost_shared", "witness",
                                   "reversed", "unbounded", "wrong_symbol"])
def test_joint_cells_cannot_silently_lose_a_control(study, original, fault):
    plan, spec, prior, labels, joint, _ = original
    overlap = joint.copy()
    if fault == "stale_endpoint":
        overlap["endpoint_coefficient"] = 1.
    elif fault == "single_gap":
        overlap["vacancy_high"] = 2.
    elif fault == "unpaired":
        overlap = pd.concat([overlap, overlap.iloc[[0]]])
    elif fault == "lost_shared":
        overlap = overlap.loc[overlap["values"].eq("claim")]
    elif fault == "reversed":
        overlap["cross_shared_low"] = overlap.cross_low - 1.
    elif fault == "unbounded":
        overlap["combined_high"] = np.inf
    elif fault == "wrong_symbol":
        overlap["missing"] = "DF"
    else:
        overlap["bottom_to_top_positive"] = 4.
    with pytest.raises(WorkflowError):
        study.summary.daily_cells(prior, labels, overlap, plan.support, spec["comparison"])


def test_matching_keeps_real_scores_but_cannot_restore_a_displaced_member(study):
    names = pd.Index([f"{group}{i:02}" for group in "ABC" for i in range(12)], name="symbol")
    groups = np.repeat(np.arange(3), 12)
    classification = pd.DataFrame({"industry": "Energy", "band": groups, "cap_usd": np.arange(36, 0, -1.)},
                                  index=names)
    rows = pd.DataFrame({"tier": groups, "outcome": 0.}, index=names).drop("C11")
    rows.loc["C00", "outcome"] = np.nan
    market = SimpleNamespace(classification=classification)
    keys = study.parent.universe_controls.priority_keys(names, draws=5, seed=7)
    annual = SimpleNamespace(market=market, keys=keys)
    tiers = pd.Series({"C11": 2})
    for displaced in ((), ("C00",)):
        option = Roster(("C11",), ("C11",), displaced, True, True, True)
        current, base = study.panels._match(annual, rows, tiers, option, restore=False)
        full, new = study.panels._match(annual, rows, tiers, option, restore=True)
        assert (base.item(), new.item()) == (10, 10 if displaced else 12)
        assert not (current["index_small"] == 24).any()
        assert int((full["index_small"] == 24).sum()) == (0 if displaced else 5)


def test_cli_rejects_overwrite_or_changes_to_locked_rules(study, monkeypatch, tmp_path):
    root = tmp_path / "occupied"
    root.mkdir()
    (root / "user.csv").write_text("keep")
    monkeypatch.setattr(study.inputs, "inputs", lambda *args: pytest.fail("Unexpected market load"))
    for args in ([str(root)], [str(tmp_path / "clean"), "--years", "2025"],
                 [str(tmp_path / "clean"), "--lookback", "10"], [str(tmp_path / "clean"), "--lower", "0"]):
        monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", *args])
        with pytest.raises(SystemExit):
            study.main()
    assert (root / "user.csv").read_text() == "keep"


def test_reference_rejects_changed_parent_and_missing_tables(study, monkeypatch, tmp_path):
    lock, _, _ = study.protocol()
    assert set(study.verified_reference(lock)["tables_sha256"]) == study.TABLES
    with monkeypatch.context() as patch:
        reference = study.verified_reference(lock)
        reference["tables_sha256"].pop("overlap")
        path = tmp_path / "partial.json"
        path.write_text(json.dumps(reference))
        patch.setattr(study, "REFERENCE", path)
        with pytest.raises(WorkflowError, match="Incomplete"):
            study.verified_reference(lock)
    wrong = tmp_path / "lock.json"
    wrong.write_text(study.LOCK.read_text().replace(
        "cap_vacancies_reference.json", "cap_vacancies_other.json",
    ))
    monkeypatch.setattr(study, "LOCK", wrong)
    with pytest.raises(WorkflowError, match="lineage"):
        study.protocol()
    with pytest.raises(WorkflowError, match="revised"):
        study.verified_reference(lock)


def test_verify_only_checks_all_csv_files_without_loading_market_data(study, monkeypatch, tmp_path, capsys):
    lock, _, _ = study.protocol()
    fixture = {name: pd.DataFrame({"ticker": ["001", "NA"], "score": [1., -2.]}) for name in study.TABLES}
    for name, frame in fixture.items():
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    reference = study.verified_reference(lock)
    reference["tables_sha256"] = study.parent.result_hashes(fixture)
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(reference))
    monkeypatch.setattr(study, "REFERENCE", path)
    monkeypatch.setattr(study.inputs, "inputs", lambda *args: pytest.fail("Unexpected market read"))
    monkeypatch.setattr(sys, "argv", ["study", "--artifact-dir", str(tmp_path), "--verify-only"])
    study.main()
    assert "Verified 7 joint-gap tables" in capsys.readouterr().out
    target = tmp_path / "overlap.csv"
    target.write_text(target.read_text().replace("-2.0", "-1.0"))
    with pytest.raises(WorkflowError, match="overlap"):
        study.main()
    target.rename(tmp_path / "unexpected.csv")
    with pytest.raises(WorkflowError, match="overlap, unexpected"):
        study.main()
