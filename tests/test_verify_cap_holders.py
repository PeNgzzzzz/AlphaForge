"""Holder disclosures are retrospective checks. Neither pooled sales nor account dates set payoffs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip


@pytest.fixture(scope="module")
def review():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import verify_cap_holders
        yield verify_cap_holders


@pytest.fixture(scope="module")
def evidence(review):
    prep = review.prepare
    records = json.loads((prep.parent.CONFIG / "cap_official_claims.json").read_bytes())
    rows, _ = review.lots(records)
    terms = prep.quotes(prep.RAW.parent / "cap_replication" / "exits.csv")
    payments = read_csv_round_trip(prep.RAW / "payments.csv")
    exits = terms.merge(payments[["symbol", "extra_cash"]], how="left", on="symbol", validate="one_to_one")
    return rows, exits, records


def test_cash_coverage_and_dated_identifiers(review, evidence):
    rows, exits, _ = evidence
    assert len(rows) == 77 and rows.symbol.nunique() == 65
    assert set(rows.symbol) == set(exits.loc[exits.shares.eq(0), "symbol"])
    last = read_csv_round_trip(review.prepare.RAW.parent / "cap_source_check" / "event_quotes.csv")
    known = last.loc[last.kind.eq("last") & last.identity.eq("same")].set_index("target").cusip
    identifiers = rows.drop_duplicates("symbol").set_index("symbol").cusip
    overlap = known.index.intersection(identifiers.index)
    assert len(overlap) == 41 and known.loc[overlap].equals(identifiers.loc[overlap])
    checked = review.reconcile(rows, exits)
    assert checked.status.value_counts().to_dict() == {"excluded": 27, "within_rounding": 27, "different": 23}
    assert checked.per_share.isna().equals(checked.status.eq("excluded"))
    assert checked.loc[checked.symbol.eq("BIVV"), "status"].eq("excluded").all()
    assert checked.loc[checked.symbol.eq("CSRA"), "calendar_offset"].item() == -2
    assert checked.loc[checked.symbol.eq("LPNT"), "calendar_offset"].item() == 3


def test_separate_lots_and_statement_precision_preserve_disagreement(review, evidence):
    rows, exits, _ = evidence
    checked = review.reconcile(rows, exits)
    assert checked.loc[checked.symbol.eq("EDR")].groupby("part").status.unique().map(list).to_dict() == {
        "D4": ["different"], "D5": ["within_rounding"],
    }
    qcp = checked.loc[checked.symbol.eq("QCP")]
    assert len(qcp) == 3 and qcp.status.eq("within_rounding").all()
    assert (qcp.consideration - qcp.units * 20.75).max() == .5
    later = checked.loc[checked.source.eq("tiaa2019.pdf") & checked.kind.eq("Corporate Action")]
    assert len(later) == 21 and later.ratio.between(.97987, .98005).all()
    assert later.loc[later.symbol.eq("VVC"), "base"].item() == 72.
    broker = checked.loc[checked.part.eq("1099-B")]
    assert len(broker) == 3 and broker.consideration.sum() == 326329.25
    np.testing.assert_allclose(broker.per_share, 51.35)
    changed = rows.copy()
    changed.loc[broker.index[0], "consideration"] += .01
    revised = review.reconcile(changed, exits)
    assert revised.loc[broker.index[0], "status"] == "different"


def test_statement_amounts_are_checked_independently_of_contract_prices(review, evidence):
    rows, exits, _ = evidence
    checked = review.reconcile(rows, exits)
    comparable = checked.loc[checked.part.eq("D4") & checked.kind.eq("Corporate Action")]
    assert checked.statement_gap.notna().sum() == len(comparable) == 45
    early = comparable.loc[comparable.source.eq("tiaa2018.pdf")]
    assert len(early) == 24 and early.statement_gap.eq(0).all()
    assert early.loc[early.symbol.eq("EDR"), "status"].eq("different").all()
    late = comparable.loc[comparable.source.eq("tiaa2019.pdf")].set_index("symbol")
    assert len(late) == 21 and late.statement_gap.abs().gt(1.5).all()
    assert late.loc[["BKS", "EFII", "WAGE"], "statement_gap"].tolist() == [-1740., 1124., -8.]
    assert late.at["BKS", "total_gain"] < 0
    for field, value in [
        ("total_gain", np.nan), ("disposal_book", -1.), ("total_gain", .5), ("total_gain", np.inf),
    ]:
        changed = rows.copy()
        changed.loc[changed.symbol.eq("BKS"), field] = value
        with pytest.raises(WorkflowError, match="Part 4"):
            review.reconcile(changed, exits)
    with pytest.raises(WorkflowError, match="Part 4"):
        review.reconcile(rows.fillna({"total_gain": 0.}), exits)


def test_signed_changes_require_an_actual_crossing_skip_the_cash_only_interval(review, evidence):
    rows, exits, _ = evidence
    checked = review.reconcile(rows, exits)
    claims = pd.DataFrame({
        "symbol": ["WAGE"] * 3, "outcome": [.01, 0., .01], "joint_coefficient": [-.1, .4, 0.],
        "entry_date": pd.to_datetime(["2019-08-29", "2019-08-30", "2019-08-28"]),
        "end_date": pd.Timestamp("2019-08-30"),
    })
    change = review.signed_changes(claims, checked)
    assert change.item() == pytest.approx(1.01 * (73019 / (1451 * 51.35) - 1) * -.1 * 1e4)
    with pytest.raises(WorkflowError, match="one separate"):
        review.signed_changes(claims, pd.concat([checked, checked]))


def test_invalid_identity_date_or_lot_cannot_pass(review, evidence):
    rows, exits, _ = evidence
    changed = rows.copy()
    changed.loc[rows.part.eq("1099-B"), "cusip"] = "000000000"
    for invalid in [
        changed, rows.loc[rows.symbol.ne("BKS")], pd.concat([rows, rows.iloc[[0]]], ignore_index=True),
        rows.assign(units=0), rows.assign(consideration=np.inf), rows.assign(date=pd.Timestamp("2022-01-01")),
        rows.assign(kind="Merger"), rows.assign(acquired=pd.Timestamp("2020-01-01")),
    ]:
        with pytest.raises(WorkflowError):
            review.reconcile(invalid, exits)


def test_report_hashes_are_optional_but_incomplete_or_revised_archives_fail(review, evidence, tmp_path):
    _, _, records = evidence
    assert len(records["holder_reports"]) == 7
    assert all(entry["url"].startswith("https://") for entry in records["holder_reports"].values())
    with pytest.raises(WorkflowError, match="Missing or revised"):
        review.lots(records, tmp_path)
    for name in records["holder_reports"]:
        (tmp_path / name).write_bytes(b"wrong edition")
    with pytest.raises(WorkflowError, match="Missing or revised"):
        review.lots(records, tmp_path)


def test_stock_deliveries_require_both_identifiers_and_isolated_same_day_lots(review, evidence):
    _, exits, records = evidence
    _, stock = review.lots(records)
    root = review.prepare.RAW.parent
    filings = read_csv_round_trip(root / "cap_official_claims.csv")
    terms = exits.loc[exits.shares.gt(0) & exits.symbol.isin(filings.symbol)]
    quotes = read_csv_round_trip(root / "cap_source_check" / "event_quotes.csv", dtype={"cusip": str})
    paired = review.deliveries(stock, terms, quotes).set_index("symbol")
    assert paired.status.value_counts().to_dict() == {"comparable": 6, "pooled": 2, "off_date": 1}
    assert paired.loc[["CJ", "RTEC", "FNSR"], "share_difference"].isna().all()
    assert paired.at["FNSR", "status"] == "off_date"
    assert paired.at["CJ", "annual_dividends"] == paired.at["CJ", "units"] == 1777
    assert paired.at["CJ", "cash"] == 0
    assert paired.share_difference.abs().max() == pytest.approx(.4018)
    assert paired.at["LLL", "share_difference"] == pytest.approx(3645 - 2804 * 1.3)
    for altered in [
        stock.iloc[:-1], stock.assign(received_cusip=stock.cusip), stock.assign(other_holding="UNKNOWN"),
        stock.assign(cusip=stock.received_cusip), stock.assign(received=0),
    ]:
        with pytest.raises(WorkflowError):
            review.deliveries(altered, terms, quotes)
    with pytest.raises(WorkflowError, match="delivery"):
        review.deliveries(stock, terms, quotes.loc[quotes.identity.ne("renamed")])
