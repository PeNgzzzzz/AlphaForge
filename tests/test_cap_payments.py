"""Shareholder evidence must agree with the correct class, date and payment basis."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.data import cap_payments as payments
from alphaforge.data._validation import DataValidationError


def _evidence():
    dates = pd.bdate_range("2019-01-10", periods=3)
    events = pd.DataFrame({
        "symbol": ["D", "VVC", "RDC", "U", "N"], "last_trade": dates[0], "first_unquoted": dates[1],
        "cash": [37., 72.41145, 0., 15., 25.], "shares": [0., 0., .6875, 0., 1.],
        "successor": [None, None, "NEW", None, "K"],
    })
    filings = pd.DataFrame({
        "symbol": ["D", "VVC", "RDC", "U"], "date": dates[1], "filed": dates[2], "units": 150.,
        "code": "D", "accession": ["a", "b", "c", "d"], "transaction": 1, "title": "Common Stock",
        "scope": ["attached", "base_only", "pre_consolidation", "record_only"],
        "price": [0., np.nan, np.nan, 250.], "cash": [37., 72., np.nan, np.nan],
        "shares": [np.nan, np.nan, 2.75, np.nan], "notes": ["F1", "F2", "F1", None],
        "notes_sha256": ["0" * 64] * 3 + [None],
    })
    disclosures = pd.DataFrame({
        "symbol": ["D", "VVC", "N"], "base_cash": [37., 72., 25.], "extra_cash": [0., .41145, 0.],
        "delivered_symbol": [None, None, "K"], "delivered_shares": [0., 0., 1.],
        "source": "https://example.org/closing",
    })
    return events, filings, disclosures


def test_zero_field_record_only_and_separate_stub_are_not_cash_amounts():
    rows = payments.payment_evidence(*_evidence()).set_index("symbol")
    assert rows.at["D", "price"] == 0 and rows.at["D", "filing_cash"] == 37.
    assert rows.at["VVC", "filing_cash"] == 72. and rows.at["VVC", "disclosed_cash"] == 72.41145
    assert rows.at["RDC", "filing_shares"] == 2.75 and rows.at["RDC", "shares"] == .6875
    assert pd.isna(rows.at["U", "filing_cash"]) and pd.isna(rows.at["U", "disclosed_cash"])
    assert rows.at["N", "filing_scope"] == "no_disposition" and rows.at["N", "disclosed_cash"] == 25.


@pytest.mark.parametrize("mistake", [
    "consolidation", "wrong_day", "wrong_class", "unlinked", "duplicate", "unsupported",
    "wrong_stub", "zero_as_paid", "different_cash", "missing_stock", "early_filing", "wrong_successor",
])
def test_payment_evidence_rejects_wrong_issuer_class_basis_or_amount(mistake):
    events, filings, disclosures = _evidence()
    if mistake == "consolidation":
        filings.loc[2, "shares"] /= 4
    if mistake == "wrong_day":
        filings.loc[0, "date"] = filings.loc[0, "filed"]
    if mistake == "wrong_class":
        filings.loc[0, "title"] = "Option on preferred stock"
    if mistake == "unlinked":
        filings.loc[0, "notes_sha256"] = None
    if mistake == "duplicate":
        filings.loc[2, "accession"] = "a"
    if mistake == "unsupported":
        filings.loc[3, "cash"] = 15.
    if mistake == "wrong_stub":
        disclosures.loc[1, "extra_cash"] = 0.
    if mistake == "zero_as_paid":
        filings.loc[0, ["scope", "notes", "notes_sha256"]] = ["direct", None, None]
    if mistake == "different_cash":
        disclosures.loc[0, "base_cash"] = 36.99
    if mistake == "missing_stock":
        filings.loc[2, "shares"] = np.nan
    if mistake == "early_filing":
        filings.loc[0, "filed"] = events.loc[0, "last_trade"]
    if mistake == "wrong_successor":
        disclosures.loc[2, "delivered_symbol"] = "Z"
    with pytest.raises(DataValidationError):
        payments.payment_evidence(events, filings, disclosures)


def _accounting():
    day = pd.Timestamp("2019-06-04")
    events = pd.DataFrame({
        "symbol": ["A", "B"], "first_unquoted": day, "last_price": [10., 20.], "successor_price": [18., np.nan],
        "successor": ["C", None], "cash": [2., 25.], "shares": [.5, 0.],
    })
    rows = events[["symbol", "first_unquoted", "cash", "shares", "successor"]].assign(
        date=day, pool="sp500", parameter_value=20, is_settlement=True, executed_weight=[.4, .0],
        asset_return=[.1, .25], gross_return_contribution=[.04, 0.], settlement_successor=["C", None],
        cash_received_weight=[.08 / 1.05, 0.], stock_delivered_weight=[.36 / 1.05, 0.],
    )
    daily = pd.DataFrame([{"date": day, "parameter_value": 20, "pool": "sp500", "gross_return": .05}])
    return events, rows, daily


def test_mixed_delivery_uses_dollars_and_gross_portfolio_denominator_once():
    ledger = payments.ledger_check(*_accounting())
    np.testing.assert_allclose(ledger.reconstructed_cash, [.08 / 1.05, 0.])
    np.testing.assert_allclose(ledger.reconstructed_stock, [.36 / 1.05, 0.])
    np.testing.assert_allclose(ledger.reconstructed_return, [.1, .25])


@pytest.mark.parametrize("mistake", [
    "gross_denominator", "successor", "wrong_day", "missing_held", "cash", "shares", "contribution", "duplicate",
])
def test_settlement_audit_rejects_wrong_company_day_units_and_double_counting(mistake):
    events, rows, daily = _accounting()
    if mistake == "gross_denominator":
        daily["gross_return"] = .04
    if mistake == "successor":
        rows.loc[0, "settlement_successor"] = "A"
    if mistake == "wrong_day":
        daily["date"] += pd.Timedelta(1, unit="D")
    if mistake == "missing_held":
        rows.loc[0, "cash_received_weight"] = 0.
    if mistake in ("cash", "shares"):
        # Even a zero-weight line must agree with the dated contract.
        rows.loc[1, mistake] += 1
    if mistake == "contribution":
        rows.loc[0, "gross_return_contribution"] *= 2
    if mistake == "duplicate":
        rows = pd.concat([rows, rows.iloc[:1]])
    with pytest.raises(DataValidationError):
        payments.ledger_check(events, rows, daily)
