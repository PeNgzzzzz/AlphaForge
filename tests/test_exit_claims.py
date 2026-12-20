"""The acquisition ledger supplies outcomes only. A gap is never a fill price."""

import numpy as np
import pandas as pd
import pytest

from alphaforge.cli.errors import WorkflowError
from alphaforge.cli.momentum_universe import label_levels
from alphaforge.data._validation import DataValidationError
from alphaforge.data.exit_claims import prepare_quotes_and_claims


DAYS = pd.bdate_range("2025-01-02", periods=5)


@pytest.fixture
def acquisition():
    bars = []
    # Target unadjusted and adjusted closes differ. The successor pays a
    # dividend after closing, so use the adjusted ratio on the stock leg only.
    for symbol, prices, adjusted in [
        ("MIX", [21, 22], [10, 12]),
        ("CASH", [12, 13, 11], [12, 13, 11]),
        ("BUYER", [95, 90, 100, 98, 106], [85, 80, 90, 90, 99]),
        ("IPO", [2, 3, 4, 5, 6], [2, 3, 4, 5, 6]),
    ]:
        for date, price, adj in zip(DAYS, prices, adjusted):
            bars.append({
                "symbol": symbol, "date": date, "open": price, "close": price, "low": price,
                "high": price, "adj_close": adj, "volume": 50, "stock_splits": 0, "source": "yahoo",
            })
    exits = pd.DataFrame({
        "symbol": ["MIX", "CASH"], "first_unquoted": [DAYS[2], DAYS[3]], "cash": [4.0, 11.45],
        "successor": ["BUYER", None], "shares": [.2, 0], "max_contingent": [0.0, 3.0],
    })
    return pd.DataFrame(bars), dict(
        dates=DAYS, symbols={"MIX", "CASH", "BUYER", "IPO"},
        first_quotes={"IPO": str(DAYS[2].date())}, exits=exits,
    )


def test_stock_leg_reinvests_distributions_and_cash_remains_cash(acquisition):
    bars, options = acquisition
    real, claims = prepare_quotes_and_claims(bars.sample(frac=1, random_state=1), **options)
    quotes = real.pivot(index="date", columns="symbol", values="close")
    assert list(real.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert quotes.MIX.iloc[2:].isna().all() and len(claims) == 5
    base = label_levels(quotes, claims, "base")
    upper = label_levels(quotes, claims, "upper")
    assert base.IPO.iloc[:2].isna().all() and base.IPO.iloc[2] == 100
    assert base.MIX.iloc[:2].to_list() == [100, 120]
    expected = np.round(120 / 22 * np.array([24, 24, 26]), 6)
    np.testing.assert_array_equal(base.MIX.iloc[2:], expected)
    assert base.MIX.equals(upper.MIX)
    assert (base.CASH.iloc[3:] == round(11.45 / 12 * 100, 6)).all()
    assert (upper.CASH.iloc[3:] == round(14.45 / 12 * 100, 6)).all()
    assert quotes.CASH.iloc[3:].isna().all() and base.BUYER.equals(quotes.BUYER)
    options["exits"].loc[0, "cash"] = 123
    revised, new_claims = prepare_quotes_and_claims(bars, **options)
    pd.testing.assert_frame_equal(real, revised, check_exact=True)
    assert not claims.equals(new_claims)


@pytest.mark.parametrize("field,value", [
    ("first_unquoted", DAYS[1]), ("first_unquoted", DAYS[3]), ("first_unquoted", "2025-01-04"),
    ("successor", "CASH"), ("successor", "MISSING"), ("successor", None),
    ("cash", -1), ("shares", 0), ("max_contingent", np.inf),
])
def test_reject_inconsistent_dates_or_ambiguous_terms(acquisition, field, value):
    bars, options = acquisition
    options["exits"].loc[0, field] = value
    with pytest.raises(DataValidationError):
        prepare_quotes_and_claims(bars, **options)


def test_no_patches_unexplained_disappearances_or_successor_basis_changes(acquisition):
    bars, options = acquisition
    buyer = bars.symbol.eq("BUYER")
    for invalid in [
        bars.loc[~(buyer & bars.date.eq(DAYS[2]))], bars.loc[~(buyer & bars.date.eq(DAYS[-1]))],
        pd.concat([bars, bars.iloc[[0]]]), bars.assign(volume=0), bars.assign(source="carried-patch"),
        bars.assign(stock_splits=np.where(buyer, 2, 0)), bars.assign(adj_close=np.inf),
    ]:
        with pytest.raises(DataValidationError):
            prepare_quotes_and_claims(invalid, **options)


def test_claims_cannot_overwrite_quotes_or_short_listings(acquisition):
    bars, options = acquisition
    real, claims = prepare_quotes_and_claims(bars, **options)
    quotes = real.pivot(index="date", columns="symbol", values="close")
    for invalid in [
        claims.iloc[:-1], pd.concat([claims, claims.iloc[[0]]]), claims.assign(base=0),
        claims.assign(symbol="OTHER"), claims.assign(symbol="BUYER"), claims.assign(symbol="IPO"),
    ]:
        with pytest.raises(WorkflowError):
            label_levels(quotes, invalid, "base")
