"""Raw USD, secondary quotes and post-event marks are separate contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaforge.data import cap_prices
from alphaforge.data._validation import DataValidationError


def _bars(symbol, prices, dates):
    return pd.DataFrame({
        "symbol": symbol, "act_symbol": symbol, "date": dates, "volume": 100, "source": "dolt",
        **{key: prices for key in cap_prices.PRICES},
    })


def test_reused_tickers_and_issuer_rename_do_not_splice_unrelated_companies():
    raw = pd.DataFrame({
        "act_symbol": ["B", "B", "WOLF", "WOLF", "CEIX", "CNR", "CWEN.A"],
        "date": ["2025-01-03", "2025-05-09", "2025-09-26", "2025-09-29",
                 "2025-01-14", "2025-01-15", "2025-02-10"],
    })
    result = cap_prices.canonical_tickers(raw, {"CNR": "CEIX"})
    assert result.symbol.tolist() == ["B", "WOLF", "WOLF_NEW", "CEIX", "CEIX", "CWEN-A"]
    raw.loc[5, "date"] = "2025-01-14"
    with pytest.raises(DataValidationError, match="Ambiguous"):
        cap_prices.canonical_tickers(raw, {"CNR": "CEIX"})


def test_exact_quote_supplement_restores_dollar_and_share_units_without_filling():
    dates = pd.date_range("2025-01-02", periods=3)
    daily = _bars("X", [15, 16, 17], dates)
    daily.loc[1, "volume"] = 0
    extra = _bars("X", [8], dates[1:2]).assign(act_symbol="NEW")
    required = extra[["symbol", "act_symbol", "date"]].assign(scale=2.0)
    combined = cap_prices.combine_quotes(daily, extra, required)
    assert combined.close.tolist() == [15, 16, 17]
    assert combined.volume.tolist() == [100, 50, 100]
    assert combined.source.tolist() == ["dolt", "yahoo", "dolt"]
    for quotes, fallback in [
        (daily.assign(volume=10), extra), (daily, extra.assign(date=dates[-1])),
        (daily, extra.assign(act_symbol="Y")), (daily, extra.assign(volume=0)),
        (daily.assign(volume=0), extra),
    ]:
        with pytest.raises(DataValidationError):
            cap_prices.combine_quotes(quotes, fallback, required)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_quote_dates_match_by_session_across_timestamp_units(unit):
    dates = pd.date_range("2025-01-02", periods=3, unit=unit)
    primary = _bars("X", [15, 16, 17], dates)
    primary.loc[1, "volume"] = 0
    extra = _bars("X", [8], dates[1:2].as_unit("ns")).assign(act_symbol="NEW")
    required = extra[["symbol", "act_symbol"]].assign(date=dates[1:2].as_unit("us"), scale=2.0)
    inputs = (primary, extra, required)
    originals = [table.copy() for table in inputs]

    combined = cap_prices.combine_quotes(*inputs)
    assert combined.date.dtype == np.dtype("datetime64[ns]")
    assert combined.date.tolist() == list(dates)
    assert combined.source.tolist() == ["dolt", "yahoo", "dolt"]
    assert combined.close.tolist() == [15, 16, 17]
    assert combined.volume.tolist() == [100, 50, 100]
    for table, original in zip(inputs, originals, strict=True):
        pd.testing.assert_frame_equal(table, original, check_exact=True)


@pytest.mark.parametrize("source", ["dolt", "yahoo"])
def test_quote_merge_keeps_session_keys_when_only_one_source_has_valid_bars(source):
    dates = pd.date_range("2025-01-02", periods=2, unit="us")
    primary = _bars("X", [15.0, 16.0], dates)
    extra = _bars("X", [7.5, 8.0], dates).assign(act_symbol="NEW")
    if source == "dolt":
        extra = extra.iloc[:0]
    else:
        primary["volume"] = 0
    required = extra[["symbol", "act_symbol", "date"]].assign(scale=2.0)

    combined = cap_prices.combine_quotes(primary, extra, required)
    assert combined.date.tolist() == list(dates)
    assert combined.date.dtype == np.dtype("datetime64[ns]")
    assert combined.source.tolist() == [source, source]
    assert combined.close.tolist() == [15.0, 16.0]
    assert combined.volume.tolist() == ([100, 100] if source == "dolt" else [50, 50])


@pytest.mark.parametrize("bad", ["2025-01-02 12:00", "2025-01-02 00:00+00:00", None])
def test_quote_dates_cannot_be_truncated_to_match_a_declared_session(bad):
    dates = pd.date_range("2025-01-02", periods=2, unit="us")
    primary = _bars("X", [15, 16], dates)
    primary.loc[0, "volume"] = 0
    extra = _bars("X", [15], dates[:1])
    required = extra[["symbol", "act_symbol", "date"]].assign(scale=1.0)
    with pytest.raises(DataValidationError, match="date|timestamp"):
        cap_prices.combine_quotes(primary, extra, required.assign(date=bad))
    with pytest.raises(DataValidationError, match="date|timestamp"):
        cap_prices.combine_quotes(primary.assign(date=bad), extra, required)


def _example():
    dates = pd.date_range("2025-01-02", periods=3)
    bars = pd.concat([_bars("X", [50., 24., 25.], dates), _bars("Y", [4., 5., 6.], dates)])
    cash = pd.DataFrame({"symbol": ["X"], "date": dates[1:2], "amount": .5})
    fixes = cash.rename(columns={"amount": "original"}).assign(total=1.)
    split = cash.drop(columns="amount").assign(to_factor=2., for_factor=1.)
    spin = pd.DataFrame({"symbol": ["X"], "date": dates[-1:], "shares": .5, "successor": "Y"})
    return bars, cash, split, fixes, spin


def test_total_return_uses_ex_close_and_extra_cash_once_without_seeing_future_bars():
    bars, cash, split, fixes, spin = _example()
    result = cap_prices.total_return_quotes(bars, cash, split, fixes, exchange=spin)
    np.testing.assert_allclose(result.adj_close[:3], [1., 49/50, 49/50 * (25+3)/24])
    changed = bars.copy()
    changed.loc[changed.date.eq(changed.date.max()), cap_prices.PRICES] = 99.
    again = cap_prices.total_return_quotes(changed, cash, split, fixes, exchange=spin)
    np.testing.assert_array_equal(again.adj_close[:2], result.adj_close[:2])
    assert again.adj_close.iloc[2] != result.adj_close.iloc[2]


def test_invalid_off_grid_actions_and_revised_dividends_fail_closed():
    bars, cash, split, fixes, spin = _example()
    for dividends, conversions, distribution in [
        (cash.assign(amount=.6), split, spin), (pd.concat([cash, cash]), split, spin),
        (cash, split.assign(for_factor=0), spin), (cash, split.assign(date=pd.Timestamp("2025-01-01")), spin),
        (cash, split, spin.assign(successor="Z")), (cash, split, pd.concat([spin, spin])),
    ]:
        with pytest.raises(DataValidationError):
            cap_prices.total_return_quotes(bars, dividends, conversions, fixes, exchange=distribution)


def test_acquirer_outside_both_indices_stays_out_of_quotes_and_does_not_patch_a_gap():
    dates = pd.date_range("2025-02-01", periods=4)
    bars = pd.concat([_bars("X", [50., 55.], dates[:2]), _bars("M", [1., 2., 3., 4.], dates),
                      _bars("Y", [20., 22.], dates[2:])], ignore_index=True)
    bars = bars.assign(adj_close=bars.close, cash=0., distribution=0., stock_splits=1.)
    terms = pd.DataFrame({"symbol": ["X"], "first_unquoted": dates[2:3], "cash": 10.,
                          "successor": "Y", "shares": 2.})
    options = dict(pools={"large": {"M"}, "small": {"X"}}, dates=dates,
                   starts={"Y": str(dates[2].date())}, exits=terms)
    tables = cap_prices.build_cap_inputs(bars, **options)
    assert tables["small"].date.tolist() == list(dates[:2])
    assert set(tables["large"].symbol) == {"M"}
    assert tables["claims"].base.tolist() == [100., 108.]
    with pytest.raises(DataValidationError, match="missing quote"):
        cap_prices.build_cap_inputs(bars.drop(index=3), **options)
