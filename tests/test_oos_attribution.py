"""Check symbol attribution against a hand-calculated, continuous portfolio."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from alphaforge.analytics import AnalyticsError, compute_oos_attribution, summarize_oos_attribution


@pytest.fixture
def ledgers() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2026-02-02", periods=4)
    daily = pd.DataFrame({
        "date": dates,
        "fold_index": [1, 1, 2, 2],
        "gross_return": [0.1, 0.02, -0.05, 0.03],
        "turnover": [1.0, 1.5, 0.0, 1.0],
        "trading_cost": [0.01, 0.005, 0.0, 0.002],
        "borrow_cost": [0.0, 0.001, 0.002, 0.0],
        "net_return": [0.09, 0.014, -0.052, 0.028],
    })
    daily["net_nav"] = 100 * (1 + daily["net_return"]).cumprod()
    positions = pd.DataFrame({
        "date": dates.repeat(2),
        "fold_index": [1] * 4 + [2] * 4,
        "symbol": ["A", "B"] * 4,
        "trade_weight": [1.0, 0.0, -1.0, -0.5, 0.0, 0.0, 0.5, 0.5],
        "position_return_contribution": [0.1, 0.0, 0.0, 0.02, 0.0, -0.05, 0.03, 0.0],
        "borrow_cost_contribution": [0.0, 0.0, 0.0, 0.001, 0.0, 0.002, 0.0, 0.0],
        "transaction_cost_contribution": [0.01, 0.0, 0.002, 0.004, 0.0, 0.002, 0.001, 0.001],
    })
    trades = positions.loc[positions["trade_weight"] != 0, [
        "date", "fold_index", "symbol", "trade_weight",
    ]].reset_index(drop=True)
    trades["trading_cost"] = [0.01, 0.002, 0.003, 0.001, 0.001]
    return daily, positions, trades


def test_symbol_contributions_link_by_prior_net_wealth_and_reset_per_fold(ledgers) -> None:
    daily, positions, trades = ledgers
    result = compute_oos_attribution(daily, positions.iloc[::-1], trades.iloc[::-1])
    rows = result.set_index(["fold_index", "symbol"])
    assert list(rows.index) == [(1, "A"), (1, "B"), (2, "A"), (2, "B")]
    first = rows.loc[1, "A"]
    assert first["gross_return_contribution"] == pytest.approx(0.1)
    assert first["turnover"] == 2
    # A incurs an exit fee on day two despite having no remaining exposure.
    assert first["trading_cost"] == pytest.approx(0.012)
    assert first["trading_cost_contribution"] == pytest.approx(0.01 + 1.09 * 0.002)
    assert first["net_return_contribution"] == pytest.approx(0.09 - 1.09 * 0.002)
    short = rows.loc[1, "B"]
    assert short["borrow_cost"] == pytest.approx(0.001)
    assert short["borrow_cost_contribution"] == pytest.approx(1.09 * 0.001)
    assert short["net_return_contribution"] == pytest.approx(1.09 * (0.02 - 0.003 - 0.001))
    assert rows.loc[(2, "B"), "net_return_contribution"] == pytest.approx(-0.052 - 0.948 * 0.001)
    assert rows.loc[(2, "A"), "net_return_contribution"] == pytest.approx(0.948 * 0.029)
    fold_returns = result.groupby("fold_index")["net_return_contribution"].sum()
    assert fold_returns.tolist() == pytest.approx([1.09 * 1.014 - 1, 0.948 * 1.028 - 1])
    assert result["fold_start_growth"].tolist() == pytest.approx([1, 1, 1.09 * 1.014, 1.09 * 1.014])

    overall = summarize_oos_attribution(result).set_index("symbol")
    assert overall.loc["A", "net_return_contribution"] == pytest.approx(
        first["net_return_contribution"] + 1.09 * 1.014 * 0.948 * 0.029
    )
    assert overall["net_return_contribution"].sum() == pytest.approx(daily.iloc[-1]["net_nav"] / 100 - 1)
    assert overall["trading_cost"].sum() == pytest.approx(daily["trading_cost"].sum())
    assert overall["borrow_cost"].sum() == pytest.approx(daily["borrow_cost"].sum())


@pytest.mark.parametrize("table", [1, 2], ids=["positions", "trades"])
def test_symbol_attribution_rejects_duplicate_keys(ledgers, table: int) -> None:
    rows = list(ledgers)
    rows[table] = pd.concat([rows[table], rows[table].iloc[:1]])
    with pytest.raises(AnalyticsError, match="duplicate"):
        compute_oos_attribution(*rows)


@pytest.mark.parametrize(
    ("table", "column", "value", "reason"),
    [
        (0, "net_return", 0.1, "net_return"),
        (0, "net_return", -1.0, "positive daily net growth"),
        (0, "fold_index", 3, "consecutive"),
        (0, "gross_return", 0.12, "gross_return"),
        (0, "turnover", 1.2, "turnover"),
        (1, "fold_index", 2, "fold_index"),
        (1, "symbol", " ", "symbol"),
        (1, "date", pd.Timestamp("2026-01-30"), "date"),
        (1, "position_return_contribution", math.nan, "position_return_contribution"),
        (1, "borrow_cost_contribution", -0.01, "negative"),
        (1, "transaction_cost_contribution", 0.02, "transaction_cost_contribution"),
        (2, "trade_weight", -1.0, "trade_weight"),
        (2, "trading_cost", math.inf, "trading_cost"),
        (2, "symbol", "C", "trade"),
    ],
)
def test_symbol_attribution_rejects_invalid_ledger_values(
    ledgers, table: int, column: str, value: object, reason: str
) -> None:
    ledgers[table].loc[0, column] = value
    with pytest.raises(AnalyticsError, match=reason):
        compute_oos_attribution(*ledgers)


def test_missing_execution_cannot_be_replaced_with_zero_cost(ledgers) -> None:
    daily, positions, trades = ledgers
    with pytest.raises(AnalyticsError, match="trade"):
        compute_oos_attribution(daily, positions, trades.iloc[1:])


def test_offsetting_position_errors_fail_even_if_the_gross_return_is_unchanged(ledgers) -> None:
    daily, positions, trades = ledgers
    positions["ending_weight"] = [1.0, 0.0, 0.0, -0.5, 0.0, -0.5, 0.5, 0.0]
    positions["asset_return"] = [0.1, math.nan, 0.0, -0.04, 0.0, 0.1, 0.06, 0.0]
    # A new flat symbol can have no previous close. An exposed symbol needs its return.
    compute_oos_attribution(daily, positions, trades)
    positions.loc[0, "asset_return"] = math.nan
    with pytest.raises(AnalyticsError, match="asset_return"):
        compute_oos_attribution(daily, positions, trades)
    positions.loc[0, "asset_return"] = 0.1
    positions.loc[[0, 1], "position_return_contribution"] = [0.08, 0.02]
    with pytest.raises(AnalyticsError, match="position_return_contribution"):
        compute_oos_attribution(daily, positions, trades)


def test_trading_cost_must_match_the_execution_breakdown(ledgers) -> None:
    daily, positions, trades = ledgers
    trades["commission_cost"] = trades["trading_cost"]
    trades["slippage_cost"] = 0.0
    trades["market_impact_cost"] = 0.0
    trades.loc[1, "commission_cost"] += 0.001
    trades.loc[2, "commission_cost"] -= 0.001
    with pytest.raises(AnalyticsError, match="trading_cost"):
        compute_oos_attribution(daily, positions, trades)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("fold_start_growth", 0.7),
        ("gross_return_contribution", math.inf),
        ("net_return_contribution", math.nan),
        ("trading_cost_contribution", -0.1),
        ("borrow_cost_contribution", 1.0),
    ],
)
def test_overall_attribution_rejects_inconsistent_symbol_tables(
    ledgers, column: str, bad_value: float
) -> None:
    result = compute_oos_attribution(*ledgers)
    result.loc[0, column] = bad_value
    with pytest.raises(AnalyticsError):
        summarize_oos_attribution(result)


def test_missing_zero_return_date_is_not_implicitly_cash(ledgers) -> None:
    daily, positions, trades = ledgers
    daily.loc[2, ["gross_return", "borrow_cost", "net_return"]] = 0.0
    with pytest.raises(AnalyticsError, match="every test date"):
        compute_oos_attribution(daily, positions.drop(index=[4, 5]), trades)


def test_symbols_are_grouped_only_in_folds_where_they_were_observed(ledgers) -> None:
    daily, positions, trades = ledgers
    positions.loc[6, "symbol"] = "C"
    trades.loc[3, "symbol"] = "C"
    result = compute_oos_attribution(daily, positions.drop(index=4), trades)
    assert list(zip(result["fold_index"], result["symbol"], strict=True)) == [
        (1, "A"), (1, "B"), (2, "B"), (2, "C"),
    ]
    overall = summarize_oos_attribution(result)
    assert overall["net_return_contribution"].sum() == pytest.approx(daily.iloc[-1]["net_nav"] / 100 - 1)
