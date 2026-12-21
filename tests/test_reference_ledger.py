"""Hand checks for the independent cash journal and its input boundary."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pandas as pd
import pytest

from alphaforge.audit import LedgerError, verify_daily_ledger
from alphaforge.backtest import run_daily_backtest
from alphaforge.common.config import BacktestConfig, LiquiditySlippageBucketConfig
from alphaforge.data import apply_split_adjustments


def bars(symbol, prices, targets, start="2024-01-25"):
    return pd.DataFrame({
        "date": pd.bdate_range(start, periods=len(prices)), "symbol": symbol,
        "open": prices, "high": prices, "low": prices, "close": prices, "volume": 100,
        "portfolio_weight": targets,
    })


def run(frame, **settings):
    daily, panel = run_daily_backtest(frame, return_panel=True, **settings)
    return daily, panel


def test_gross_cash_and_independent_net_path_through_a_no_trade_day():
    a = bars("A", [10, 15, 30], [.6, 0., 0.], start="2024-01-26")
    b = bars("B", [10, 5, 10], [.2, 0., 0.], start="2024-01-26")
    frame = pd.concat([b, a], ignore_index=True)
    options = dict(
        initial_nav=1000., rebalance_frequency="weekly", commission_bps=2., slippage_bps=3.,
        market_impact_bps_per_turnover=10.,
    )
    daily, panel = run(frame, **options)
    snapshot = [df.copy() for df in (frame, daily, panel)]
    path = verify_daily_ledger(frame, daily.iloc[::-1], panel.iloc[::-1], config=BacktestConfig(**options))
    for actual, original in zip((frame, daily, panel), snapshot, strict=True):
        pd.testing.assert_frame_equal(actual, original, check_exact=True)
    # Buy 60 and 20 units on Friday. Monday marks them at 900 and 100.
    # Neither position rebalances on Tuesday. Fees never reduce the 200 in cash.
    assert path.purchases.tolist() == pytest.approx([0, 800, 0])
    assert path.closing_cash.tolist() == pytest.approx([1000, 200, 200])
    assert path.closing_inventory.tolist() == pytest.approx([0, 1000, 2000])
    assert path.gross_nav.tolist() == pytest.approx([1000, 1200, 2200])
    assert path.turnover.tolist() == pytest.approx([0, .8, 0])
    assert path.market_impact_cost.iloc[1] == pytest.approx((.6**2 + .2**2) * .001)
    assert path.net_nav.tolist() == pytest.approx([1000, 1199.2, 1199.2 * 2200 / 1200])


def test_reference_replays_a_complete_book_without_loading_any_production_execution(tmp_path):
    frame = bars("NA", [10, 20, 10], [.5, 0., 0.])
    daily, panel = run(frame)
    for name, df in (("frame", frame), ("daily", daily), ("panel", panel)):
        df.to_csv(tmp_path / (name + ".csv"), index=False)
    program = dedent("""
        import sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        import pandas as pd
        from alphaforge.audit import verify_daily_ledger
        from alphaforge.common.csv_io import read_csv_cells

        frame = pd.read_csv("frame.csv", keep_default_na=False)
        path = verify_daily_ledger(frame, read_csv_cells(Path("daily.csv")), read_csv_cells(Path("panel.csv")))
        assert path.closing_cash.tolist() == [1, .5, 1.5]
        assert not any(m.startswith(("alphaforge.backtest", "alphaforge.research")) for m in sys.modules)
    """)
    subprocess.run(
        [sys.executable, "-I", "-B", "-W", "error", "-c", program, str(Path(__file__).parents[1] / "src")],
        cwd=tmp_path, check=True,
    )


def test_cash_cannot_be_spent_twice_when_the_sale_is_blocked():
    frame = pd.concat([
        bars("A", [10] * 4, [1., 0., 0., 0.]).assign(sell=[True, True, False, True]),
        bars("B", [10] * 4, [0., 1., 1., 0.]).assign(sell=True),
    ])
    options = dict(can_sell_column="sell", max_turnover=1., transaction_cost_bps=5.)
    daily, panel = run(frame, **options)
    path = verify_daily_ledger(frame, daily, panel, config=BacktestConfig(**options))
    assert path.cash_limit_applied.tolist() == [False, False, True, False]
    assert path.sales.tolist() == [0, 0, 0, .5]
    assert path.purchases.tolist() == [0, 1, 0, .5]
    assert path.closing_cash.tolist() == [1, 0, 0, 0]
    assert path.transaction_cost.tolist() == pytest.approx([0, .0005, 0, .0005])


def test_turnover_cap_can_leave_existing_leverage_partially_unwound():
    frame = pd.concat([bars("A", [1] * 3, [1.4, 0., 0.]), bars("B", [1] * 3, [0., 1., 0.])])
    daily, panel = run(frame, max_turnover=1.5)
    path = verify_daily_ledger(frame, daily, panel, config=BacktestConfig(max_turnover=1.5))
    assert path.closing_cash.tolist() == pytest.approx([1, -.4, -.15])
    assert path.sales.iloc[-1] == pytest.approx(.875)
    assert path.purchases.iloc[-1] == pytest.approx(.625)


def test_delayed_short_and_borrow_on_an_idle_day_use_different_rate_clocks():
    frame = bars("SHORT", [10, 10, 8, 8], [-.5, 0., 0., 0.]).assign(
        borrow_is_borrowable=[False, True, False, False], commission=[0., 1., 2., 3.],
        annual=[0., 0., 252., 504.], bucket=["a", "a", "b", "a"],
    )
    options = dict(fill_timing="next_close", rebalance_frequency="weekly", commission_bps_column="commission",
                   liquidity_bucket_column="bucket", borrow_fee_bps_column="annual",
                   shortable_column="borrow_is_borrowable")
    daily, panel = run(frame, **options, slippage_bps_by_liquidity_bucket={"a": 5., "b": 8.})
    rates = (LiquiditySlippageBucketConfig("a", 5.), LiquiditySlippageBucketConfig("b", 8.))
    config = BacktestConfig(**options, slippage_bps_by_liquidity_bucket=rates)
    path = verify_daily_ledger(frame, daily, panel, config=config)
    assert path.closing_cash.tolist() == pytest.approx([1, 1, 1.5, 1.5])
    assert path.closing_inventory.tolist() == pytest.approx([0, 0, -.4, -.4])
    assert path.trading_cost.tolist() == pytest.approx([0, 0, .0005, 0])
    assert path.borrow_cost.tolist() == pytest.approx([0, 0, .00005, .4 / 1.1 * .0002])
    assert pd.isna(path.realized_trading_cost_bps.iloc[-1])


def test_clipping_uses_change_in_representable_weight_after_the_size_cap():
    frame = bars("A", [10] * 4, [.4, .8, .8, 0.]).assign(cap=[1., .4, .1, .2])
    options = dict(max_trade_weight_column="cap", min_trade_weight=.1)
    daily, panel = run(frame, **options)
    path = verify_daily_ledger(frame, daily, panel, config=BacktestConfig(**options))
    assert .4 + .1 - .4 < .1
    assert path.purchases.tolist() == pytest.approx([0., .4, 0., .2])


def test_mixed_settlement_values_the_last_fill_then_credits_the_successor_once():
    old = bars("OLD", [100, 100], [.6, .6]).assign(raw_close=20., fee=[8., 4.])
    new = bars("NEW", [20, 20, 30, 30], [.3, 0., 0., 0.]).assign(raw_close=50., fee=2.)
    frame = pd.concat([old, new], ignore_index=True)
    terms = pd.DataFrame([dict(
        symbol="OLD", first_unquoted="2024-01-29", cash=5., shares=.4, successor="NEW",
    )])
    options = dict(fill_timing="next_close", rebalance_frequency="weekly", execution_horizon_periods=3,
                   commission_bps_column="fee", initial_nav=1000.)
    daily, panel = run(frame, settlements=terms, **options)
    config = BacktestConfig(**options)
    path = verify_daily_ledger(frame, daily, panel, config=config, settlements=terms)
    # 200 in OLD at 20 buys ten shares. Receive 50 cash and four NEW shares at 50.
    # The original 100 in NEW grows to 150. The delivered 200 earns no earlier return.
    receipt = path.iloc[2]
    assert receipt.purchases == pytest.approx(300)
    assert receipt.settlement_cash == pytest.approx(50)
    assert receipt.closing_cash == pytest.approx(750)
    assert receipt.closing_inventory == pytest.approx(350)
    assert receipt.gross_nav == pytest.approx(1100)
    assert receipt.transaction_cost == pytest.approx(.0001)
    assert path.settlement_cash.sum() == pytest.approx(50)
    # Same terminal consideration, different cash and stock. A NAV-only check misses this.
    with pytest.raises(LedgerError, match="(cash_received|stock_received|post_return)_weight"):
        verify_daily_ledger(frame, daily, panel, config=config, settlements=terms.assign(cash=10., shares=.3))
    panel.loc[panel.is_settlement, "cancelled_plan_periods"] = 0
    with pytest.raises(LedgerError, match="cancelled_plan_periods"):
        verify_daily_ledger(frame, daily, panel, config=config, settlements=terms)


@pytest.mark.parametrize(("price", "cash", "ratio", "clipped"), [
    (10., 1., .4, True), (10., 1., .2, False), (20., 12., .3, False),
])
def test_stock_receipt_preserves_the_next_minimum_trade_decision(price, cash, ratio, clipped):
    old = bars("OLD", [10.] * 2, [.2, .2]).assign(raw_close=10., cap=1.)
    new = bars("NEW", [price] * 4, [0., 0., .8, 0.]).assign(raw_close=price, cap=.05)
    frame = pd.concat([old, new], ignore_index=True)
    terms = pd.DataFrame([dict(
        symbol="OLD", first_unquoted="2024-01-29", cash=cash, shares=ratio, successor="NEW",
    )])
    options = dict(max_trade_weight_column="cap", min_trade_weight=.05)
    daily, panel = run(frame, settlements=terms, **options)
    # The old position buys .02 shares. Reconstructing the successor's sizing
    # weight from its marked value can move the next .05 order across the cutoff.
    path = verify_daily_ledger(frame, daily, panel, config=BacktestConfig(**options), settlements=terms)
    assert path.closing_cash.iloc[2] == pytest.approx(.8 + .02 * cash)
    assert path.closing_inventory.iloc[2] == pytest.approx(.02 * ratio * price)
    assert bool(path.trade_clip_applied.iloc[-1]) is clipped
    assert path.turnover.iloc[-1] == pytest.approx(0. if clipped else .05)


def test_split_units_and_previous_volume_determine_returns_and_fill_capacity():
    frame = bars("A", [20, 10, 12], [1., 1., 0.]).assign(volume=[10., 50., 0.])
    actions = pd.DataFrame([dict(
        symbol="A", ex_date="2024-01-26", action_type="split", split_ratio=2., cash_amount=np.nan,
    )])
    frame = apply_split_adjustments(frame, actions)
    options = dict(max_participation_rate=.1, participation_notional=100.)
    daily, panel = run(frame, **options)
    path = verify_daily_ledger(frame, daily, panel, config=BacktestConfig(**options))
    assert path.turnover.tolist() == pytest.approx([0., .2, .5])
    assert path.gross_nav.tolist() == pytest.approx([1., 1., 1.14])


def test_close_only_terminal_cash_never_erases_a_nonzero_residual():
    frame = pd.concat([
        bars("OLD", [100] * 2, [6.56e-14] * 2),
        bars("B", [10] * 3, [0.] * 3),
    ], ignore_index=True).drop(columns=["open", "high", "low", "volume"]).assign(raw_close=50.)
    terms = pd.DataFrame([dict(
        symbol="OLD", first_unquoted="2024-01-29", cash=55., shares=0., successor=None,
    )])
    daily, panel = run(frame, close_only=True, settlements=terms)
    path = verify_daily_ledger(frame, daily, panel, close_only=True, settlements=terms)
    assert path.settlement_cash.iloc[-1] == pytest.approx(6.56e-14 * 1.1, abs=1e-27)
    panel.loc[panel.is_settlement, "cash_received_weight"] = 0.
    with pytest.raises(LedgerError, match="cash_received_weight"):
        verify_daily_ledger(frame, daily, panel, close_only=True, settlements=terms)


def test_self_consistent_wrong_rates_and_fill_timing_do_not_match_original_inputs():
    frame = bars("A", [10, 12, 8], [.5, 0., 0.])
    config = BacktestConfig(commission_bps=1., slippage_bps=2.)
    # Repricing both the panel and the daily book at 3 bps leaves total fees and NAV intact.
    daily, panel = run(frame, commission_bps=3.)
    with pytest.raises(LedgerError, match="2024-01-26 A commission_cost_contribution"):
        verify_daily_ledger(frame, daily, panel, config=config)
    daily, panel = run(frame, fill_timing="next_close")
    with pytest.raises(LedgerError, match="fill_timing"):
        verify_daily_ledger(frame, daily, panel)
    # The two reports are internally consistent but the original quote was 12.
    wrong = bars("A", [10, 14, 8], [.5, 0., 0.])
    daily, panel = run(wrong)
    with pytest.raises(LedgerError, match="2024-01-26 A asset_return"):
        verify_daily_ledger(frame, daily, panel)


@pytest.mark.parametrize(("table", "field"), [
    ("panel", "weight_change"), ("panel", "post_return_weight"),
    ("panel", "previous_effective_weight"), ("panel", "gross_return_contribution"),
    ("panel", "borrow_cost_contribution"), ("panel", "slippage_rate_bps"),
    ("daily", "turnover"), ("daily", "net_nav"), ("daily", "gross_nav"),
    ("daily", "transaction_cost"), ("daily", "market_impact_cost"),
    ("daily", "net_return"), ("daily", "realized_trading_cost_bps"),
])
def test_first_difference_identifies_date_and_accounting_field(table, field):
    frame = bars("A", [10, 12, 8], [-.5, 0., 0.]).assign(loan=20., slip=2.)
    options = dict(borrow_fee_bps_column="loan", slippage_bps_column="slip", market_impact_bps_per_turnover=3.)
    daily, panel = run(frame, **options)
    actual = daily if table == "daily" else panel
    actual.at[1, field] += .001
    with pytest.raises(LedgerError, match=f"{table} 2024-01-26 .*{field}"):
        verify_daily_ledger(frame, daily, panel, config=BacktestConfig(**options))


def test_flat_rows_keys_finite_values_and_structural_blanks_are_mandatory():
    frame = bars("A", [10, 10, 10], [0., 0., 0.])
    daily, panel = run(frame)
    with pytest.raises(LedgerError, match="duplicate"):
        verify_daily_ledger(frame, daily, pd.concat([panel, panel.iloc[[0]]]))
    with pytest.raises(LedgerError, match="missing row"):
        verify_daily_ledger(frame, daily, panel.iloc[1:])
    with pytest.raises(LedgerError, match="unexpected"):
        verify_daily_ledger(frame, daily, pd.concat([panel, panel.assign(symbol="OTHER")]))
    with pytest.raises(LedgerError, match="missing net_return"):
        verify_daily_ledger(frame, daily.drop(columns="net_return"), panel)
    with pytest.raises(LedgerError, match="asset_return"):
        verify_daily_ledger(frame, daily, panel.fillna({"asset_return": 0.}))
    for value in (np.inf, -np.inf, np.nan, True, "NaN"):
        with pytest.raises(LedgerError, match="net_nav"):
            verify_daily_ledger(frame, daily.assign(net_nav=value), panel)


def test_held_name_cannot_disappear_or_earn_a_return_across_a_gap():
    frame = pd.concat([
        bars("A", [10, 12, 14], [1., 1., 0.]),
        bars("B", [10, 10, 10], [0., 0., 0.]),
    ], ignore_index=True)
    daily, panel = run(frame)
    with pytest.raises(LedgerError, match="missing price"):
        verify_daily_ledger(frame.drop(index=2), daily, panel)
    flat = frame.drop(index=1).assign(portfolio_weight=0.)
    daily, panel = run(flat)
    verify_daily_ledger(flat, daily, panel)
    panel.loc[panel.symbol.eq("A") & panel.date.eq("2024-01-29"), "asset_return"] = .4
    with pytest.raises(LedgerError, match="2024-01-29 A asset_return"):
        verify_daily_ledger(flat, daily, panel)


def test_invalid_or_ambiguous_settings_and_label_inputs_fail_closed():
    frame = bars("A", [10] * 3, [0.] * 3).assign(forward_return_1d=0.)
    daily, panel = run(frame)
    for changed in (
        dict(signal_delay=0), dict(commission_bps=-1), dict(initial_nav=np.nan),
        dict(commission_bps_column="forward_return_1d"), dict(commission_bps_column="portfolio_weight"),
        dict(max_participation_rate=.1), dict(transaction_cost_bps=1, commission_bps=2),
        dict(rebalance_stagger_count=2), dict(rebalance_frequency="unknown"),
    ):
        with pytest.raises(LedgerError):
            verify_daily_ledger(frame, daily, panel, config=replace(BacktestConfig(), **changed))


def test_staggered_installments_keep_cash_and_reset_the_monthly_limit():
    frame = pd.concat([
        bars("A", [10.] * 5, [1.] * 5, start="2024-01-29").assign(bucket=1),
        bars("B", [10.] * 5, [.5] * 5, start="2024-01-29").assign(bucket=0),
    ])
    options = dict(
        rebalance_stagger_column="bucket", rebalance_stagger_count=2,
        partial_rebalance_fraction=.5, execution_horizon_periods=2, turnover_budget=.2,
    )
    daily, panel = run(frame, **options)
    audit = verify_daily_ledger(frame, daily, panel, config=BacktestConfig(**options))
    assert audit.turnover.tolist() == pytest.approx([0., .2, 0., .2, 0.])
    assert audit.closing_cash.tolist() == pytest.approx([1., .8, .8, .6, .6])
    assert audit.turnover_budget_remaining_before.tolist() == pytest.approx([.2, .2, 0., .2, 0.])


def test_exhausted_capital_cannot_be_certified_or_carried_into_the_next_interval():
    frame = bars("SHORT", [10., 10., 10.], [-1., 0., 0.])
    daily, panel = run(frame)
    wiped_out = bars("SHORT", [10., 20., 10.], [-1., 0., 0.])
    with pytest.raises(LedgerError, match="2024-01-26 invalid gross NAV"):
        verify_daily_ledger(wiped_out, daily, panel)
    with pytest.raises(LedgerError, match="2024-01-26 invalid net NAV"):
        verify_daily_ledger(frame, daily, panel, config=BacktestConfig(commission_bps=10_000.))


def test_reference_requires_separate_pre_execution_inputs():
    frame = bars("A", [10, 10, 10], [.5, .2, .1])
    daily, panel = run(frame)
    with pytest.raises(LedgerError, match="original targets"):
        verify_daily_ledger(panel, daily, panel)
    renamed = frame.rename(columns={"portfolio_weight": "intent"})
    path = verify_daily_ledger(renamed, daily, panel, weight_column="intent")
    assert path.purchases.tolist() == [0., .5, 0.]


@pytest.mark.parametrize("seed", [4, 12, 27, 51])
def test_small_seeded_books_are_invariant_to_row_order_and_nav_units(seed):
    rng = np.random.default_rng(seed)
    size = 22
    rows = []
    for i, symbol in enumerate(["A", "B", "C", "D"]):
        prices = 100 * np.cumprod(1 + rng.uniform(-.08, .08, size))
        weights = rng.uniform(-.4 if seed % 2 else 0, .6, size)
        rows.append(bars(symbol, prices, weights).assign(
            group=i % 2, trading_is_tradable=rng.random(size) > .1, buy=rng.random(size) > .15,
            loan=rng.uniform(0, 25, size), fees=rng.uniform(0, 8, size), cap=rng.uniform(.05, .3, size),
        ))
    frame = pd.concat(rows, ignore_index=True)
    options = dict(
        fill_timing="next_close" if seed % 2 else "close", rebalance_stagger_column="group",
        rebalance_stagger_count=2, partial_rebalance_fraction=.75, execution_horizon_periods=3,
        tradable_column="trading_is_tradable", can_buy_column="buy", borrow_fee_bps_column="loan",
        commission_bps_column="fees", market_impact_bps_per_turnover=4., max_trade_weight_column="cap",
        min_trade_weight=.015, max_turnover=.25, turnover_budget=1.2,
    )
    shuffled = frame.sample(frac=1, random_state=seed)
    paths = []
    for nav in (1., 10_000.):
        daily, panel = run(frame, initial_nav=nav, **options)
        audit = verify_daily_ledger(shuffled, daily, panel, config=BacktestConfig(initial_nav=nav, **options))
        paths.append(audit[["gross_nav", "net_nav", "closing_inventory", "closing_cash"]] / nav)
    np.testing.assert_allclose(paths[0], paths[1], rtol=1e-12, atol=1e-12)
