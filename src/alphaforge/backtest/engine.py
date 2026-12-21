"""Assemble validated targets, continuous execution, fees and daily returns."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from alphaforge.backtest import constraints, schedule, validation
from alphaforge.backtest.costs import attach_costs, cost_bps_per_realized_turnover, resolve_cost_bps
from alphaforge.backtest.positions import execute_sessions
from alphaforge.backtest.settlements import add_settlement_rows
from alphaforge.backtest.validation import BacktestError
from alphaforge.common.validation import normalize_decision_column
from alphaforge.data.adjusted_prices import return_close_column


def prepare_daily_backtest_panel(
    frame: pd.DataFrame,
    *,
    settlements: pd.DataFrame | None = None,
    close_only: bool = False,
    weight_column: str = "portfolio_weight",
    signal_delay: int = 1,
    fill_timing: str = "close",
    rebalance_frequency: str = "daily",
    rebalance_stagger_column: str | None = None,
    rebalance_stagger_count: int | None = None,
    partial_rebalance_fraction: float = 1.0,
    shortable_column: str | None = None,
    tradable_column: str | None = None,
    can_buy_column: str | None = None,
    can_sell_column: str | None = None,
    max_trade_weight_column: str | None = None,
    max_participation_rate: float | None = None,
    participation_notional: float | None = None,
    min_trade_weight: float | None = None,
    execution_horizon_periods: int = 1,
    max_turnover: float | None = None,
    turnover_budget: float | None = None,
    turnover_budget_frequency: str = "monthly",
) -> pd.DataFrame:
    """Prepare per-symbol daily backtest fields from target portfolio weights.

    Timing convention:
    - periods are the sorted union of dates across symbols
    - ``asset_return`` requires closes on adjacent portfolio dates ``t-1`` and ``t``
    - ``target_weight`` on date ``t`` is observed at the close of ``t``
    - ``signal_delayed_target_weight`` on date ``t`` is the signal-delayed target
    - ``delayed_target_weight`` on date ``t`` is the fill-timing-adjusted desired allocation
    - ``delayed_target_date`` is the symbol's close that supplied that target
    - ``is_base_rebalance_date`` is the date-level rebalance schedule
    - ``is_rebalance_date`` is the row-level schedule after optional staggering
    - ``previous_effective_weight`` is the prior close's drifted weight before trading
    - ``short_constrained_target_weight`` clips negative desired allocations
      to zero when an explicit shortable flag says the row is not shortable
    - ``tradability_constrained_target_weight`` keeps the drifted pre-trade
      weight when an explicit tradable flag says the row cannot trade
    - ``direction_constrained_target_weight`` keeps the drifted pre-trade
      weight when explicit buy/sell flags block the desired trade direction
    - ``partial_rebalance_target_weight`` moves only a configured fraction from
      the drifted pre-trade weight toward the constrained target on rebalance rows
    - ``execution_horizon_target_weight`` moves toward the constrained target
      over multiple close-to-close periods when an execution horizon is configured
    - participation caps use the previous session's close times volume,
      with zero capacity if that symbol has no quote on that session
    - joined trading and borrow flags use that same previous close. Custom
      execution columns must already describe the interval starting there
    - ``executed_weight`` on date ``t`` applies the rebalance schedule,
      short availability, tradability, direction-specific execution flags,
      partial rebalance fraction, execution horizon, row-level trade /
      participation limits, trade clipping, available long-only buying power,
      turnover limit, and optional period turnover budget
    - ``effective_weight`` on date ``t`` is the executed allocation used for return ``t``
    - ``post_return_weight`` marks that allocation to market after return ``t``
      using gross portfolio growth and zero interest on residual cash
    - optional long-only ``settlements`` require as-traded ``raw_close``.
      A terminal row has no quote. It earns the consideration return
      after any genuine prior-close fills and delivers inventory at t.
    - ``gross_implementation_shortfall`` compares the return from the
      fill-timing-adjusted target weight to the realized gross return before
      transaction and borrow costs
    """
    signal_delay = validation.normalize_positive_int(signal_delay, parameter_name="signal_delay")
    fill_timing = validation.normalize_fill_timing(fill_timing)
    rebalance_frequency = validation.normalize_rebalance_frequency(rebalance_frequency)
    rebalance_stagger_column = validation.normalize_optional_column_name(
        rebalance_stagger_column,
        parameter_name="rebalance_stagger_column",
    )
    rebalance_stagger_count = validation.resolve_rebalance_stagger_inputs(
        rebalance_stagger_column=rebalance_stagger_column,
        rebalance_stagger_count=rebalance_stagger_count,
    )
    partial_rebalance_fraction = validation.normalize_partial_rebalance_fraction(
        partial_rebalance_fraction,
        parameter_name="partial_rebalance_fraction",
    )
    shortable_column = validation.normalize_optional_column_name(
        shortable_column,
        parameter_name="shortable_column",
    )
    tradable_column = validation.normalize_optional_column_name(
        tradable_column,
        parameter_name="tradable_column",
    )
    can_buy_column = validation.normalize_optional_column_name(
        can_buy_column,
        parameter_name="can_buy_column",
    )
    can_sell_column = validation.normalize_optional_column_name(
        can_sell_column,
        parameter_name="can_sell_column",
    )
    max_trade_weight_column = validation.normalize_optional_column_name(
        max_trade_weight_column,
        parameter_name="max_trade_weight_column",
    )
    max_participation_rate, participation_notional = validation.resolve_participation_inputs(
        max_participation_rate=max_participation_rate,
        participation_notional=participation_notional,
    )
    min_trade_weight = validation.normalize_optional_non_negative_float(
        min_trade_weight,
        parameter_name="min_trade_weight",
    )
    execution_horizon_periods = validation.normalize_positive_int(
        execution_horizon_periods,
        parameter_name="execution_horizon_periods",
    )
    max_turnover = validation.normalize_optional_non_negative_float(
        max_turnover,
        parameter_name="max_turnover",
    )
    turnover_budget = validation.normalize_optional_non_negative_float(
        turnover_budget,
        parameter_name="turnover_budget",
    )
    turnover_budget_frequency = validation.normalize_turnover_budget_frequency(
        turnover_budget_frequency
    )

    weight_column = normalize_decision_column(
        weight_column, parameter_name="weight_column", error_factory=BacktestError,
    )
    if weight_column in validation.RESERVED_WEIGHTS:
        raise BacktestError(f"weight_column cannot use a price or backtest output '{weight_column}'.")
    if close_only and max_participation_rate is not None:
        raise BacktestError("Participation limits require observed volume.")
    panel = validation.prepare_backtest_input(
        frame,
        close_only=close_only,
        weight_column=weight_column,
        source="daily backtest input",
    )
    fill_delay_periods = schedule.fill_delay_periods(fill_timing)
    execution_delay = signal_delay + fill_delay_periods
    deliveries = {}
    if settlements is not None:
        panel, deliveries = add_settlement_rows(
            panel, settlements, weight_column=weight_column, execution_delay=execution_delay,
            close_only=close_only,
            execution_fields=[shortable_column, tradable_column, can_buy_column, can_sell_column,
                              rebalance_stagger_column, max_trade_weight_column],
        )
    validation.check_execution_inputs(
        frame, weight_column, shortable_column=shortable_column, tradable_column=tradable_column,
        can_buy_column=can_buy_column, can_sell_column=can_sell_column,
        rebalance_stagger_column=rebalance_stagger_column, max_trade_weight_column=max_trade_weight_column,
    )
    flags = []
    for output, column, parameter in (
        ("is_shortable", shortable_column, "shortable_column"),
        ("is_tradable", tradable_column, "tradable_column"),
        ("is_buyable", can_buy_column, "can_buy_column"),
        ("is_sellable", can_sell_column, "can_sell_column"),
    ):
        values = constraints.prepare_bool_values(
            panel, column_name=column, parameter_name=parameter, source="daily backtest input",
        )
        flags.append((output, column, values))
    rebalance_stagger_values = constraints.prepare_rebalance_stagger_values(
        panel,
        column_name=rebalance_stagger_column,
        rebalance_stagger_count=rebalance_stagger_count,
        source="daily backtest input",
    )
    explicit_max_trade_weight = constraints.prepare_max_trade_weight_values(
        panel,
        column_name=max_trade_weight_column,
        source="daily backtest input",
    )
    sessions = pd.DatetimeIndex(panel["date"].unique()).sort_values()
    previous_session = panel["date"].map(sessions.to_series().shift(1))
    by_symbol = panel.groupby("symbol", sort=False)
    consecutive = by_symbol["date"].shift(1).eq(previous_session)
    panel["participation_trade_weight_limit"] = (
        constraints.prepare_participation_trade_weight_limit(
            panel,
            consecutive=consecutive,
            use_nominal=settlements is not None,
            max_participation_rate=max_participation_rate,
            participation_notional=participation_notional,
        )
    )
    panel["max_trade_weight"] = pd.concat(
        [explicit_max_trade_weight, panel["participation_trade_weight_limit"]],
        axis=1,
    ).min(axis=1)
    close_by_symbol = by_symbol[return_close_column(panel)]
    panel["asset_return"] = close_by_symbol.pct_change(fill_method=None).where(consecutive)
    for events in deliveries.values():
        for event in events:
            panel.at[event.row, "asset_return"] = event.terminal_return
    panel["target_weight"] = panel[weight_column]
    decision_dates, targets = schedule.session_targets(panel, sessions, execution_delay)
    panel["signal_delayed_target_weight"] = (
        schedule.session_targets(panel, sessions, signal_delay)[1] if fill_delay_periods else targets
    )
    panel["fill_timing"] = fill_timing
    panel["fill_delay_periods"] = fill_delay_periods
    panel["execution_delay_periods"] = execution_delay
    panel["delayed_target_date"] = decision_dates
    panel["delayed_target_weight"] = targets
    # A flag first effective at t cannot block a t-1 fill. Keep the original
    # joined observations intact for decisions and expose the applied flags.
    for output, name, values in flags:
        if name in validation.ASOF_FLAGS:
            values = values.groupby(panel["symbol"], sort=False).shift(fill_value=False)
            values = values.where(consecutive, False)
        panel[output] = values.to_numpy()
    panel["rebalance_stagger_bucket"] = rebalance_stagger_values.to_numpy()
    rebalance_dates = schedule.build_rebalance_date_lookup(
        panel["date"], rebalance_frequency=rebalance_frequency,
    )
    active_buckets = schedule.build_active_rebalance_stagger_lookup(
        rebalance_dates, rebalance_stagger_count=rebalance_stagger_count,
    )
    execute_sessions(
        panel, sessions, deliveries,
        execution_delay=execution_delay,
        base_rebalance=panel["date"].map(rebalance_dates).astype(bool),
        active_bucket=panel["date"].map(active_buckets).fillna(-1).astype("int64"),
        partial_rebalance_fraction=partial_rebalance_fraction,
        execution_horizon_periods=execution_horizon_periods,
        min_trade_weight=min_trade_weight,
        max_turnover=max_turnover,
        turnover_budget=turnover_budget,
        turnover_budget_frequency=turnover_budget_frequency,
    )
    panel["target_return_contribution"] = (
        panel["delayed_target_weight"] * panel["asset_return"].fillna(0.0)
    )
    panel["gross_implementation_shortfall_contribution"] = (
        panel["target_return_contribution"] - panel["gross_return_contribution"]
    )
    panel["gross_implementation_shortfall_contribution_abs"] = panel[
        "gross_implementation_shortfall_contribution"
    ].abs()

    return panel


def run_daily_backtest(
    frame: pd.DataFrame,
    *,
    settlements: pd.DataFrame | None = None,
    close_only: bool = False,
    weight_column: str = "portfolio_weight",
    signal_delay: int = 1,
    fill_timing: str = "close",
    rebalance_frequency: str = "daily",
    rebalance_stagger_column: str | None = None,
    rebalance_stagger_count: int | None = None,
    partial_rebalance_fraction: float = 1.0,
    transaction_cost_bps: float | None = None,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
    commission_bps_column: str | None = None,
    slippage_bps_column: str | None = None,
    liquidity_bucket_column: str | None = None,
    slippage_bps_by_liquidity_bucket: Mapping[str, float] | None = None,
    market_impact_bps_per_turnover: float = 0.0,
    borrow_fee_bps_column: str | None = None,
    shortable_column: str | None = None,
    tradable_column: str | None = None,
    can_buy_column: str | None = None,
    can_sell_column: str | None = None,
    max_trade_weight_column: str | None = None,
    max_participation_rate: float | None = None,
    participation_notional: float | None = None,
    min_trade_weight: float | None = None,
    execution_horizon_periods: int = 1,
    max_turnover: float | None = None,
    turnover_budget: float | None = None,
    turnover_budget_frequency: str = "monthly",
    initial_nav: float = 1.0,
    return_panel: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Run a daily backtest from target weights.

    With ``return_panel=True``, return the daily results and their underlying
    per-symbol panel, including trading and borrow cost contributions and
    the effective rates of variable commission and slippage models.
    With ``close_only=True``, supply positive return-index ``close`` and
    traded ``raw_close`` instead of OHLCV. Volume participation is unavailable.
    For long-only exit settlement, supply nominal ``raw_close`` and terms
    keyed by symbol with first_unquoted, cash, shares and successor.
    """
    signal_delay = validation.normalize_positive_int(signal_delay, parameter_name="signal_delay")
    fill_timing = validation.normalize_fill_timing(fill_timing)
    rebalance_frequency = validation.normalize_rebalance_frequency(rebalance_frequency)
    rates = resolve_cost_bps(
        transaction_cost_bps=transaction_cost_bps,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        commission_bps_column=commission_bps_column,
        slippage_bps_column=slippage_bps_column,
        liquidity_bucket_column=liquidity_bucket_column,
        slippage_bps_by_liquidity_bucket=slippage_bps_by_liquidity_bucket,
        market_impact_bps_per_turnover=market_impact_bps_per_turnover,
    )
    borrow_fee_bps_column = validation.normalize_optional_column_name(
        borrow_fee_bps_column,
        parameter_name="borrow_fee_bps_column",
    )
    execution_horizon_periods = validation.normalize_positive_int(
        execution_horizon_periods,
        parameter_name="execution_horizon_periods",
    )
    max_turnover = validation.normalize_optional_non_negative_float(
        max_turnover,
        parameter_name="max_turnover",
    )
    turnover_budget = validation.normalize_optional_non_negative_float(
        turnover_budget,
        parameter_name="turnover_budget",
    )
    turnover_budget_frequency = validation.normalize_turnover_budget_frequency(
        turnover_budget_frequency
    )
    initial_nav = validation.normalize_positive_float(initial_nav, parameter_name="initial_nav")

    panel = prepare_daily_backtest_panel(
        frame,
        settlements=settlements,
        close_only=close_only,
        weight_column=weight_column,
        signal_delay=signal_delay,
        fill_timing=fill_timing,
        rebalance_frequency=rebalance_frequency,
        rebalance_stagger_column=rebalance_stagger_column,
        rebalance_stagger_count=rebalance_stagger_count,
        partial_rebalance_fraction=partial_rebalance_fraction,
        shortable_column=shortable_column,
        tradable_column=tradable_column,
        can_buy_column=can_buy_column,
        can_sell_column=can_sell_column,
        max_trade_weight_column=max_trade_weight_column,
        max_participation_rate=max_participation_rate,
        participation_notional=participation_notional,
        min_trade_weight=min_trade_weight,
        execution_horizon_periods=execution_horizon_periods,
        max_turnover=max_turnover,
        turnover_budget=turnover_budget,
        turnover_budget_frequency=turnover_budget_frequency,
    )
    panel = attach_costs(
        panel, frame=frame, weight_column=weight_column, rates=rates,
        borrow_fee_bps_column=borrow_fee_bps_column, has_settlements=settlements is not None,
        include_rates=return_panel,
    )
    daily = _aggregate_daily(panel, initial_nav)
    if return_panel:
        return daily, panel
    return daily


def _aggregate_daily(panel: pd.DataFrame, initial_nav: float) -> pd.DataFrame:
    """Aggregate contributions before compounding gross and net returns independently."""
    daily = (
        panel.groupby("date", sort=True)
        .agg(
            gross_return=("gross_return_contribution", "sum"),
            target_return=("target_return_contribution", "sum"),
            gross_implementation_shortfall=(
                "gross_implementation_shortfall_contribution",
                "sum",
            ),
            gross_implementation_shortfall_abs=(
                "gross_implementation_shortfall_contribution_abs",
                "sum",
            ),
            target_turnover=("target_turnover_contribution", "sum"),
            turnover=("turnover_contribution", "sum"),
            commission_cost=("commission_cost_contribution", "sum"),
            slippage_cost=("slippage_cost_contribution", "sum"),
            market_impact_cost=("market_impact_cost_contribution", "sum"),
            borrow_cost=("borrow_cost_contribution", "sum"),
            gross_exposure=("effective_weight", lambda values: values.abs().sum()),
            short_exposure=("short_exposure", "sum"),
            net_exposure=("effective_weight", "sum"),
            gross_target_exposure=(
                "delayed_target_weight",
                lambda values: values.abs().sum(),
            ),
            target_net_exposure=("delayed_target_weight", "sum"),
            holdings_count=(
                "effective_weight",
                lambda values: int(values.ne(0.0).sum()),
            ),
            target_holdings_count=(
                "delayed_target_weight",
                lambda values: int(values.ne(0.0).sum()),
            ),
            target_effective_weight_gap=("target_effective_weight_gap_abs", "sum"),
            is_base_rebalance_date=("is_base_rebalance_date", "max"),
            is_rebalance_date=("is_rebalance_date", "max"),
            short_availability_limit_applied=(
                "short_availability_limit_applied",
                "max",
            ),
            tradability_limit_applied=("tradability_limit_applied", "max"),
            buy_limit_applied=("buy_limit_applied", "max"),
            sell_limit_applied=("sell_limit_applied", "max"),
            rebalance_stagger_skipped=("rebalance_stagger_skipped", "max"),
            partial_rebalance_applied=("partial_rebalance_applied", "max"),
            execution_horizon_active=("execution_horizon_active", "max"),
            execution_horizon_applied=("execution_horizon_applied", "max"),
            participation_limit_applied=("participation_limit_applied", "max"),
            trade_limit_applied=("trade_limit_applied", "max"),
            trade_clip_applied=("trade_clip_applied", "max"),
            cash_limit_applied=("cash_limit_applied", "max"),
            turnover_limit_applied=("turnover_limit_applied", "max"),
            turnover_budget_period=("turnover_budget_period", "first"),
            turnover_budget_remaining_before=(
                "turnover_budget_remaining_before",
                "first",
            ),
            turnover_budget_remaining_after=(
                "turnover_budget_remaining_after",
                "first",
            ),
            turnover_budget_applied=("turnover_budget_applied", "max"),
        )
        .reset_index()
    )

    daily["transaction_cost"] = (
        daily["commission_cost"]
        + daily["slippage_cost"]
        + daily["market_impact_cost"]
        + daily["borrow_cost"]
    )
    daily["trading_cost"] = (
        daily["commission_cost"]
        + daily["slippage_cost"]
        + daily["market_impact_cost"]
    )
    daily["realized_commission_bps"] = cost_bps_per_realized_turnover(
        daily["commission_cost"],
        daily["turnover"],
    )
    daily["realized_slippage_bps"] = cost_bps_per_realized_turnover(
        daily["slippage_cost"],
        daily["turnover"],
    )
    daily["realized_market_impact_bps"] = cost_bps_per_realized_turnover(
        daily["market_impact_cost"],
        daily["turnover"],
    )
    daily["realized_trading_cost_bps"] = cost_bps_per_realized_turnover(
        daily["trading_cost"],
        daily["turnover"],
    )
    daily["net_return"] = daily["gross_return"] - daily["transaction_cost"]
    exhausted = ~np.isfinite(daily["net_return"]) | daily["net_return"].le(-1.0)
    if exhausted.any():
        date = daily.loc[exhausted, "date"].iloc[0]
        raise BacktestError(
            f"{date.date()}: net portfolio growth must be finite and positive after costs."
        )
    daily["net_implementation_shortfall"] = (
        daily["target_return"] - daily["net_return"]
    )
    daily["gross_nav"] = initial_nav * (1.0 + daily["gross_return"]).cumprod()
    daily["net_nav"] = initial_nav * (1.0 + daily["net_return"]).cumprod()

    return daily
