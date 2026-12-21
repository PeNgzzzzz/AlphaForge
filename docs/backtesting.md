[AlphaForge](../README.md) / [Documentation](README.md)

# Daily execution and accounting

A ledger date is the **end** of a close-to-close return interval.
If a row ends on Wednesday, the effective position earned Tuesday's close to
Wednesday's close. With `signal_delay = 1`, the two fill rules differ by one session.

| Rule | Decision | Earliest fill | First possible return row |
| --- | --- | --- | --- |
| `close` | Monday close | Monday close | Tuesday |
| `next_close` | Monday close | Tuesday close | Wednesday |

This example assumes consecutive sessions and no trading constraints.
`close` assumes that the trade can use the price that completed the signal.
The [four-year study](research/four-year.md) uses `next_close`. The
[2×2 experiment](research/timing.md) varies training and execution separately.

[Timing rules](#timing-and-evaluation-conventions) · [Worked example](#daily-walk-forward-reconciliation) · [Cross-window fees](aapl.md) · [Exit settlement](research/settlement.md#settlement-on-a-permanent-exit)

For the implementation, follow [one portfolio through the engine](architecture.md#where-each-calculation-lives).
`run_daily_backtest(..., return_panel=True)` returns the daily totals and
the rows used to compute them. Use `generate_target_weight_orders` and
`build_position_ledger` with the same execution settings to inspect individual
orders and holdings. All three functions are available from `alphaforge.backtest`.
For an independent check, the [reference ledger](reference-ledger.md) starts
from the original quotes and targets, sizes its own orders and marks inventory
in units of gross NAV.

## Timing and evaluation conventions

- **Portfolio dates.** The daily engine counts `signal_delay` and the extra
  period for `next_close` on the sorted union of input dates. Each target comes
  from the matching symbol on that exact decision date. By default a nonzero delayed target
  needs quotes at both ends of the return interval, including for target-return
  diagnostics on skipped rebalance dates. A missing quote for a holding or a
  pending plan also stops the run. After a gap in a flat name, the first new
  quote has no one-period return. An entire date absent from the panel is
  invisible to this engine.
- **Documented exits.** With [explicit settlement terms](research/settlement.md#settle-exits-and-separate-size-from-reselection)
  the terminal return replaces only the last unquoted endpoint of the
  exiting stock. The last trade uses its previous close's flags and rates.
  Receipt of cash or successor shares happens after the gross drift below.
  The old weight becomes zero. Successor inventory includes the delivery
  before the next interval. Orders and turnover still refer only to trades.
- **Position drift.** The engine starts each date with the prior close's
  `post_return_weight`. Trades move that weight to `effective_weight`, which
  earns the close-to-close return ending on that date. In the position ledger,
  `starting_weight + trade_weight = ending_weight` before returns. For signed
  weights `w` and asset returns `r`, each closing weight is
  `w_i * (1 + r_i) / (1 + sum(w_j * r_j))`. Residual cash earns zero. The
  denominator uses gross portfolio growth. Fees reduce net returns separately.
  The run stops if gross growth or net growth after realized costs is
  nonpositive or nonfinite. Hypothetical fee shocks remain separate.
- **Long-only buying power.** After per-symbol limits and small-trade clipping,
  available weight equals unused capacity plus executable sales. If buys exceed
  that amount, the engine scales only the buys in proportion to their size and
  records `cash_limit_applied`. A remaining capacity of at most `1e-12` counts
  as zero when scaling buys. Daily and period turnover limits then scale both
  sides together. A frozen 100% holding leaves no room for a replacement buy.
  The weight ceiling is 100% or the delayed target's total if it explicitly
  requests leverage. Missing weights default to zero and infinite weights
  raise an error. Signed books retain their existing short and borrow rules.
  Trading costs use actual fills and reduce net return separately. The engine
  does not reserve cash for fees or simulate margin.
- **Turnover.** The engine sums absolute trades from the drifted weights.
  If two equal positions become 80/20 through price moves, holding them costs
  zero turnover. Restoring 50/50 trades 30% on each side for 0.60 turnover.
  A pending execution plan can still trade between scheduled rebalances.
  Borrow fees can accrue on short positions even on a day without trades.
- **Walk-forward holdings.** Each winner starts supplying targets at the final
  training close. The first test window starts from cash. With the default
  one-period delay the first eligible trade pays entry costs on the first
  test return. Longer delays and rebalance rules can postpone that trade.
  All test windows use one continuous backtest, carrying marked positions,
  delayed targets, execution plans and unused turnover budgets across splits.
  Changing parameters does not force a rebalance. There is no terminal sale.
  Fold results include `test_total_turnover` and `test_transaction_cost`.
  The latter and the overall `total_transaction_cost` sum daily cost fractions
  including borrow. Net returns already deduct these costs before compounding.
- **Label isolation.** Signal, portfolio and execution columns cannot reference
  `forward_return_<horizon>d`, even on precomputed panels. The configuration
  also protects the label named by `diagnostics.forward_return_column`.
  Feature caches apply this check to features and signal aliases, including
  horizons omitted from the cache manifest. Diagnostics can still read labels.
  Cross-sectional transforms must group by `date`, optionally with other
  fields. Scores must be finite where observed. Weight outputs cannot replace
  the scores, constraints or quotes used to form a portfolio.
- **Execution inputs.** A trade on the row ending at `t` uses the close at
  `t-1`. The joined flags `trading_is_tradable` and `borrow_is_borrowable`
  use their values at that close for both fill timings. A halt first reported
  at `t` cannot cancel a purchase at `t-1`. Custom flags, stagger buckets,
  limits and trading rates on row `t` must already describe the fill at
  `t-1`. Give custom weights and rates names distinct from price fields
  and generated execution columns. For example, `delayed_target_weight`
  cannot double as a commission rate. An explicit `target_weight` input
  and a separate `commission_rate_bps` input are supported. The borrow fee
  on row `t` accrues on that interval's actual short exposure.
  Callers must verify the timing of custom inputs,
  including renamed external data.
- **Walk-forward IC and coverage.** Each train or test window uses only labels
  whose final close falls within that window. For `forward_return_2d`, the
  symbol must have two later observations by the window's last close. A gap can
  therefore exclude a label earlier for one symbol than for another. The row
  still counts in the coverage denominator and the backtest retains all return dates.
  `diagnostics.forward_return_column` must match a horizon in
  `dataset.forward_horizons`. If no candidate has a valid training IC,
  `--selection-metric mean_ic` fails. Other selection metrics can report a
  missing IC as `NaN`.
- **Participation.** For the close-to-close return ending on date `t`, the
  engine limits the absolute change in weight using dollar volume on the
  preceding portfolio date. The cap is
  `previous_close * previous_volume * max_participation_rate / participation_notional`.
  The cap is zero after a missing quote or zero volume. If an explicit
  `max_trade_weight_column` is set, the tighter cap applies.
- **Drawdown.** Each return series starts at a normalized NAV of 1 before the
  first return. A loss of 10% followed by a flat day gives a maximum drawdown
  of −10%. The output keeps exactly one row per input date.

## Daily walk-forward reconciliation

The [weekly walk-forward example](walk-forward.md#export-daily-walk-forward-holdings-and-trades)
uses `stage2_execution_example.toml`. It produces 6 daily rows, 24 position
rows across four symbols and 4 trades. The selected lookback changes from
1 to 2 on January 10. AAPL starts that day at the previous close's weight
of 0.381627 and carries it through the rebalance check without trading.

| Return date | Fold | AAPL starting weight | AAPL trade | AAPL post-return weight | Portfolio turnover | Portfolio trading cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024-01-08 | 1 | 0.000000 | +0.375794 | 0.378743 | 0.750000 | 0.00037500 |
| 2024-01-09 | 1 | 0.378743 | 0 | 0.381627 | 0 | 0 |
| 2024-01-10 | 2 | 0.381627 | 0 | 0.382289 | 0 | 0 |
| 2024-01-15 | 3 | 0.387816 | +0.116065 | 0.505703 | 0.237449 | 0.00011872 |

On January 15, the portfolio buys 0.116065 of AAPL and 0.121384 of XOM.
Their total turnover of 0.237449 costs about 0.00011872 at 5 bps. These
figures are fractions of portfolio value. The daily NAV continues through
all three windows and ends at 1.067112.

The [HTML report](walk-forward.md#read-a-walk-forward-html-report) shows **6.71%**
net return, **98.74%** total turnover and **4.94 bp** of costs. The only
marker connects the January 9 decision close to the January 10 test date,
when the lookback changed from 1 to 2. There is no bar on that date.
The January 15 bars show turnover and costs without a parameter change.

After running the example, the following check reconciles all six daily rows,
including the four dates with no trades.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward")
daily = read_csv_round_trip(root / "oos_daily.csv").set_index("date")
positions = read_csv_round_trip(root / "oos_positions.csv").groupby("date")
trades = read_csv_round_trip(root / "oos_trades.csv").groupby("date")
executed = trades[["turnover", "trading_cost"]].sum().reindex(daily.index, fill_value=0)
gross = positions["position_return_contribution"].sum()
cost = executed["trading_cost"] + positions["borrow_cost_contribution"].sum()
np.testing.assert_allclose(executed["turnover"], daily["turnover"], atol=1e-12)
np.testing.assert_allclose(cost, daily["transaction_cost"], atol=1e-12)
np.testing.assert_allclose(gross - cost, daily["net_return"], atol=1e-12)
```
