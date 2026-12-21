[AlphaForge](../README.md) / [Documentation](README.md) / [Daily accounting](backtesting.md)

# Check a portfolio with an independent ledger

On March 4 the example portfolio bought AAPL and XOM, sold MSFT and
finished with zero cash. How could it fund both purchases? The reference
ledger rebuilds the trades from the closing prices and targets, then checks
the proceeds against the purchases. [Open March 4 in the browser](https://pengzzzzz.github.io/AlphaForge/#ledger/2026-03-04)
to follow each fill back to its decision or [read the daily columns](demo.md#read-a-day).

## Audit a saved walk-forward run

After the [quick start](../README.md#quick-start), run this command from
the repository root with the installed environment active.

```bash
python scripts/verify_ledger.py \
  --config configs/alpha_vantage_us_equities_example.toml \
  --run-dir artifacts/aapl_walk --date 2026-03-04
```

```text
Ledger verified for 60 sessions, 240 positions, 63 trades.
Closing gross cash 0.00000000, inventory 0.99120072, gross NAV 0.99120072, net NAV 0.98941657.
2026-03-04 cash in gross NAV units
  Opening 0.00000000 + sales 0.16196852 - purchases 0.16196852 + settlement 0.00000000 = closing 0.00000000
  Turnover 33.188865%, trading cost 0.9957 bp, borrow cost 0.0000 bp
```

The sale financed both buys. Turnover counts the two sides, each measured
against the preceding gross NAV. Multiplying total turnover by 3 bp gives
the day's cost. The [AAPL installment](aapl.md#tracing-a-trade-across-folds)
alone cost 0.4761 bp. Its decision came from fold 3 and its fill appears in
fold 4. The first line counts every symbol-date row, including flat positions.
The closing NAVs on the second line refer to the end of the run on
May 1. The browser shows the selected day's close. On March 4, gross
NAV was 0.96717802 and net NAV was 0.96631619.

The [script](../scripts/verify_ledger.py) checks the entire path even when
`--date` requests one session. It reads the local configuration, the grid
and calendar settings in `metadata.json`, and the recorded winners in
`results.csv`. It rebuilds candidate targets with the research API and
carries one order book from cash across the test windows. Its checks cover
`oos_daily.csv`, `oos_positions.csv`, `oos_trades.csv`, fold totals and the
accounting summaries in the metadata. A mismatch exits with status 1.
A row error identifies the date, symbol when applicable, and field.
The files stay unchanged.

## Follow the cash in Python

This small example spends 500 of 1,000 on 50 units at 10. They rise to
12. Selling them at that close brings back 600 before the next return.
Each side pays 3 bp on the value traded.

```python
import pandas as pd
from alphaforge.audit import verify_daily_ledger
from alphaforge.backtest import run_daily_backtest
from alphaforge.common.config import BacktestConfig

prices = [10., 12., 11.]
targets = pd.DataFrame({
    "date": pd.bdate_range("2024-01-02", periods=3), "symbol": "A",
    "open": prices, "high": prices, "low": prices, "close": prices,
    "volume": 100, "portfolio_weight": [.5, 0., 0.],
})
fees = dict(initial_nav=1000., commission_bps=3.)
daily, panel = run_daily_backtest(targets, return_panel=True, **fees)
journal = verify_daily_ledger(targets, daily, panel, config=BacktestConfig(**fees))
print(journal[["closing_cash", "closing_inventory", "gross_nav", "net_nav"]])
```

| Return date | Closing cash | Marked inventory | Gross NAV | Net NAV |
| --- | ---: | ---: | ---: | ---: |
| Jan 2 | 1,000 | 0 | 1,000 | 1,000 |
| Jan 3 | 500 | 600 | 1,100 | 1,099.85 |
| Jan 4 | 1,100 | 0 | 1,100 | 1,099.670025 |

The [timing rules](backtesting.md#timing-and-evaluation-conventions)
label an interval by its ending close. The second trade therefore sells
the drifted weight of `600 / 1100`. Its cost fraction is
`(600 / 1100) × 0.0003`. Apply that fraction to the prior **net** NAV.
Fees leave the gross cash balance and the next order size unchanged.

Pass the original target frame and the full execution panel, including
inactive rows. For a custom target column, traded-close input or documented
exit, supply the same `weight_column`, `close_only` and `settlements` settings
to both functions. For an in-memory [walk-forward run](architecture.md#follow-a-run-in-python),
use `verify_walk_forward_ledger(design, config=config.backtest, folds=run.fold_results,
daily=run.oos_daily, positions=run.oos_positions, trades=run.oos_trades)`.

## What agreement establishes

- **Fills.** The [scalar order book](../src/alphaforge/audit/orders.py) uses
  the portfolio calendar, delayed targets, eligibility flags, staggered
  schedules, partial orders, size limits, funding and turnover budgets.
  It keeps the original decision on each pending plan. Order sizing stays
  in floating-point weights because a one-bit difference can change a strict
  minimum-trade comparison. After a stock acquisition, each delivery adds
  to the successor's weight directly. Converting receipts from the cash
  journal back into weights can change which side of the cutoff a trade lands on.
- **Cash and drift.** The [cash journal](../src/alphaforge/audit/book.py)
  carries amounts, debits purchases, credits sales and marks units at the
  next close. It checks the residual cash implied by reported weights before
  trading, after trading and after returns. Signed books and authorized
  leverage can have negative cash. [Exit terms](research/settlement.md)
  use nominal prices. Cash and successor shares arrive after that interval's
  fills and earn no duplicate return.
- **Costs.** Commission and slippage use each absolute fill. Impact uses
  the square of each fill. Borrow uses the short exposure times the annual
  rate divided by 252, including on idle days. All four rates use basis
  points. The net path compounds gross returns less these daily charges.
- **Comparison.** Each required key must occur exactly once. Accounting
  numbers use absolute and relative tolerances of `1e-12` for different
  arithmetic orders. Trades, costs and settlement transfers also retain
  their zero or nonzero state and direction. The
  [tests](../tests/test_walk_forward_ledger.py) include swapping entire
  symbol histories while leaving aggregate P&L unchanged.

The audit shares input validation and takes the selected parameters and
price history as given. Use [`verify-run`](reproducibility.md#verify-a-saved-experiment)
to repeat training and compare the complete experiment, including source
and input fingerprints. Adding the audit changes the package fingerprint
of older runs even when every result table matches. Neither check can
confirm the accuracy of vendor quotes or actual broker settlement.
