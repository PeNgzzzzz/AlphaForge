[Project home](../README.md) / [Documentation](README.md)

# Interactive research demo

[Open the backtest](https://pengzzzzz.github.io/AlphaForge/) in a browser.
The site reads three saved snapshots. It has no live market feed, order
submission or parameter controls. Changing a view never reruns a study.

## Four checks to try

1. **[Select window 9](https://pengzzzzz.github.io/AlphaForge/#backtest/9).**
   The winning lookback changed from 10 to 5 sessions. The portfolio had
   zero turnover across all six test dates. Use the arrow keys over the
   chart or tap a date to inspect it. The chart begins at the last training
   close, before the first SPY return. Every test window has equal width.
   Select a test date and follow its ledger link. The training close has
   no test ledger. Choosing a window selects its first test date.
2. **[Trace AAPL](https://pengzzzzz.github.io/AlphaForge/#trades).**
   The trade list initially shows the five trades carried across windows.
   The decision panel includes all three buys from February 27. The last
   one cost 0.4761 bp. All trades on the March 4 return row cost 0.9957 bp,
   and all trades in window 4 cost 3.9982 bp. Clear **Cross-window only**
   to see all 63 trades. The detail totals always use the full ledger.
3. **[Balance the March 4 ledger](https://pengzzzzz.github.io/AlphaForge/#ledger/2026-03-04).**
   Selling MSFT funded purchases of AAPL and XOM. Both sides moved
   0.16196852 units of gross NAV. Click a fill to find its February 27
   decision. Follow the daily ledger link back from the fee breakdown.
   Even a list filtered to AAPL opens the full day. Try
   [February 5](https://pengzzzzz.github.io/AlphaForge/#ledger/2026-02-05)
   for an all-cash day and
   [April 16](https://pengzzzzz.github.io/AlphaForge/#ledger/2026-04-16)
   for weights that drifted without a trade.
4. **[Compare the historical results](https://pengzzzzz.github.io/AlphaForge/#research).**
   Select a calendar year to compare five portfolios over the same dates.
   Each annual return compounds only that slice of the continuous path.
   The 2024 slice ends on December 26. The signal panel compares the two
   samples independently of the calendar selector. Switch between Rank IC
   and the gross top-minus-bottom quintile spread. All four primary
   holdout intervals include zero.

The four-stock accounting example allows a first trade at the signal
close. The historical Dow study delays the first fill to the next close.
See [execution timing](research/timing.md) and [coverage limits](../RESULTS.md).
The snapshots report simulations and carry no claim of a tradable edge.

## Read a day

**Daily ledger** opens on March 4. Choose any of the 60 return dates or
step through adjacent sessions with the arrows. The address follows the
selected date so you can share it. A date outside the test calendar has
no ledger. The [independent replay](reference-ledger.md) runs at export
time. The browser looks up the checked accounts.

| Column | Meaning on March 4 |
| --- | --- |
| Decision | The order started on February 27 in window 3. |
| Start and fill | At the March 3 close the AAPL weight was 32.6145%. The fill added 15.8706 percentage points. |
| After fill and close | AAPL held 48.4851% after trading. Its weight drifted to 48.7013% by the March 4 close. This last weight carries into the next session. |
| Cash flow | A buy spends cash and a sale releases it. Multiply the signed fill weight by −1 and the opening gross NAV of 0.97604136. AAPL used 0.15490365 units. |
| Cost | Both sides count toward 33.188865% turnover. Commission contributed 0.3319 bp and slippage 0.6638 bp. Impact and borrow were zero. The three rounded fill costs can differ from their unrounded total by 0.0001 bp. |

Cash and inventory use units of initial NAV, which starts at one.
Opening cash plus sales, less purchases, plus settlement cash gives
closing cash. The example has no settlement events. Adding closing
inventory gives gross NAV. Fees reduce the return compounded on the
previous **net** NAV. The March 4 closing values were 0.96717802 gross
and 0.96631619 net. The cash display rounds to eight decimals.

## Inspect the inputs

| Snapshot | Tables and units |
| --- | --- |
| [walk.json](../site/walk.json) | Selected columns of `results.csv`, `candidate_folds.csv`, `oos_daily.csv` and `oos_trades.csv` from the [bundled example](aapl.md). Weights, returns and fees are fractions. Net and SPY NAV start at one. |
| [ledger.json](../site/ledger.json) | The 60 daily cash accounts, costs, returns and NAVs from the [reference ledger](reference-ledger.md), plus 240 checked position rows from `oos_positions.csv`. Only the 63 fills carry a decision date from `oos_trades.csv`. `price_date` is the previous trading close, including the last training close for the first row. |
| [research.json](../site/research.json) | Aggregate `results.csv` and `yearly.csv` from the [four-year study](research/four-year.md) and the four primary rows of `comparison.csv` from the [holdout](research/holdout.md). Rank IC is a correlation. Spreads are return fractions. |

**Daily CSV** exports the backtest series. **Ledger CSV** exports all 60
daily accounts. **Filtered CSV** exports every matching trade across
all pages. All three preserve source units and dates.
Multiply weight changes by 100 for percentage points (pp) and fees by
10,000 for basis points (bp). Sum before rounding. Relative return is the
net NAV divided by SPY NAV, minus one.

## Preview and verify

Serve just the [static directory](../site/) from the repository root.

```bash
python -m http.server --bind 127.0.0.1 --directory site 8000
```

Open [the local preview](http://127.0.0.1:8000/). It uses relative asset
paths, browser modules and the bundled Public Sans font
([license](../site/OFL.txt)). No frontend build or external CDN is needed.

After [running and verifying the example](../README.md#run-and-verify),
export to a separate directory for comparison.

```bash
python scripts/export_demo.py --run-dir artifacts/aapl_walk --output-dir artifacts/demo_check
python -m pytest -q -W error tests/test_demo_site.py tests/test_walk_forward_trade_demo.py
```

The [exporter](../scripts/export_demo.py) uses the bundled configuration,
the 5, 10 and 20-session grid and the 40/6 calendar. It holds the saved
winners fixed and checks the full accounting path against quotes and
targets before writing `walk.json` and `ledger.json`. A discrepancy stops
the export. Only named fields reach the site. Keep the separate
`verify-run` step to check training and selection. The exporter leaves
`research.json` untouched unless supplied with `--study-dir`.

Tests rebuild both four-stock snapshots. Dates, symbols, window numbers
and lookbacks must match exactly. The relative tolerance is 1e-9 for
the backtest and 1e-12 for the reference ledger. Both allow 1e-12
absolute error. Checks also cover shuffled accounts, altered fees,
holdings and decisions, cash continuity, daily and window costs,
calendar compounding and the published confidence intervals.

Regenerating the research snapshot requires the separate
[historical inputs](research/README.md). With `djia_multiyear/` and
`djia_momentum_holdout/` under `artifacts/`, append `--study-dir artifacts`
to the export command. Inspect the resulting files before replacing the
reviewed copies in `site/`.

## Publish a reviewed version

The Pages source is the root of `gh-pages`. It contains only the files
under `site/`. From the reviewed commit, check the file list and publish
the subtree with a regular fast-forward push.

```bash
git ls-tree -r --name-only HEAD:site
git subtree push --prefix=site origin gh-pages
```

Compare the published branch tree with `HEAD:site` and repeat the four
browser checks above on a phone and a desktop. Reload a shared ledger
date and compare **Ledger CSV** with the daily rows in `ledger.json`.
The existing Python CI checks snapshots offline.
Publishing and live browser checks are separate from that job.
