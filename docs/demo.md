[Project home](../README.md) / [Documentation](README.md)

# Interactive research demo

[Open the backtest](https://pengzzzzz.github.io/AlphaForge/) in a browser.
The site reads two saved snapshots. It has no live market feed, order
submission or parameter controls. Changing a view never reruns a study.

## Three checks to try

1. **[Select window 9](https://pengzzzzz.github.io/AlphaForge/#backtest/9).**
   The winning lookback changed from 10 to 5 sessions. The portfolio had
   zero turnover across all six test dates. Use the arrow keys over the
   chart or tap a date to inspect it. The chart begins at the last training
   close, before the first SPY return. Every test window has equal width.
2. **[Trace AAPL](https://pengzzzzz.github.io/AlphaForge/#trades).**
   The trade list initially shows the five trades carried across windows.
   The decision panel includes all three buys from February 27. The last
   one cost 0.4761 bp. All trades on the March 4 return row cost 0.9957 bp,
   and all trades in window 4 cost 3.9982 bp. Clear **Cross-window only**
   to see all 63 trades. The detail totals always use the full ledger.
3. **[Compare the historical results](https://pengzzzzz.github.io/AlphaForge/#research).**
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

## Inspect the inputs

| Snapshot | Tables and units |
| --- | --- |
| [walk.json](../site/walk.json) | Selected columns of `results.csv`, `candidate_folds.csv`, `oos_daily.csv` and `oos_trades.csv` from the [bundled example](aapl.md). Weights, returns and fees are fractions. Net and SPY NAV start at one. |
| [research.json](../site/research.json) | Aggregate `results.csv` and `yearly.csv` from the [four-year study](research/four-year.md) and the four primary rows of `comparison.csv` from the [holdout](research/holdout.md). Rank IC is a correlation. Spreads are return fractions. |

**Daily CSV** exports the daily series. **Filtered CSV** exports every
matching trade across all pages. Both preserve source units and dates.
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

The [exporter](../scripts/export_demo.py) selects named fields only.
It leaves `research.json` untouched unless supplied with `--study-dir`.
The tests rebuild the four-stock snapshot. Dates, symbols, window numbers
and lookbacks must match exactly. Continuous values use the existing
replay tolerances. The tests also check daily and window costs, calendar
compounding and the published confidence intervals.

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

Compare the published branch tree with `HEAD:site` and repeat the three
browser checks above. The existing Python CI checks snapshots offline.
Publishing and live browser checks are separate from that job.
