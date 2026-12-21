[AlphaForge](../README.md) / [Documentation](README.md)

# Walk-forward reports

The [Quick Start](../README.md#quick-start) produces one continuous portfolio.
Read `oos_daily.csv` for the portfolio, `oos_positions.csv` for the holdings
and `oos_trades.csv` for the trades. The [AAPL example](aapl.md) reconciles all three.

[Export](#export-daily-walk-forward-holdings-and-trades) · [HTML report](#read-a-walk-forward-html-report) · [Trades](#trace-cross-fold-trades) · [Stability](#check-parameter-stability) · [Attribution](#trace-returns-to-symbols) · [Costs](#stress-trading-and-borrow-costs) · [Benchmark](#compare-walk-forward-results-with-a-benchmark)

## Export daily walk-forward holdings and trades

Use the weekly example to inspect a parameter change between rebalance dates.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage2_execution_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 2 \
  --artifact-dir artifacts/example_walk_forward
```

Both `--artifact-dir` and `--experiment-root` write the following tables. The
single-file `--output` option continues to write only the fold summary.

| File | One row per | What to inspect |
| --- | --- | --- |
| `results.csv` | Completed fold | Training score, selected parameter, test returns, turnover and costs |
| `oos_daily.csv` | Test date, including days in cash | Gross and net returns, NAV, exposure, turnover, fees and execution limits |
| `oos_positions.csv` | Observed test date and symbol, including flat and closed positions | Starting, traded, effective and post-return weights, target gaps, return contributions and borrow fees |
| `oos_trades.csv` | Nonzero executed weight change for one symbol on one test date | Buy or sell side, signed weight change, turnover, commission, slippage, impact and originating decision |
| `oos_attribution.csv` | Completed fold and observed symbol | Gross and net contributions, trading and borrow costs, turnover and the starting wealth of the fold |
| `oos_cost_sensitivity.csv` | Fee scenario across all test days | Cost assumptions, fee totals, compounded net return, change from baseline, annualized Sharpe and maximum drawdown |
| `candidate_folds.csv` | Completed fold and candidate, including candidates never selected | Window dates, training scores, ranks, selection, fixed-parameter test returns and the realized winner's return gap |
| `parameter_stability.csv` | Candidate in input order | Selection frequency, average rank, daily return gaps, compounded fixed-parameter test return, turnover and fees |

For variable trading fees, `oos_positions.csv` keeps the effective
`commission_rate_bps` or `slippage_rate_bps` used by the engine, including
bucket-based slippage and days with zero turnover. The annualized borrow rate
is in `borrow_fee_bps`. Constant trading rates live in the configuration snapshot.

Only complete test windows contribute rows. A run with no trades writes a
header-only trade file. The date on a trade is the end of its close-to-close
return interval. Trades are simulated weight changes. The engine has no share
counts, fill prices or intraday timestamps.

`fold_index` and `selected_parameter_value` describe the window earning the
return. A trade's `decision_date`, `decision_fold_index`,
`decision_parameter_value` and `decision_target_weight` identify the original
signal and its target before execution limits. A delay or a multi-day execution plan
can carry that signal into another window. The position table shows the
current delayed target, which may already differ from a pending trade's target.

For current exports the offline report checks the originating close against
the execution delay, the selected parameter against the winner on that close,
and the target against the scheduled plan. It recomputes post-return weights
and checks that each position carries to the next portfolio date, including
across folds. Older exports without decision fields cannot establish trade
origins. Use [the replay command](reproducibility.md#verify-a-saved-experiment) to compare the
saved results with a new computation from the inputs.

To reconcile a date, sum `position_return_contribution` for gross return.
Sum `trading_cost` across trades and `borrow_cost_contribution` across positions
for total cost. Subtract it once to obtain `net_return`. See the
[worked example](backtesting.md#daily-walk-forward-reconciliation).

Python callers can import `run_walk_forward_with_details` from
`alphaforge.research`. The previous `alphaforge.cli.walk_forward` import
resolves to the same function. It accepts the same arguments as
`run_walk_forward_parameter_selection` and returns a `WalkForwardResult` with
`fold_results`, `overall_summary`, `oos_daily`, `oos_positions` and `oos_trades`.
The `oos_attribution` and `oos_cost_sensitivity` properties compute per-symbol
contributions and the default cost scenarios on demand.
The `stability` field contains `candidate_folds` and `by_parameter` DataFrames.
To recalculate the tables from saved scores, use
`compute_parameter_stability(folds, candidate_folds, values=..., train_periods=..., test_periods=...)`
from `alphaforge.analytics` with the ordered values and window lengths in
`metadata.json`. Use [the precision-preserving CSV reader](cli-reference.md#csv-precision-and-experiment-indexes)
for both tables. An exact tie selects the first candidate in `--values` order,
even when the CSV rows have been rearranged.

Set `include_stability=False` to skip the extra portfolio replays and get
`stability=None`. The two-value summary API, terminal-only mode and
`--output` already skip these replays.

### Reuse training decisions

The [Python example](architecture.md#follow-a-run-in-python) shows how
`prepare_walk_forward`, `select_walk_forward_candidates` and
`evaluate_selected_path` fit together. A training selection keeps its
original dates, candidates and training evidence. The test path gets a
fresh portfolio and a copy of the fold summaries for each evaluation.
Use the exact strings `"close"` and `"next_close"` when building a config
in Python. TOML parsing strips surrounding whitespace. With a hand-built
config, the bounded training warm-up checks the literal value before the
execution engine validates it. Padding `"next_close"` can shorten the
warm-up by one session.

For studies that only need the ranking dates, `build_decision_calendar`
maps each test session to the preceding close and selected parameter.
The actual trade can occur later. Use `oos_trades.decision_date` and
`decision_fold_index` to trace a fill back to the originating target.

The [settled training study](../src/alphaforge/research/settled_training.py)
supplies daily paths to `score_training_paths`. A supplied set must cover
every candidate with one row per training date, including `date`,
`net_return` and `turnover`. A partial set fails before scoring. Each fold
uses its own training dates and label cutoff. Callers remain responsible for
building those paths with the correct information and execution assumptions.

## Read a walk-forward HTML report

Open `artifacts/example_walk_forward/index.html` after running the weekly
example above. With `--experiment-root`, open `index.html` inside the individual
run directory. The page links to the ledgers, attribution, fee scenarios,
candidate scores and parameter summaries available for that run.
For offline viewing, keep the HTML, linked CSVs and PNGs in their original
relative locations. Without `--snapshot-inputs` the saved configuration can
contain absolute data paths. Index and output paths can also identify the
original directory. Review these before sharing a bundle.

The weekly example has three panels in `charts/walk_forward_oos.png` sharing
the observed test dates. A [configured benchmark](#compare-walk-forward-results-with-a-benchmark)
adds a second NAV line and two more panels.

| Panel or marker | How to read it |
| --- | --- |
| Net NAV | The recorded `net_nav` continues across folds. Net return compounds all test returns, including entry-day costs. |
| Realized turnover | Sum of absolute executed weight changes for the day. A full switch between two long positions is 200%. |
| Daily cost | Stacked `trading_cost` and `borrow_cost`, in basis points of portfolio value. The headline sums daily `transaction_cost` rates. Net returns already include both costs. |
| Purple diamond and dashed line | First test date of a changed parameter. The **Parameter switches** table shows the decision close, old and new values, and the actual turnover and cost on that first test date. |

In the [weekly example](backtesting.md#daily-walk-forward-reconciliation) the
January 10 marker has zero turnover. The next trades occur on January 15.

To add the same section to a full research report, point `--walk-forward-dir`
at one saved run and choose a separate output directory.

```bash
./.venv/bin/alphaforge report \
  --config configs/stage2_execution_example.toml \
  --walk-forward-dir artifacts/example_walk_forward \
  --artifact-dir artifacts/example_report_with_walk_forward
```

The command runs the full-sample pipeline once and reads the saved run's
`metadata.json`, `results.csv` and `oos_daily.csv`. It checks dates, winners,
continuous NAV and fold accounting, then saves the two tables as
`walk_forward_folds.csv` and `oos_daily.csv`. The main `results.csv`, text
report and performance summary still describe the full-sample backtest.
Check the source configuration and dates on the page before comparing runs.
When the source includes both position and trade ledgers, the command
rebuilds `oos_attribution.csv` and checks any existing attribution against
them. The detailed ledgers stay in the source directory. A saved run with
neither ledger still shows the performance tables and identifies attribution
as unavailable. A single ledger is an incomplete pair and fails validation.
Older bundles without the daily ledger must be regenerated.
When the source includes candidate scores, the combined report also saves
both [parameter stability tables](#check-parameter-stability).

### Trace cross-fold trades

Open `index.html#cross-fold-trades` in the [four-stock example](../README.md#quick-start)
or a combined report. The table groups executed weight changes by decision
close and symbol. It shows the entire group if any trade reaches a later
test window. Highlighted rows cross the boundary. Read **3 → 4** as a
decision from fold 3 whose return, turnover and trading cost enter fold 4.
The date is the end of a close-to-close return interval. Weight changes are
in percentage points of the portfolio and costs are in basis points.

When attaching an existing run, AlphaForge checks the recorded decision
close against the last scheduled target for that symbol. It checks the
decision fold against the trading calendar, including closes on window
boundaries. A run with no cross-fold trades or older ledgers without
decision dates and folds omits the link and table. The [worked example](aapl.md#tracing-a-trade-across-folds)
shows how to repeat the checks in the CSVs.

### Compare performance by fold

Open `index.html#fold-performance` in either report. **Performance by fold**
lists every completed test window in date order, including windows with no
trades. The parameter column shows the training winner. A diamond marks a
change from the preceding window. The first selection and repeats have no
marker. Focus the table and use the arrow keys to scroll on smaller screens.

| Column | Scope within one test window |
| --- | --- |
| Days, Net return | All test days, including cash days. Net return compounds daily returns after costs. |
| Turnover, Cost (bp) | Sum of executed absolute weight changes and sum of daily trading and borrow costs in basis points. The switch table below covers the first day only. |
| Benchmark, Excess | Compounded benchmark return and the strategy growth factor divided by benchmark growth, minus one. |
| TE (ann.), IR (ann.) | Annualized tracking error and information ratio from the window's paired daily returns. A one-day window shows `N/A` for both, even when the pooled estimates exist. |

Benchmark, Excess, TE and IR appear only when the saved run has an
out-of-sample benchmark. In the [SPY example](aapl.md#reading-the-fold-table),
the window with the weakest excess return earned a positive net return. Use `fold_index` to
check a row against `oos_daily.csv`. If an older fold CSV lacks turnover or
cost columns, the report reconstructs them from that ledger. Existing values
must reconcile. The source files stay unchanged.

### Check parameter stability

Run the [weekly example](#export-daily-walk-forward-holdings-and-trades) and
open `index.html#parameter-stability`. The same section appears in indexed
runs and reports attached with `--walk-forward-dir`.

1. **Selected path by fold** expands to show the winning parameter's training
   return and the switching portfolio's realized test return in each window.
2. **Parameter stability** counts selections across all completed windows.
   The scored column counts valid training scores. Higher scores rank first.
   Equal scores share a rank and the first tied value in `--values` wins.
   If the chosen metric is undefined, that candidate has no rank and cannot
   win that window. A window with no valid scores stops the run.
   A candidate with no valid scores still appears with zero selections.
3. **Net return by test fold** shows what holding each parameter fixed would
   have earned. A check marks the training winner. The **Switching** row
   follows the actual decisions. In the [SPY example](aapl.md#parameter-stability-across-test-windows),
   these returns have opposite signs in fold 3.

Training and test periods can have different lengths. For each window,
convert the compounded net return to `(1 + return) ** (1 / trading_days) - 1`.
The gap subtracts the training rate from the test rate. A negative value
means the daily rate fell. The report averages these rates and gaps with
equal weight per fold. CSV returns and frequency use decimal fractions.
The report multiplies daily rates by 10,000 to show basis points per day.

| Field | Interpretation |
| --- | --- |
| `train_selection_score`, `train_rank`, `selected` | The configured training metric, its within-fold rank and the decision made at the training close. All three training metrics are saved separately. |
| `fixed_test_cumulative_return`, `fixed_test_total_turnover`, `fixed_test_transaction_cost` | Net return, executed turnover and daily fee sum within the candidate's own continuous test path. |
| `daily_return_gap` | Fixed-parameter test rate minus training rate, available even if the selection metric is undefined. |
| `realized_test_cumulative_return`, `realized_test_daily_return`, `realized_daily_return_gap` | The switching portfolio's return, equivalent daily rate and gap. Only the selected row in each fold contains these values. |
| `mean_daily_return_gap`, `mean_realized_daily_return_gap` | The first uses all test folds for a fixed parameter. The second uses only folds where the candidate won and stays blank if it never won. |
| `fixed_oos_cumulative_return` | Compound only that candidate's non-overlapping test returns. Its total turnover and costs sum across those windows. |

The engine completes all training decisions before replaying any fixed
parameter. Each replay starts in cash at the same test boundary and keeps
its own holdings, pending executions and turnover budget. This adds at most
one test run per candidate. If a candidate wins every fold, its fixed path
is the switching path and the engine reuses those results.

Training windows that need history from the first session share one replay
per candidate through the last training close. Each window scores only its
own dates and masks forward returns that mature after its cutoff. The run
keeps only dates, net returns and turnover for reuse. Daily strategies with
a bounded warm-up still replay each window from its own start. Training
holdings never carry into the test portfolio. See the
[timings and exact-result checks](benchmarks.md#walk-forward-training-replay-benchmark).

When attaching a run, the report rebuilds the summary from
`candidate_folds.csv`. It checks the full candidate grid, training winners,
selection counts, realized returns and any saved summary. A summary alone
cannot recover the candidates. Older bundles without either table keep
their other sections. Daily ledgers cover the switching portfolio. To
inspect one fixed path day by day, rerun the same configuration with just
that value in `--values` and `--selection-metric cumulative_return`.

Overlapping training windows share observations. Use the gaps to investigate
sensitivity. Choosing a parameter after comparing these test results would
require a fresh holdout to evaluate it.

### Trace returns to symbols

Select a fold number in **Performance by fold** to open its symbol table.
The **Return attribution by symbol** section at `index.html#return-attribution`
also ranks symbols over all test days. Net contributions add up to the
portfolio's compounded net return before display rounding. Trading and
borrow charges are positive deductions. A closed position can incur a sale
fee, and a short position can incur a borrow fee on a day without trades.
Delayed trades count in the window in which they execute.

For each day, multiply the symbol's return and cost rates by the previous
close's net NAV divided by the NAV just before the window began. The first
day has a multiplier of 1. This puts every contribution on the same starting
capital base. The CSV stores decimal fractions. The HTML shows contributions
in basis points (100 bp = 1%) and turnover as a percentage.

| Fields in `oos_attribution.csv` | How to use them |
| --- | --- |
| `fold_index`, `symbol` | Join to `results.csv` by fold. Each symbol observed in that window appears once, including flat positions. |
| `turnover`, `trading_cost`, `borrow_cost` | Sum of daily absolute traded weights and fee rates. The two costs sum to the fold's `test_transaction_cost` across symbols. |
| `gross_return_contribution`, `trading_cost_contribution`, `borrow_cost_contribution` | Opening-NAV-weighted sums of position returns, execution fees and borrow fees. |
| `net_return_contribution` | Gross contribution less the two cost contributions. Sum across symbols to recover the fold's `test_cumulative_return`. |
| `fold_start_growth` | Net NAV immediately before the fold divided by initial OOS NAV. Multiply each contribution by this factor before adding it across folds. |

Use `alphaforge.analytics.summarize_oos_attribution(result.oos_attribution)`
to produce the all-days table. This attributes realized portfolio returns.
Excess return by benchmark constituent is outside its scope.
The [SPY reconciliation](aapl.md#symbol-contributions-across-test-windows)
shows why adding the daily fee rates and measuring their effect on starting
capital give different numbers.

### Stress trading and borrow costs

Open `index.html#cost-sensitivity` in a standalone or combined report.
The table holds each training winner, position weight and executed trade
fixed. It measures how much a different fee schedule would change the return
on those trades. It cannot predict how the strategy would trade or which
parameter would win if fees changed during training.

| Scenario | Daily cost assumption |
| --- | --- |
| Baseline | Recorded trading fees, including market impact, plus borrow fees |
| No costs, Half costs, Double costs | Multiply every recorded fee by 0, 0.5 or 2 |
| Commission, Slippage | Add 1 bp or 5 bp respectively per unit of executed turnover, counting both buys and sells |
| Borrow | Add 100 bp per year on that day's absolute short exposure, divided by 252, including days with no trades |
| Combined increases | Add all three increases to baseline |

To change the three increases, pass finite, nonnegative basis points in
commission, slippage and annual borrow order. The default is `1 5 100`.
The option requires `--artifact-dir` or `--experiment-root`.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage2_execution_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 2 \
  --cost-shocks-bps 2 3 252 --artifact-dir artifacts/example_cost_shocks
```

Each scenario deducts its daily fees from gross return once, then compounds
across all completed test windows. **Change (bp)** measures the difference
in compounded return from baseline. **Cost (bp)** sums daily fee rates.
In the [60-day example](aapl.md#cost-sensitivity-on-the-fixed-path),
removing 18.00 bp in fees improved return by 17.84 bp. Maximum drawdown
includes the starting NAV. Sharpe uses zero risk-free return and the daily
sample standard deviation, annualized with 252 trading days. One observation
or zero volatility gives `N/A`.

In `oos_cost_sensitivity.csv`, the three `*_add_bps` fields use basis points.
Cost totals, returns, `return_delta` and drawdown use decimal fractions.
If a stress makes any daily growth factor zero or negative, its
`status` is `non_positive_growth`. Its performance fields are blank and
the fee totals still describe the entire fixed path. The baseline must
have positive growth factors throughout.

The report saves the settings in `metadata.json` under
`walk_forward.cost_shocks_bps`. When attaching a run, the report rebuilds
the scenarios from its daily ledger and verifies any saved sensitivity CSV.
Older runs with recorded `short_exposure` use the defaults. Older runs
without that column omit the table. To reprice a saved ledger directly
in Python, use `compute_oos_cost_sensitivity(daily, shocks=CostShocks(2, 3, 252))`
from `alphaforge.analytics`. Provide one row per test day in increasing
order with timezone-naive dates. Intraday observations would overcount
daily borrowing charges and invalidate the annualization.

## Compare walk-forward results with a benchmark

The bundled SPY example has 100 market dates. The first 40 form the initial
training window. The remaining 60 form ten complete test windows.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/alpha_vantage_us_equities_example.toml \
  --parameter lookback --values 5 10 20 --train-periods 40 --test-periods 6 \
  --artifact-dir artifacts/example_walk_forward_spy
./.venv/bin/alphaforge report \
  --config configs/alpha_vantage_us_equities_example.toml \
  --walk-forward-dir artifacts/example_walk_forward_spy \
  --artifact-dir artifacts/example_report_with_walk_forward_spy
```

With `[benchmark]` configured, the benchmark file must cover the full market
calendar exactly. Returns must be finite and greater than −100%. The comparison
uses only completed test dates, including days held in cash. Both NAVs start
at `initial_nav` before the first test return, which spans the last training
close to the first test close. Adding a reporting benchmark alone leaves
the signal features and selection rules unchanged.

| Additional fields in `oos_daily.csv` | Interpretation |
| --- | --- |
| `benchmark_return`, `benchmark_nav` | Daily simple return and its compounded NAV on test dates |
| `excess_return` | Daily arithmetic spread, `net_return - benchmark_return` |
| `relative_return`, `relative_nav` | Daily growth ratio minus one, `(1 + net_return) / (1 + benchmark_return) - 1`, and its compounded NAV |
| `excess_cumulative_return` | `net_nav / benchmark_nav - 1` using net returns after costs |
| `relative_drawdown` | Decline of that NAV ratio from its running peak, including the starting ratio of 1 |

Each fold in `results.csv` reports `test_benchmark_cumulative_return`,
`test_excess_cumulative_return` and `test_max_relative_drawdown` from the start
of that fold. The chart and overall summary retain the peak across folds.
The [SPY example](aapl.md#walk-forward-performance-against-spy) illustrates
the difference. An attached run uses its own saved benchmark series. Older
runs without these fields remain readable and can be regenerated to add them.

### Tracking error and information ratio

Each paired test day contributes one arithmetic active return
`a = net_return - benchmark_return`, including cash days and days with zero
turnover. The net return already includes costs. Missing or invalid returns
fail validation. The report uses a 252-day trading year.

| Fold column in `results.csv` | Calculation |
| --- | --- |
| `test_active_observations` | Number of paired daily returns in the fold |
| `test_tracking_error` | Sample standard deviation of `a` (`ddof=1`) × √252, displayed as a percentage |
| `test_information_ratio` | Mean of `a` divided by its sample standard deviation × √252, displayed as a unitless ratio |

The HTML and text summaries use **all paired test days** to estimate these
metrics. Averaging fold ratios can even change the sign, as the
[SPY calculation](aapl.md#walk-forward-performance-against-spy) shows.
The same keys without `test_` appear in `metadata.json` under `overall_summary`
and `walk_forward`. The combined report keeps them under `walk_forward`.
Its full-sample card uses the same units over a different date range.

With one observation both estimates are unavailable. A constant active return
over at least two days gives zero tracking error and an undefined information
ratio. Undefined values appear as `N/A` in the report, blank cells in CSV and
`null` in JSON. Positive tracking errors below one basis point display as
`<0.01%`. Short samples can produce extreme annualized ratios.

When attaching an older run with a complete daily benchmark ledger, the report
recomputes these metrics without changing the source files. Partial or
inconsistent risk fields fail validation. Runs without a benchmark series
omit the estimates.
