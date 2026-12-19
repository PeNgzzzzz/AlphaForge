# AlphaForge

[![CI](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml/badge.svg)](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/PeNgzzzzz/AlphaForge)](LICENSE)

AlphaForge is a modular quant research workbench for daily cross-sectional equity research.

The project is built to be technically conservative, reproducible, and easy to explain. The emphasis is on timing correctness, transparent assumptions, inspectable backtests, and lightweight research tooling rather than exaggerated institutional realism.

- Representative outputs and charts: [RESULTS.md](RESULTS.md)

## What AlphaForge Covers

- Daily OHLCV, benchmark return-series, symbol-metadata, corporate-actions, fundamentals, shares-outstanding, classifications, memberships, borrow-availability, trading-status, and trading-calendar validation with explicit schema, duplicate checks, and conservative integrity rules.
- Research dataset construction with close-anchored features, forward-return labels, optional fundamental valuation/quality/growth/stability features, optional effective-date market-cap features, optional average true range, optional Garman-Klass volatility, optional Parkinson volatility, optional Rogers-Satchell volatility, optional Yang-Zhang volatility, optional realized-volatility family features, optional trailing rolling skew/kurtosis features, and optional benchmark-aware rolling beta/correlation plus residual-return features.
- Optional lagged universe filters for price, rolling volume, rolling dollar volume, listing history, required index membership, and explicit trading status.
- Reusable price signals backed by inspectable factor definitions: momentum, mean reversion, and trend, with optional within-date transform definitions for winsorization, clipping, numeric exposure residualization, z-score, robust z-score, and rank normalization.
- Long-only and long-short portfolio construction with equal-weight or score-weight normalization.
- Conservative daily close-to-close backtesting with explicit signal delay, configurable close-to-close fill timing, rebalance frequency, explicit staggered rebalance cohorts, explicit weight-level partial rebalance fractions, explicit weight-level execution horizons, weight-level execution shortfall measures, trade cost attribution, weight-level inventory path summaries, transaction costs, liquidity-bucket slippage bps, market-impact cost approximations, short borrow costs from explicit annualized fee columns, explicit short availability flags, explicit tradability flags, turnover limits, period turnover budgets, participation caps, minimum trade clipping, target-weight order diagnostics, and a weight-based position ledger.
- Performance, risk, and factor diagnostics, including benchmark-relative metrics, IC, rolling IC, quantile analysis, and coverage diagnostics.
- Walk-forward return attribution by test window and symbol, reconciled to the daily position and trade ledgers.
- [Parameter stability](#check-parameter-stability) across rolling windows, with training ranks, selection frequencies and separate fixed-parameter and switching returns.
- [Cost sensitivity](#stress-trading-and-borrow-costs) across eight fee scenarios on the same out-of-sample trades and holdings.
- [Experiment fingerprints](#experiment-fingerprints) for active inputs, package sources, runtime versions and daily universe eligibility.
- [Archive experiment inputs and dependencies](#archive-experiment-inputs-and-dependencies) for replay from a copied run directory.
- [Export and import a complete experiment](#export-and-import-a-complete-experiment) with the original Python sources, data, reports and a per-file SHA-256 manifest.
- [Cross-environment replay in CI](#cross-environment-replay-in-ci) to check package migration, controlled version changes and recovery with archived sources.
- [Replay a saved experiment](#verify-a-saved-experiment) to check returns, holdings and trades against a fresh execution.
- [Walk-forward run comparisons](#compare-walk-forward-experiments) with checks on trading dates, benchmark returns, fees and rolling windows before ranking.
- Config-driven CLI workflows for validation, dataset building, backtesting, reporting, parameter sweeps, walk-forward evaluation, and experiment comparison.
- Static report visualization, HTML report packaging, and lightweight artifact bundles.

## Key Design Choices

- Daily data only: the current engine is intentionally close-to-close and date-based.
- Explicit timing: feature timing, signal timing, and execution timing are separated.
- Conservative defaults: benchmark alignment is exact, malformed data fail loudly, and artifact outputs stay simple files.
- Lightweight tooling: CSV, TOML, PNG, HTML, `runs.csv`, and `registry.json` are preferred over heavier tracking infrastructure.
- Scoped workflow internals: config-driven data loading helpers, pipeline assembly helpers, validation report helpers, parameter-sweep workflow helpers, walk-forward workflow helpers, report context helpers, report package orchestration helpers, research metadata helpers, artifact writers, chart writers, report text/metadata/HTML helpers, and run-comparison helpers live outside the main workflow orchestration module. The CLI entrypoint imports those focused modules directly, while `alphaforge/cli/workflows.py` remains an explicit legacy compatibility surface instead of absorbing every reference-data, research-pipeline, validate-data reporting, sweep-signal, walk-forward-signal, report-context, report-packaging, research-metadata, file-output, chart-output, or compare-runs concern.
- Shared validation core: repeated positive-integer, finite-float, optional/runtime float-bound, numeric-series parsing, scalar/string-series non-empty checks, config/runtime scalar choice checks, signal-registry/runtime normalization choices, signal transform sequence parameters, signal score/output column names, portfolio score/weight column names, unique string-sequence / string-pair checks, feature metric-name / metric-pair selections, reference/config field and index selections, and required-column checks delegate to `alphaforge.common.validation` while package wrappers preserve their existing exception types.
- Shared error boundary: public AlphaForge package errors inherit from `alphaforge.common.AlphaForgeError` while preserving `ValueError` compatibility.

## Current Capabilities

### Data and Research

- CSV and Parquet OHLCV loading
- Canonical schema validation
- CSV and Parquet trading calendar loading with canonical date-only session normalization
- CSV and Parquet benchmark return-series loading with canonical `date` / `benchmark_return` normalization
- CSV and Parquet corporate-actions loading with canonical `symbol` / `ex_date` / `action_type` / `split_ratio` / `cash_amount` normalization
- CSV and Parquet long-form fundamentals loading with canonical `symbol` / `period_end_date` / `release_date` / `metric_name` / `metric_value` normalization
- CSV and Parquet shares-outstanding loading with canonical `symbol` / `effective_date` / `shares_outstanding` normalization
- CSV and Parquet sector/industry classifications loading with canonical `symbol` / `effective_date` / `sector` / `industry` normalization
- CSV and Parquet index membership loading with canonical `symbol` / `effective_date` / `index_name` / `is_member` normalization
- CSV and Parquet borrow availability loading with canonical `symbol` / `effective_date` / `is_borrowable` / `borrow_fee_bps` normalization
- CSV and Parquet trading status loading with canonical `symbol` / `effective_date` / `is_tradable` / `status_reason` normalization
- Optional config-driven split-adjusted OHLCV loading with explicit backward price/volume adjustment factors
- CSV and Parquet symbol metadata loading with canonical `symbol` / `listing_date` / `delisting_date` normalization
- Deterministic sorting by `symbol` and `date`
- Forward returns, rolling volatility, and rolling average volume
- Optional next-session-safe fundamentals joins into the research dataset with explicit metric selection
- Optional valuation-style fundamental-to-price ratios for explicitly selected PIT fundamentals
- Optional quality-style fundamental ratios for explicitly selected PIT numerator/denominator metric pairs
- Optional growth-style period-over-period changes for explicitly selected PIT fundamentals
- Optional stability-style balance-sheet ratios for explicitly selected PIT numerator/denominator metric pairs
- Optional effective-date-safe sector/industry classification joins into the research dataset with explicit field selection
- Optional effective-date-safe index membership joins into the research dataset with explicit index selection
- Optional effective-date-safe borrow availability joins into the research dataset with explicit field selection
- Optional effective-date-safe trading status joins into the research dataset
- Optional effective-date-safe shares-outstanding joins that generate `shares_outstanding` and `market_cap`
- Optional trading calendar joins with fail-fast off-calendar date validation
- Optional trading-calendar validation for corporate-action `ex_date` values under `validate-data`
- Optional symbol metadata joins with fail-fast listing/delisting window validation
- Calendar-aware and metadata-aware listing-history counts for universe eligibility when those inputs are provided
- Lagged tradability-aware universe filtering with explicit eligibility diagnostics, including optional required effective-date-safe index membership and explicit trading status
- Optional within-date signal transforms with explicit `winsorize_quantile`, `clip_lower_bound` / `clip_upper_bound`, same-date numeric exposure residualization via `cross_sectional_residualize_columns`, same-date grouped de-meaning via `cross_sectional_neutralize_group_column`, and `cross_sectional_normalization` settings including `zscore`, `robust_zscore`, or `rank`; normalization can optionally be scoped within same-date groups such as `classification_sector`
- Optional trailing Garman-Klass volatility in the research dataset with an explicit window
- Optional trailing Parkinson volatility in the research dataset with an explicit window
- Optional trailing average true range in the research dataset with an explicit window
- Optional trailing Rogers-Satchell volatility in the research dataset with an explicit window
- Optional trailing Yang-Zhang volatility in the research dataset with an explicit window
- Optional trailing realized-volatility family features in the research dataset with explicit windows
- Optional trailing rolling skew/kurtosis features in the research dataset with explicit windows
- Optional exact-date benchmark rolling beta/correlation features in the research dataset with explicit trailing windows

### Portfolio and Backtest

- Long-only and long-short construction
- Equal-weight and score-weight allocation
- Optional `max_position_weight`
- Optional explicit `position_cap_column` for row-level position caps, such as
  precomputed liquidity-aware weight caps
- Optional `group_column` plus `max_group_weight` to cap same-date exposure
  by an explicit dataset group such as `classification_sector` or
  `classification_industry`
- Optional shrink-only `factor_exposure_bounds` to cap target-weight net
  exposure to explicit numeric dataset columns
- Configurable daily fill timing with `close` as the default existing
  close-to-close convention and `next_close` as an extra one-period
  close-to-close delay
- Daily, weekly, and monthly rebalancing with price-driven weight drift between trades
- Optional `rebalance_stagger_column` plus `rebalance_stagger_count` to rotate
  explicit row-level rebalance cohorts across base rebalance dates
- Optional `partial_rebalance_fraction` to move each rebalance row only partway
  from its drifted pre-trade weight toward the schedule- and
  execution-constrained target weight
- Optional `execution_horizon_periods` to spread a rebalance target over
  multiple close-to-close periods at the weight level
- Split commission/slippage costs with legacy `transaction_cost_bps`
  compatibility and optional explicit row-level bps cost columns
- Optional `liquidity_bucket_column` plus
  `slippage_bps_by_liquidity_bucket` to map explicit row-level liquidity
  bucket labels to slippage bps
- Optional `market_impact_bps_per_turnover` to add a simple quadratic
  weight-turnover cost approximation
- Optional `borrow_fee_bps_column` to deduct annualized borrow fees from
  realized short exposure using a daily 252-session convention
- Optional `shortable_column` to block negative target weights on rebalance
  dates from explicit row-level short availability flags, such as
  `borrow_is_borrowable`
- Optional `tradable_column` to block all rebalance trades on explicitly
  untradable rows, such as `trading_is_tradable`, while carrying existing
  positions and exposing target gaps
- Optional `can_buy_column` / `can_sell_column` to block only positive or
  negative rebalance trade-weight changes, allowing explicit limit-up /
  limit-down-style side constraints without inferring them from OHLCV data
- Optional explicit `max_trade_weight_column` for row-level execution limits,
  such as externally precomputed volume-aware trade caps
- Optional `max_participation_rate` plus `participation_notional` to derive
  trade-weight caps from each symbol's previous observed `close * volume`
- Optional `min_trade_weight` to clip nonzero per-symbol trade-weight changes
  below a configured minimum execution threshold
- Optional turnover caps and period turnover budgets with target vs realized execution diagnostics
- Daily target-return, gross implementation shortfall, and net
  implementation shortfall measures comparing fill-timing-adjusted target
  weights with realized effective weights and costs
- Daily trade cost attribution with commission, slippage, market-impact,
  borrow-cost, trading-cost totals, and realized trading-cost bps based on
  executed weight turnover
- Weight-level inventory path summaries for invested periods, gross/net/short
  exposure paths, holdings counts, target holdings, and target-effective weight
  gaps
- Target-weight order diagnostics with desired/executed weight deltas,
  rebalance-schedule skips, partial rebalance targets, execution-horizon
  slices, turnover- and budget-limited gaps, weight-level shortfall
  contribution, and simple buy/sell side labels
- Weight-based position ledger with starting, trade, ending and post-return weights, position
  return contribution, short borrow cost contribution, partial rebalance
  targets, execution-horizon state, turnover budget state, target gaps, and
  weight-level shortfall contribution, and simple long/short/flat labels

### Analytics and Visualization

- Cumulative return, annualized return, volatility, Sharpe, drawdown, hit rate
- Benchmark-relative return, tracking error, and information ratio
- Walk-forward benchmark NAV, cumulative excess return, relative drawdown, tracking error and information ratio on the same test dates
- Rolling beta and rolling correlation versus a benchmark
- Target-weight portfolio diversification metrics based on absolute weights,
  effective number of positions, and top-name concentration
- Target-weight group exposure diagnostics when a portfolio `group_column` is
  configured
- Target-weight numeric exposure diagnostics for explicitly configured dataset
  columns
- IC / Rank IC summaries plus trailing rolling IC and IC decay diagnostics
- Quantile bucket returns and top-bottom quantile spread diagnostics
- Signal coverage summary and coverage-through-time diagnostics
- Static PNG charts for NAV, drawdown, exposure/turnover, IC, cumulative IC, grouped diagnostics, coverage, quantile diagnostics, and benchmark risk
- Offline HTML reports with charts, summaries, the plain-text report and an optional walk-forward section

### Tooling

- `validate-data`
- `build-dataset`
- `run-backtest`
- `report`
- `plot-report`
- `sweep-signal`
- `walk-forward-signal`
- `list-runs`
- `compare-runs`
- `verify-run`
- `export-run`
- `import-run`

## Repository Layout

```text
.
├── README.md
├── RESULTS.md
├── .github/
├── configs/
├── data/
├── artifacts/
├── scripts/
├── src/
│   └── alphaforge/
│       ├── analytics/
│       ├── backtest/
│       ├── cli/
│       ├── common/
│       ├── data/
│       ├── features/
│       ├── portfolio/
│       ├── risk/
│       └── signals/
├── tests/
├── pyproject.toml
└── setup.py
```

## Installation

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

AlphaForge supports Python 3.10 and newer. The [CI matrix](#pandas-compatibility-in-ci)
covers Python 3.10 through 3.14. The committed `.python-version` selects
Python 3.14 for local version managers that honor it.

For branch protection, require the stable GitHub Actions check named
`required-checks`. It requires the full Python and pandas matrix, experiment export
and all [replay jobs](#cross-environment-replay-in-ci) to succeed. A failed,
skipped or cancelled prerequisite fails the aggregate check.

## Quick Start

Validate data and build a research report:

```bash
./.venv/bin/alphaforge validate-data --config configs/stage4_flagship_example.toml
./.venv/bin/alphaforge report --config configs/stage4_flagship_example.toml
```

Write a full report artifact bundle:

```bash
./.venv/bin/alphaforge report --config configs/stage4_flagship_example.toml --artifact-dir artifacts/example_stage4_report
```

Write charts only:

```bash
./.venv/bin/alphaforge plot-report --config configs/stage4_flagship_example.toml --output-dir artifacts/example_stage4_charts
```

Index a parameter sweep and a walk-forward evaluation in the same directory.

```bash
./.venv/bin/alphaforge sweep-signal --config configs/momentum_example.toml --parameter lookback --values 1 2 3 --experiment-root artifacts/example_runs
./.venv/bin/alphaforge walk-forward-signal --config configs/momentum_example.toml --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 2 --experiment-root artifacts/example_runs
```

Inspect the two most recent runs. This example mixes an in-sample sweep and
an out-of-sample portfolio. The report shows both and labels the selection
`mixed_scope`. It leaves the overall winners blank.

```bash
./.venv/bin/alphaforge compare-runs --experiment-root artifacts/example_runs --limit 2 --artifact-dir artifacts/example_compare_report
```

### Export daily walk-forward holdings and trades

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

To reconcile a date, sum `position_return_contribution` for gross return.
Sum `trading_cost` across trades and `borrow_cost_contribution` across positions
for total cost. Subtract it once to obtain `net_return`. See the
[worked example](RESULTS.md#daily-walk-forward-reconciliation).

Python callers can import `run_walk_forward_with_details` from
`alphaforge.cli.walk_forward`. It accepts the same arguments as
`run_walk_forward_parameter_selection` and returns a `WalkForwardResult` with
`fold_results`, `overall_summary`, `oos_daily`, `oos_positions` and `oos_trades`.
The `oos_attribution` and `oos_cost_sensitivity` properties compute per-symbol
contributions and the default cost scenarios on demand.
The `stability` field contains `candidate_folds` and `by_parameter` DataFrames.
To recalculate the tables from saved scores, use
`compute_parameter_stability(folds, candidate_folds, values=..., train_periods=..., test_periods=...)`
from `alphaforge.analytics` with the ordered values and window lengths in
`metadata.json`. Use [the precision-preserving CSV reader](#csv-precision-and-experiment-indexes)
for both tables. An exact tie selects the first candidate in `--values` order,
even when the CSV rows have been rearranged.

Set `include_stability=False` to skip the extra portfolio replays and get
`stability=None`. The two-value summary API, terminal-only mode and
`--output` already skip these replays.

### Read a walk-forward HTML report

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

In the [weekly example](RESULTS.md#daily-walk-forward-reconciliation) the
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

#### Compare performance by fold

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
out-of-sample benchmark. In the [SPY example](RESULTS.md#reading-the-fold-table),
the window with the weakest excess return earned a positive net return. Use `fold_index` to
check a row against `oos_daily.csv`. If an older fold CSV lacks turnover or
cost columns, the report reconstructs them from that ledger. Existing values
must reconcile. The source files stay unchanged.

#### Check parameter stability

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
   follows the actual decisions. In the [SPY example](RESULTS.md#parameter-stability-across-test-windows),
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

#### Trace returns to symbols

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
The [SPY reconciliation](RESULTS.md#symbol-contributions-across-test-windows)
shows why adding the daily fee rates and measuring their effect on starting
capital give different numbers.

#### Stress trading and borrow costs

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
In the [60-day example](RESULTS.md#cost-sensitivity-on-the-fixed-path),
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

### Compare walk-forward results with a benchmark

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
The [SPY example](RESULTS.md#walk-forward-performance-against-spy) illustrates
the difference. An attached run uses its own saved benchmark series. Older
runs without these fields remain readable and can be regenerated to add them.

#### Tracking error and information ratio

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
[SPY calculation](RESULTS.md#walk-forward-performance-against-spy) shows.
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

### Experiment fingerprints

Save a `sweep-signal` or `walk-forward-signal` run with `--experiment-root`.
Use `list-runs --experiment-root PATH` to see the first 12 hexadecimal
characters of each SHA-256. `compare-runs` compares all 64 characters.
[Four controlled runs](RESULTS.md#experiment-fingerprint-controls) illustrate
how equal returns can hide different inputs.

| Fingerprint | What determines it |
| --- | --- |
| `data_sha256` | File role, raw bytes, byte count, price adjustment and column mappings. Includes OHLCV, the configured benchmark, corporate actions for split adjustments and the reference files the dataset loads. |
| `code_sha256` | Every `.py` file under the installed `alphaforge` package, keyed by its relative path. Includes local edits and new source files. Excludes caches, tests outside the package, documentation and outputs. |
| `environment_sha256` | Python implementation and version, OS family, machine architecture and installed versions of NumPy, pandas, PyArrow and Matplotlib. Includes `tomli` on Python 3.10. |
| `universe_sha256` | Effective screening rules plus the sorted eligible symbols on every input date, including dates with zero eligible names. Without a filter, every observed date and symbol pair qualifies. |

The data and universe checks cover the **full input sample**, including
training history and any incomplete final window. Eligibility is measured
after the configured lag, before signal warm-up, portfolio construction or
trading. Selecting a new lookback can change holdings while leaving all four
fingerprints unchanged. A file move is harmless. Rewriting a CSV in a different
row order changes the file fingerprint even if daily eligibility stays the same.

The environment digest covers the sorted, compact JSON version map.
It omits hostnames, paths and environment variables. It cannot establish
identical native libraries, build flags or transitive dependencies. Use
the [archive options](#archive-experiment-inputs-and-dependencies) to save
input copies and exact package versions.

The workflow checks input file state before loading and after hashing and
stops on a detected change. It reuses the prepared dataset for evaluation
and metadata. Python callers should pass the same `inputs` from
`alphaforge.cli.pipeline.load_experiment_inputs(config)` to both the runner
and the artifact metadata builder. Building metadata from results alone
leaves their versions unverified.

- In a run's `metadata.json`, `research_context.experiment_fingerprints`
  stores version 2 manifests with per-file hashes, `environment.versions`,
  the membership digest and coverage counts. Standalone `--artifact-dir`
  runs also store the manifests.
  A standalone `report` stores `experiment_fingerprints` at the top level
  for its own inputs. A results-only CSV carries no manifest.
- The index columns in `runs.csv` and `runs[].lineage` in `registry.json`
  record the four hashes, schema version, Git commit and package edit status.
  Git fields can be missing outside a checkout. Identical package sources
  match across different commits. A shared commit alone cannot establish
  equality when local files differ.
- Compare from the saved evidence alone. The command validates the manifests
  and checks index entries against them. Invalid manifests, conflicting
  digests and mixed bundle paths stop the comparison. Version 1 manifests
  retain their data, source and universe checks. Their environment is
  `unverified`. Older runs without any manifests remain inspectable. The
  current installation cannot supply missing evidence for a past run.

### Archive experiment inputs and dependencies

Use these options on `sweep-signal` or `walk-forward-signal` with
`--artifact-dir` or `--experiment-root`. A standalone archive needs a new
or empty directory. The options apply when the experiment runs. They do
not backfill earlier runs.

| Option | Saved with the results | Inputs used by `verify-run` by default |
| --- | --- | --- |
| No archive flags | Effective configuration and the four fingerprints | Original file paths |
| `--lock-dependencies` | Also `requirements.lock` | Original file paths |
| `--snapshot-inputs` | Also `requirements.lock` and the active files under `inputs/` | Copies inside the run |
| `--snapshot-source` | Also the input snapshot, lock and Python sources for [ZIP export](#export-and-import-a-complete-experiment) | Copies inside the run |

For a portable synthetic example, run the following from the project root.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage4_flagship_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 3 \
  --cost-shocks-bps 2 3 252 --snapshot-inputs --artifact-dir artifacts/example_snapshot_walk

./.venv/bin/alphaforge verify-run --run-dir artifacts/example_snapshot_walk \
  --artifact-dir artifacts/example_snapshot_verified
```

**Moving the run.** Copy the complete run directory to another location
and point `--run-dir` there. To retain the index, copy the entire experiment
root and use `--experiment-root NEW_ROOT --run-id ID`. The CLI locates
each child under the new root after checking its recorded paths. The
[relocation example](RESULTS.md#verifying-a-portable-archive) needs no
separate TOML or market data on the receiving side.

**Data.** Each copy retains the original CSV or Parquet bytes. The file
name comes from its role, such as `inputs/data.csv` or
`inputs/benchmark.parquet`. This avoids collisions between sources with the
same file name. `metadata.json` records the relative paths in
`input_snapshot.files` and the effective configuration. The working set
includes training data, the benchmark, split adjustments and every active
reference input. Unused reference sections are omitted. Review file sizes
and redistribution rights before enabling snapshots or sharing archives.

The writer stages the complete bundle, compares each copy's byte count
and SHA-256 with the data used for evaluation, then publishes the run
before updating the index. Verification repeats those checks before reading
the ledgers. A missing file, path substitution, symlink or damaged lock
stops replay even when the original data are available. An explicit
`--config` can supply alternate inputs for an intact archive.

**Packages.** The lock contains sorted `name==version` pins for the active
direct and transitive runtime dependencies. `packaging` evaluates the
installed dependency metadata, platform conditions and requested extras.
The lock excludes the AlphaForge source, development extras and unrelated
packages. `dependency_lock` records the package map and lock file SHA-256.
The version 2 environment fingerprint still describes the interpreter,
platform and core packages.

Check a trusted lock against the current installation without downloading
or installing packages.

```bash
./.venv/bin/python -m pip install --dry-run --no-index \
  -r artifacts/example_snapshot_walk/requirements.lock
```

To rebuild the environment, start with the recorded Python version and a
compatible platform. In a clean virtual environment, run
`python -m pip install -r RUN_DIR/requirements.lock`, then install the
matching AlphaForge checkout with `python -m pip install --no-deps -e .`.
Run `verify-run` there to check the recorded versions and results.
Pins describe one installation. The lock omits the interpreter, wheels
and native libraries. Availability and numerical behavior can vary across
platforms.

### Export and import a complete experiment

Capture sources when launching a new sweep or walk-forward experiment.
`--snapshot-source` includes the active inputs and dependency lock. It also
assigns a run ID before rendering the report, even with `--artifact-dir`.
Older runs without this snapshot can still use [verify-run](#verify-a-saved-experiment).
`export-run` requires the recorded sources so today's checkout cannot be
mistaken for historical code.

Use fresh paths for this example with the bundled synthetic data. The final
command executes Python from the run you just created. **Only use
`--use-snapshot-source` with trusted code.**

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage4_flagship_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 3 \
  --cost-shocks-bps 2 3 252 --snapshot-source --artifact-dir artifacts/example_portable_walk

./.venv/bin/alphaforge export-run --run-dir artifacts/example_portable_walk \
  --output artifacts/alphaforge_portable_example.zip

./.venv/bin/alphaforge import-run --input artifacts/alphaforge_portable_example.zip \
  --artifact-dir artifacts/example_portable_imported --verify

./.venv/bin/alphaforge verify-run --run-dir artifacts/example_portable_imported \
  --use-snapshot-source --artifact-dir artifacts/example_portable_verified
```

For a shared experiment root, replace `--artifact-dir` on import with
`--experiment-root artifacts/example_portable_runs`. The importer preserves
the ID and UTC creation time, creates the run directory, and records local
paths in `runs.csv` and relative paths in `registry.json`. Use `list-runs` to
look up the ID. Both `export-run` and `verify-run` accept
`--experiment-root ROOT --run-id ID` in place of `--run-dir PATH`.
Imported experiments participate in `compare-runs` under the same
comparability rules as local experiments.

| Step | Checks and behavior |
| --- | --- |
| `--snapshot-source` | Copies the Python package to `source/alphaforge/`. Checks the file list and each SHA-256 against `experiment_fingerprints.code.files`. Includes local edits and untracked package modules. Linked source directories stop capture. |
| `export-run` | Writes a new ZIP outside the run. Includes only declared inputs, package sources, pins, metadata with effective settings, CSVs and reports. Walk-forward exports include the HTML and chart. Omits the old output directory, other experiments and unrelated files. |
| `import-run` | Checks the file list, sizes and digests in `manifest.json`, validates the inner snapshots and lock, then publishes the staged directory. Requires a new or empty standalone destination, or an unused ID in a consistent experiment root. |
| `import-run --verify` | Also replays with installed code before publication. On a mismatch or incomplete verification, the CLI identifies the failing checks and cancels import. No import mode executes the archived Python. |
| `verify-run --use-snapshot-source` | Validates the snapshots, then loads the archived AlphaForge in a fresh `python -I -B` process with the current interpreter and installed dependencies. Fails if the snapshot is missing or damaged. |

**When versions differ.** To inspect a run from a different checkout, omit
`--verify` on import. Run `verify-run` with installed code first, then use
the explicit source option after reviewing the package. The [round-trip
example](RESULTS.md#round-trip-a-complete-experiment) shows a change to one
source file with all numerical results unchanged.

**Integrity and trust.** The ZIP holds `manifest.json` (format
`alphaforge.run`, schema 1) and ordinary files under `run/`. SHA-256 detects
changes against a given manifest. Anyone able to replace the package can
also replace the manifest. Authenticate the sender separately before
executing code, opening HTML or installing packages. Python isolated mode
still permits file and network access. Review data redistribution rights,
uncommitted source and report contents before sharing.

The reader accepts up to 4,096 payload files, 4 GiB uncompressed including
the manifest and 8 MiB per JSON file. It rejects unsafe paths, links,
duplicates, ambiguous JSON fields and encrypted entries. Version 1 expects the standard AlphaForge
package layout with ASCII module names. Exports use a temporary file and a
hard link on the destination filesystem to prevent overwrites. Use one
writer per experiment root. Import rolls back ordinary index write failures.
A crash during the separate file replacements can require recovery.

### Verify a saved experiment

By default `verify-run` repeats a saved experiment with the installed
AlphaForge package. A run saved without data copies needs access to its input
files. For a small example, use fresh directories and the bundled synthetic data.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage4_flagship_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 3 \
  --cost-shocks-bps 2 3 252 --artifact-dir artifacts/example_verify_source

./.venv/bin/alphaforge verify-run \
  --run-dir artifacts/example_verify_source --artifact-dir artifacts/example_verified
```

For an indexed experiment, use `--experiment-root` and a single `--run-id`
instead of `--run-dir`. Copy an ID from `list-runs`. This also checks the
index against the run and the replay, including candidate values, result row
count and the walk-forward cumulative return.

```bash
./.venv/bin/alphaforge list-runs --experiment-root artifacts/example_runtime_walk_forward_runs
./.venv/bin/alphaforge verify-run \
  --experiment-root artifacts/example_runtime_walk_forward_runs --run-id RUN_ID
```

The command reads `research_context.workflow_configuration` from the saved
`metadata.json`. It revalidates the effective settings without reopening the
original TOML. If the inputs moved, pass `--config PATH` with equivalent
settings and updated file paths. A change to a recorded research setting
stops the replay. A run without a configuration snapshot requires an explicit
config and cannot receive `verified`. The command never checks out historical code,
installs dependencies or fetches missing data.

The replay evaluates the saved grid and training rule again. Each fold
selects a winner from its training window. The reconstructed portfolio
carries positions across test windows and applies the original cost shocks.
Saved winners, holdings and trades are used only for comparison.

| Saved command | Evidence checked |
| --- | --- |
| `sweep-signal` | Each candidate in `results.csv` by parameter value, best candidate and top candidates. Sweeps have no saved daily holdings or trades. |
| `walk-forward-signal` | Selection and performance summaries, fold results, daily OOS returns and NAV, holdings, trades, candidate folds, parameter stability, attribution and cost sensitivity. |

The [worked replay](RESULTS.md#replaying-a-saved-experiment) shows all eight
walk-forward tables and a controlled price revision. Every column is checked.
Daily rows use the date. Holdings and trades use the date and symbol.
Reordering rows or columns is harmless. Duplicate keys, missing or extra
rows and changed fields fail the check. Where unique keys are available,
the report still compares shared rows and columns to expose differences
in [older archives](RESULTS.md#replay-the-historical-showcase). Empty
trade ledgers still need headers. Counts, choices, flags and labels must
match exactly. Floating-point comparisons use `rtol=1e-9` and `atol=1e-12`. Blank numeric cells match only
undefined replay values.

Without `--artifact-dir` the command prints a report. A new or empty directory
outside the source run receives `report.txt`, `verification.json` and the
recalculated CSVs under `replay/`. The report records separate configuration,
version and result checks, changed fields and up to five cell examples per
table. Verification leaves the source and experiment index untouched.

`code_source` identifies `installed` or `snapshot`. For complete runs,
`source_snapshot` reports the integrity of the saved files independently
of the `code` fingerprint comparison with the executing package.
`input_source` identifies `snapshot`, `saved_paths` or an explicit `config`.
When present, `input_snapshot` lists the verified files. `dependency_lock`
reports the number of pins and any differing or missing installed packages.
Version differences still allow a replay when the current installation can
execute the experiment. A run that never requested a lock keeps its original
verification rules.

| Overall status | Exit code | Interpretation |
| --- | ---: | --- |
| `verified` | 0 | The configuration, fingerprints, any archived inputs, sources and package pins, summaries and applicable tables all match. |
| `mismatch` | 1 | At least one known difference, including a changed version or a missing declared file. See `results_status` to tell whether the numbers still match. |
| `unverified` | 1 | Evidence is incomplete with no known mismatch. Examples include an absent runtime manifest or a ledger never exported by an older run. |

Invalid metadata, conflicting index entries and unavailable inputs stop the
command with an error. A bare `--output` CSV lacks the settings for replay.
For comparisons using just the archived results, use `compare-runs`.

### Compare walk-forward experiments

Use a fresh experiment root for this example. Keep the SPY benchmark, signals,
candidate grid and execution settings fixed. Change only the training score.

```bash
for metric in cumulative_return mean_ic sharpe_ratio; do
  ./.venv/bin/alphaforge walk-forward-signal \
    --config configs/alpha_vantage_us_equities_example.toml \
    --parameter lookback --values 5 10 20 --train-periods 40 --test-periods 6 \
    --selection-metric "$metric" --experiment-root artifacts/example_runtime_walk_forward_runs
done

./.venv/bin/alphaforge compare-runs \
  --experiment-root artifacts/example_runtime_walk_forward_runs \
  --command-name walk-forward-signal --limit 3 --require-comparable \
  --artifact-dir artifacts/example_runtime_walk_forward
```

Open `report.txt` and `charts/compare_walk_forward.png`. R1, R2 and R3
follow the order of `results.csv`. See the [worked comparison](RESULTS.md#comparing-training-rules)
for the numbers and a check against the original ledgers. Without
`--artifact-dir`, the command prints the report. To inspect specific runs,
replace the filter and limit with `--run-id ID1 ID2`.

| Output | What it contains |
| --- | --- |
| `results.csv` | One row per run with full fingerprints, source roles, changed code paths when present, eligible counts, comparison status, dates, benchmark, cost inputs, selection frequency of the most frequent winner, switches, realized gaps and stressed returns. |
| `parameter_stability.csv` | One row per run and candidate, including candidates with no wins. Fixed paths use each candidate's own holdings. |
| `oos_cost_sensitivity.csv` | One row per run and fee scenario, including the actual shock sizes, status, cumulative return and change from baseline. |
| `metadata.json` | `comparison_summary.comparability` records checks and reasons. Performance-based selection also records the full pool of run IDs and checks in `selection_comparability` before the limit. |

Each detail CSV includes `run_id` and is written when evidence is available.
Write the comparison to a separate directory. Reusing a previous comparison
is allowed if it leaves no obsolete detail tables behind.
The comparison reads saved artifacts, checks the ledgers and rebuilds the
two summaries. It never reloads the current market data or reruns selection.
An older run without a daily ledger can still be inspected. Missing candidate
scores or short exposure leave the corresponding diagnostics unavailable.
Missing values stay blank in CSV and appear as `N/A` in the diagnostic tables.
A saved table that contradicts its underlying evidence stops the comparison.
For a daily ledger with short exposure and no recorded shock amounts,
`cost_shock_source=default` identifies the replay with the default additions.

#### What the checks cover

| Check | Matching rule |
| --- | --- |
| `data_version` | Match the active file manifests. A revision to a training-only benchmark row can fail this check even if every OOS benchmark return matches. |
| `code_version` | Match the package source digest. The report names up to five differing files. `code_changed_files` lists all differing paths across runs with manifests. |
| `environment` | Match interpreter, platform, core package versions and any saved dependency locks. The report identifies differing components. `environment_versions` and, when present, `locked_packages` in `results.csv` hold the saved versions. |
| `universe` | Match screening rules and daily eligibility. Separate `universe_rules_sha256` and `universe_membership_sha256` fields distinguish the two causes. |
| `oos_dates` | Same initial decision close and every test trading date in order, including days in cash. |
| `benchmark` | All runs explicitly have no benchmark, or the name and every dated benchmark return agree. A configured benchmark with no saved series is unverified. |
| `base_costs` | Match effective commission, slippage, market impact, bucket rules and borrow settings. Compare variable rates by date and symbol, even on days without trades. The engine books `transaction_cost_bps` as commission. |
| `cost_shocks` | Match all three added rates, including the annualized borrow shock. Equal realized fees alone do not establish equivalent assumptions. |
| `fold_windows` | Same training and test lengths and all window boundaries. |
| `ic_definition` | Same forward return column, IC method, minimum cross-sectional observations and folds with defined test ICs. |

When at least one selected run has a lock, the environment check requires
matching `dependency_lock_sha256` values throughout the comparison. A
missing lock leaves this check `unverified` unless a known difference takes
precedence. Without locks, the environment check uses the core fingerprints
alone. `compare-runs` validates the lock against its saved metadata offline.
Use `verify-run` to rehash archived inputs and check installed versions.

The CSV stores SHA-256 hashes of the dated inputs so that a change of file
location alone has no effect. With holdings and rates, `fee_reconciliation`
checks the daily charges against actual trade weights and short positions.
For impact, it squares each symbol's turnover before summing.
`fee_conflicts` lists components that conflict with the recorded model.
A conflict blocks ranking. If holdings are unavailable, constant rates can
still be compared from metadata, while missing variable rates remain unverified.

Ordinary inspection retains every selected row and explains differences.
`--require-comparable` requires at least two runs of the same command, with
all applicable checks matched. **Sweeps check only the four fingerprints.**
They remain in-sample comparisons. Walk-forward checks all ten rows above.

| Status | Interpretation |
| --- | --- |
| `comparable` | All applicable checks match. |
| `not_comparable` | A fingerprint differs or the OOS dates, benchmark or base costs disagree. |
| `unverified` | Evidence for a required baseline check is missing, with no known baseline mismatch. |
| `partial` | The seven walk-forward baseline checks match. Shocks, windows or IC definitions differ or lack evidence. |
| `single_run`, `mixed_scope` | One run, or sweeps and walk-forward portfolios together. Neither supports a strict comparison. |

See `stability_available` and
`cost_sensitivity_available` for the diagnostics each run can supply.

#### Ranking compatible runs

For an in-sample sweep, `best_candidate`, the comparison summary and the
top-candidate table use the same order. Higher cumulative return wins.
Break exact ties by higher Sharpe, then higher mean IC, then smaller
parameter value. A defined score ranks ahead of a blank at that step.
Reloading or reordering the CSV preserves this choice. Walk-forward
selection uses its [training rule and candidate order](#export-daily-walk-forward-holdings-and-trades).

A sweep can stay in cash when the lookback exceeds the available history.
It still has a return. Undefined Sharpe, mean IC and IC information ratio
(`ic_ir`) use blank CSV cells and JSON `null`. Missing cumulative returns,
non-finite numbers and text such as `N/A` in numeric fields are invalid.
See the [replay checks](RESULTS.md#csv-precision-and-parameter-ranking).

Both `--rank-by` and `--sort-by overall_cumulative_return` check all filtered
experiments **before** applying `--limit`. A mixed scope or any mismatched
or unverified fingerprint blocks ranking. Walk-forward ranking also requires
matching OOS dates, benchmark and base costs.
The same rule suppresses global best-run metadata. Additional checks depend
on the requested walk-forward metric.

| Rank metric | Additional requirement |
| --- | --- |
| `summary_cumulative_return`, `summary_sharpe_ratio` | Use the complete baseline portfolio. |
| `summary_mean_ic` | Match windows and IC definition. |
| `summary_mean_realized_daily_return_gap` | Match windows. Average the winner's test rate minus training rate once per fold. |
| `summary_double_cost_return` | Reprice original fees at twice the rate. |
| `summary_combined_cost_return`, `summary_combined_cost_delta` | Match the three additional fee assumptions. |

Higher values rank first. The signed gap can improve when training results
are weak. Read it alongside both return levels. Each requested metric must
be defined for every selected run. The comparison summary also leaves a
metric's best run unset if any selected run lacks that metric.
Ranked CSVs retain the ranks, normalized
weights and scores from the full eligible pool. The following command weights
the rank of the combined scenario three times as heavily as the rank of the
realized daily gap.

```bash
./.venv/bin/alphaforge compare-runs \
  --experiment-root artifacts/example_runtime_walk_forward_runs \
  --command-name walk-forward-signal --limit 1 --require-comparable \
  --rank-by summary_combined_cost_return summary_mean_realized_daily_return_gap \
  --rank-weight summary_combined_cost_return=3 summary_mean_realized_daily_return_gap=1 \
  --artifact-dir artifacts/example_runtime_ranked
```

Review candidate grids, portfolio and execution rules separately. Matching
IC folds cannot establish identical within-fold observations. Hashes help
detect version differences. Neither hashes nor file copies establish data
authenticity or point-in-time data quality.
Selecting a research design after inspecting its test returns requires another
holdout for evaluation.

### Timing and evaluation conventions

- **Position drift.** The engine starts each date with the prior close's
  `post_return_weight`. Trades move that weight to `effective_weight`, which
  earns the close-to-close return ending on that date. In the position ledger,
  `starting_weight + trade_weight = ending_weight` before returns. For signed
  weights `w` and asset returns `r`, each closing weight is
  `w_i * (1 + r_i) / (1 + sum(w_j * r_j))`. Residual cash earns zero. The
  denominator uses gross portfolio growth. Fees reduce net returns separately.
  A missing quote for a held symbol or nonpositive gross growth stops the run.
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
  engine limits the absolute change in weight using the symbol's previous
  observed dollar volume. The cap is
  `previous_close * previous_volume * max_participation_rate / participation_notional`.
  The cap is zero on the first observation or after zero volume. If an explicit
  `max_trade_weight_column` is set, the tighter cap applies.
- **Drawdown.** Each return series starts at a normalized NAV of 1 before the
  first return. A loss of 10% followed by a flat day gives a maximum drawdown
  of −10%. The output keeps exactly one row per input date.

## Bundled Example Configs

- `configs/momentum_example.toml`
- `configs/mean_reversion_example.toml`
- `configs/trend_example.toml`
- `configs/stage1_universe_example.toml`
- `configs/stage2_execution_example.toml`
- `configs/stage3_benchmark_example.toml`
- `configs/stage4_flagship_example.toml`
- `configs/market_cap_grouped_diagnostics_example.toml`
- `configs/alpha_vantage_us_equities_example.toml`

Most example datasets in `data/raw/` are deterministic and synthetic. They are intended for reproducibility and pipeline inspection, not for claims about tradable alpha.

`configs/alpha_vantage_us_equities_example.toml` points at a small checked-in
Alpha Vantage `TIME_SERIES_DAILY` smoke dataset for AAPL, MSFT, NVDA, XOM, and a
SPY benchmark return series. It is a real-data ingestion example, not a broad
research universe or a basis for alpha claims. The example uses a simple weekly
long-only backtest with explicit costs, a three-period weight-level execution
horizon, a per-rebalance turnover cap, and a monthly turnover budget to keep the
smoke run conservative. API keys should stay in local environment files such as
`.env`, which is ignored by Git.

`configs/market_cap_grouped_diagnostics_example.toml` demonstrates the optional shares-outstanding join, same-date market-cap buckets, and explicit grouped IC / grouped coverage diagnostics with `diagnostics.group_columns = ["market_cap_bucket"]`.

Example universe membership filter settings:

```toml
[universe]
required_membership_indexes = ["S&P 500"]
lag = 1

[memberships]
path = "memberships.csv"
effective_date_column = "effective_date"
index_column = "index_name"
is_member_column = "is_member"
```

Membership universe filters use the same effective-date-safe membership join as
dataset descriptors, then apply the configured `universe.lag` before deciding
eligibility. Missing lagged membership status and explicit non-membership both
exclude the row. This is a conservative tradability / universe membership
filter; it does not model constituent weights, intraday membership timing, or
survivorship bias by itself.

Example trading status universe filter settings:

```toml
[universe]
require_tradable = true
lag = 1

[trading_status]
path = "trading_status.csv"
effective_date_column = "effective_date"
is_tradable_column = "is_tradable"
status_reason_column = "status_reason"
```

Trading status filters use the effective-date-safe trading status join, then
apply `universe.lag` before deciding eligibility. Missing lagged status and
explicit `is_tradable = false` both exclude the row. The joined
`trading_is_tradable` column can also be passed to `[backtest].tradable_column`
to block rebalance trades on explicitly untradable rows while carrying existing
positions. This is a conservative halt/suspension-style research and execution
constraint; separate explicit `[backtest].can_buy_column` /
`[backtest].can_sell_column` settings can block only the matching trade
direction for limit-up / limit-down-style research assumptions. These settings
do not infer market states from OHLCV data, model intraday halt timing, partial
fills, or venue-specific order state.

Example signal transform settings:

```toml
[signal]
name = "momentum"
lookback = 20
winsorize_quantile = 0.05
clip_lower_bound = -3.0
clip_upper_bound = 3.0
# Optional: residualize against same-date numeric exposures already present in the dataset.
# cross_sectional_residualize_columns = ["rolling_benchmark_beta_20d"]
# Optional: de-mean within same-date groups after classifications are attached.
# cross_sectional_neutralize_group_column = "classification_sector"
cross_sectional_normalization = "robust_zscore"
# Optional: normalize within same-date groups after classifications are attached.
# cross_sectional_group_column = "classification_sector"
```

These transforms are applied within each date only, after any lagged universe eligibility mask has already removed ineligible rows. Explicit clipping requires both numeric bounds and preserves missing values; it is a conservative score-bounding step, not an execution constraint or liquidity model. If `cross_sectional_residualize_columns` is set, the signal is residualized with a same-date OLS regression against finite numeric exposure columns; rows with missing exposures, underidentified date groups, or non-full-rank exposure matrices remain missing rather than being converted into artificial neutral scores. If `cross_sectional_neutralize_group_column` is set, the signal is de-meaned within `date` plus that group before optional normalization; single-name or missing-group rows remain missing. Robust z-score normalization uses same-date median and scaled median absolute deviation, returning missing values when the robust scale is not available. If `cross_sectional_group_column` is set, only the normalization step is grouped by `date` plus that column; winsorization, explicit clipping, and residualization remain date-wide. This residualization is a simple research transform for numeric exposures, not automatic categorical sector one-hot residualization, portfolio exposure control, or execution realism. The built-in transform steps are also exposed through a small registry that records accepted parameters, default output suffixes, and same-date timing metadata.

The built-in signal names are also exposed through a small factor-definition registry. Each definition records accepted parameters, default output-column naming, required columns, and close-anchored timing metadata. This is a reusable wrapper around the existing signal builders; it is not a factor DAG, cache, or composite-alpha engine.

Example portfolio group constraint settings:

```toml
[portfolio]
construction = "long_only"
top_n = 20
weighting = "score"
exposure = 1.0
max_position_weight = 0.08
# Optional: a precomputed maximum absolute weight column already present in the dataset.
position_cap_column = "liquidity_weight_cap"
# Requires this column to already exist in the dataset.
group_column = "classification_sector"
max_group_weight = 0.30
# Requires this numeric column to already exist in the dataset.
factor_exposure_bounds = [
  { column = "rolling_benchmark_beta_20d", min = -0.10, max = 0.10 },
]
```

Global and row-level position caps are applied before group constraints, within
each rebalance date. `position_cap_column` must already exist in the dataset and
must contain nonnegative maximum absolute weights in portfolio-weight units; it
can be produced by a liquidity policy outside AlphaForge, but the framework does
not infer AUM, market impact, or executable shares from raw volume. Missing cap
values are treated as zero for selected names. For long-short portfolios,
position and group caps are applied independently to long and short side absolute
exposure. Missing or blank group labels are zero-weighted rather than assigned
to a fallback bucket, and the remaining exposure is left as cash or unused side
exposure rather than re-optimized into other groups.

Factor exposure bounds are applied after position and group caps to the combined
same-date target book. Each configured bound uses the net weighted exposure
`sum(portfolio_weight * exposure_column)`. If a bound is violated, AlphaForge
only shrinks the weights contributing in the violating direction toward zero; it
does not reallocate leftover exposure or solve an optimizer. Missing exposure
values for active selected names are zero-weighted because the bound cannot be
verified for those rows. Bounds must include zero, so this shrink-only method can
always fall back to cash or unused side exposure rather than invent offsetting
positions.

Example valuation-feature settings:

```toml
[dataset]
valuation_metrics = ["eps"]

[fundamentals]
path = "fundamentals.csv"
period_end_column = "period_end_date"
release_date_column = "release_date"
metric_name_column = "metric_name"
metric_value_column = "metric_value"
```

This dataset feature first attaches selected fundamentals with the existing next-session-safe release-date convention, then writes `valuation_<metric>_to_price = fundamental_<metric> / close`. It is intended for per-share or otherwise price-comparable metrics; AlphaForge does not infer market capitalization here.

Optional shares-outstanding files can be validated independently and, when explicitly enabled, used for market-cap features:

```toml
[dataset]
include_market_cap = true
market_cap_bucket_count = 3

[shares_outstanding]
path = "shares_outstanding.csv"
effective_date_column = "effective_date"
shares_outstanding_column = "shares_outstanding"
```

When `dataset.include_market_cap = true`, AlphaForge joins shares outstanding with the same effective-date convention as other reference data: an `effective_date` becomes active on the first market session not earlier than that date. The dataset then writes `shares_outstanding` and `market_cap = close * shares_outstanding`. Missing pre-effective rows remain missing. This feature does not automatically drive valuation ratios, portfolio constraints, or backtest behavior.

When `dataset.market_cap_bucket_count` is set, AlphaForge also writes `market_cap_bucket` as a same-date cross-sectional descriptor. Bucket `1` is the smallest market-cap bucket for that date. Dates with too few usable names, too few distinct positive market caps, or unstable duplicate quantile edges are left missing rather than forced into arbitrary buckets. The column is intended for explicit grouped diagnostics such as `diagnostics.group_columns = ["market_cap_bucket"]`, or as an explicit portfolio `group_column`; it does not change signal, portfolio, or backtest behavior unless referenced by configuration.

Example quality-feature settings:

```toml
[dataset]
quality_ratio_metrics = [["net_income", "total_assets"]]

[fundamentals]
path = "fundamentals.csv"
period_end_column = "period_end_date"
release_date_column = "release_date"
metric_name_column = "metric_name"
metric_value_column = "metric_value"
```

This dataset feature first attaches the selected numerator and denominator fundamentals with the existing next-session-safe release-date convention, then writes `quality_<numerator>_to_<denominator> = fundamental_<numerator> / fundamental_<denominator>`. Nonpositive denominators are treated as unavailable rather than forced into finite ratios.

Example growth-feature settings:

```toml
[dataset]
growth_metrics = ["revenue"]

[fundamentals]
path = "fundamentals.csv"
period_end_column = "period_end_date"
release_date_column = "release_date"
metric_name_column = "metric_name"
metric_value_column = "metric_value"
```

This dataset feature compares adjacent `period_end_date` observations for each selected metric and writes `growth_<metric> = current / prior - 1`. The growth value becomes available only on the current period's next-session-safe release date. Nonpositive prior values are treated as unavailable, and restatement lineage is not inferred.

Example balance-sheet stability-feature settings:

```toml
[dataset]
stability_ratio_metrics = [["total_debt", "total_assets"]]

[fundamentals]
path = "fundamentals.csv"
period_end_column = "period_end_date"
release_date_column = "release_date"
metric_name_column = "metric_name"
metric_value_column = "metric_value"
```

This dataset feature first attaches the selected numerator and denominator fundamentals with the existing next-session-safe release-date convention, then writes `stability_<numerator>_to_<denominator> = fundamental_<numerator> / fundamental_<denominator>`. Nonpositive denominators are treated as unavailable. AlphaForge does not infer whether a ratio is good or bad; the column is a timing-safe balance-sheet descriptor for downstream research.

Report artifacts also include `dataset_feature_metadata`, a JSON-friendly provenance plan for configured feature and label columns. Each entry records the output column, role, feature family, data source, input columns or metrics, timing convention, missing-data policy, and parameters. Reports and shared research-context metadata also include `signal_pipeline_metadata`, which records the configured factor definition, factor parameters, raw signal column, same-date transform steps, and final signal column. The `feature_cache_metadata` block adds a stable SHA-256 cache identity for the feature/signal plan and keeps future-return labels separate from reusable feature columns. This metadata does not change calculations or imply alpha quality.

The feature package also exposes a small materialized cache helper for future cache workflows. `write_research_feature_cache` writes `features.parquet` plus `manifest.json` from a precomputed frame and cache metadata. It writes only `date`, `symbol`, reusable feature columns, and configured signal columns; future-return labels are recorded as excluded labels and are never materialized. `load_research_feature_cache` validates the manifest, schema version, row count, and optional expected cache key before returning cached columns. This is a file-level helper, not a CLI cache engine, invalidation service, or dataset-versioning system.

Diagnostics can also compute trailing rolling IC statistics from the already computed per-date IC series:

```toml
[diagnostics]
rolling_ic_window = 20
```

Each rolling value uses only IC observations dated on or before the current date. Missing daily IC values are ignored, and the summary remains unavailable until the configured trailing window has enough valid IC observations.

Report artifacts also summarize IC decay across the configured dataset labels:

```toml
[dataset]
forward_horizons = [1, 5, 10]
```

The IC decay table reuses the same signal and IC method for each generated `forward_return_<horizon>d` column. Report artifacts also store a long-form horizon-by-horizon IC series and render an `ic_decay_series.png` chart. The primary `diagnostics.forward_return_column` still controls the single-horizon IC, quantile, coverage, and rolling IC sections.

Quantile diagnostics include mean forward returns by within-date signal bucket, top-minus-bottom spread through time, cumulative quantile mean forward-return paths, and a spread stability summary. The stability summary reports the mean top-minus-bottom spread, sample dispersion, mean/std stability ratio, sign consistency, and latest spread from label-based quantile buckets. These quantile views are research diagnostics; they are not portfolio backtests, execution simulations, or claims of tradable NAV.

Reports can also compute grouped IC diagnostics for explicit dataset columns:

```toml
[diagnostics]
group_columns = ["classification_sector"]
```

Grouped IC uses the configured `diagnostics.forward_return_column`, IC method, and minimum observation count, then computes same-date cross-sectional IC independently inside each non-missing group. The same `group_columns` setting also drives grouped coverage diagnostics for signal, forward-return label, and jointly usable rows by date and by group. When grouped diagnostics are configured, report chart bundles also include `grouped_ic_timeseries.png`, `grouped_ic_summary.png`, `grouped_coverage_timeseries.png`, and `grouped_coverage_summary.png`. Missing group values are excluded rather than assigned to a fallback bucket. These are diagnostic views of factor behavior and data availability by explicit dataset group column; they are not sector/style regression neutralization, automatic group-column inference, or portfolio exposure constraints.

Reports can also summarize generated target-weight exposure to explicit numeric
dataset columns:

```toml
[diagnostics]
exposure_columns = ["rolling_benchmark_beta_20d", "market_cap"]
```

Numeric exposure summaries use generated `portfolio_weight` targets, not
post-turnover effective holdings. For each configured column, reports show
absolute-weighted average exposure, net weighted exposure, and active weight
coverage with missing exposure values surfaced separately. Missing exposures are
not filled or inferred, and these diagnostics do not neutralize, constrain, or
optimize the portfolio.

Example Garman-Klass-volatility settings:

```toml
[dataset]
garman_klass_volatility_window = 20
```

This dataset feature uses trailing `open` / `high` / `low` / `close` observations through the current close and applies the daily Garman-Klass variance proxy before taking the rolling square root of the positive window mean.

Example Parkinson-volatility settings:

```toml
[dataset]
parkinson_volatility_window = 20
```

This dataset feature uses only trailing `high` / `low` observations through the current close and applies the daily Parkinson variance proxy before taking the rolling square root of the window mean.

Example average-true-range settings:

```toml
[dataset]
average_true_range_window = 20
```

This dataset feature uses trailing daily true range, defined as `max(high - low, abs(high - close_{t-1}), abs(low - close_{t-1}))`, and writes the trailing window mean in price units.

Example normalized-average-true-range settings:

```toml
[dataset]
normalized_average_true_range_window = 20
```

This dataset feature uses the same trailing daily true-range definition as ATR, then divides the trailing ATR level by the same-day `close` so the output is a dimensionless range proxy rather than a price-unit series.

Example Amihud-illiquidity settings:

```toml
[dataset]
amihud_illiquidity_window = 20
```

This dataset feature uses trailing `abs(daily_return) / (close * volume)` observations through the current close and writes the trailing mean. Days with zero dollar volume are treated conservatively as unavailable rather than forced into finite illiquidity values.

Example dollar-volume-z-score settings:

```toml
[dataset]
dollar_volume_zscore_window = 20
```

This dataset feature uses same-day `log(close * volume)` compared with the trailing mean and sample standard deviation of the prior `window` log dollar-volume observations. The window must be at least 2, and the rolling baseline excludes the current day.

Example dollar-volume-shock settings:

```toml
[dataset]
dollar_volume_shock_window = 20
```

This dataset feature uses same-day `log(close * volume)` minus the trailing mean of the prior `window` log dollar-volume observations. The rolling baseline excludes the current day, and zero-dollar-volume observations are treated as unavailable.

Example volume-shock settings:

```toml
[dataset]
volume_shock_window = 20
```

This dataset feature uses same-day `log(volume)` minus the trailing mean of the prior `window` log-volume observations. The rolling baseline excludes the current day, and zero-volume observations are treated as unavailable.

Example relative-volume settings:

```toml
[dataset]
relative_volume_window = 20
```

This dataset feature uses same-day `volume` divided by the trailing mean of the prior `window` daily volume observations. The denominator excludes the current day on purpose, so the baseline stays explicitly historical.

Example relative-dollar-volume settings:

```toml
[dataset]
relative_dollar_volume_window = 20
```

This dataset feature uses same-day `close * volume` divided by the trailing mean of the prior `window` daily dollar-volume observations. The denominator excludes the current day on purpose, so the baseline stays explicitly historical.

Example Rogers-Satchell-volatility settings:

```toml
[dataset]
rogers_satchell_volatility_window = 20
```

This dataset feature uses trailing `open` / `high` / `low` / `close` observations through the current close and applies the daily Rogers-Satchell variance proxy before taking the rolling square root of the window mean.

Example Yang-Zhang-volatility settings:

```toml
[dataset]
yang_zhang_volatility_window = 20
```

This dataset feature uses trailing overnight, open-to-close, and Rogers-Satchell OHLC components through the current close. It currently requires a window of at least 2 because the overnight and open-to-close variance terms use sample variance.

Example realized-volatility family settings:

```toml
[dataset]
realized_volatility_window = 20
```

This dataset feature uses trailing strategy `daily_return` observations through the current close and writes root-mean-square realized volatility plus downside/upside variants over the same window.

Example rolling higher-moments settings:

```toml
[dataset]
higher_moments_window = 20
```

This dataset feature uses only trailing strategy `daily_return` observations through the current close and currently rejects windows smaller than 4.

Example benchmark-aware rolling statistics settings:

```toml
[dataset]
benchmark_rolling_window = 20

[benchmark]
path = "benchmark.csv"
name = "S&P 500"
return_column = "benchmark_return"
rolling_window = 20
```

This dataset feature requires exact benchmark/date alignment and uses only trailing strategy `daily_return` plus same-day benchmark returns observable through the current close.

Example benchmark-residual-return settings:

```toml
[dataset]
benchmark_residual_return_window = 20

[benchmark]
path = "benchmark.csv"
name = "S&P 500"
return_column = "benchmark_return"
rolling_window = 20
```

This dataset feature requires exact benchmark/date alignment. It estimates a one-factor market-model alpha/beta from the prior `window` strategy and benchmark returns, then writes the same-day residual return. The fitted exposure excludes the current day, while the residual itself is anchored at the current close.

## Results and Artifacts

Representative report outputs are documented in [RESULTS.md](RESULTS.md).

The current artifact design is intentionally lightweight:

- `results.csv` stores tabular outputs
- Optional archives add `requirements.lock` and, with `--snapshot-inputs`,
  `inputs/`. Indexed runs record `dependency_lock_sha256` in lineage and
  `dependency_lock_path` and any `snapshot_dir` in their artifact paths.
  With `--snapshot-source` the additional `source_snapshot_dir` points to
  `source/alphaforge/`. The source hashes remain in the code fingerprint.
- Walk-forward bundles also list the three daily ledgers, symbol attribution,
  cost sensitivity, candidate folds, parameter stability and their row counts
  under `metadata.json` → `additional_tables`. Indexed runs record their paths
  in `runs.csv` and their experiment-root-relative paths in `registry.json`.
- `report.txt` stores the plain-text report
- `metadata.json` stores the workflow snapshot, input, code, environment and universe fingerprints, summaries, feature provenance, signal pipeline and cache metadata
- `report` and `walk-forward-signal` bundles include `index.html`. When present,
  `metadata.json` → `walk_forward` stores the OOS metrics in return units and
  `parameter_switches` records the decision and first test dates. Indexed
  runs also record `html_path`, `chart_dir` and `chart_manifest_path`.
- `charts/manifest.json` plus `charts/*.png` store static visual outputs
- `runs.csv` provides a minimal experiment index for repeated sweeps and walk-forward runs
- `registry.json` provides a structured file-based experiment registry with run lineage, summaries, and artifact paths while keeping `runs.csv` compatibility

### CSV precision and experiment indexes

Use `read_csv_round_trip` from [alphaforge.common.csv_io](src/alphaforge/common/csv_io.py)
to reload numerical results. On pandas 2.3 and 3.0 it requests
`float_precision="round_trip"`. [pandas 3.1](https://pandas.pydata.org/docs/whatsnew/v3.1.0.html)
unified float parsing and deprecated that option, so the reader uses the
default parser there. This keeps adjacent training scores distinct.
The same reader handles prices, benchmark returns, borrow fees, corporate
actions, fundamentals and shares outstanding. Older pandas defaults could
round the last digit of high-precision inputs.

When adding a run, AlphaForge reads existing `runs.csv` cells as text.
It preserves the row and column order, adds new columns at the end and
leaves missing fields blank. Use `load_run_index` from `alphaforge.cli.artifacts`
for typed queries. It keeps labels such as `00017` and `NA` as text.
The index is a single-writer file. To check a return already rounded by
an older writer, consult that run's `metadata.json`. Appending a row cannot
recover missing digits. See the [ranking and replay checks](RESULTS.md#csv-precision-and-parameter-ranking).

## Testing

Run the full suite from the project root with the same warning policy as CI.

```bash
./.venv/bin/python -m pytest -q -W error
```

See the [recorded GitHub Actions results](RESULTS.md#github-actions-verification)
for the Ubuntu matrix and Ubuntu-to-macOS replay, and the
[CI workflow runs](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml)
for the latest test counts.

### pandas compatibility in CI

The [test job](.github/workflows/ci.yml) runs eight times on Ubuntu for
pushes and pull requests targeting `main`. Five jobs allow pip to resolve
compatible releases from `.[dev]`. Three additional jobs keep Python
constant while specifying exact pandas versions.

| Python | pandas requirement | Coverage |
| --- | --- | --- |
| 3.10, 3.11, 3.12, 3.13, 3.14 | `pandas` | Dependency upgrades on each supported interpreter |
| 3.13 | `pandas==2.3.3` | Declared minimum |
| 3.13 | `pandas==3.0.2` | pandas version in the replay reference environment |
| 3.13 | `pandas==3.1.2` | Unified CSV parser and updated assignment warnings |

Only pandas is pinned in the three extra jobs. Other dependencies can
change. A floating job can resolve to the same version as a pinned job
today and diverge on the next release.

All eight jobs run `pip check`, print the Python and package versions,
then run the entire suite. [pytest's warning filter](https://docs.pytest.org/en/stable/how-to/capture-warnings.html)
turns unexpected warnings into errors during collection and test execution.
A failing job blocks `required-checks`. Other combinations keep running
so their logs are available for comparison. The pinned experiment replay
jobs below have their own dependency lock.

To reproduce a failing combination, use a fresh environment. This example
selects the minimum pandas release. Change `python3.13` and `PANDAS_SPEC`
to match the job, using `pandas` for a floating run.

```bash
work="$(mktemp -d)"
python3.13 -m venv "$work"
py="$work/bin/python"
PANDAS_SPEC="pandas==2.3.3"
"$py" -m pip install --upgrade pip
"$py" -m pip install --upgrade -e '.[dev]' "$PANDAS_SPEC"
"$py" -m pip check
"$py" -VV
"$py" -m pip list
"$py" -m pytest -q -W error
```

If the failure only occurs with a newer dependency, compare the version
lists and rerun the failing test with `-W error`. When a warning is an
expected part of a function's contract, assert it locally with `pytest.warns`.

### Cross-environment replay in CI

In the [CI workflow](.github/workflows/ci.yml), `export-experiments` runs
the CLI on Ubuntu with Python 3.14. It creates a momentum sweep and a
Stage 4 walk-forward experiment from synthetic data.
Before export, each run's `requirements.lock` must match the full
[reference pin list](.github/replay-requirements.txt), including indirect
dependencies. Only the two ZIPs pass to `replay-experiments`. Each receiver
checks out the source and CI tooling without `configs/` or `data/` and installs
the project with those pins into a fresh virtual environment. The regular
test matrix resolves its dependencies separately.

**Pillow in the replay environment.** The reference list pins Pillow, a
Matplotlib dependency, to a release with the
[13.0.0 security fixes](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html).
The metadata test rejects a shared downgrade even when both jobs would
produce identical locks. Replay uses Python 3.13 and 3.14. Pillow 13
requires Python 3.11 or later, so the floating Python 3.10 compatibility
job still uses an older release. Keep that job on trusted fixtures.

Keep archived `requirements.lock` files intact. When replaying a trusted
snapshot from Pillow 12.2.0 under 13.0.0, inspect `verification.json`
before interpreting exit code 1. Check that `dependency_lock.changed`
lists only `pillow`. The overall status stays `mismatch` even when
`results_status` is `matched`. Compare the replay CSVs with the saved
files separately when byte equality matters.

The [replay script](scripts/ci_experiment_replay.py) imports both runs,
moves the experiment root, verifies by run ID and re-exports each run.
The new ZIP's file list, sizes and SHA-256 values must equal the original
manifest. Compression may vary across systems.

| Receiver | Required evidence |
| --- | --- |
| `baseline` | Same Python patch, OS and pins. `import-run --verify` succeeds. A temporary copy with one added comment in `__init__.py` triggers only a code mismatch. Replaying the original snapshot from this changed installation returns `verified`. |
| `python` | Python 3.13 with the same package pins. Only the interpreter version changes. |
| `platform` | macOS with the producer's Python patch and pins. The OS must change. The machine architecture may also change. |
| `numpy` | Replacing NumPy 2.4.4 with 2.4.3 changes both the environment fingerprint and dependency lock. |
| `six` | Replacing the indirect dependency `six` 1.17.0 with 1.16.0 changes only the lock. |

All cases require matching data, universe, effective configuration,
summaries, sweep candidates and all eight walk-forward tables. That includes
six daily rows, 24 positions and five trades. Both installed and archived
code must produce `results_status=matched`. In the four changed environments
the overall status must remain `mismatch` even with the original source.
Every expected mismatch requires exit code 1 **and** a fresh
`verification.json` identifying exactly the expected differences.
A crash, missing ledger, extra change or unexpected success fails the check.

The receiver uses the producing job's artifact ID and rejects
[download digest mismatches](https://github.com/actions/download-artifact/blob/v8.0.2/action.yml).
It downloads the raw artifact with `skip-decompress: true` to avoid the
[Node extraction warning](https://github.com/actions/toolkit/issues/2003).
Before writing any bundles, the Python driver checks that the outer ZIP
contains exactly one `sweep.zip` and one `walk-forward.zip`. It then
checks the imported results with installed code before running saved code.
Local `replay --bundles` accepts either this outer ZIP or the directory
created by `export`.

Use this script only with trusted ZIPs you just generated. The added
comment simulates a later source revision. This test does not establish
compatibility with arbitrary releases or authenticate third-party archives.

**Inspect a failure.** In the workflow run, open `replay-<scenario>-<attempt>`
for the verification JSON and text reports (seven days). The transfer ZIPs
expire after one day. Rerun the producer and receivers together if needed.
The [hosted results](RESULTS.md#github-actions-verification) and
[local controls](RESULTS.md#cross-environment-replay-checks) show how to
distinguish dependency drift from a numerical regression.

**Reproduce locally.** From the repository root, use disposable environments
with Python 3.14 and 3.13 available. The dependency controls change
packages only in the disposable 3.14 environment. Changing the OS requires
another host.

```bash
mkdir -p artifacts
work=$(mktemp -d artifacts/ci-replay.XXXXXXXX)
python3.14 -m venv "$work/reference"
python3.13 -m venv "$work/other"
for env in reference other; do
  "$work/$env/bin/python" -m pip install --only-binary=:all: -r .github/replay-requirements.txt .
  "$work/$env/bin/python" -m pip check
done

driver=scripts/ci_experiment_replay.py
py="$work/reference/bin/python"
"$py" -I -B "$driver" export --bundles "$work/bundles"
"$py" -I -B "$driver" replay --bundles "$work/bundles" --case baseline --output "$work/baseline"
"$work/other/bin/python" -I -B "$driver" replay \
  --bundles "$work/bundles" --case python --output "$work/python"

"$py" -m pip install --only-binary=:all: --no-deps six==1.16.0
"$py" -I -B "$driver" replay --bundles "$work/bundles" --case six --output "$work/six"
"$py" -m pip install --only-binary=:all: --no-deps six==1.17.0 numpy==2.4.3
"$py" -I -B "$driver" replay --bundles "$work/bundles" --case numpy --output "$work/numpy"
```

For `platform`, transfer the original two ZIPs to a second OS running the
same project revision and exact Python patch. Install the reference pins
and project there as above. From the project root, run the following with
the fresh environment active and the ZIPs in `incoming/`.

```bash
python -I -B scripts/ci_experiment_replay.py replay \
  --case platform --bundles incoming --output artifacts/platform-check
```

## Limitations

- Daily data only; no intraday timestamps or intraday execution modeling
- No realistic market impact, queue position, or order book simulation; row-level
  commission/slippage bps columns, liquidity-bucket slippage maps,
  `market_impact_bps_per_turnover`, and borrow fee bps columns must be
  explicit inputs and do not infer liquidity, short-sale availability, or
  capacity
- Explicit `tradable_column` values can block rebalance trades and carry
  existing positions, but they do not infer halts from OHLCV gaps or volume,
  model intraday halt/resume timing, or apply venue-specific order state
- Explicit `can_buy_column` / `can_sell_column` values can block directional
  rebalance trade-weight changes, but they do not infer limit-up/limit-down
  states from prices or volume, model intraday LULD events, or simulate queue
  priority and partial fills
- Explicit staggered rebalancing requires a precomputed integer cohort column
  and cycles one cohort per base rebalance date; it does not optimize execution
  priority, forecast liquidity, or infer cohorts from real market data
- `partial_rebalance_fraction` is a weight-level policy that moves targets
  gradually on rebalance rows; it is not share-level partial fills, fill-price
  simulation, queue priority, or broker-style order state
- `execution_horizon_periods` carries a rebalance target over multiple daily
  close-to-close periods at the weight level; it is not intraday participation,
  child-order scheduling, fill-price simulation, or broker order state
- Implementation shortfall measures compare delayed target-weight returns with
  realized effective-weight returns and transaction costs at the daily weight
  level; they are not trade-level arrival-price shortfall, broker TCA, or
  fill-level slippage attribution
- Trade cost attribution is computed from configured cost components and
  realized weight turnover; borrow cost is reported as a separate holding /
  financing component and the attribution is not broker TCA, venue analysis, or
  fill-level cost reconstruction
- Inventory path summaries are daily weight-level exposure and holdings-count
  summaries; they are not share-count inventory, cash accounting, tax-lot
  tracking, broker position state, or fill-level holdings reconstruction
- The participation cap uses one historical observation per symbol. After a
  trading gap that observation may be stale. The cap does not forecast volume
  or model intraday fills. Callers must supply explicit trade limits that were
  available at the start of the return interval.
- Minimum trade clipping is a weight-delta threshold for the daily backtest
  engine; it is not lot-size rounding, share-level order generation, or a
  broker execution model
- No optimizer-based portfolio construction, benchmark-relative exposure
  constraints, or factor-neutral portfolio optimization; row-level position caps
  require an explicit precomputed cap column and do not infer execution capacity;
  factor exposure bounds are shrink-only caps on explicit numeric columns, not a
  general optimizer or beta-neutral portfolio construction engine
- Benchmark analysis is based on date-only simple return series, not constituent-level attribution
- Trading calendar support currently uses explicit date-only session lists, not multi-exchange or intraday session engines
- Corporate actions currently support split-adjusted OHLCV plus split/cash-dividend event contracts; cash dividends are still not applied to total-return or dividend-adjusted price series
- Fundamentals currently support a long-form release-date-aware contract plus next-session-safe dataset joins, simple fundamental-to-price valuation ratios, explicit numerator/denominator quality ratios, adjacent-period growth rates, and explicit balance-sheet stability ratios, but still do not model release-time-of-day, restatement lineage, shares-outstanding-aware valuation, or broader point-in-time reference joins
- Shares outstanding currently supports an effective-date data contract, `validate-data` summary, optional research-dataset `shares_outstanding` / `market_cap` columns, and optional same-date `market_cap_bucket` descriptors; it does not yet drive valuation ratios and only affects portfolio constraints when a generated column is explicitly configured as `portfolio.group_column`
- Classifications currently support only effective-date-safe sector/industry histories; they do not yet cover more complex classification lineage
- Borrow availability currently supports effective-date-safe borrowable/fee histories; configured `borrow_fee_bps` and `borrow_is_borrowable` dataset columns can drive simple daily short borrow cost deduction and explicit short target blocking. These features do not yet model locate quantities, recalls, cash financing, rebates, lender-level availability, or broker-style short-sale approval state
- Memberships currently support effective-date-safe index membership histories and optional lagged universe eligibility filters; they do not yet model constituent weights, intraday membership timing, survivorship bias control, or broader reference-data lineage
- Trading status currently supports effective-date-safe tradable/not-tradable histories, optional lagged universe eligibility filters, and explicit backtest trade blocking through `tradable_column`; side-specific `can_buy_column` / `can_sell_column` inputs can express conservative limit-up/limit-down-style constraints, but the project still does not infer those states, model intraday halt timing, partial-session trading, share-level order execution, or fill realism
- Grouped IC diagnostics currently support explicitly configured dataset group columns such as `classification_sector`; they do not infer sector fields automatically and do not implement style regression or exposure attribution
- Portfolio group exposure diagnostics summarize target weights by explicit
  group column; they do not infer sectors, optimize exposures, or model
  benchmark-relative active risk
- Numeric exposure diagnostics summarize generated target weights for explicit
  numeric columns; they do not impose factor bounds, neutralize exposures, or
  infer a style model
- Portfolio diversification metrics summarize generated target weights; they do
  not optimize the portfolio, infer benchmark-relative concentration, or model
  post-turnover effective holdings
- Cross-sectional signal transforms currently cover within-date winsorization, explicit numeric clipping, numeric exposure residualization, grouped de-meaning, z-score, robust z-score, and rank normalization; they do not yet cover automatic categorical one-hot residualization, factor-neutral portfolio optimization, or multi-step robust scaling stacks
- Dataset-level rolling statistics currently cover average true range, normalized average true range, Amihud illiquidity, dollar volume shock, dollar volume z-score, volume shock, relative volume, relative dollar volume, Garman-Klass volatility, Parkinson volatility, Rogers-Satchell volatility, Yang-Zhang volatility, daily-return-based realized volatility families, trailing skew/kurtosis, exact-date-aligned trailing beta/correlation versus a single benchmark, and benchmark-residualized returns; they do not yet cover richer range-based estimators, intraday volatility estimators, multi-benchmark features, or broader residualization pipelines
- Symbol metadata currently covers symbol-level listing/delisting dates only, not identifier-history workflows
- Visual outputs are static PNG/HTML artifacts, not interactive dashboards
- Feature provenance, factor definitions, transform definitions, signal pipeline metadata, and feature cache helpers are metadata/lightweight registry and file-cache layers, not a full factor DAG, CLI cache engine, invalidation service, or dataset versioning system
- Artifact tracking remains intentionally file-based rather than database-backed
