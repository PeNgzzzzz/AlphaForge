# AlphaForge

[![CI](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml/badge.svg)](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/PeNgzzzzz/AlphaForge)](LICENSE)

AlphaForge is a Python workbench for daily equity research. Build cross-sectional
signals, carry one portfolio across walk-forward windows and verify its trades
by replaying the experiment.

[Install](#installation) · [Research findings](#research-findings) · [Timing assumptions](#timing-and-evaluation-conventions) · [Results](RESULTS.md) · [Benchmark](RESULTS.md#walk-forward-training-replay-benchmark) · [CI verification](RESULTS.md#github-actions-verification)

## Quick Start

**AAPL’s rebalance starts in fold 3. Which fold pays for the last buy?**

Fold 4 pays **0.4761 basis points**. The February 27 decision belongs to fold 3.
The backtest spreads the purchase over three return periods ending March 2,
3 and 4. The last period belongs to fold 4. Both folds chose the same 20-day
momentum lookback.

After [installation](#installation), run these two commands from the repository
root. The [example](configs/alpha_vantage_us_equities_example.toml) uses local
data for four stocks and SPY. No API key is needed.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/alpha_vantage_us_equities_example.toml \
  --parameter lookback --values 5 10 20 --train-periods 40 --test-periods 6 \
  --artifact-dir artifacts/aapl_walk
./.venv/bin/alphaforge verify-run --run-dir artifacts/aapl_walk
```

1. Open `artifacts/aapl_walk/index.html` and select **Trace cross-fold trades**.
   The first three rows show AAPL. [Reconcile the last buy](RESULTS.md#tracing-a-trade-across-folds)
   with the portfolio’s **0.9957 bp** of trading costs on March 4.
2. Look for `Verification: verified` in the terminal. The second command
   reruns selection and execution, then checks the summary and all eight
   result tables. Repeating the first command replaces the example outputs.

Over the 60 test days the strategy returned **−1.06%** after costs versus
**+5.02%** for SPY. The purple markers show changes in the winning lookback.
All three switch dates had zero turnover. This small sample illustrates how
execution and accounting work.

![Strategy and SPY net asset values, excess return, relative drawdown, turnover and trading costs across ten test windows](artifacts/showcase_walk_forward_spy.png)

## Research findings

**Rolling momentum trailed both baselines.** Across 1,002 out-of-sample
trading days in 2021–2024, the strategy earned **+22.81%** after costs,
versus **+46.50%** for equal weights on the same historical Dow members
and **+40.33%** for fixed 20-day momentum. The later tests asked whether
the ranking itself worked and whether training on smaller companies helped.

| Question | Evidence | Reproduce |
| --- | --- | --- |
| Did execution timing matter? | In the [60-day example](RESULTS.md#fill-timing-and-reselection), delaying fills added 1.10 percentage points at fixed selections. Selecting again under delayed fills added 5.28 points. The order matters. | [2×2 comparison](#separate-fill-delay-from-reselection) |
| What drove the four-year gap? | The [monthly turnover budget](RESULTS.md#four-year-return-gap-attribution) reversed rolling momentum’s 7.07-point lead over the fixed rule into a 17.53-point deficit. At 5, 10, 15 and 20 holdings, both rules trailed the [median random portfolio](RESULTS.md#selection-and-concentration-risk) of the same size. | [Baselines](#run-the-frozen-four-year-study) · [Attribution](#attribute-the-four-year-return-gap) · [Random portfolios](#test-selection-at-fixed-portfolio-sizes) |
| Did stronger momentum predict better returns? | [Five-session Rank IC](RESULTS.md#momentum-signal-diagnostics) averaged −0.0046 for fixed and −0.0077 for rolling momentum. All four primary [block intervals](RESULTS.md#statistical-robustness-of-momentum) included zero, as did the four on the [2025 holdout](RESULTS.md#momentum-on-the-2025-holdout). | [Diagnostics](#diagnose-the-frozen-momentum-signals) · [Inference](#test-the-statistical-robustness-of-momentum) · [Holdout](#validate-momentum-on-the-2025-holdout) |
| Did the training pool matter? | The [S&P 500 spread](RESULTS.md#momentum-across-stock-universes) moved from +4.87 bp with Dow lookbacks to −17.38 bp after refitting. [Settling exits](RESULTS.md#exit-settlement-and-local-retraining) allowed all three size panels to complete 32 local folds each. | [S&P 500](#compare-momentum-across-stock-universes) · [Size panels](#compare-momentum-across-market-caps) · [Exits](#settle-exits-and-separate-size-from-reselection) |
| Did the size effect repeat? | Switching both panels from S&P 500 to SmallCap 600 lookbacks changed the industry-matched small-minus-large spread by +35.96 bp in 2025. The [earlier samples](RESULTS.md#size-and-reselection-in-two-earlier-years) gave +6.55 bp in 2018 and −4.16 bp in 2019. Both missed the full-coverage requirement. | [Earlier years](#repeat-the-size-interaction-on-earlier-years) · [Sources](#cross-check-historical-inputs) |
| Could missing data reverse the finding? | After [three endpoint marks](RESULTS.md#closing-prices-and-independent-returns), the original-close estimate was +1.080 bp. [157 vacant seat-days and nine missing returns](RESULTS.md#vacant-seats-and-missing-returns-together) overlapped once in 344 decisions. The wider assumptions admit either sign. Every admissible 95% interval includes zero. | [Prices](#check-closing-prices-and-returns) · [Vacancies](#attribute-historical-seat-shortfalls) · [Joint check](#cross-vacant-seats-with-missing-returns) |

The portfolio figures include costs. Signal spreads compare the strongest
and weakest fifths before costs, from the next close through five sessions
later. The [historical studies](RESULTS.md#four-year-validation) require
separate market data. The [CI replay](#cross-environment-replay-in-ci)
uses two small synthetic experiments that ship with the repository.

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

## Reference

| Task | Start here |
| --- | --- |
| Run a backtest or a parameter sweep | [CLI examples](#cli-examples) · [Example configs](#bundled-example-configs) |
| Audit a portfolio | [Daily ledgers](#export-daily-walk-forward-holdings-and-trades) · [Cross-fold trades](#trace-cross-fold-trades) · [Symbol attribution](#trace-returns-to-symbols) |
| Evaluate a signal | [Parameter stability](#check-parameter-stability) · [Fill timing](#separate-fill-delay-from-reselection) · [Costs](#stress-trading-and-borrow-costs) · [Benchmark risk](#tracking-error-and-information-ratio) |
| Test momentum across stocks | [2025 holdout](#validate-momentum-on-the-2025-holdout) · [Historical universes](#compare-momentum-across-stock-universes) · [Market cap and industry](#compare-momentum-across-market-caps) · [Exit settlement and retraining](#settle-exits-and-separate-size-from-reselection) |
| Check the interaction across years | [2018 and 2019 replay](#repeat-the-size-interaction-on-earlier-years) · [Results and coverage](RESULTS.md#size-and-reselection-in-two-earlier-years) |
| Check historical data sources | [Replay four input cases](#cross-check-historical-inputs) · [Holdings, halts and exit returns](RESULTS.md#historical-source-checks) |
| Trace three changed lookbacks | [Check closing prices and returns](#check-closing-prices-and-returns) · [MAT, missing outcomes and payments](RESULTS.md#closing-prices-and-independent-returns) |
| Trace historical vacancies | [Reproduce the vacancy study](#attribute-historical-seat-shortfalls) · [Industry matching, ranks and bounds](RESULTS.md#historical-seat-shortfalls) |
| Check both data gaps together | [Reproduce the four comparisons](#cross-vacant-seats-with-missing-returns) · [Overlap, price assumptions and joint bounds](RESULTS.md#vacant-seats-and-missing-returns-together) |
| Evaluate a rolling rule against baselines | [Frozen four-year study](#run-the-frozen-four-year-study) · [Annual results](RESULTS.md#four-year-validation) · [Return gap attribution](#attribute-the-four-year-return-gap) · [Matched random portfolios](#test-selection-at-fixed-portfolio-sizes) |
| Reproduce a result | [Archive](#archive-experiment-inputs-and-dependencies) · [Verify](#verify-a-saved-experiment) · [Compare runs](#compare-walk-forward-experiments) |

<details>
<summary>Capabilities, design choices and repository layout</summary>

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
- Optional [cash and stock settlement](#settle-exits-and-separate-size-from-reselection)
  for documented permanent exits in long-only research portfolios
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
  trade-weight caps from the same symbol's `close * volume` on the preceding portfolio date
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

</details>

## CLI examples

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

#### Trace cross-fold trades

Open `index.html#cross-fold-trades` in the [four-stock example](#quick-start)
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
decision dates and folds omits the link and table. The [worked example](RESULTS.md#tracing-a-trade-across-folds)
shows how to repeat the checks in the CSVs.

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

Training windows that need history from the first session share one replay
per candidate through the last training close. Each window scores only its
own dates and masks forward returns that mature after its cutoff. The run
keeps only dates, net returns and turnover for reuse. Daily strategies with
a bounded warm-up still replay each window from its own start. Training
holdings never carry into the test portfolio. See the
[timings and exact-result checks](RESULTS.md#walk-forward-training-replay-benchmark).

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

### Separate fill delay from reselection

**How much of the 6.38 percentage point gap comes from waiting one more
close?** With the Quick Start lookbacks fixed, the return rose by
**1.10 percentage points**. With lookbacks chosen under `next_close`, it
rose by **4.88 points**. The [four portfolios and trade example](RESULTS.md#fill-timing-and-reselection)
show why the answer depends on the training rule.

Run the [study](scripts/study_fill_timing.py) from the repository root after
[installation](#installation). Omit `--artifact-dir` for terminal output only,
or choose a new or empty directory to save the evidence.

```bash
./.venv/bin/python scripts/study_fill_timing.py --artifact-dir artifacts/fill_timing
```

The script uses the same US equities, SPY, 5/10/20-day lookbacks and
40-day training / 6-day test windows as the Quick Start. It selects by
training cumulative net return. Each **row** fixes the lookbacks chosen in
training and replays the entire portfolio twice. Each **column** fixes the
out-of-sample (OOS) execution rule and compares the two selection histories.
Each path starts from cash and carries its own positions, pending trades
and monthly turnover budget across the ten windows.

With `signal_delay = 1`, a target computed at close `t` can first earn the
return from `t` to `t+1` under `close`. This assumes execution at the same
close used to compute the signal. If the signal arrives after that close,
`next_close` first allows the return from `t+1` to `t+2`. Weekly scheduling
and trading limits still apply. Ledger dates mark the end of each interval.

| Output | What to check |
| --- | --- |
| `report.txt`, `results.csv` | The 2×2 table and four full-period summaries. |
| `effects.csv` | Four conditional differences, their interaction and the joint change. Multiply decimal `return_delta` by 100 for percentage points. |
| `training_scores.csv` | One row per training rule, fold and candidate. Check `selected` against `train_selection_score`. |
| `fold_results.csv`, `oos_daily.csv`, `oos_positions.csv`, `oos_trades.csv` | Filter by **both** `training_fill_timing` and `oos_fill_timing` before reconciling a path. |
| `metadata.json` | Base configuration and fingerprints, script hash, timing overrides, training settings and additional table counts. |

Add `--selection-metric mean_ic` as a control. IC depends on signals and
completed labels, so changing training fills should leave both rows identical.
The script also accepts `sharpe_ratio`. To use another configuration, call
[`run_fill_timing_study`](src/alphaforge/cli/walk_forward_timing.py) with the
usual walk-forward settings. The study is a standalone sensitivity analysis.
Reproduce it with the script. `verify-run` handles ordinary saved experiments.

### Run the frozen four-year study

The [protocol](configs/studies/djia_walk_forward.toml) fixes the universe
rules, windows, score, candidate order, costs and primary comparisons.
The [lock](configs/studies/djia_walk_forward.lock.json) records the SHA-256
of that file, the [membership history](data/raw/djia_memberships_2020_2024.csv),
both prepared inputs and the original upstream snapshot. The [runner](scripts/study_multiyear.py)
checks the protocol and inputs before computing any portfolio results.

After [installation](#installation), use a local copy of
[`prices.parquet` from sp500-data](https://github.com/Johnbrick123/sp500-data/releases/tag/data).
The large price files stay outside Git. From the repository root, download
only if you do not already have the snapshot.

```bash
mkdir -p artifacts/multiyear_inputs
snapshot=artifacts/multiyear_inputs/prices.parquet
test -f "$snapshot" || curl -fL --retry 2 \
  https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet \
  -o "$snapshot"
./.venv/bin/python scripts/study_multiyear.py --prices "$snapshot" --prepare-only
./.venv/bin/python scripts/study_multiyear.py --prices "$snapshot" \
  --artifact-dir artifacts/djia_multiyear
```

The first Python command validates the full date and symbol grid and
prepares `djia_daily.csv` and `spy_returns.csv` under `artifacts/multiyear_inputs/`.
The second runs all five portfolios in a new or empty output directory.
Once both CSVs exist, omit `--prices` for an offline rerun. That mode still
checks the CSVs and leaves the observed Parquet hash empty.

The [upstream release](https://github.com/Johnbrick123/sp500-data) changes
over time. A new snapshot is usable only if the prepared study inputs
still match byte for byte. The runner leaves existing CSVs untouched.
If the slice changes, recover the original snapshot or both locked CSVs.
Keep revisions in a separate study with a new identifier and lock.

Each 40-session training window selects 5-, 10- or 20-day momentum by
cumulative net return, breaking ties in that order. Test windows span six
sessions. The [baseline runner](src/alphaforge/cli/walk_forward_baselines.py)
also holds each lookback fixed for the entire test and targets equal
weights across all eligible names. All five portfolios use `next_close`,
weekly rebalancing, the same execution limits and separate inventories.
The [results](RESULTS.md#four-year-validation) cover the data sources,
membership changes, omitted tail, fees and limitations.

| Output | What to check |
| --- | --- |
| `report.txt`, `comparison.png` | Return gaps and drawdowns against the two preselected baselines. |
| `results.csv`, `yearly.csv` | All five portfolios over the full period and by calendar year. |
| `training_scores.csv`, `fold_results.csv` | Join on `fold_index` to check every candidate against its training cutoff and winner. |
| `universe.csv` | Effective membership, lagged filter date and eligibility, including former members. |
| `oos_daily.csv`, `oos_positions.csv`, `oos_trades.csv` | Filter by `portfolio` before reconciling NAV, turnover, decisions and charges. Equal weights have no lookback. |
| `metadata.json` | Protocol, lock, observed snapshot and script hashes, input and package fingerprints, environment and table counts. |

Use this script to reproduce the standalone study. The ordinary
`verify-run` command handles saved sweeps and single walk-forward runs.

### Attribute the four-year return gap

**How much did changing the lookback help?** Rolling momentum beat fixed
20-day momentum by **7.07 percentage points** with the monthly turnover
budget off. With the original monthly budget it trailed by **17.53 points**.
The [ten paths and NKE example](RESULTS.md#four-year-return-gap-attribution)
show how different holdings produced that reversal.

Use the [prepared inputs](#run-the-frozen-four-year-study) and a new or
empty output directory. The original study output directory can stay in place.

```bash
./.venv/bin/python scripts/study_return_gap.py --artifact-dir artifacts/djia_return_gap
```

Alternatively pass `--prices artifacts/multiyear_inputs/prices.parquet`
to prepare and check the same locked slice. The [runner](scripts/study_return_gap.py)
trains once under the frozen rules. It checks the original lock, 167
decisions and three daily paths against the [saved hashes](configs/studies/djia_gap_reference.json).
Any mismatch stops publication. The alternative executions never feed
back into training.

The [replay](src/alphaforge/cli/walk_forward_gap.py) crosses five portfolios
with two out-of-sample budget settings. `pool_equal` holds the eligible pool
at equal target weights. `fixed_equal` and `fixed_score` target the two
highest-ranked stocks using the fixed 20-day lookback. `rolling_equal` and
`rolling_score` use the original sequence of winning lookbacks. For each
pair, `equal` splits weight evenly between the two and `score` uses the
original score weights. `monthly` retains the 2.0 monthly turnover limit.
`off` removes only that limit. Both retain the 1.0 daily cap, costs,
weekly schedule, three-session execution and `next_close` timing.

| Output | What to check |
| --- | --- |
| `report.txt`, `return_gap.png`, `results.csv` | Net returns, turnover, effective number of holdings and budget effects. |
| `decisions.csv`, `metadata.json` | Training cutoffs, winners, fingerprints, baseline checks and out-of-sample overrides. |
| `effects.csv` | Select `period == "full"` and `component == True` for the five additive rows. Multiply decimal contributions by 100 for percentage points. |
| `symbol_effects.csv` | Sum one effect across symbols to recover its full-period value. |
| `oos_daily.csv`, `oos_positions.csv`, `oos_trades.csv` | Filter by **both** `portfolio` and `budget` to trace one continuous path. |

The [attribution](src/alphaforge/analytics/return_gap.py) uses each
portfolio's own prior net wealth. Calendar-year rows contribute to the
full gap in units of initial capital. Only rows marked `component` are
additive within a period. The remaining rows show conditional comparisons
and totals. The experiment diagnoses one historical sample.

### Test selection at fixed portfolio sizes

[Compare momentum with random stocks](RESULTS.md#selection-and-concentration-risk)
at **2, 5, 10, 15, 20 and 30 names**. The [protocol](configs/studies/djia_breadth.toml)
and [lock](configs/studies/djia_breadth.lock.json) fix the sizes, two random
controls, seed and permutations. They also link back to the earlier
[study and inputs](#run-the-frozen-four-year-study). This is a diagnostic
on that same sample. The original top-two strategy stays frozen.

Run from the repository root with the prepared price and benchmark CSVs.
Use a new or empty directory. No earlier results directory is required.

```bash
./.venv/bin/python scripts/study_breadth.py --artifact-dir artifacts/djia_breadth
```

Alternatively add `--prices artifacts/multiyear_inputs/prices.parquet` to
verify the original price slice. The [runner](scripts/study_breadth.py)
accepts no overrides for the seed, number of draws or portfolio sizes.

1. [Train once](src/alphaforge/cli/breadth_targets.py) under the original
   score weights, monthly budget and top-two rule. Reuse the same 167 winners
   and the fixed 20-day reference. Change only the out-of-sample targets.
2. For each size, compare equal-weight momentum with random names at the
   same weights. Repeat with the original capped score formula, keeping
   the exact vector of rank weights when randomizing the names.
3. [Draw without replacement](src/alphaforge/portfolio/breadth.py) from
   the lagged decision-date pool. `weekly` redraws on every scheduled
   decision. `persistent` applies one random mapping to membership slots
   throughout each draw, retaining target overlap while members stay the same.
4. [Replay each book](src/alphaforge/backtest/breadth.py) from cash with
   `next_close`, weekly trading, three-session plans, the original daily
   and monthly turnover limits and 3 bp per unit of realized turnover.
   The [workflow](src/alphaforge/cli/walk_forward_breadth.py) checks five
   original paths and two random examples against the regular daily engine.
5. [Compare compounded net returns](src/alphaforge/analytics/breadth.py),
   volatility, drawdown and realized concentration. The random distributions
   describe alternative portfolios on one price history.

| Output | What to inspect |
| --- | --- |
| `report.txt`, `breadth.png` | Matched return gaps, empirical ranks and risk across sizes. |
| `results.csv`, `yearly.csv` | Full-period statistics and calendar-year returns. Multiply `ranking_gap` and `random_gap_to_pool` by 100 for percentage points. |
| `momentum.csv`, `draws.csv` | All 24 ranked books and 2,048 draws in each of 48 comparisons. Pair controls by `draw` within one policy. |
| `targets.csv`, `oos_daily.csv` | All ranked books (`draw = -1`) and the preselected first draw (`draw = 0`) of each control. Filter by `rule`, `weighting`, `holdings` and `control`. |
| `decisions.csv`, `metadata.json` | Training cutoffs, winners, protocol and input hashes, permutation checks and engine comparisons. |

The [worked check](RESULTS.md#recheck-the-breadth-results) reconstructs
the two-stock gap and checks paired risks from the exported tables.

### Diagnose the frozen momentum signals

[How well did the ranks predict returns?](RESULTS.md#momentum-signal-diagnostics)
The [diagnostic protocol](configs/studies/djia_momentum_diagnostics.toml)
uses the [same four-year inputs](#run-the-frozen-four-year-study).
From the repository root, choose a new or empty directory.

```bash
./.venv/bin/python scripts/study_momentum_diagnostics.py \
  --artifact-dir artifacts/djia_momentum_diagnostics
```

The [runner](scripts/study_momentum_diagnostics.py) accepts the prepared
CSVs offline or `--prices artifacts/multiyear_inputs/prices.parquet`.
The [lock](configs/studies/djia_momentum_diagnostics.lock.json) links to the
original study through its [reference](configs/studies/djia_gap_reference.json).
It also pins the fixed and rolling rankings from the 207 weekly decisions.
No prior results directory is required.

1. [Recover all 167 winners](src/alphaforge/cli/breadth_targets.py) under
   the original net-return objective, execution limits and costs.
   [Check the ranks](src/alphaforge/cli/momentum_panel.py) against the weekly
   records before building outcomes. Keep all three fixed lookbacks and
   the rolling winner. Each day uses the 30 eligible names at the decision close.
2. [Measure returns](src/alphaforge/cli/momentum_diagnostics.py) over 1, 3,
   5, 10 and 20 sessions. For a score at close `t`, `delay=1` starts at
   `t+1` (`next_close`). The primary comparison uses five sessions and the
   fixed 20-day and rolling rules. `delay=0` measures the immediate response.
3. [Compute daily Spearman correlations and five equal groups](src/alphaforge/analytics/momentum_diagnostics.py).
   Compare stale scores with subsequent one-day returns and with refreshed
   scores of the same lookback. Split results by prior SPY trend and
   volatility. The original training diagnostics and portfolio rules stay frozen.

| Output | What to inspect |
| --- | --- |
| `report.txt`, `momentum_diagnostics.png` | Horizon, quintile, age, market and year comparisons. |
| `results.csv` | Filter by `rule`, `delay`, `horizon` and `sample`. Use `common` for 982 matched origins, `weekly` for the 203 scheduled origins within them, or `available` for the full history of each label. |
| `calendar.csv`, `decisions.csv`, `metadata.json` | Decision date, test date, eligibility of the date for each sample, SPY cutoff, training choices and hashes. |
| `scores.csv`, `labels.csv` | Join on `decision_date` and `symbol` after selecting a rule. Column `d1_h5` is the return from close `t+1` to `t+6`. Blank tail labels would extend past the final test close. |
| `daily.csv` | Per-date IC, group means, spreads, label bounds and rank persistence for one-day outcomes. |
| `decay.csv`, `regimes.csv`, `yearly.csv` | Age 0–20 on matched origins, plus four SPY states and test years at `delay=1`. |

Group returns are gross, overlapping observations. Multiply spreads by
10,000 for basis points. The [worked check](RESULTS.md#recheck-the-signal-diagnostics)
rebuilds the five-day diagnostics from individual scores and outcomes.

### Test the statistical robustness of momentum

[How strong is the evidence for a negative relationship?](RESULTS.md#statistical-robustness-of-momentum)
This follow-up uses the [frozen inputs](#run-the-frozen-four-year-study)
and the [same signal diagnostics](#diagnose-the-frozen-momentum-signals).
From the repository root, choose a new or empty directory.

```bash
./.venv/bin/python scripts/study_momentum_inference.py \
  --artifact-dir artifacts/djia_momentum_inference
```

The [runner](scripts/study_momentum_inference.py) uses the prepared
CSVs offline. Add `--prices artifacts/multiyear_inputs/prices.parquet`
to verify the original slice. It rebuilds the parent study and checks
eight tables against the [lock](configs/studies/djia_momentum_inference.lock.json).
It needs no previous results directory and accepts no statistical overrides.

- The [protocol](configs/studies/djia_momentum_inference.toml) fixes the
  two-sided tests, 5% threshold, seeds, block lengths and comparison family
  before resampling. The historical estimates were already known.
- [Map the earlier comparisons](src/alphaforge/cli/momentum_hypotheses.py)
  to 704 distinct tests of mean Rank IC and gross Q5−Q1. Keep the original
  four five-day estimates in the full family.
- [Resample daily observations](src/alphaforge/analytics/resampling.py)
  99,999 times with circular blocks of 40 sessions. Use 20 and 60 sessions
  for sensitivity. The separate permutation test reassigns entire stock
  histories using one mapping of the 30 eligible slots per draw.
- [Check the random streams and adjust p-values](src/alphaforge/cli/momentum_inference.py)
  across all 704 tests for each method. The main assessment uses Holm
  with 40-session blocks. Benjamini–Hochberg (BH) is exploratory.

| Output | How to read it |
| --- | --- |
| `report.txt`, `momentum_inference.png` | Primary estimates, pointwise intervals and counts before and after correction. |
| `results.csv` | Start with `primary == True`. For each test, `boot_` refers to the primary bootstrap and `perm_` to the permutation null. Spreads are decimal returns. |
| `blocks.csv` | Join to `results.csv` on `test_id` for the three block lengths. Check valid and empty draws. `support_min` and `support_max` bound all possible means on uninterrupted spans. |
| `families.csv` | Rejection counts by method before and after each correction. |
| `aliases.csv` | Maps each metric and one-based data row of the original four summary tables to a test. |
| `primary_draws.csv` | Paired bootstrap means and permutation statistics for all four primary estimates. |
| `calendar.csv`, `slots.csv`, `metadata.json` | Inspect sample membership, date-to-symbol assignments, parent checks, stream hashes and runtime. |

The [worked example](RESULTS.md#recheck-the-inference-results) reproduces
the p-values from saved draws and applies Holm and BH to the full family.

### Validate momentum on the 2025 holdout

[Compare the two periods](RESULTS.md#momentum-on-the-2025-holdout) using
the unused trading dates between the four-year study and the bundled
Alpha Vantage example. Start with the local Parquet snapshot from
[the four-year study](#run-the-frozen-four-year-study). No previous
results directory is required.

```bash
./.venv/bin/python scripts/study_momentum_holdout.py \
  --prices artifacts/multiyear_inputs/prices.parquet \
  --artifact-dir artifacts/djia_momentum_holdout
```

The [runner](scripts/study_momentum_holdout.py) checks the [protocol](configs/studies/djia_momentum_holdout.toml),
[historical DJIA roster](data/raw/djia_memberships_2025.csv),
[earlier estimates](configs/studies/djia_momentum_prior.csv) and prepared
inputs against the [pre-outcome lock](configs/studies/djia_momentum_holdout.lock.json).
The upstream file changes. A different vintage must reproduce the exact
prepared slice. Once `artifacts/holdout_inputs/` contains both verified CSVs,
omit `--prices` and choose a new or empty output directory for offline replay.
The date boundaries, universe and statistical settings have no CLI overrides.

- [Isolate the calendar](src/alphaforge/cli/momentum_holdout.py) from
  January 2 through December 5, 2025, including the first SPY close and
  40 training days. Refit on each training window using the frozen rules.
  The [replay reference](configs/studies/djia_momentum_holdout_reference.json)
  records the resulting 32 selections, weekly ranks and diagnostic table
  hashes separately from the original sample lock.
- Start with `comparison.csv`. Pair all 40 common next-close estimates by
  rule, delay, horizon and metric. Columns ending in `_prior` refer to
  2021–2024. Use `role == "primary"` for the four five-day tests.
  `negative_repeat` requires both estimates below zero.
  `negative_supported` also requires a holdout Holm p-value at most 0.05
  for the 40-session bootstrap. Spreads are decimal returns.
- Inspect `decisions.csv`, `calendar.csv`, `scores.csv`, `labels.csv` and
  `daily.csv` to trace each estimate. The four diagnostic tables are
  `diagnostics.csv`, `decay.csv`, `regimes.csv` and `yearly.csv`.
  In `aliases.csv`, source `results` points to `diagnostics.csv`.
- The [inference outputs](#test-the-statistical-robustness-of-momentum)
  retain all 544 distinct holdout tests in `results.csv`. The one-year
  sample makes each annual row identical to its matched counterpart.
  See [the independent checks](RESULTS.md#recheck-the-holdout) and
  `momentum_holdout.png` for the side-by-side comparison.

### Compare momentum across stock universes

Use the [same price snapshot](#run-the-frozen-four-year-study) to replay
the DJIA and historical S&P 500 on the same 2025 sessions. This is a
cross-universe comparison on previously studied dates. No earlier results
directory is required.

```bash
./.venv/bin/python scripts/study_sp500_momentum.py \
  --prices artifacts/multiyear_inputs/prices.parquet \
  --artifact-dir artifacts/sp500_momentum
```

The [runner](scripts/study_sp500_momentum.py) checks the
[protocol](configs/studies/sp500_momentum.toml), the
[input and simulation lock](configs/studies/sp500_momentum.lock.json)
and the [replay reference](configs/studies/sp500_momentum_reference.json).
It verifies the earlier study and the four prepared files across
`artifacts/holdout_inputs/` and `artifacts/sp500_inputs/`. A revised
snapshot must reproduce those files exactly. For offline replay, omit
`--prices` once the verified slices exist. Each run needs a new or empty
output directory. The 500-slot permutation tables use several GB of RAM
during construction.

- Read [the results and source notes](RESULTS.md#momentum-across-stock-universes)
  alongside `sp500_momentum.png`. Start with the four primary rows of
  `comparison.csv`. The columns `djia` and `sp500` are means for the two
  pools. Inference columns refer to the S&P sample. The full family of 544
  tests and its [diagnostic and inference tables](#validate-momentum-on-the-2025-holdout)
  remain available. Spreads in the CSV files are decimal returns.
- Audit the [historical membership events](data/raw/sp500_memberships_2025.csv)
  in `coverage.csv`. Membership lags one session. The
  [selection logic](src/alphaforge/cli/momentum_universe.py) keeps 500
  securities by a fixed, price-independent priority for equal quintiles.
  `panels.csv` also reports all eligible names and the result without Dow
  stocks. [Acquisition terms](data/raw/sp500_exits_2025.csv) produce
  [separate label values](src/alphaforge/data/exit_claims.py). Check
  `exit_exposure.csv` for missing start and end quotes in each cohort.
  `metadata.json` records a separate check of a backdated Lennar
  distribution. Publication stops if masking its affected early scores
  changes any training target or if Lennar could have been held.
- Compare `djia_decisions.csv`, `decisions.csv` and `candidates.csv` to
  trace the rolling choices. The [paired comparisons](src/alphaforge/cli/momentum_comparison.py)
  keep the Dow lookback path through the stock-pool changes, then refit on
  S&P stocks. `effects.csv` gives the five differences and their sum,
  each with a paired 40-session block interval. `panel_daily.csv` retains
  the 172 aligned observations for each primary metric.
- The [sampling code](src/alphaforge/analytics/universe_controls.py)
  uses one set of persistent priorities across panels and rules. The
  [historical SPY ranks](data/raw/spy_size_ranks_20241231.csv) enter only
  the size controls. Inspect `control_draws.csv` for the 2,048 path means
  per rule and control. [Recheck the paired estimates](RESULTS.md#recheck-the-cross-universe-comparison)
  from these outputs.

### Compare momentum across market caps

[Read the evidence](RESULTS.md#momentum-across-market-caps) or open the
[paired estimates](artifacts/showcase_cap_momentum.png). The
[study](scripts/study_cap_momentum.py) reuses the 2025 dates, trading
rules and inference settings from the [S&P 500 replay](#compare-momentum-across-stock-universes).
It adds historical [MidCap 400](data/raw/sp400_memberships_2025.csv) and
[SmallCap 600](data/raw/sp600_memberships_2025.csv) rosters. The
[protocol](configs/studies/cap_momentum.toml) specifies the direction,
sample, industry quotas and stability criterion before evaluating the new signals.

For a first run, obtain the [parent price snapshot](#run-the-frozen-four-year-study)
and the [pinned US stock price file](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/tree/27903a4981c9b3d7d339b186f0a5e051a14ad4b1/data/US).
The latter supplies only the [listed exceptions](data/raw/sp1000_supplements_2025.csv).
The commands below assume the parent snapshot is in place. The
[preparation script](scripts/prepare_cap_inputs.py) can build its slices
directly. No prior results directory is required.

```bash
mkdir -p artifacts/cap_inputs
alternate=artifacts/cap_inputs/stock_prices.parquet
test -f "$alternate" || curl -fL --retry 3 \
  https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/resolve/27903a4981c9b3d7d339b186f0a5e051a14ad4b1/data/US/stock_prices.parquet \
  -o "$alternate"
./.venv/bin/python scripts/prepare_cap_inputs.py \
  --prices artifacts/multiyear_inputs/prices.parquet \
  --fetch --supplement "$alternate"
./.venv/bin/python scripts/study_cap_momentum.py \
  --artifact-dir artifacts/cap_momentum
```

Only `--fetch` enables the batched [DoltHub](https://www.dolthub.com/repositories/post-no-preference/stocks)
queries through `curl`. They can take tens of minutes. Keep the four
verified CSV slices in `artifacts/cap_inputs/raw/` locally because public
archives can change or expire. With those and the prepared parent inputs
in place, run the preparation script without arguments to rebuild offline.
The [input lock](configs/studies/cap_momentum.lock.json) checks the
slices and derived files. The [replay reference](configs/studies/cap_momentum_reference.json)
checks scores, decisions and paired results. Each study run needs a new
or empty directory and several GB of RAM. Price archives and full runs
stay outside Git.

- Start with `contrasts.csv` and `stability.csv`. Every difference is the
  smaller group's estimate minus the larger group's estimate. The 36
  comparisons share one Holm correction at the primary 40-session block
  length. `paired_blocks.csv` includes 20 and 60 sessions as sensitivity checks.
- `results.csv` keeps three separate 544-test families. Read
  `rolling_source` with `index_name`. All full-period rolling series in
  this run [carry over](src/alphaforge/cli/momentum_cap.py) the S&P 500
  lookback and rank each group's own stocks. CSV spreads are decimal
  returns, before trading costs.
- [Local training](src/alphaforge/cli/cap_training.py) hits missing
  prices at the exits of X and TGI. Only 13 of 32 MidCap folds and 17
  SmallCap folds have full local comparisons. `local_decisions.csv`
  and `candidates.csv` retain those prefixes. `training_audit.csv`
  records the first failure per candidate. `decisions.csv` shows the
  path actually used in the full series. Missing local refits stay
  unavailable in this original run. The [settlement study](#settle-exits-and-separate-size-from-reselection)
  completes the interrupted folds in a separate directory.
- Audit [opening disclosures](data/raw/sp1500_classification_20241231.csv),
  `classifications.csv`, `industry_counts.csv` and the
  [matching logic](src/alphaforge/analytics/cap_controls.py).
  `panel_daily.csv` contains one mean per date, rule, metric and panel.
  `control_draws.csv` keeps the 2,048 individual path means per sampled
  panel. These paths share trading dates.
- Follow corporate actions through [quote conventions](configs/studies/cap_prices.toml),
  [cash corrections](data/raw/sp1000_cash_2025.csv),
  [exit terms](data/raw/sp1000_exits_2025.csv), `input_audit.csv`,
  `coverage.csv` and `exit_exposure.csv`. Acquisition values enter only
  the forward labels. [Recheck the comparisons](RESULTS.md#recheck-the-size-comparison)
  from the output files.

### Settle exits and separate size from reselection

[Results and checks](RESULTS.md#exit-settlement-and-local-retraining) ·
[Paired estimates](artifacts/showcase_cap_settlement.png) ·
[Protocol](configs/studies/cap_settlement.toml) ·
[Replay reference](configs/studies/cap_settlement_reference.json)

The [settlement study](scripts/study_cap_settlement.py) completes all
32 local training folds in each of the MidCap 400 and SmallCap 600.
It reruns the [original comparison](#compare-momentum-across-market-caps)
from the same inputs and verifies its 13 and 17 complete local folds,
all forward labels and all 36 paired tests. Keep the four raw CSVs in
`artifacts/cap_inputs/raw/` for dollar prices. With the prepared parent
inputs, both commands run offline. Use a fresh output directory.

```bash
./.venv/bin/python scripts/prepare_cap_inputs.py
./.venv/bin/python scripts/study_cap_settlement.py \
  --artifact-dir artifacts/cap_settlement
```

**Accounting.** The Python backtest, order and position-ledger APIs
accept an optional `settlements` DataFrame for long-only books. Supply
`raw_close` in original dollars alongside the return series, plus
[terms](data/raw/sp1000_exits_2025.csv) with one row per exiting
`symbol`, `first_unquoted`, `cash`, `shares` and `successor` (blank for
cash only). The portfolio calendar must cover the event. An index
removal alone triggers no settlement. Without terms the original price
requirements still apply.

On the first unquoted session, keep only trades already due at the
last real close. [Settle](src/alphaforge/backtest/settlements.py)
the resulting position, including any nonzero residual. Cancel the old
symbol's pending plan and count later nonzero signals that can no longer
fill. The conversion consumes no turnover. Any subsequent sale of
delivered shares uses the usual execution limits and costs. The
[training replay](src/alphaforge/cli/settled_training.py) adds outside
successor quotes only after computing targets. Diagnostic marks stay
in the label layer.

**Read the run.** Start with `report.txt` and `cap_settlement.png`.

- `terms.csv` shows dollars and settlement ratios. `settlements.csv`
  includes zero-exposure events. `inventory.csv` keeps active rows and
  event rows. `training_daily.csv` covers the six local candidate paths.
  `parent_training_audit.csv` describes the earlier interruptions.
- `fold_comparison.csv`, `candidates.csv` and `decisions.csv` show the
  lookback choices and scores. In `results.csv`, `rolling_source`
  equals the evaluated index. Each index retains a 544-test family.
  The pools choose independently. Neighboring 40-session windows overlap
  by 34 sessions.
- In `panel_daily.csv`, `rolling`, `sp400` and `sp600` apply one index's
  chosen lookback to every panel on a given date. `fixed_20` stays fixed.
  `matrix.csv` crosses each matched evaluation pool with each training
  pool. `attribution_daily.csv` and `attribution.csv` separate the
  common-path gap from reselection and show both orders of change.
- `contrasts.csv` contains 54 new paired tests at the primary 40-session
  block length. `paired_blocks.csv` adds the 20- and 60-session checks.
  `stability.csv` evaluates the two additional shared paths. The
  `parent_` comparison tables retain the earlier 36-test family. Spreads
  in CSVs are gross decimal returns. The report and chart use basis points.

### Repeat the size interaction on earlier years

[Evidence and limitations](RESULTS.md#size-and-reselection-in-two-earlier-years) ·
[Chart](artifacts/showcase_cap_replication.png) ·
[Study rules](configs/studies/cap_replication.toml) ·
[Missing data rules](configs/studies/cap_replication_support.toml) ·
[Input lock](configs/studies/cap_replication.lock.json)

The [runner](scripts/study_cap_replication.py) rebuilds the S&P 500,
MidCap 400 and SmallCap 600 panels in **2018 and 2019**. Each pool
starts fresh each year and selects 32 lookbacks from the same three
candidates. The joint estimate gives each year half the weight. The
[2025 comparison](configs/studies/cap_replication_discovery.csv) is
checked against its previous digest and kept out of the estimate.

**Data.** The [input specification](configs/studies/cap_replication_inputs.toml)
lists versions, SHA-256 digests and the two chart URLs. Under the
applicable provider terms, place the following files in
`artifacts/cap_replication_inputs/archives/` or another local directory.
The repository includes the [historical transcriptions](data/raw/cap_replication/).
The raw quote files and their projections stay local.

| Local name | Source |
| --- | --- |
| `daily.zip` | [Historical daily security file, version 1](https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24/versions/1) |
| `alternate.zip` | [Stock Market Dataset, version 2](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset/versions/2) for SNCR and SMCI |
| `MDXG.json` and `TTSH.json` | Yahoo Finance daily chart replies for the exact `MDXG` and `TTS` windows in the input specification |

The [preparation step](scripts/prepare_cap_replication.py) streams the
daily archive, retains supplemental overlaps and verifies both
projected files. Skip it when both locked projections already exist.
Neither command downloads data. Use a new or empty result directory.

```bash
./.venv/bin/python scripts/prepare_cap_replication.py \
  --archives artifacts/cap_replication_inputs/archives
./.venv/bin/python scripts/study_cap_replication.py \
  --artifact-dir artifacts/cap_replication
```

**Read the run.** Begin with `report.txt` and `support.csv`. Both
years had vacancies. This prevents a formal full-seat replication.
The runner inherits the DJIA study settings. The market and SPY
series come from this study's `market.csv`, and the opening roster
and changes come from `data/raw/cap_replication/`. No DJIA price
cache is needed.
The auxiliary analysis preserves every decision, ranks only names with
observable endpoints in the evaluation step and reports every omission.
No missing price is filled. Revisions that change input or
[output digests](configs/studies/cap_replication_reference.json) stop the replay.

- `coverage.csv`, `gap_checks.csv`, `missing_endpoints.csv` and
  `sensitivity.csv` distinguish eligibility, trading exposure and
  missing labels. `evaluation.csv` retains the original seated rows.
- `event_coverage.csv` links each exit to the training and labeling
  counts. `terms.csv`, `settlements.csv`, `inventory.csv` and
  `training_daily.csv` let you reconcile the accounting. The explicit
  `close_only=True` mode requires a positive return index in `close`
  and traded dollars in `raw_close`. It rejects volume participation.
  The default path still requires OHLCV.
- `fold_comparison.csv` and `candidates.csv` show all choices and net
  scores. `matrix.csv` and `attribution.csv` cross the three training
  pools with three industry-matched evaluation pools.
- `results.csv` shows the six interactions. `replication.csv` separates
  direction, statistical support and data availability. For the complete
  54-test family use `contrasts.csv` and `paired_blocks.csv`. The
  `parent_` tables retain the separate 36 controls. CSV spreads are
  decimal returns. The chart uses basis points.

### Cross-check historical inputs

[Results and source notes](RESULTS.md#historical-source-checks) ·
[Chart](artifacts/showcase_cap_source_check.png) ·
[Rules](configs/studies/cap_source_check.toml) ·
[Input lock](configs/studies/cap_source_check.lock.json) ·
[Replay reference](configs/studies/cap_source_check_reference.json)

The [source check](scripts/study_cap_source_check.py) uses the same
2018 and 2019 sample. It pairs two choices of daily close with two
choices of evaluation endpoints. Every case uses the original rules
for training, industry matching and inference. The 2025 result stays
outside the comparison.

**The two-year size-by-reselection estimate changes sign.** The
original +1.1911 bp becomes −1.9700 bp with alternate eligible
closes and −2.0812 bp with three OTC marks added as well. Only
three of 192 lookback choices change. The annual signs disagree
in every case and every joint interval includes zero.

Start with the two local price projections from the
[earlier-years replay](#repeat-the-size-interaction-on-earlier-years).
The repository supplies the [dated evidence](data/raw/cap_source_check/).
If the alternate `artifacts/cap_source_check_inputs/quotes.csv` is
absent, the first command below reads the pinned
[DoltHub daily archive](https://www.dolthub.com/repositories/post-no-preference/stocks).
It makes up to 792 requests and can take a long time. Rerun the command
after an interruption to reuse completed queries from
`artifacts/cap_source_check_inputs/evidence/responses/`. For an offline rebuild
replace `--download` with `--responses PATH` to read the same raw JSON
replies. Skip preparation if the locked CSV is already present.

```bash
./.venv/bin/python scripts/prepare_cap_source_check.py --download
./.venv/bin/python scripts/study_cap_source_check.py \
  --artifact-dir artifacts/cap_source_check
```

Use a new or empty destination. The study runs offline and checks the
original 31 table digests before publishing the comparison. Start with
`report.txt`, `results.csv` and `support.csv`. Prices and returns in
the CSVs use dollars and decimal returns respectively. The chart uses bp.

| Question | Where to check |
| --- | --- |
| Did another manager hold the same shares on that date? | `memberships.csv`, `membership_differences.csv`, `change_checks.csv`, `later_checks.csv`, `seat_exposure.csv` |
| Which closes changed and did any training window choose a different lookback? | `price_counts.csv`, `price_changes.csv`, `price_exclusions.csv`, `prior_copies.csv`, `decisions.csv` |
| What traded, what could be valued and what stayed missing? | `gap_evidence.csv`, `events.csv`, `event_legs.csv`, `exit_exposure.csv`, `fund_marks.csv`, `restored_endpoints.csv`, `fixed_ranks.csv` |
| Did the conclusion change? | `daily.csv`, `paired_blocks.csv`, `parent_paired_blocks.csv`, `replication.csv`, `digests.csv` |

To inspect raw sources separately, save each file listed in
[reports.csv](data/raw/cap_source_check/reports.csv) under `sec/` in
the evidence directory and the files in
[evidence.csv](data/raw/cap_source_check/evidence.csv) at their listed
relative paths. The optional [verifier](scripts/verify_cap_sources.py)
checks the archived bytes, holding locators and amounts, settlement
fields, reported volumes, fund valuations and trading halts.
The [filing example](RESULTS.md#historical-members-and-disclosure-timing)
uses its verified positions to check share units and prices for
all 20,044 shared holdings.
Issuer mappings and [transaction terms](data/raw/cap_source_check/contracts.csv)
still require document review.

```bash
./.venv/bin/python scripts/verify_cap_sources.py \
  --evidence-dir artifacts/cap_source_check_inputs/evidence
```

Later filings never determine a seat. The close comparison retains
the original adjustment factors. Only three verified same-share OTC
endpoints enter the retrospective sensitivity. Neither year passes
the original full-seat requirement.

**Trace the three changed choices.** Run the baseline study above
as well as the four cases. This [post-run audit](scripts/verify_cap_paths.py)
rebuilds the alternate training books and checks them against the
original comparison digests. It uses the already measured 20-session
spreads to split each date's change into switching lookbacks at
original prices, then repricing with those choices. See the
[accounting details](RESULTS.md#why-the-joint-estimate-crosses-zero).

```bash
./.venv/bin/python scripts/verify_cap_paths.py \
  --baseline-dir artifacts/cap_replication \
  --study-dir artifacts/cap_source_check \
  --artifact-dir artifacts/cap_source_paths
```

`results.csv` pairs each decision with its test close. Compare
`candidates.csv`, `training_daily.csv`, `inventory.csv` and `calendar.csv`
with the same files in `artifacts/cap_replication/`. A useful place
to start is the 500's 20-session candidate on February 14 and 19, 2019.

**Optional trade audit.** After the replay, [check intraday evidence](scripts/verify_cap_prints.py)
without feeding it into any case. Place the 24 original monthly
`FNYXshYYYYMM.zip` files under the archive directory below. The
[separate reference](configs/studies/cap_source_check_prints.json)
lists their FINRA URL pattern and hashes, plus 17 dated closing-price
lookups. These archives contain about 2 GB of compressed short-sale
reports. Keep them local.

```bash
./.venv/bin/python scripts/verify_cap_prints.py \
  --study-dir artifacts/cap_source_check \
  --archives artifacts/cap_source_check_inputs/evidence/prints \
  --artifact-dir artifacts/cap_source_prints
```

### Check closing prices and returns

[Findings](RESULTS.md#closing-prices-and-independent-returns) ·
[Chart](artifacts/showcase_cap_official.png) ·
[30 estimates](artifacts/showcase_cap_official.csv) ·
[Protocol](configs/studies/cap_official.toml) ·
[Additional checks](configs/studies/cap_official_checks.toml)

On February 14, 2019, the alternate archive repeats the previous
close for HBI and MAT. Restoring MAT alone to $16.91 reverses all
three S&P 500 lookback changes. Restoring HBI alone leaves all three
in place. The [CTA archive](https://www.ctaplan.com/files) supports
$18.71 for HBI. [Nasdaq's MAT history](https://www.nasdaq.com/market-activity/stocks/mat/historical?page=20&rows_per_page=100&timeline=y10)
shows $17.07 on February 13 and $16.91 on February 14 under
`Close/Last`. The [market-specific NOCP](https://www.nasdaq.com/market-activity/stocks/mat/historical-nocp)
for that date remains unverified.

**Restoring MAT changes the joint estimate from −2.0812 to +1.0845 bp.**
All ten replays remain positive in 2018 and negative in 2019. All
joint intervals include zero. Independent adjusted prices cover
both signal paths and the five-day holding period for 469,115 of
515,382 direct observations. The nine unsupported returns and
224 vacant seat-days remain open. Issuer filings support the
gross terms of all nine cash deals held in training.
[Holder reports](RESULTS.md#what-did-holders-report) give a more
qualified picture. Three WAGE tax lots show $51.35 per share,
while a separate account reports about $50.32. The simulated
account's net receipts and payment dates remain unknown.
In the separate account's 2019 report all 21 reviewed cash
actions have differences between consideration and the sum of
book value and disposal gain that exceed whole-dollar rounding.
A separate 2% reduction in all 2019 cash-only merger prices changed
none of the 192 choices. The joint estimate moved from +1.1856
to +1.1780 bp. One secondary Holm decision crossed 5%.

Start with the price projections and four-case
[source check](#cross-check-historical-inputs) above. Keep
`prior_copies.csv`, `events.csv` and `digests.csv` together in the
original output directory or pass its path via `--source-dir`.
The first command reads the same local `alternate.zip` as the
[earlier-years replay](#repeat-the-size-interaction-on-earlier-years).
It also accepts `--archive PATH`. The second command needs a new or
empty directory and reruns the historical training and inference.

```bash
./.venv/bin/python scripts/prepare_cap_official.py
./.venv/bin/python scripts/study_cap_official.py --artifact-dir artifacts/cap_official
./.venv/bin/python scripts/study_cap_official.py --artifact-dir artifacts/cap_official --verify-only
```

The last command checks the existing CSV tables against the
[replay reference](configs/studies/cap_official_reference.json)
without retraining. Follow the change from `trace.csv` through
`carry.csv`, `decisions.csv` and `fold_effects.csv`. Compare
`missing_endpoints.csv` with `sensitivity.csv` and the per-share
disclosures in `exits.csv` with the simulated deliveries in
`settlements.csv`.

To check the underlying signals and five-day returns, keep the
same input caches and use the [calendar-based verifier](scripts/verify_cap_returns.py).
It uses the saved choices, rebuilds all ten evaluation tables
without retraining and checks each against its recorded digest.
It compares the [three transcribed Nasdaq rows](data/raw/cap_official_nasdaq.csv)
with MAT's original 20-day endpoints, prior close and archived
vendor observations. The transcription is a post-replay check.
It also prints coverage by year and size tier, requiring every
daily adjustment inside the relevant windows. It reconstructs
the observed ranks and checks the signed contributions against all
344 daily interactions before grouping by coverage. It also compares
[77 disposition rows](data/raw/cap_official_holders.csv) against the
cash terms and measures the 2019 differences at those ranks. It checks
[nine stock deliveries](data/raw/cap_official_deliveries.csv)
separately, flagging pooled lots and date conflicts. Use the same
`--source-dir` as the replay if you moved the four-case tables.
The verifier also [bounds the joint intervals and raw p-values](RESULTS.md#nine-outcomes-that-stay-missing)
using the original ranks and bootstrap draws. Leaving all nine
returns free within the frozen −100% to +100% range preserves
zero inside every joint interval. This check leaves the vacant
seats unresolved.

```bash
./.venv/bin/python scripts/verify_cap_returns.py --artifact-dir artifacts/cap_official
```

**Optional source verification.** The [evidence manifest](configs/studies/cap_official_evidence.json)
lists the URL prefix, original file names and hashes for 117 public
CTA daily files and eight [SEC insider transaction archives](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets).
The [archive checker](scripts/fetch_cap_official.py) defaults to
`artifacts/cap_official_inputs/evidence/`. Its first command
lists missing originals with their URLs and exits unsuccessfully
if the set is incomplete. The second explicitly enables downloads.
The default scope is 125 files (2.50 GB). Add `--supplemental`
for 20 additional CTA files, two MIDAS archives and seven holder
reports, bringing the total to 154 files (3.31 GB).

```bash
./.venv/bin/python scripts/fetch_cap_official.py
./.venv/bin/python scripts/fetch_cap_official.py --supplemental --download
```

Completed files are reusable. Each response must match its SHA-256
before installation. A changed local file stops the check without
being replaced. If a host blocks a request or revises a report,
keep that source unresolved until the matching edition is available.
For [SEC fair access](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data),
an optional local `ALPHAFORGE_SEC_USER_AGENT` value can identify
the requester. It applies only to direct requests to `www.sec.gov`.
Keep downloaded originals and any contact details local.

The verifier uses the original
`daily.zip` to identify historical listing venues and rebuilds
the dated price checks. It matches Form 4 transactions and linked
notes to the [transcriptions](data/raw/cap_official/). Reading a
contract, determining the applicable election and interpreting
payment disclosures still require review.

```bash
./.venv/bin/python scripts/verify_cap_official.py
```

To check the [activity around the nine gaps](data/raw/cap_official_activity.csv),
place the two [SEC MIDAS exchange archives](https://www.sec.gov/data-research/sec-markets-data/market-structure-data-security-exchange)
for 2018 Q1 and 2019 Q4 in the same evidence directory and add
`--activity` to the command above. Use the by-exchange files in
the [follow-up manifest](configs/studies/cap_official_claims.json).
An absent venue row stays blank. A zero trade count can coexist
with a positive order volume.

For a separate check on the exact PDF editions, place the seven
files under `holder_reports` in the same directory, using the names
in the [manifest](configs/studies/cap_official_claims.json). Add
`--holder-reports` to `verify_cap_official.py`. This checks the
document and CSV hashes. The table headings, security identities
and treatment of each disposition were reviewed manually. The
return verifier uses the small transcriptions without the PDFs.

```bash
./.venv/bin/python scripts/verify_cap_official.py --activity --holder-reports
```

**Contract endpoints.** The return verifier checks the [28 closing
filings](data/raw/cap_official_claims.csv) transcribed for the union
of held exits and nonzero contract exposures in `total`.
The optional `--claims` export keeps all 449 contract observations
from `total`, including zero coefficients.
Choose a new file outside the replay directory. To compare the
nonzero exposures with listing prices, add the 20 daily files in
the [follow-up list](configs/studies/cap_official_claims.json) to the
same CTA directory. Omit `--claim-prices` to skip that comparison.
Where CTA lacks a Nasdaq leg, the verifier uses [secondary prices](data/raw/cap_official_secondary.csv)
for the target and archived Yahoo closes for the delivered shares.
These comparisons appear only in `secondary_*` columns. They preserve
the blank CTA fields and never enter the study. [Interpreting the export](RESULTS.md#which-settlements-matter-to-the-measured-interaction)
explains how to distinguish absent exchange corroboration from a
missing study return.

```bash
./.venv/bin/python scripts/verify_cap_returns.py \
  --artifact-dir artifacts/cap_official \
  --claims artifacts/cap_official_claims.csv \
  --claim-prices artifacts/cap_official_inputs/evidence
```

**Offline regression tests.** To check the study logic, published
results and small extracts without any downloaded archive, run

```bash
./.venv/bin/python -m pytest -q -W error \
  tests/test_cap_returns.py tests/test_cap_payments.py \
  tests/test_verify_cap_official.py tests/test_study_cap_official.py \
  tests/test_study_cap_replication.py tests/test_verify_cap_returns.py \
  tests/test_verify_cap_holders.py tests/test_fetch_cap_official.py
```

### Attribute historical seat shortfalls

[Findings](RESULTS.md#historical-seat-shortfalls) ·
[Chart](artifacts/showcase_cap_vacancies.png) ·
[Blocked members](artifacts/showcase_cap_vacancy_ledger.csv) ·
[105 dates](artifacts/showcase_cap_vacancy_days.csv) ·
[404 subsets](artifacts/showcase_cap_vacancy_subsets.csv) ·
[30 estimates](artifacts/showcase_cap_vacancies.csv) ·
[Protocol](configs/studies/cap_vacancies.toml)

**The 157 vacancies occur on 105 of 344 common decision dates.**
On short pool-days, 181 lagged members fail the price-history rule.
The historical lists have 24 more securities than the seat limits on
those dates. Subtracting that excess gives 127 mid-cap and 30 small-cap
vacant seat-days. The ledger keeps all candidates. Filter `common` and
`allocated` to see one allocation under the existing priority order.

Under that ordering, hypothetical additions change industry quotas
on 11 dates. Only 13 dates can move the main interaction at the original
lookbacks. The original-price estimate is +1.080 bp. Across all daily
subsets, using observable contract or security values for missing
members gives a range of +0.665 to +1.670 bp. Allowing returns between
−100% and +100% instead gives −8.284 to +10.621 bp. Mid caps account
for ten of the eleven quota changes. Varying just the 30 small-cap
vacancies gives 99.58% of the wider range's width. These are sensitivity
bounds. The wider assumptions allow either sign, while the paired
tests still give no evidence of a stable interaction. The original
full-seat and return-coverage requirements still fail.

**Reproduce the checks.** The small evidence extracts and four linked
CSVs support offline tests without any market downloads. The
[worked examples](RESULTS.md#historical-seat-shortfalls) recover the
effect by pool, by member and by decision from these files.

```bash
./.venv/bin/python -m pytest -q -W error \
  tests/test_cap_vacancies.py tests/test_study_cap_vacancies.py \
  tests/test_verify_cap_vacancies.py tests/test_study_cap_replication.py
```

The full replay uses the files prepared for the
[earlier years](#repeat-the-size-interaction-on-earlier-years),
[source comparison](#cross-check-historical-inputs) and
[closing-price checks](#check-closing-prices-and-returns).
Keep their input caches, including `market.csv`, `quotes.csv` and
`vendor.csv`, and the `cap_source_check` and `cap_official` bundles.
The command checks the parent tables before training. Use a new or
empty output directory. The second command checks the 22 saved CSVs
against the [result hashes](configs/studies/cap_vacancies_reference.json)
without loading the large caches or rerunning training.

```bash
./.venv/bin/python scripts/study_cap_vacancies.py --artifact-dir artifacts/cap_vacancies
./.venv/bin/python scripts/study_cap_vacancies.py --artifact-dir artifacts/cap_vacancies --verify-only
```

**Optional source check.** The [evidence manifest](configs/studies/cap_vacancies_evidence.json)
pins six extracts separately from the [study lock](configs/studies/cap_vacancies.lock.json).
The command below checks the linked rows of 94 S&P announcements,
18 Nasdaq alerts, 52 CTA files and 137 FINRA files.
It reads `artifacts/cap_vacancies_inputs/` and reuses matching CTA files
in `artifacts/cap_official_inputs/evidence/`. Append `--download` to
fetch missing public files. Original files are not bundled. A missing
or revised source can prevent this optional check. The Nasdaq check
reads the last trading date when listed and distinguishes anticipated
from published suspension dates. Narrative statements in issuer and
clearing notices still require manual review.

```bash
./.venv/bin/python scripts/verify_cap_vacancies.py
```

### Cross vacant seats with missing returns

[Findings](RESULTS.md#vacant-seats-and-missing-returns-together) ·
[Frozen rules](configs/studies/cap_joint_gaps.toml) ·
[Chart](artifacts/showcase_cap_joint_gaps.png) ·
[Estimates](artifacts/showcase_cap_joint_gaps.csv) ·
[344 decisions](artifacts/showcase_cap_joint_days.csv) ·
[Missing returns](artifacts/showcase_cap_joint_endpoints.csv) ·
[Shared decision](artifacts/showcase_cap_joint_overlap.csv)

The four comparisons retain the same dates, ten price histories and
original training choices. They change which securities enter the
evaluation. On October 28, 2019, the missing AMAG return coincides
with a SmallCap 600 vacancy. The study rematches and reranks the stocks
for each admission subset on that date. The missing return is shared
across both lookbacks and all 2,048 draws.

With the original closes and observable values for hypothetical
additions, the joint estimate ranges from **+0.181 to +2.142 bp**.
Allowing the additions to return anywhere from −100% to +100% widens
it to **−8.767 to +11.093 bp**. The nine missing incumbent returns can
vary from −100% to +100% in either case. These are conditional
sensitivity bounds. No new price enters a signal, trade or settlement.

Under the wider assumptions, the 40-session bootstrap still gives a
raw p-value of at least **0.13647** for the joint test across all ten
price histories. The evidence for a stable interaction between size
and parameter selection remains insufficient.

Run the offline regressions from the repository root with the installed
development dependencies. They use the small published tables and
include a direct sorting check against the paired rank calculation.

```bash
./.venv/bin/python -m pytest -q -W error \
  tests/test_joint_gaps.py tests/test_study_cap_joint_gaps.py
```

For a full replay, keep the inputs and completed bundles from the
[seat study](#attribute-historical-seat-shortfalls), including
`cap_vacancies`, `cap_official` and `cap_source_check` under `artifacts/`.
The command verifies both parent result sets, reconstructs every
original evaluation, and recomputes matches on the nine affected
return dates. Use a new or empty output directory. The second command
checks all seven saved CSV tables without opening market caches.

```bash
./.venv/bin/python scripts/study_cap_joint_gaps.py --artifact-dir artifacts/cap_joint_gaps
./.venv/bin/python scripts/study_cap_joint_gaps.py --artifact-dir artifacts/cap_joint_gaps --verify-only
```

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

- **Portfolio dates.** The daily engine counts `signal_delay` and the extra
  period for `next_close` on the sorted union of input dates. Each target comes
  from the matching symbol on that exact decision date. By default a nonzero delayed target
  needs quotes at both ends of the return interval, including for target-return
  diagnostics on skipped rebalance dates. A missing quote for a holding or a
  pending plan also stops the run. After a gap in a flat name, the first new
  quote has no one-period return. An entire date absent from the panel is
  invisible to this engine.
- **Documented exits.** With [explicit settlement terms](#settle-exits-and-separate-size-from-reselection)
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
  Nonpositive or nonfinite gross growth stops the run.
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
  Diagnostics can still read these labels. Callers must verify the availability
  of other custom columns, including renamed external data.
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

The dataset divides each available fundamental by the same day's as-traded
close to produce `valuation_<metric>_to_price`. Supply per-share metrics in
the same units as that price. The release becomes usable on the next session.

With `data.price_adjustment = "split_adjusted"`, the panel provides three
price series for different calculations.

| Columns | Meaning and use |
| --- | --- |
| `raw_close`, `raw_volume` | As-traded units for universe thresholds, average volume, participation caps, market cap and valuation. A later 2-for-1 split leaves a prior $100 close above a $75 threshold. |
| `return_close` | Value of one share held since the symbol's first observation, including splits effective through each date. Returns, forward labels and the three built-in price signals use this series. A later split cannot change a historical tie through rounding. |
| `open`, `high`, `low`, `close`, `volume` | Backward-adjusted OHLCV. These levels and the two adjustment factors depend on future splits. Use the as-traded fields for custom historical level comparisons. |

Rebuild older adjusted panels from raw OHLCV and corporate actions to include
all three series. Passing an adjusted panel through the adjustment step again
raises a validation error.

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

With `dataset.include_market_cap = true`, the share count becomes active on
the first session on or after `effective_date`. Market cap equals the
as-traded close times that effective share count. Missing pre-effective rows
remain missing. The reference file must supply changes in shares outstanding
on the correct dates. The engine does not infer share counts from splits.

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

The full suite runs from a clean checkout without downloading market data.
The DJIA tests bind their synthetic inputs to the four-year study settings
before validating paths. Running the [historical study](#run-the-frozen-four-year-study)
itself still requires the frozen DJIA and SPY inputs.

Run the full suite from the project root with the same warning policy as CI.

```bash
./.venv/bin/python -m pytest -q -W error
```

See the [recorded GitHub Actions results](RESULTS.md#github-actions-verification)
for the Ubuntu matrix and Ubuntu-to-macOS replay. To check a new run,
[download and audit its evidence](#audit-a-completed-pr-run) from
[CI workflow runs](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml).

### pandas compatibility in CI

For branch protection, require the stable GitHub Actions check named
`required-checks`. It requires the full Python and pandas matrix, experiment export
and all [replay jobs](#cross-environment-replay-in-ci) to succeed. A failed,
skipped or cancelled prerequisite fails the aggregate check.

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

To reproduce the [NumPy 2.5.5 regression](RESULTS.md#numpy-255-compatibility),
use Python 3.13 and append `"numpy==2.5.5"` to the installation command
that uses `"$PANDAS_SPEC"`. Run once with `pandas==2.3.3` and once with
`pandas==3.0.2` in separate environments. The CI matrix keeps NumPy
floating on each supported Python version.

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

### Audit a completed PR run

Use a checkout of the PR head, `jq` and an authenticated GitHub CLI with
Actions read access. Set `run_id` to the number at the end of the run URL.
The producer ZIP expires after one day and the five report ZIPs after
seven. Save the raw files and API responses together before they expire.

```bash
(
set -euo pipefail
api=repos/PeNgzzzzz/AlphaForge/actions
mkdir -p artifacts/github_actions
out="$(mktemp -d "artifacts/github_actions/${run_id:?Set run_id to the Actions run ID}.XXXXXX")"
echo "$out"
gh api "$api/runs/$run_id" > "$out/run.json"
gh api "$api/runs/$run_id/jobs?per_page=100" > "$out/jobs.json"
gh api "$api/runs/$run_id/artifacts?per_page=100" > "$out/artifacts.json"
attempt="$(jq -r .run_attempt "$out/run.json")"
jq -r --arg suffix "-$attempt" '.artifacts[] | select(.name | endswith($suffix)) | .id' \
  "$out/artifacts.json" | while read -r id; do
    gh api "$api/artifacts/$id/zip" > "$out/$id.zip"
done
./.venv/bin/python scripts/audit_ci_run.py "$out" --run-id "$run_id" --head "$(git rev-parse HEAD)"
)
```

The last command works offline with Python 3.10 or later. The
[auditor](scripts/audit_ci_run.py) reads the archives without running saved
code. It checks all 15 job names and outcomes and binds each ZIP to the run,
PR head and GitHub SHA-256 digest. It requires one complete attempt.
Use **Re-run all jobs** if a partial rerun has mixed results from different
attempts.

Expect four `verified` reports and 18 controlled `mismatch` reports. All
22 must match the producer's inputs and results. The 99 table checks use
`rtol=1e-9` and `atol=1e-12`. Read the individual Actions logs for test
counts and installed versions. The [historical CSV checks](RESULTS.md#numpy-255-compatibility)
use a separate local archive.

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
- The participation cap uses the preceding portfolio date only and cannot
  forecast volume or model intraday fills. Callers must supply explicit trade
  limits available at the start of the return interval.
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
- The corporate-action engine adjusts splits and validates cash-dividend events.
  The four-year study reads externally adjusted total-return levels. The engine
  does not credit dividends to a cash account. The separate settlement
  path requires known positive cash or stock consideration. Unknown
  recoveries, chained events, payment delays and contingent payouts
  remain outside its scope.
- Fundamentals currently support a long-form release-date-aware contract plus next-session-safe dataset joins, simple fundamental-to-price valuation ratios, explicit numerator/denominator quality ratios, adjacent-period growth rates, and explicit balance-sheet stability ratios, but still do not model release-time-of-day, restatement lineage, shares-outstanding-aware valuation, or broader point-in-time reference joins
- Shares outstanding currently supports an effective-date data contract, `validate-data` summary, optional research-dataset `shares_outstanding` / `market_cap` columns, and optional same-date `market_cap_bucket` descriptors; it does not yet drive valuation ratios and only affects portfolio constraints when a generated column is explicitly configured as `portfolio.group_column`
- Classifications currently support only effective-date-safe sector/industry histories; they do not yet cover more complex classification lineage
- Borrow availability currently supports effective-date-safe borrowable/fee histories; configured `borrow_fee_bps` and `borrow_is_borrowable` dataset columns can drive simple daily short borrow cost deduction and explicit short target blocking. These features do not yet model locate quantities, recalls, cash financing, rebates, lender-level availability, or broker-style short-sale approval state
- Memberships support effective dates and lagged eligibility. The DJIA study
  reconstructs historical members from public records. Data revisions,
  incomplete histories and missing delisting payoffs can still bias results.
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
