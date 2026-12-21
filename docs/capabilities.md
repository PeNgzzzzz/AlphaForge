[AlphaForge](../README.md) / [Documentation](README.md)

# Capabilities and limits

[Data](#data-and-research) · [Trading](#portfolio-and-backtest) · [Analysis](#analytics-and-visualization) · [Tools](#tooling) · [Limits](#limitations)

For the path from quotes to a trade, start with the [architecture](architecture.md).
This page lists supported inputs, calculations and assumptions.

## What AlphaForge covers

- **Portfolio research.** Build a daily signal, constrain weights, and trace a
  [position through a rebalance](backtesting.md#daily-walk-forward-reconciliation).
  Compare [parameter stability](walk-forward.md#check-parameter-stability)
  with [cost sensitivity](walk-forward.md#stress-trading-and-borrow-costs) on
  the realized trade path.
- **Experiments.** Compare [walk-forward runs](comparison.md#compare-walk-forward-experiments)
  after checking dates, benchmarks and fees. Inspect [fingerprints](reproducibility.md#experiment-fingerprints),
  [save the inputs](reproducibility.md#archive-experiment-inputs-and-dependencies)
  and [replay the run](reproducibility.md#verify-a-saved-experiment).
- **Portability.** [Export and import](reproducibility.md#export-and-import-a-complete-experiment)
  a complete experiment with its Python sources, data, reports and SHA-256
  manifest. The [offline replay checks](reproducibility.md#experiment-replay)
  exercise changes to the installed code.

## Key design choices

Daily dates determine when input records, signals and trades take effect.
The benchmark must match the evaluation calendar. Configurations use TOML,
and [output bundles](cli-reference.md#results-and-artifacts) use local files.

The [CLI entry point](../src/alphaforge/cli/main.py) and historical studies
share the [Python research API](architecture.md#follow-a-run-in-python).
Training, execution and attribution can run in memory without loading the
CLI or the plotting backend. [Legacy exports](../src/alphaforge/cli/workflows.py)
preserve existing public imports. Packages share [validation helpers](../src/alphaforge/common/validation.py)
and a common [`AlphaForgeError`](../src/alphaforge/common/errors.py)
that callers can catch as `ValueError`.

## Current capabilities

### Data and research

- CSV and Parquet OHLCV loading. The CSV loaders for quotes and dated
  security data read `symbol` as text. Codes such as `000001`, `1` and `NA`
  stay distinct. Empty symbols, duplicate headers and inferred row indexes
  fail validation. Store symbols as text in Parquet as well.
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

### Portfolio and backtest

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
- Optional [cash and stock settlement](research/settlement.md#settle-exits-and-separate-size-from-reselection)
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

### Analytics and visualization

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

## Repository layout

```text
.
├── README.md
├── RESULTS.md
├── docs/
│   └── research/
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
└── pyproject.toml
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
