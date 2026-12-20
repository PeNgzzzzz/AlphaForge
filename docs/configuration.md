[AlphaForge](../README.md) / [Documentation](README.md)

# Configuration examples

Start with a [complete TOML file](../configs/) and copy only the settings you need.
Each snippet shows a separate example. Paths inside TOML resolve relative to the
configuration file.

[Universe](#membership-and-trading-status) · [Signals and weights](#signals-and-weights) · [Fundamentals](#fundamentals-and-share-counts) · [Diagnostics](#diagnostics) · [Rolling statistics](#rolling-statistics)

## Bundled example configs

- [`configs/momentum_example.toml`](../configs/momentum_example.toml)
- [`configs/mean_reversion_example.toml`](../configs/mean_reversion_example.toml)
- [`configs/trend_example.toml`](../configs/trend_example.toml)
- [`configs/stage1_universe_example.toml`](../configs/stage1_universe_example.toml)
- [`configs/stage2_execution_example.toml`](../configs/stage2_execution_example.toml)
- [`configs/stage3_benchmark_example.toml`](../configs/stage3_benchmark_example.toml)
- [`configs/stage4_flagship_example.toml`](../configs/stage4_flagship_example.toml)
- [`configs/market_cap_grouped_diagnostics_example.toml`](../configs/market_cap_grouped_diagnostics_example.toml)
- [`configs/alpha_vantage_us_equities_example.toml`](../configs/alpha_vantage_us_equities_example.toml)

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

## Membership and trading status

### Index membership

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

### Trading status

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
to block trades when the security was untradable at the execution close.
The position carries forward. Separate explicit `[backtest].can_buy_column` /
`[backtest].can_sell_column` settings can block only the matching trade
direction for limit-up / limit-down-style research assumptions. These settings
do not infer market states from OHLCV data, model intraday halt timing, partial
fills, or venue-specific order state.

## Signals and weights

### Cross-sectional transforms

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

### Position, group and exposure limits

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

## Fundamentals and share counts

### Valuation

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

### Price basis for splits

With `data.price_adjustment = "split_adjusted"`, the panel provides three
price series for different calculations.

| Columns | Meaning and use |
| --- | --- |
| `raw_open`, `raw_high`, `raw_low`, `raw_close`, `raw_volume` | As-traded bars. Universe thresholds, participation caps, dollar volume, market cap and valuations use observed units. A later 2-for-1 split leaves a prior $100 close above a $75 threshold. |
| `return_close`, `effective_split_factor` | The value of one initial share equals the raw close times the product of splits effective since the first observation. Returns, forward labels and the three built-in price signals use this series. |
| `open`, `high`, `low`, `close`, `volume` | Backward-adjusted display values. These levels and the price and volume adjustment factors depend on future splits. Decision inputs on this panel cannot use them directly. |

Rolling ranges compare bars in initial-share units using effective splits.
Average true range (ATR) is converted back to the current share basis.
Normalized ATR divides by the current raw close. Relative volume and volume
shock use raw volume divided by the effective factor. A later split leaves
all these historical features unchanged.

Rebuild older adjusted panels from raw OHLCV and corporate actions. Missing
or inconsistent split fields, nonfinite quotes and repeated adjustment raise
validation errors.

### Market capitalization

Enable market-cap features after validating the shares-outstanding file.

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

### Quality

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

### Growth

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

### Balance-sheet stability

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

## Diagnostics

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

## Rolling statistics

### Garman-Klass volatility

```toml
[dataset]
garman_klass_volatility_window = 20
```

This dataset feature uses trailing `open` / `high` / `low` / `close` observations through the current close and applies the daily Garman-Klass variance proxy before taking the rolling square root of the positive window mean.

### Parkinson volatility

```toml
[dataset]
parkinson_volatility_window = 20
```

This dataset feature uses only trailing `high` / `low` observations through the current close and applies the daily Parkinson variance proxy before taking the rolling square root of the window mean.

### Average true range

```toml
[dataset]
average_true_range_window = 20
```

This dataset feature uses trailing daily true range, defined as `max(high - low, abs(high - close_{t-1}), abs(low - close_{t-1}))`, and writes the trailing window mean in price units.

### Normalized average true range

```toml
[dataset]
normalized_average_true_range_window = 20
```

This dataset feature uses the same trailing daily true-range definition as ATR, then divides the trailing ATR level by the same-day `close` so the output is a dimensionless range proxy rather than a price-unit series.

### Amihud illiquidity

```toml
[dataset]
amihud_illiquidity_window = 20
```

This dataset feature uses trailing `abs(daily_return) / (close * volume)` observations through the current close and writes the trailing mean. Days with zero dollar volume are treated conservatively as unavailable rather than forced into finite illiquidity values.

### Dollar volume z-score

```toml
[dataset]
dollar_volume_zscore_window = 20
```

This dataset feature uses same-day `log(close * volume)` compared with the trailing mean and sample standard deviation of the prior `window` log dollar-volume observations. The window must be at least 2, and the rolling baseline excludes the current day.

### Dollar volume shock

```toml
[dataset]
dollar_volume_shock_window = 20
```

This dataset feature uses same-day `log(close * volume)` minus the trailing mean of the prior `window` log dollar-volume observations. The rolling baseline excludes the current day, and zero-dollar-volume observations are treated as unavailable.

### Volume shock

```toml
[dataset]
volume_shock_window = 20
```

This dataset feature uses same-day `log(volume)` minus the trailing mean of the prior `window` log-volume observations. The rolling baseline excludes the current day, and zero-volume observations are treated as unavailable.

### Relative volume

```toml
[dataset]
relative_volume_window = 20
```

This dataset feature uses same-day `volume` divided by the trailing mean of the prior `window` daily volume observations. The denominator excludes the current day on purpose, so the baseline stays explicitly historical.

### Relative dollar volume

```toml
[dataset]
relative_dollar_volume_window = 20
```

This dataset feature uses same-day `close * volume` divided by the trailing mean of the prior `window` daily dollar-volume observations. The denominator excludes the current day on purpose, so the baseline stays explicitly historical.

### Rogers-Satchell volatility

```toml
[dataset]
rogers_satchell_volatility_window = 20
```

This dataset feature uses trailing `open` / `high` / `low` / `close` observations through the current close and applies the daily Rogers-Satchell variance proxy before taking the rolling square root of the window mean.

### Yang-Zhang volatility

```toml
[dataset]
yang_zhang_volatility_window = 20
```

This dataset feature uses trailing overnight, open-to-close, and Rogers-Satchell OHLC components through the current close. It currently requires a window of at least 2 because the overnight and open-to-close variance terms use sample variance.

### Realized volatility

```toml
[dataset]
realized_volatility_window = 20
```

This dataset feature uses trailing strategy `daily_return` observations through the current close and writes root-mean-square realized volatility plus downside/upside variants over the same window.

### Higher moments

```toml
[dataset]
higher_moments_window = 20
```

This dataset feature uses only trailing strategy `daily_return` observations through the current close and currently rejects windows smaller than 4.

### Benchmark beta and correlation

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

### Benchmark residual returns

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
