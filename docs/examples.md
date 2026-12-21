[AlphaForge](../README.md) / [Documentation](README.md)

# Bundled examples

These small inputs make it possible to check eligibility, execution and
reports by hand. See the [commands](cli-reference.md#reproducibility) and
the [four-stock example](aapl.md) for a longer trade history.

[Eligibility](#data-and-universe-filtering) · [Execution](#execution-and-benchmark-aware-backtest) · [Report](#full-report-artifact) · [Run comparison](#research-workflow-and-run-comparison)

## Data And Universe Filtering

Primary config:

- `configs/stage1_universe_example.toml`

`validate-data` summary:

| Metric | Value |
| --- | --- |
| Eligible Rows | `17/40` |
| Eligible Symbols Ever | `3/4` |
| First Eligible Date | `2024-01-05` |
| Representative Exclusion Reasons | `below_min_average_dollar_volume=9`, `insufficient_listing_history=8`, `insufficient_average_volume_history=8`, `below_min_price=6` |

Research dataset excerpt from `build-dataset`:

```csv
date,symbol,universe_filter_date,universe_lagged_close,passes_universe_min_price,passes_universe_min_average_volume,passes_universe_min_average_dollar_volume,passes_universe_min_listing_history,is_universe_eligible,universe_exclusion_reason
2024-01-03,AAPL,2024-01-02,100.0,True,False,False,False,False,insufficient_listing_history;insufficient_average_volume_history;insufficient_adv_history
2024-01-04,AAPL,2024-01-03,101.0,True,False,False,False,False,insufficient_listing_history;insufficient_average_volume_history;insufficient_adv_history
2024-01-05,AAPL,2024-01-04,103.0,True,True,True,True,True,
```

The important point here is not the pass rate by itself. The important point is that tradability-aware filtering is explicit and lagged: the dataset stores the reference date, lagged close, per-rule pass flags, final eligibility, and a human-readable exclusion reason.

## Execution And Benchmark-Aware Backtest

Primary config:

- `configs/stage3_benchmark_example.toml`

Execution and accounting behavior:

| Item | Value |
| --- | --- |
| Rebalance Frequency | `weekly` |
| Max Turnover | `0.75` |
| Commission / Slippage | `2.0 / 3.0 bps` |
| Benchmark-Relative Columns | `benchmark_return`, `excess_return`, `benchmark_nav`, `relative_nav` |
| Execution Diagnostics | `is_rebalance_date`, `turnover_limit_applied`, `target_turnover`, `turnover` |

Selected backtest rows from `run-backtest`:

| Date | Gross Exposure | Turnover | Commission Cost | Slippage Cost | Benchmark Return | Excess Return | Relative NAV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2024-01-08` | `0.750000` | `0.750000` | `0.00015000` | `0.00022500` | `0.005` | `0.005942` | `0.993965` |
| `2024-01-09` | `0.752798` | `0` | `0` | `0` | `0.004` | `0.007190` | `1.001083` |
| `2024-01-12` | `0.759991` | `0` | `0` | `0` | `0.004` | `0.006864` | `1.023596` |
| `2024-01-15` | `1.000000` | `0.237429` | `0.00004749` | `0.00007123` | `0.005` | `0.008914` | `1.032675` |

Gross exposure is measured after trades and before that date's return. The January 8 entry hits the 0.75 turnover cap. Exposure rises with prices on January 9–12 without trading. The January 15 rebalance starts from 0.762571 exposure, so buying the remaining 0.237429 reaches full investment.

## Full Report Artifact

Primary config:

- `configs/stage4_flagship_example.toml`

The report command below writes these metrics to `artifacts/example_stage4_report/metadata.json` alongside the daily results, text report, charts and HTML page.

| Metric | Value |
| --- | ---: |
| Cumulative Return | `1.65%` |
| Max Drawdown | `0.00%` |
| Excess Cumulative Return | `-1.63%` |
| Tracking Error | `7.39%` |
| Mean IC | `1.00` |
| Joint Coverage Ratio | `35.00%` |
| Top-Bottom Quantile Spread | `2.78%` |
| Turnover Limit Applied Dates | `2/10` |

The benchmark returned 3.34% over the same ten dates. Dividing the strategy's final NAV by the benchmark's final NAV gives a relative return of −1.63%.

<details>
<summary>Historical Stage 4 charts from the earlier engine</summary>

The [archived HTML report](../artifacts/stage4_report/index.html) and the charts below predate weight drift. Use the commands below to reproduce the current table.

![NAV Overview](../artifacts/stage4_report/charts/nav_overview.png)

![Exposure And Turnover](../artifacts/stage4_report/charts/exposure_turnover.png)

![Cumulative IC](../artifacts/stage4_report/charts/ic_cumulative.png)

![Coverage Through Time](../artifacts/stage4_report/charts/coverage_timeseries.png)

![Top-Bottom Quantile Spread](../artifacts/stage4_report/charts/quantile_spread_timeseries.png)

![Benchmark Risk](../artifacts/stage4_report/charts/benchmark_risk.png)

</details>

## Research Workflow And Run Comparison

The commands below write new runs to `artifacts/example_runs/` and their comparison to `artifacts/example_compare_report/`. The checked-in `artifacts/showcase_runs/` and `artifacts/showcase_compare_report/` are historical snapshots. They predate both the within-window label checks and the continuous out-of-sample portfolio.

| Workflow | Result |
| --- | --- |
| Parameter Sweep | Best in-sample candidate is `lookback=2` with `11.60%` cumulative return, `20.71` Sharpe, and `0.64` mean IC. |
| Walk-Forward | All 3 folds select `lookback=2`. The six out-of-sample returns compound to `10.52%`. The mean of the three test ICs is `0.73`. |
| Compare-Runs | The sweep covers all 10 dates in sample. The walk-forward summary covers 6 test dates, so the cumulative returns span different periods. |

Each two-date test window has one complete one-bar label per symbol. The final date contributes to portfolio returns and the coverage denominator. Its forward return is unavailable at the end of the window, so joint coverage is 50% in all three folds.

| Fold | Selected Value | Test Cumulative Return | Test Mean IC | Joint Coverage | Turnover | Sum of Daily Costs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `2` | `3.80%` | `0.77` | `50.00%` | `1.00` | `0.05%` |
| `2` | `2` | `2.78%` | `0.79` | `50.00%` | `0.00` | `0.00%` |
| `3` | `2` | `3.60%` | `0.63` | `50.00%` | `0.00` | `0.00%` |

The portfolio buys its first position on the January 8 return and pays 5 bps. The same holding carries through both later windows. The six daily net returns compound to 10.52% with no forced exit. In the separate switching test, the portfolio moves from 100% B to 100% A. Selling B and buying A produce 2.00 turnover and cost 20 bps at 10 bps per leg.

The first training window ends on January 5, 2024. Changing only the January 8 NFLX close from 100 to 97.5 leaves the first training mean IC and selected lookback unchanged under `--selection-metric mean_ic`. The regression test in [test_walk_forward.py](../tests/test_walk_forward.py) also checks that the test IC responds to the price change.
