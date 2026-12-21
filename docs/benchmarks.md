[AlphaForge](../README.md) / [Documentation](README.md)

# Backtest performance

[Daily execution](#daily-execution) · [Full walk-forward run](#full-walk-forward-run) · [Reproduce the engine comparison](#reproduce-the-engine-comparison) · [Earlier training benchmark](#walk-forward-training-replay-benchmark)

## Daily execution

These measurements describe the [daily engine optimization](https://github.com/PeNgzzzzz/AlphaForge/pull/131).
The current [workflow layout](architecture.md#where-each-calculation-lives)
separates session state, limits and costs. The benchmark below still compares
the daily totals and per-symbol outputs of both source trees.

The [daily engine](../src/alphaforge/backtest/engine.py) used to scan all
rows for each date, then write each execution field through a separate
masked assignment. On a 500-symbol, 504-session panel, finding each day's
rows required 504 scans of a 252,000-row date column.

The [position loop](../src/alphaforge/backtest/positions.py) groups row
positions once and assigns each symbol an integer
index. It still processes dates in order. Within a date, NumPy arrays track
drifted positions, pending targets and remaining installments. Completed
columns go back to the original row positions. The borrow-cost step shares
unchanged columns instead of copying the entire panel. Live holdings and
orders scale with the number of symbols. The row index and execution history
still require storage proportional to the number of rows.

| Symbols × dates | Order schedule | Median seconds, before → after | Speedup | Peak RSS in MiB, before → after |
| --- | --- | ---: | ---: | ---: |
| 64 × 252 | Daily, one session | 1.735 → 0.075 | 23.02× | 137.0 → 118.7 |
| 500 × 252 | Daily, one session | 2.706 → 0.145 | 18.72× | 334.6 → 191.0 |
| 500 × 504 | Daily, one session | 6.985 → 0.259 | 27.00× | 557.2 → 279.1 |
| 1,500 × 252 | Daily, one session | 4.898 → 0.312 | 15.70× | 761.4 → 362.2 |
| 500 × 252 | Weekly, three sessions | 3.787 → 0.157 | 24.15× | 346.0 → 196.2 |
| 1,500 × 252 | Weekly, three sessions | 7.966 → 0.343 | 23.21× | 789.9 → 384.2 |

Each row measures `run_daily_backtest(return_panel=True)`, including input
validation, execution, position drift, fees and daily aggregation. The
[benchmark](../scripts/benchmark_daily_backtest.py) generates dense synthetic
OHLCV panels and daily long-only weights from seed `20261216`. Both schedules
use `signal_delay=1` and [close fills](backtesting.md). Commission and slippage
are 1 and 2 bp per unit of turnover. Weekly orders use three sessions, a 1.0
daily turnover cap and a 2.0 monthly budget. Input generation, imports,
comparisons and JSON export fall outside the timer.

**Equality checks.** Every run, including warm-ups, must match the first
reference run for its case. The script uses `assert_frame_equal(check_exact=True)`
on all 48 daily columns and all 72 per-symbol columns. It checks the index,
row and column order, dtypes, missing values and unrounded results. It also
checks the sign of floating-point zeros. Pandas treats `-0.0` and `0.0`
as equal, but the two values produce different CSV text.

[Hand-calculated cases](../tests/test_daily_execution_replay.py) cover
missing quotes, staggered long and short orders, exhausted budgets and
simultaneous merger settlements. A nonzero target normally needs quotes at
both ends of the return interval. A [documented exit](research/settlement.md)
supplies a terminal return at the first unquoted endpoint. One regression
shows how sorting that row back into symbol order changes the last bit of
the next opening weight. Another preserves a short's signed closing mark
while reopening a flat position at positive zero.

## Full walk-forward run

The same change also speeds up the [four-stock example](aapl.md) with SPY.
Both source trees use the same training windows, lookbacks, scoring rules
and warm-ups. They differ only in the daily engine and its settlement helper.

| Example | Training replays | Median seconds, before → after | Speedup | Peak RSS in MiB, before → after |
| --- | ---: | ---: | ---: | ---: |
| Weekly + SPY | 3 | 5.952 → 1.598 | 3.72× | 147.1 → 146.4 |
| Daily control + SPY | 30 | 12.413 → 2.405 | 5.16× | 146.8 → 146.3 |

The full timer includes data loading, features, weights, training, selection,
the continuous test portfolio and parameter stability. It excludes lazy
attribution and cost sensitivity, comparisons and exports. Both versions
produced identical fold results, candidate scores, parameter summaries,
daily results, positions, trades, attribution, cost sensitivity and overall
summary. The daily control trains each window independently. Its 30 training
calls process the same 1,254 candidate-sessions on both engines.

The [quick start](../README.md#run-and-verify) also produced byte-identical
CSVs, text and HTML reports, chart and chart manifest. Replaying the old
bundle with the new engine reported a source mismatch for `backtest/engine.py`
and `backtest/settlements.py`. The inputs, environment, universe, summary
and all eight tables matched. A fresh bundle passed `verify-run`.

## Checking the frozen studies

The [study guide](research/README.md) lists the separate archives needed
for the historical check. The reference set spans 16 runs, including both
scoring rules for the fill-timing experiment. It contains 271 CSVs with
7,761,813 data rows, 16 text reports and 14 charts.

Use fresh output directories, the same locked inputs and the same runtime.
Supply the regenerated source, price and vacancy tables to the
[joint sensitivity study](research/joint-gaps.md). Compare the 301 result
files byte for byte. Check each run's metadata separately so that a source
fingerprint change cannot hide a change in inputs or research settings.
The offline CI suite does not require these archives.

## Reproduce the engine comparison

Run from the repository root after [installation](../README.md#installation).
The archived [reference implementation](https://github.com/PeNgzzzzz/AlphaForge/tree/47ef4f4e544d56441fe5aaac677aa4cf9e5cc236/src/alphaforge/backtest)
is the version immediately before this change. The commands require a Git
checkout containing that commit. Only point `--baseline-src` at trusted code.
For a shorter check, run the first script with `--case daily64 --repeats 1`.

```sh
baseline=$(mktemp -d)
git archive 47ef4f4e544d56441fe5aaac677aa4cf9e5cc236 src | tar -x -C "$baseline"
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg

./.venv/bin/python -m pytest -q -W error -o pythonpath="$baseline/src" tests/test_daily_execution_replay.py
./.venv/bin/python -m pytest -q -W error tests/test_daily_execution_replay.py

./.venv/bin/python -W error scripts/benchmark_daily_backtest.py \
  --baseline-src "$baseline/src" --repeats 5 \
  --case daily64 daily500 long500 daily1500 plans500 plans1500 \
  --output artifacts/daily_engine_benchmark/daily.json

./.venv/bin/python -W error scripts/benchmark_walk_forward.py \
  --baseline-src "$baseline/src" --repeats 5 --case us daily \
  --output artifacts/daily_engine_benchmark/walk.json
```

Measured on an Apple M1 Max with 32 GiB of memory, macOS arm64,
Python 3.14.4, pandas 3.0.2 and NumPy 2.4.4. Each case used a warm-up pair
followed by five sequential pairs with alternating order. Each trial ran
in a fresh process. Speedup divides the two unrounded time medians.
Peak RSS is the median process high-water mark through the timed call,
including imports and input data. Both scripts record individual trials
in JSON. Results depend on workload and hardware. CI checks correctness
without enforcing local timing thresholds.

## Walk-forward training replay benchmark

This earlier experiment isolated shared training histories with the previous
daily engine. Its timings have a different baseline from the measurements above.

On the bundled four-stock example, sharing candidate histories reduced
median elapsed time for `run_walk_forward_with_details` from **25.70 s to
8.49 s**. All eight tables and the summary matched exactly. The daily
control retained its per-window warm-up and took essentially the same time.

[Algorithm](#shared-training-history) · [Measurements](#measurements) · [Equality checks](#equality-checks) · [Reproduce](#reproduce)

### Shared training history

The bundled US example selects a 5-, 10- or 20-session momentum lookback
by training cumulative return. A weekly schedule, three-session executions
and a monthly turnover budget require each candidate to start from cash on
the first date. The ten training windows end on sessions 40, 46, …, 94.
Replaying those prefixes independently processes 2,010 candidate-sessions.
One replay per lookback through session 94 processes 282, a reduction of
86%. The final six test sessions never enter the training replay.

Each window still scores its own 40 dates. IC and coverage use labels that
mature by that window's close. The selected and fixed-parameter portfolios
start their test paths independently of the training positions.

### Measurements

At the time of this benchmark, the two source trees shared the same correctness
fixes and differed only in `cli/walk_forward.py`. Each trial ran in a fresh
process on macOS arm64 with Python 3.14.4, pandas 3.0.2 and NumPy 2.4.4.
After one warm-up pair per case, five pairs ran sequentially, alternating
which version went first. Times below are medians in seconds. Speedup is
the ratio of the two unrounded function medians.

| Case | Symbols × dates | Train / test | Folds | Training replays | Candidate-sessions | Training engine (s) | Full function (s) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| US equities + SPY | 4 × 100 | 40 / 6 | 10 | 30 → 3 | 2,010 → 282 | 19.78 → 2.72 | 25.70 → 8.49 | 3.03× |
| Synthetic | 16 × 150 | 60 / 10 | 9 | 27 → 3 | 2,700 → 420 | 26.56 → 4.10 | 35.22 → 12.55 | 2.81× |
| Synthetic | 64 × 252 | 100 / 10 | 15 | 45 → 3 | 7,650 → 720 | 64.00 → 7.58 | 74.56 → 21.67 | 3.44× |
| Daily control + SPY | 4 × 100 | 40 / 6 | 10 | 30 → 30 | 1,254 → 1,254 | 9.51 → 9.46 | 13.80 → 13.77 | 1.00× |

The training timer sums backtest engine calls before the selected test
portfolio runs. The full timer covers `run_walk_forward_with_details`,
including input loading, signal and weight construction, all training
decisions, the continuous test portfolio and parameter stability. It
excludes interpreter startup, imports, config parsing, synthetic data
generation, lazy attribution and cost sensitivity, comparisons and exports.

Full-function times varied most on the 64-symbol panel. The ranges below
include all five measured trials per version. Peak RSS is the median worker
high-water mark through the timed call, including imports and input data.
It measures the whole process. Timings and memory use depend on hardware
and system load.

| Case | Original range (s) | Optimized range (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| US equities + SPY | 25.43–26.23 | 8.41–8.68 | 151.9 → 149.5 |
| Synthetic, 16 symbols | 34.96–35.50 | 12.47–12.86 | 163.7 → 160.2 |
| Synthetic, 64 symbols | 68.44–97.83 | 16.13–22.10 | 245.0 → 221.3 |
| Daily control + SPY | 13.62–13.88 | 12.55–14.20 | 149.7 → 149.7 |

Synthetic panels use seed `20261216`, the same lookbacks and execution
settings, and no benchmark. The 252-date panel ends with two unused dates.
The daily control uses the US data with daily rebalancing, single-session
execution and no turnover cap or budget. Each window keeps its own bounded
warm-up because starting it earlier can change its initial holdings.
The control shows no meaningful speedup.

### Equality checks

Every trial, including warm-ups, compares with the
first reference run for the same case. The script checks the fold results,
candidate grid, parameter summary, daily test ledger, positions, trades,
attribution and cost sensitivity plus the overall summary. It uses exact
pandas comparisons with the original row order, column order and dtypes.
All four cases passed, including the warm-ups and all 40 measured runs.

In a separate CLI check, both source trees ran the
[three US selection rules](comparison.md#comparing-training-rules). All 24 CSV files
matched byte for byte, as did the HTML, text, chart and chart manifest
for each run. Only the code fingerprint in `metadata.json` changed.
`verify-run` verified all three optimized bundles. The eight replayed
CSVs for each also matched the originals byte for byte.

### Reproduce

Run the full benchmark from the repository root after [installation](../README.md#installation).

```sh
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg \
  ./.venv/bin/python -W error scripts/benchmark_walk_forward.py \
  --case us synthetic16 synthetic64 daily --repeats 5 \
  --output artifacts/walk_forward_training_benchmark/local.json
```

The [script](../scripts/benchmark_walk_forward.py) defaults to the independent
per-window evaluator in the current checkout. To compare source trees as
in these measurements, add `--baseline-src /path/to/pre-change/src`.
The historical reference driver matches `76cdeab:src/alphaforge/cli/walk_forward.py`.
The current driver calls [training](../src/alphaforge/research/training.py)
and [out-of-sample replay](../src/alphaforge/research/out_of_sample.py)
separately. The script measures training in the module that performs it,
including when loading a trusted archive with the older layout. It records
both driver hashes and the supporting workflow and backtest module hashes.
Use the default reference to isolate training reuse within the current
checkout. For a shorter check, use `--case us --repeats 1`.
