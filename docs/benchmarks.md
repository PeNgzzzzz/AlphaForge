[AlphaForge](../README.md) / [Documentation](README.md)

# Walk-forward training replay benchmark

On the bundled four-stock example, sharing candidate histories reduced
median elapsed time for `run_walk_forward_with_details` from **25.70 s to
8.49 s**. All eight tables and the summary matched exactly. The daily
control retained its per-window warm-up and took essentially the same time.

[Algorithm](#shared-training-history) · [Measurements](#measurements) · [Equality checks](#equality-checks) · [Reproduce](#reproduce)

## Shared training history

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

## Measurements

The two source trees shared the same correctness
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

## Equality checks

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

## Reproduce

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
The reference driver matches `76cdeab:src/alphaforge/cli/walk_forward.py`.
Keep the rest of the package identical. The JSON records individual
samples, environment, input hashes and both driver hashes. For a shorter
check, use `--case us --repeats 1`.
