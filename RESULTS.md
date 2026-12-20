# Results

## Overview

**The historical samples do not establish a reliable momentum advantage.**
Rolling selection lagged equal weights by 23.70 percentage points after
costs in 2021–2024. Only one of four negative five-session estimates kept
its sign on the 2025 Dow holdout. A size effect found that year failed to
repeat consistently in 2018 and 2019. Both earlier samples had incomplete
coverage.

| Evidence | What to examine |
| --- | --- |
| [Accounting](#tracing-a-trade-across-folds) | Trace a three-part AAPL purchase across two folds. The [2×2 timing experiment](#fill-timing-and-reselection) separates execution delay from retraining on the same 60 sessions. |
| [Portfolio performance](#four-year-validation) | Compare rolling selection with same-pool equal weights and three fixed lookbacks. Isolate the [turnover budget](#four-year-return-gap-attribution) and compare [six portfolio sizes](#selection-and-concentration-risk) with matched random selections. |
| [Ranking skill](#momentum-signal-diagnostics) | Check return horizons, quintiles, signal age and market state. Follow [block resampling, permutations and multiple testing](#statistical-robustness-of-momentum) into the [time holdout](#momentum-on-the-2025-holdout) and [S&P 500 comparison](#momentum-across-stock-universes). |
| [Training and size](#momentum-across-market-caps) | Compare S&P 500, 400 and 600 stocks within industries. [Settle exits and vary the training pool](#exit-settlement-and-local-retraining), then [repeat across years](#size-and-reselection-in-two-earlier-years). |
| [Data quality](#historical-source-checks) | Trace [one price through three training choices](#closing-prices-and-independent-returns). Measure [157 vacant seat-days](#historical-seat-shortfalls) separately and [together with nine unresolved returns](#vacant-seats-and-missing-returns-together). |
| [Reproducibility](#github-actions-verification) | Inspect the archived test matrix and replay reports. Compare [local controls](#cross-environment-replay-checks), [NumPy 2.5.5 compatibility](#numpy-255-compatibility) and the [training benchmark](#walk-forward-training-replay-benchmark). |

### How to read the estimates

The four-year study spans 1,045 dates for 33 historical Dow stocks and
SPY. Portfolios start from cash once, then carry holdings and pending
orders through test windows. Returns include simulated costs. Signal tests
measure gross returns from the next close. The size interaction measures
how changing both panels’ training pool moves their small-minus-large
quintile spread difference.

The earlier-years estimate changed as the evidence changed. Keep the
three comparisons separate.

| 2018–2019 comparison | Joint interaction | Interpretation |
| --- | ---: | --- |
| [Original observable endpoints](#size-and-reselection-in-two-earlier-years) | +1.191 bp | Equal weight per year. The pointwise 95% interval spans −19.93 to +21.00 bp. |
| [Original closes with three additional endpoint marks](#closing-prices-and-independent-returns) | +1.080 bp | Nine outcomes still lack a price. Changing the close source can reverse the sign. |
| [Joint sensitivity at those closes](#does-the-replication-decision-change) | −8.767 to +11.093 bp | Range of point estimates under the wider return assumptions. Every admissible 95% interval includes zero. |

### What can be replayed

The bundled examples use ten synthetic dates or the 100-date Alpha Vantage
sample. Check [universe filtering](#data-and-universe-filtering), [execution
and costs](#execution-and-benchmark-aware-backtest), [report packaging](#full-report-artifact)
and [fingerprint controls](#experiment-fingerprint-controls). To review a
saved run, follow the [price revision](#replaying-a-saved-experiment),
[portable archive](#verifying-a-portable-archive) and [complete round trip](#round-trip-a-complete-experiment).

The [study configurations](configs/studies/) and selected evidence tables
are included. The historical price archives are separate. The current
Python 3.14 job runs the offline suite, including synthetic sweep and
walk-forward replays. [Historical CSV comparisons](#numpy-255-compatibility)
use the frozen inputs locally. The public snapshot collects existing work.
Its commit dates do not independently establish when the research rules
were fixed.

### Checks on timing and data integrity

These small counterexamples exercise the accounting and validation rules.
They use synthetic inputs or copies of the example ledgers.

| Perturbation | Expected result |
| --- | --- |
| [A halt first appears on the day a stock falls from 100 to 40](tests/test_backtest_engine.py) | A purchase at the preceding close earns −60%. The halt blocks the next sale. The same timing applies when the purchase is delayed by one close. |
| [The portfolio loses 99.9% before a 10 bp entry fee](tests/test_backtest_engine.py) | The fee consumes the remaining equity. The run stops before compounding another return. |
| [A fee column shares a name with a delayed weight](tests/test_backtest_engine.py) | The engine rejects the ambiguous input. With distinct columns, buying a 50% position at 250 bp costs 125 bp of portfolio value. |
| [A 3-for-1 split is added after the last quote](tests/test_split_basis.py) | All 12 trailing range, volatility and liquidity features are identical. A 2-for-1 split inside the sample gives two-day ATR of 3.5 in that day's units. |
| [A signal alias points to a future return](tests/test_feature_cache.py) or [a transform pools dates](tests/test_signal_transform_definitions.py) | Reject the feature plan or transform before ranking. |
| [Both trade and position files report the same incorrect starting weight](tests/test_walk_forward_trade_demo.py) | The first row of the new fold must still agree with the preceding close. The report rejects the edited ledgers. |
| [An exported row loses a trailing empty cell](tests/test_verify_run.py) or [gains an extra field](tests/test_study_cap_official.py) | Verification fails even if a permissive CSV reader could recover the expected values. |

The [size stability](tests/test_cap_controls.py) and [replication](tests/test_cap_replication_inference.py)
checks require complete, finite estimates and Holm probabilities in [0, 1].
The annual coverage flags must be Boolean and agree with the recorded
counts. A valid record of an incomplete sample still permits the conditional
diagnostic. It cannot establish formal replication.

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

The [archived HTML report](artifacts/stage4_report/index.html) and the charts below predate weight drift. Use the commands below to reproduce the current table.

![NAV Overview](artifacts/stage4_report/charts/nav_overview.png)

![Exposure And Turnover](artifacts/stage4_report/charts/exposure_turnover.png)

![Cumulative IC](artifacts/stage4_report/charts/ic_cumulative.png)

![Coverage Through Time](artifacts/stage4_report/charts/coverage_timeseries.png)

![Top-Bottom Quantile Spread](artifacts/stage4_report/charts/quantile_spread_timeseries.png)

![Benchmark Risk](artifacts/stage4_report/charts/benchmark_risk.png)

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

The first training window ends on January 5, 2024. Changing only the January 8 NFLX close from 100 to 97.5 leaves the first training mean IC and selected lookback unchanged under `--selection-metric mean_ic`. The regression test in [test_walk_forward.py](tests/test_walk_forward.py) also checks that the test IC responds to the price change.

### Comparing training rules

The [three-run example](README.md#compare-walk-forward-experiments) changes
only the score used to select a 5, 10 or 20 day lookback. All ten checks pass.
The three runs share the same inputs, sources, runtime and daily universe.
The full sample contains 400 eligible observations across 100 dates and
four symbols. The 60 test dates are a subset of those 100 dates.
Each portfolio starts in cash at the February 4, 2026 close. The ten test
windows cover the same 60 trading dates from February 5 to May 1, with the
same daily SPY returns. Each training window has 40 days and each test has six.

| Run | Training score | Switches | Top share | Train (bp/day) | Test (bp/day) | Gap (bp/day) | Net | Double cost | Combined | Change (bp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | `sharpe_ratio` | 5 | 50% | +13.78 | −1.55 | −15.33 | −0.94% | −1.12% | −1.30% | −35.63 |
| R2 | `mean_ic` | 1 | 60% | +9.45 | +7.73 | −1.72 | +4.72% | +4.56% | +4.40% | −31.79 |
| R3 | `cumulative_return` | 3 | 40% | +13.92 | −1.75 | −15.66 | −1.06% | −1.24% | −1.41% | −35.59 |

![Daily return gap and the change in cumulative return under two fee scenarios](artifacts/showcase_compare_walk_forward.png)

Top share is the fraction of folds won by the most frequently selected
lookback. The daily gap uses the selected training return and the realized
test return of the continuing portfolio, with one vote per fold. Differences
use unrounded inputs. Base charges are 1 bp commission and 2 bp slippage
per unit of turnover. The combined scenario adds 1 bp commission, 5 bp
slippage and 100 bp annualized borrow. All three paths are long-only.

R2 chose 5 days six times and 20 days four times. The 10-day candidate
still appears in `parameter_stability.csv` with zero wins. R2 turned over
505.51% against 600% for each of R1 and R3, so the same fee increase cost
it less. It ranks first on both metrics in the [weighted example](README.md#ranking-compatible-runs).
Its net return still trails SPY's +5.02%, with a relative wealth change of
−0.29%. Choosing a training rule after seeing these numbers would require a
fresh holdout to evaluate that choice.

**A control with mismatched fees.** Repeat R3 twice in a fresh experiment
root, adding `--cost-shocks-bps 2 3 252` only to the second invocation.
Both baseline returns are −1.06%. Combined returns are −1.41% and −1.36%.
The report flags `cost_shocks` and gives the comparison a `partial` status.
Baseline ranking still works. Ranking by combined return or using
`--require-comparable` fails even when the ranking limit is one.

#### Reconcile the comparison with the source runs

Run this from the repository root after the three-run example. It checks
the version 2 manifests, index, registry and comparison output, then
reconciles selection, training gaps and compounded costs to the ledgers.
The hashes here cover saved manifests. Recomputing an individual file hash
requires the original file bytes.

```python
import hashlib
import json
from pathlib import Path

import numpy as np

from alphaforge.cli.artifacts import load_run_index
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_runtime_walk_forward")
archive = Path("artifacts/example_runtime_walk_forward_runs")
runs = read_csv_round_trip(root / "results.csv")
index = load_run_index(archive).set_index("run_id")
registry = json.loads((archive / "registry.json").read_text())
lineage = {entry["run_id"]: entry["lineage"] for entry in registry["runs"]}
costs = read_csv_round_trip(root / "oos_cost_sensitivity.csv")
stability = read_csv_round_trip(root / "parameter_stability.csv")
assert len(runs) == 3 and runs.comparison_status.eq("comparable").all()
assert len(stability) == 9 and len(costs) == 24
assert runs.universe_eligible_rows.eq(400).all()
digests = ["data_sha256", "code_sha256", "environment_sha256", "universe_sha256"]
assert runs[digests].nunique().eq(1).all()

for run in runs.itertuples():
    source = Path(run.artifact_dir)
    context = json.loads((source / "metadata.json").read_text())["research_context"]
    saved = context["experiment_fingerprints"]
    assert saved["schema_version"] == 2
    universe = {k: v for k, v in saved["universe"].items() if k != "sha256"}
    manifests = {
        "data": saved["data"]["sources"], "code": saved["code"]["files"],
        "environment": saved["environment"]["versions"], "universe": universe,
    }
    for key, payload in manifests.items():
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        value = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        column = key + "_sha256"
        assert value == saved[key]["sha256"] == getattr(run, column)
        assert value == index.at[run.run_id, column] == lineage[run.run_id][column]

    folds = read_csv_round_trip(source / "results.csv")
    daily = read_csv_round_trip(source / "oos_daily.csv")
    candidates = stability[stability.run_id == run.run_id].set_index("parameter_value")
    wins = folds.selected_parameter_value.value_counts().reindex(candidates.index, fill_value=0)
    np.testing.assert_array_equal(wins, candidates.selection_count)

    train = (1 + folds.train_cumulative_return) ** (1 / run.train_periods) - 1
    test = (1 + folds.test_cumulative_return) ** (1 / run.test_periods) - 1
    extra = daily.turnover * (run.commission_add_bps + run.slippage_add_bps) / 10_000
    extra += daily.short_exposure * run.annual_borrow_add_bps / (252 * 10_000)
    baseline = (1 + daily.net_return).prod() - 1
    double = (1 + daily.net_return - daily.transaction_cost).prod() - 1
    combined = (1 + daily.net_return - extra).prod() - 1
    repriced = costs[costs.run_id == run.run_id].set_index("scenario")
    np.testing.assert_allclose(
        [run.summary_mean_realized_daily_return_gap, run.summary_cumulative_return,
         run.summary_double_cost_return, run.summary_combined_cost_return,
         run.summary_combined_cost_delta, repriced.loc["combined", "return_delta"]],
        [(test - train).mean(), baseline, double, combined, combined - baseline, combined - baseline],
        rtol=1e-12, atol=1e-12,
    )
```

### Experiment fingerprint controls

These four synthetic runs share the same six test dates, daily benchmark
returns, base fee assumptions, stress settings, windows and IC definition. Each uses
`lookback` values 1, 2 and 3 with four training dates and three test dates
per window. All four share the same runtime fingerprint. The data and
universe checks use the [full sample](README.md#experiment-fingerprints).
Each control changes one input relative to R1.

| Run | Single change from R1 | Eligible rows over 10 dates | OOS net | Only failed check against R1 |
| --- | --- | ---: | ---: | --- |
| R1 | Stage 4 config with the `[universe]` section removed | 40 | +6.71% | Baseline |
| R2 | AAPL volume on January 2, 2024 increased from 30,000,000 to 30,000,001 | 40 | +6.71% | `data_version` |
| R3 | One extra comment in a temporary copy of `backtest/engine.py` | 40 | +6.71% | `code_version` |
| R4 | Restore the Stage 4 lagged filters | 17 | +1.53% | `universe` |

R2 changes the input bytes without changing these trades. R3 demonstrates
that a source digest can differ even when the calculations are equivalent.
The temporary package had no Git checkout, so its commit and edit status
were unavailable. R4 admits three distinct symbols over the sample. Both
its rules and daily membership changed.

Each comparison with R1 receives `not_comparable`. Ordinary inspection shows every run
and suppresses best-run fields. `--require-comparable` rejects each pair.
Ranking the four together fails even with `--limit 1`. Focused regression
tests cover [file and code changes](tests/test_experiment_fingerprints.py)
and [walk-forward controls](tests/test_walk_forward_comparison.py),
including a revision to the benchmark confined to training dates.

To reproduce the universe control, run the following from the project root
with a fresh output directory. It creates a separate config for the baseline
and leaves the bundled files intact.

```bash
mkdir -p artifacts/example_universe_control
sed -e '/^\[universe\]/,/^\[signal\]/{ /^\[signal\]/!d; }' \
    -e 's|\.\./data/raw/|../../data/raw/|g' configs/stage4_flagship_example.toml \
    > artifacts/example_universe_control/baseline.toml

for config in artifacts/example_universe_control/baseline.toml configs/stage4_flagship_example.toml; do
  ./.venv/bin/alphaforge walk-forward-signal --config "$config" \
    --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 3 \
    --experiment-root artifacts/example_universe_control/runs
done
./.venv/bin/alphaforge compare-runs \
  --experiment-root artifacts/example_universe_control/runs --limit 2 --ascending \
  --artifact-dir artifacts/example_universe_control/comparison
```

### Replaying a saved experiment

The [Stage 4 replay](README.md#verify-a-saved-experiment) selects a lookback
from 1, 2 and 3 on four training days, then trades for three days per
window. The cost stress adds 2 bp commission, 3 bp slippage and 252 bp
annualized borrow. The two test windows cover January 8–15, 2024. The saved
and replayed daily net returns both compound to **+1.5288%**.

| Walk-forward CSV | Row key | Rows in each copy |
| --- | --- | ---: |
| `results.csv` | Fold | 2 |
| `oos_daily.csv` | Date | 6 |
| `oos_positions.csv` | Date and symbol, including zero weights | 24 |
| `oos_trades.csv` | Date and symbol | 5 |
| `candidate_folds.csv` | Fold and candidate | 6 |
| `parameter_stability.csv` | Candidate | 3 |
| `oos_attribution.csv` | Fold and symbol | 8 |
| `oos_cost_sensitivity.csv` | Scenario | 8 |

All eight tables, the summaries and four fingerprints matched. In a
separate `sweep-signal` run with `configs/momentum_example.toml` the same
grid produced three matching candidate rows. Sweep verification ends at the
candidate results and selection summaries.

Each of the [three SPY runs](#comparing-training-rules) also returned
`verified`. Their 24 replay CSVs were byte-for-byte identical to the
originals in this installation. The verifier itself permits row reordering
and small numeric rounding differences. An earlier version 1 SPY run
selected by cumulative return reproduced the same −1.06% and all eight
tables. Its source code had changed and its environment was unrecorded.
It returned `status=mismatch` with `results_status=matched`.

#### Check a market data revision

Start from the saved Stage 4 example above. This Python snippet independently
compounds the daily ledger, then creates a separate copy of the price file
with a 2% increase to the last closing prices. It raises the highs where
necessary to preserve the OHLC bounds.

```python
import csv
import json
import math
from decimal import Decimal
from pathlib import Path

source = Path("artifacts/example_verify_source")
report = json.loads(Path("artifacts/example_verified/verification.json").read_text())
assert report["status"] == "verified" and len(report["tables"]) == 8
with (source / "oos_daily.csv").open() as file:
    net = math.prod(1 + float(row["net_return"]) for row in csv.DictReader(file)) - 1
assert math.isclose(net, report["cumulative_return"]["replayed"], abs_tol=1e-12)

revised = Path("artifacts/example_verify_inputs")
revised.mkdir()
config = Path("configs/stage4_flagship_example.toml").read_text()
config = config.replace("../data/raw/example_strategies_ohlcv.csv", "revised.csv")
(revised / "revised.toml").write_text(config.replace("../data/raw/", "../../data/raw/"))
with Path("data/raw/example_strategies_ohlcv.csv").open() as file:
    rows = list(csv.DictReader(file))
last = max(row["date"] for row in rows)
for row in rows:
    if row["date"] == last:
        close = Decimal(row["close"]) * Decimal("1.02")
        row["close"] = str(close)
        row["high"] = str(max(Decimal(row["high"]), close))
with (revised / "revised.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
```

The following command should exit with code 1 and save a difference report.

```bash
./.venv/bin/alphaforge verify-run \
  --run-dir artifacts/example_verify_source \
  --config artifacts/example_verify_inputs/revised.toml \
  --artifact-dir artifacts/example_verify_mismatch
```

In `verification.json` only the data fingerprint changed. The four
January 15 asset returns and three nonzero positions' closing weights
changed. The five trades still matched. Because the last close affects
the final return after the trading decision, only one daily net return
changed. OOS net return rose to **+3.4626%**. The report flags both
`oos_daily` and `oos_positions` and preserves the original archive.
[Replay tests](tests/test_verify_run.py) also modify pairs of saved cells
in opposite directions to check that an unchanged total cannot hide
incorrect holdings or trades.

#### Replay the historical showcase

The repository includes an [older momentum experiment](artifacts/showcase_runs/20260422T162251814870Z-walk-forward-signal-lookback/metadata.json).
It predates the daily ledgers. The older showcase and Stage 4 metadata now
use repository-relative input paths. Their saved numbers are unchanged.
Use the bundled TOML to locate inputs on the current machine. This example
should exit with code 1.

```bash
./.venv/bin/alphaforge verify-run \
  --experiment-root artifacts/showcase_runs \
  --run-id 20260422T162251814870Z-walk-forward-signal-lookback \
  --config configs/momentum_example.toml \
  --artifact-dir artifacts/example_verify_archive_walk
```

The historical summary records zero turnover and **+10.5769%** cumulative
return, equal to the gross return compounded from the six replayed days.
The current portfolio enters from cash with 1.00 turnover on January 8,
pays 5 bp and holds across the two later window boundaries. Net return
compounds to **+10.5227%**. The difference grows to 5.42 bp after compounding.
Only the first fold's test return changed. The comparison also finds changes
in IC and joint coverage in the shared columns. The old fold table lacks
`test_total_turnover` and `test_transaction_cost`.

The result is `mismatch`. Missing historical positions and trades are each
`unverified`. The replay shows how the current engine traded. It cannot
establish individual historical trades. The [archived sweep](artifacts/showcase_runs/20260422T162250793801Z-sweep-signal-lookback/results.csv)
reproduces all three candidate rows, with overall status `unverified` because
the archive lacks complete settings and fingerprint evidence.

### Verifying a portable archive

The [archived Stage 4 experiment](README.md#archive-experiment-inputs-and-dependencies)
uses the same two windows and candidate grid as the [replay above](#replaying-a-saved-experiment).
A new CLI process read a copy from a temporary workspace containing no
separate configuration or data. It verified **+1.5288%** OOS net
return, 24 position rows and 5 trades. All eight tables matched.

| Evidence | Recorded in this run |
| --- | --- |
| `inputs/data.csv` | 40 price rows, 1,911 bytes, SHA-256 prefix `6f4a4a2ad3db` |
| `inputs/benchmark.csv` | 10 returns, 204 bytes, SHA-256 prefix `80fd6320e18d` |
| `requirements.lock` | 13 exact pins, SHA-256 prefix `002f505e536f` |
| Runtime | CPython 3.14.4, Darwin arm64, NumPy 2.4.4, pandas 3.0.2, PyArrow 24.0.0, Matplotlib 3.10.9 |

The lock includes indirect requirements such as `six` through
`python-dateutil`. A local offline pip dry run recognized all 13 installed
versions. Other interpreters or platforms can produce a different package
set. A second check ran Python with `-I -S`, a separate copy of the package
source without Git metadata and only the 13 locked distributions copied
from the virtual environment. The Stage 4 run and two indexed momentum
sweeps reproduced all ten CSVs byte for byte. Both checks used the same
machine and interpreter. See the [separate hosted run](#replay-across-runners)
for the Ubuntu-to-macOS check.

Run this from the repository root after generating the archive. It checks
the file bytes against the saved manifests, then verifies a copy from
another working directory using the same installed AlphaForge.

```python
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

cli = Path(".venv/bin/alphaforge").absolute()
with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
    root = Path(tmp)
    run = shutil.copytree("artifacts/example_snapshot_walk", root / "run")
    meta = json.loads((run / "metadata.json").read_text())
    sources = meta["research_context"]["experiment_fingerprints"]["data"]["sources"]
    files = meta["input_snapshot"]["files"]
    assert files.keys() == sources.keys() == {"data", "benchmark"}
    for role, relative in files.items():
        blob = (run / relative).read_bytes()
        assert len(blob) == sources[role]["size_bytes"]
        assert hashlib.sha256(blob).hexdigest() == sources[role]["sha256"]
    lock = meta["dependency_lock"]
    pins = (run / "requirements.lock").read_bytes()
    assert hashlib.sha256(pins).hexdigest() == lock["sha256"]
    assert pins.decode().splitlines() == [
        f"{name}=={version}" for name, version in sorted(lock["packages"].items())
    ]
    subprocess.run(
        [cli, "verify-run", "--run-dir", "run", "--artifact-dir", "check"],
        cwd=root, check=True,
    )
    check = json.loads((root / "check/verification.json").read_text())
    assert check["input_source"] == "snapshot" and check["status"] == "verified"
    assert check["dependency_lock"]["changed"] == {}
    assert len(check["tables"]) == 8
    assert all(item["status"] == "matched" for item in check["tables"].values())
```

[Archive regression tests](tests/test_experiment_snapshot.py) also move
the original TOML, Parquet prices and benchmark out of reach. Replacing
a single volume value with another of the same length in the archived CSV
causes a fingerprint failure before replay. In a separate test a simulated
Pillow version change leaves the core fingerprint and numerical results
unchanged. The lock check identifies the package, returns `mismatch` and
prevents performance ranking. The [dependency tests](tests/test_dependency_lock.py)
check platform markers, requested extras, name normalization and missing pins.

### Round-trip a complete experiment

The [source snapshot example](README.md#export-and-import-a-complete-experiment)
uses Stage 4 synthetic data. The original ZIP had 103 payload files. A
fresh capture with the shared CSV reader had **104 payload files** plus
`manifest.json` on Python 3.14.4. It included 88 Python files, two inputs,
a lock with 13 packages, eight result tables, metadata, a text report,
an HTML page and two chart files. Re-exporting this run from a different
experiment root produced identical ZIP bytes on the same installation.

| Check | Observation |
| --- | --- |
| Import with `--verify` | The installed package reproduced both folds and the OOS net return of +1.5288%. |
| Explicit snapshot replay | All eight CSVs were byte-identical, including six daily returns, 24 position rows and five trades. |
| Local code change | A comment added to a temporary copy of `alphaforge/__init__.py` triggered `code=mismatch` and `results_status=matched`. Using the original source snapshot restored `verified`. |
| Isolated replay on the same machine | With `python -I -S -B`, only the imported source and copies of the 13 locked distributions were added to the standard library paths. All eight tables matched without the checkout, Git, original TOML or external data. |

The first four training sessions here give all three candidates zero
cumulative return. Sharpe and IC are undefined for each candidate in
that window. Selecting by either of those metrics stops the run. For a
comparison across scores, use the [longer SPY example](#comparing-training-rules).

A second check used `--snapshot-source` for all three SPY runs. Each ID
was exported to a separate ZIP and imported into a common new root.
After moving both roots, `compare-runs --require-comparable` passed all ten
checks. Replaying the imported sources matched 60 daily rows and 240
positions per run, with 63, 54 and 55 trades for cumulative return, mean
IC and Sharpe respectively. All 24 replay CSVs and the three re-exported
ZIPs matched their originals byte for byte.

To check the transport and replay evidence after running the README
commands, run the following from the project root. The file digests
validate this transfer. The separate verification report records the
freshly computed results.

```python
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

root = Path("artifacts")
run = root / "example_portable_imported"
checked = root / "example_portable_verified"
with ZipFile(root / "alphaforge_portable_example.zip") as archive:
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["format"] == "alphaforge.run" and manifest["schema_version"] == 1
    entries = manifest["files"]
    assert set(archive.namelist()) == {"manifest.json", *(f"run/{p}" for p in entries)}
    for name, entry in entries.items():
        blob = archive.read(f"run/{name}")
        assert sha256(blob).hexdigest() == entry["sha256"]
        assert len(blob) == entry["size_bytes"] and blob == (run / name).read_bytes()

meta = json.loads((run / "metadata.json").read_text())
sources = meta["research_context"]["experiment_fingerprints"]["code"]["files"]
for name, digest in sources.items():
    assert entries[f"source/alphaforge/{name}"]["sha256"] == digest
check = json.loads((checked / "verification.json").read_text())
assert check["code_source"] == check["input_source"] == "snapshot"
assert check["status"] == "verified" and len(check["tables"]) == 8
for table in check["tables"]:
    assert (checked / "replay" / f"{table}.csv").read_bytes() == (run / f"{table}.csv").read_bytes()
```

The [bundle tests](tests/test_run_bundle.py) cover a re-packaged daily
ledger with valid ZIP hashes and missing observations. Ordinary import
can restore this package for inspection. `import-run --verify` rejects it
before publication. The [source tests](tests/test_source_snapshot.py)
use a local marker to check that import and installed-code replay leave
the archived Python untouched. This local check reused the same
interpreter and installed binaries.

### GitHub Actions verification

The results below come from the former 15-job workflow. The [current PR
check](README.md#testing) runs the suite once on Python 3.14, including
the two synthetic replay experiments.

#### Frozen research acceptance

[CI #257](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341) on 2026-12-19 ran against the frozen study snapshot
[b710a5c](https://github.com/PeNgzzzzz/AlphaForge/commit/b710a5c040250b3b9a7c635e5f2944b7a8a7d863) on [PR #126](https://github.com/PeNgzzzzz/AlphaForge/pull/126).
All 15 jobs passed, including [required-checks](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155613529237).
The 14 jobs with checkouts tested the same temporary merge commit
`d5dcf81`. Its file tree matched the PR head. Each of the eight Ubuntu 26.04 environments passed
`pip check` and **1,992 tests** with `python -m pytest -q -W error`.
Pytest reported no skips or warnings. The Python links open the job logs.

| CPython | Requested pandas | Installed pandas | NumPy |
| --- | --- | --- | --- |
| [3.10.22](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737338) | `pandas` | 2.3.3 | 2.2.6 |
| [3.11.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737327) | `pandas` | 3.1.2 | 2.4.6 |
| [3.12.16](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737520) | `pandas` | 3.1.2 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737429) | `pandas` | 3.1.2 | 2.5.5 |
| [3.14.11](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737507) | `pandas` | 3.1.2 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737578) | `pandas==2.3.3` | 2.3.3 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737580) | `pandas==3.0.2` | 3.0.2 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737576) | `pandas==3.1.2` | 3.1.2 | 2.5.5 |

The [producer](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155605737132) used Ubuntu 24.04 x86-64, CPython 3.14.10 and
the [13 pinned packages](.github/replay-requirements.txt). The producer and test
matrix resolved Python 3.14 separately. Each receiver
downloaded artifact `17285988780` with the same SHA-256 digest
`e74bca5ffb815b45458318a8e4b2718897b09b7d41e42af5d4df9224ded4d9db`.

| Receiver | Expected change | Verified | Expected mismatch |
| --- | --- | ---: | ---: |
| [Baseline](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155606005141) | Only `__init__.py` changed in the control copy. Using archived code restored both runs. | 4 | 2 |
| [Python](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155606005199) | 3.14.10 to 3.13.18 | 0 | 4 |
| [Platform](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155606005148) | Linux x86-64 to macOS 15 arm64 on the same Python patch | 0 | 4 |
| [NumPy](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155606005173) | 2.4.4 to 2.4.3 in the runtime and dependency lock | 0 | 4 |
| [six](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50431459341/job/155606005139) | 1.17.0 to 1.16.0 only in the lock | 0 | 4 |

All six ZIPs matched their GitHub digests. All **22 reports** had
`results_status=matched`. Eleven sweep replays checked one table each.
Eleven walk-forward replays checked eight tables each. The **99 comparisons** found
zero differing cells at `rtol=1e-9` and `atol=1e-12`. Recomputing the
daily totals from 24 position rows and five trades reconciled six net
returns and a **+1.5288%** cumulative return on the synthetic fixture.

After this snapshot, [12 regression cases for the audit](tests/test_audit_ci_run.py)
and [two tolerance checks](tests/test_ci_experiment_replay.py)
raised the local suite to **2,006 tests**, all passing. See the [PR checks](https://github.com/PeNgzzzzz/AlphaForge/pull/126/checks)
and [offline audit procedure](README.md#audit-an-archived-matrix-run).

**Historical validation ran separately.** On macOS arm64 with Python
3.14.4, pandas 3.0.2 and NumPy 2.4.4, fresh local runs of the
[four archived studies](#numpy-255-compatibility) reproduced **83 CSVs
with 4,674,354 rows**, four text reports and four figures byte for byte.
The original prices, 13 study locks and research code were unchanged.
This comparison covers those files in the same environment. The hosted
replays use synthetic inputs and compare keyed values within tolerance.

#### Earlier PR verification

[CI #252](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401)
ran on 2026-12-15 for [PR #124](https://github.com/PeNgzzzzz/AlphaForge/pull/124)
with branch head [`bda70c8`](https://github.com/PeNgzzzzz/AlphaForge/commit/bda70c85adc307c1232d360babf9280ecce76cc4).
All 15 jobs passed, including the
[aggregate check](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152289205891).

Each Ubuntu 26.04 job below passed `pip check` and all 1,324 tests with
`python -m pytest -q -W error`. Pytest reported no warnings. The Python
links open the individual logs with the installed package versions.

| CPython | pandas requirement | Installed pandas | NumPy |
| --- | --- | --- | --- |
| [3.10.22](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285040993) | `pandas` | 2.3.3 | 2.2.6 |
| [3.11.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285041252) | `pandas` | 3.1.2 | 2.4.6 |
| [3.12.16](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285040884) | `pandas` | 3.1.2 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285041021) | `pandas` | 3.1.2 | 2.5.5 |
| [3.14.10](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285041146) | `pandas` | 3.1.2 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285041104) | `pandas==2.3.3` | 2.3.3 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285041139) | `pandas==3.0.2` | 3.0.2 | 2.5.5 |
| [3.13.18](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285041046) | `pandas==3.1.2` | 3.1.2 | 2.5.5 |

The floating and pinned 3.1.2 jobs resolved to the same pandas version
on Python 3.13. The pinned job kept 3.1.2 in that matrix independently of
newer releases.

##### Replay across runners

The [producer](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285040592)
used Ubuntu 24.04 x86-64, CPython 3.14.10 and the 13 reference pins.
Five receivers downloaded the same artifact by ID. Each logged the
producer's SHA-256 digest. All five imported the two synthetic runs,
moved the experiment index and reproduced both manifests on re-export.

| Receiver | Change detected | `verified` | Expected `mismatch` |
| --- | --- | ---: | ---: |
| [Baseline](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285340149) | Only `__init__.py` in the modified copy. Saved code restored `verified` for both runs. | 4 | 2 |
| [Python](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285340223) | CPython 3.14.10 to 3.13.18 | 0 | 4 |
| [Platform](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285340172) | Linux x86-64 to macOS 15 arm64, same Python patch | 0 | 4 |
| [NumPy](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285340124) | 2.4.4 to 2.4.3 in the runtime fingerprint and lock | 0 | 4 |
| [six](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49469206401/job/152285340152) | 1.17.0 to 1.16.0 only in the lock | 0 | 4 |

All **22** reports had `results_status=matched`. The 18 expected
mismatches identified precisely the changes above. Eleven sweep replays
checked one table each and eleven walk-forward replays checked eight each.
All 99 keyed comparisons had zero differing cells at `rtol=1e-9` and
`atol=1e-12`. Each walk-forward replay reproduced the six daily returns,
24 position rows, five trades and the synthetic +1.5288% net return.

[The first run](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/49467811406)
passed with 1,319 tests per job. Its five downloads each emitted
[Node `DEP0005`](https://github.com/actions/toolkit/issues/2003) during
automatic extraction. Downloading the raw artifact and validating both ZIP
names in Python removed the warning in all five jobs. The archived inputs,
source files, dependency locks and nine result CSVs matched byte for byte
between CI #251 and #252. [Five new tests](tests/test_ci_experiment_replay.py)
check that a valid archive preserves the bundles and that missing, duplicate,
unexpected or traversal entries are rejected before extraction.

### Cross-environment replay checks

The former CI workflow transferred
a momentum sweep and a Stage 4 walk-forward run. CPython 3.14.4 on Darwin
arm64 produced the local bundles. Both runs captured all 13 reference pins.
Using NumPy 2.4.3 on the producer caused the export check to stop before
writing a ZIP.

Four isolated receivers installed AlphaForge from the package tree without
the original TOML or market files. Each imported both runs, moved the index,
verified the results and reproduced the original payload manifests on
re-export.

| Local control | Observed difference | Installed code | Saved code |
| --- | --- | --- | --- |
| Reference interpreter and 13 pins | None | `verified` | `verified` |
| One extra comment in a temporary package copy | Only `__init__.py` | `mismatch` | `verified` |
| CPython 3.13.18 | Python version | `mismatch` | `mismatch` |
| NumPy 2.4.3 in place of 2.4.4 | NumPy in both the environment fingerprint and lock | `mismatch` | `mismatch` |
| `six` 1.16.0 in place of 1.17.0 | Only the dependency lock | `mismatch` | `mismatch` |

The reference and changed-code rows share one receiver and one saved-code
replay per experiment. This produced **18 verification reports** across
the four environments. Four returned `verified` and 14 identified the
intended differences. All 18 returned `results_status=matched`. The three
sweep candidates and eight walk-forward tables gave 81 table checks across
these repeated runs. Each replay CSV matched its original bytes locally.
The workflow used the verifier's keyed comparisons and numerical
tolerances. All walk-forward replays matched the synthetic +1.5288% net
return, 24 positions and five trades.

Two additional checks used the same sweep configuration. The Python-only
check failed when CPython 3.13 also brought newer versions of Matplotlib,
NumPy, pandas and PyArrow. Running the `six` check with only
NumPy changed also failed. The sweep results matched in both cases.
The driver stopped before launching either source snapshot. These rejected
controls are separate from the 18 reports above.

These local measurements cover two interpreters on one OS. The
[hosted replay](#replay-across-runners) adds a fifth receiver on macOS
using bundles produced on Ubuntu.

Run this in the same shell after the README commands. It uses `$py` and
`$work` to inspect all nine local walk-forward reports.

```bash
"$py" - "$work" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for scenario in ("baseline", "python", "numpy", "six"):
    paths = sorted((root / scenario / "walk-forward").glob("*/verification.json"))
    assert len(paths) == (3 if scenario == "baseline" else 2)
    for path in paths:
        check = json.loads(path.read_text())
        assert check["results_status"] == "matched"
        assert len(check["tables"]) == 8
        changes = {key: value["changed"] for key, value in check["fingerprints"].items()
                   if value["status"] == "mismatch"}
        print(scenario, path.parent.name, check["status"], changes,
              check["dependency_lock"]["changed"])
PY
```

#### NumPy 2.5.5 compatibility

**All eight former CI combinations passed
locally on 2026-12-19.** Each ran in its own macOS arm64 environment
with the repository fixtures and no downloaded research cache.
`pip check` passed throughout. With pytest 9.2.0, the unchanged command
`python -m pytest -q -W error` reported no skips or warnings.

| CPython | pandas requirement | Installed pandas | NumPy | Passed |
| --- | --- | --- | --- | ---: |
| 3.10.22 | `pandas` | 2.3.3 | 2.2.6 | 1,992 |
| 3.11.18 | `pandas` | 3.1.2 | 2.4.6 | 1,992 |
| 3.12.16 | `pandas` | 3.1.2 | 2.5.5 | 1,992 |
| 3.13.18 | `pandas` | 3.1.2 | 2.5.5 | 1,992 |
| 3.14.4 | `pandas` | 3.1.2 | 2.5.5 | 1,992 |
| 3.13.18 | `pandas==2.3.3` | 2.3.3 | 2.5.5 | 1,992 |
| 3.13.18 | `pandas==3.0.2` | 3.0.2 | 2.5.5 | 1,992 |
| 3.13.18 | `pandas==3.1.2` | 3.1.2 | 2.5.5 | 1,992 |

The project environment separately passed the same 1,992 tests on
Python 3.14.4, pandas 3.0.2 and NumPy 2.4.4. The CI workflow, dependency
constraints and replay lock were unchanged. The
[hosted checks](#github-actions-verification) describe an earlier revision.

**Reproducing the failures.** On the previous code with Python 3.13.18
and NumPy 2.5.5, rerunning the previously failing cases reproduced all 31
failures on pandas 2.3.3 and all three on pandas 3.0.2. Each raised a
`DeprecationWarning` for a NumPy time difference without an explicit unit.

| Trigger | pandas 2.3.3 | pandas 3.0.2 | Change |
| --- | ---: | ---: | --- |
| Day offsets in tests | 28 | 0 | Specify days explicitly with `unit="D"` |
| An idle portfolio in a [walk-forward ledger](src/alphaforge/cli/walk_forward_baselines.py) | 1 | 0 | Keep both dates as index levels during concatenation and restore the original column order |
| Mixed timestamp precision in [quote data](src/alphaforge/data/cap_prices.py) | 0 | 1 | Validate all three sets of session dates, then combine quotes by symbol and session |
| Missing dates in the [synthetic coverage table](tests/test_study_cap_momentum.py) | 2 | 2 | Build coverage from the anchor's actual fixture membership and calendar |

An independent clean-checkout test on the previous source also found one
failure and 21 setup errors. Four synthetic test modules validated paths
to the ignored DJIA price cache before substituting their own data.
The [shared fixture](tests/conftest.py) now supplies the files before
path validation. Historical runs retain the original file and hash checks.

The test inventory grew from 1,981 to 1,992 with all original cases
retained. The [quote tests](tests/test_cap_prices.py) cover four timestamp
resolutions, invalid dates and cases where only one provider has usable
bars. The [ledger tests](tests/test_walk_forward_baselines.py) cover an
idle equal-weight portfolio and an entirely idle book. Dropping an empty
equal-weight ledger could export a parameter as `2` instead of `2.0`.
The tests check types as well as rows. A separate three-scenario comparison
matched all 21 in-memory table schemas and CSV encodings against the
previous code on NumPy 2.4.4.

**Historical results.** With NumPy 2.5.5, both pandas 2.3.3 and 3.0.2
reproduced all 83 archived CSVs and four text reports byte for byte.
Rebuilding the two capitalization panels, claim values and quote audit
from the frozen market archive also reproduced all four input hashes.
The source and data checks used no downloads or revised research locks.

| Frozen study | CSVs | Rows per run |
| --- | ---: | ---: |
| [Four-year walk-forward](#four-year-validation) | 8 | 228,322 |
| [Market capitalization](#momentum-across-market-caps) | 29 | 2,183,148 |
| [Exit settlement and retraining](#exit-settlement-and-local-retraining) | 39 | 2,257,940 |
| [Vacant seats and missing returns](#vacant-seats-and-missing-returns-together) | 7 | 4,944 |
| **Total** | **83** | **4,674,354** |

Each study also ran on both code revisions in four environments. These
were the three pinned pandas jobs above and the original project environment.
Within each environment all 83 CSVs, four text reports and four PNGs
matched byte for byte. That gives **332 identical CSV pairs**. Metadata
recorded the changed source hashes and Git state where applicable.

Changing the environment gives a separate comparison. Both revisions
on pandas 3.1.2 matched 76 of the 83 archived CSVs byte for byte. The
remaining seven differed only in `train_mean_ic` or `test_mean_ic`,
by at most `1.39e-16` after parsing as binary64. The same cells differed
before the fix. All selected lookbacks, trades, returns, settlement
results and joint sensitivity bounds matched. PNGs can differ between
Matplotlib 3.10.9 and 3.11.2.

**Checking research output.** Run the [four-year study](README.md#run-the-frozen-four-year-study)
in each checkout using the same environment, prepared inputs and two fresh
output directories. This check includes the table inventory, column order,
row order and printed precision. Use the two output paths as arguments.

```bash
python - "$before_dir" "$after_dir" <<'PY'
from pathlib import Path
from hashlib import sha256
import sys

def tables(directory):
    return {p.name: sha256(p.read_bytes()).hexdigest()
            for p in Path(directory).glob("*.csv")}

before, after = (tables(path) for path in sys.argv[1:3])
changed = sorted(k for k in before.keys() | after.keys()
                 if before.get(k) != after.get(k))
assert len(before) == 8 and not changed, changed
print(f"{len(before)} identical CSVs")
PY
```

**Experiment replay.** Two exports built from the previous and revised
sources used identical input CSVs, dependency locks and nine result CSVs.
Of the 127 packaged Python files, only the two modules linked above changed.
The revised packages then went through four local receivers without the
original config and input directories. All 18 reports matched on results,
including 14 that detected the expected code or environment change.
All 81 repeated CSV comparisons were byte-identical.

#### Local test matrix

The former workflow tested five Python versions with floating dependencies
and three additional pandas versions on Python 3.13. The pinned versions
kept the older CSV parser under test as new pandas releases appeared.

This earlier local run preceded the five outer ZIP tests. Each row
used a fresh virtual environment on macOS arm64, installed
the project and the indicated pandas requirement together, ran `pip check`
and executed `python -m pytest -q -W error`. The floating rows show what
pip selected for this run. Only the pandas requirement differs between
the three pinned install commands. Transitive dependencies can still vary.

| Python | pandas requirement | Resolved pandas | NumPy | Passed | Warnings |
| --- | --- | --- | --- | ---: | ---: |
| 3.10.22 | `pandas` | 2.3.3 | 2.2.6 | 1,319 | 0 |
| 3.11.18 | `pandas` | 3.1.2 | 2.4.6 | 1,319 | 0 |
| 3.12.16 | `pandas` | 3.1.2 | 2.5.5 | 1,319 | 0 |
| 3.13.18 | `pandas` | 3.1.2 | 2.5.5 | 1,319 | 0 |
| 3.14.11 | `pandas` | 3.1.2 | 2.5.5 | 1,319 | 0 |
| 3.13.18 | `pandas==2.3.3` | 2.3.3 | 2.5.5 | 1,319 | 0 |
| 3.13.18 | `pandas==3.0.2` | 3.0.2 | 2.5.5 | 1,319 | 0 |
| 3.13.18 | `pandas==3.1.2` | 3.1.2 | 2.5.5 | 1,319 | 0 |

The same eight requirements also resolved to Linux x86-64 wheels in
a separate dependency check. The [hosted matrix](#github-actions-verification)
records the actual Ubuntu test runs.

**What the matrix caught.** The first run with pandas 2.3.3 and NumPy 2.5.5
failed seven parameterized cases in [the verification tests](tests/test_verify_run.py).
They all built the same extra holding by concatenating a row whose
delayed target date was missing. That operation triggered a NumPy
`DeprecationWarning` inside pandas. A separate check held Python 3.13.18,
pandas 2.3.3 and pytest 9.2.0 constant and changed only NumPy.

| Construction of the extra holding | NumPy 2.2.6 | NumPy 2.5.5 |
| --- | ---: | ---: |
| Concatenate a single row with a missing date | 7 passed | 7 failed |
| Copy the holding by position and change its symbol | 7 passed | 7 passed |

The old and new fixtures produced identical CSV bytes in all five
environments checked. The comparison rules and numerical tolerances
stayed the same.

**Warning controls.** Before the CSV compatibility fix, the 1,307-test
suite reported one warning on pandas 2.3.3 and 1,797 on pandas 3.1.2.
A separate check used the old index writer and an unmarked test that
appends a sweep after a walk-forward run. With `pytest -q` the test passed
despite the warnings. With `-W error` it failed on the pandas 2.3.3
concatenation warning and the pandas 3.1.2 `float_precision` warning.
Removing only that CSV argument exposed a second pandas 3.1.2 warning
about assigning incompatible types. The current writer passed the same
check on all three pinned versions.

The [workflow tests](tests/test_project_metadata.py) also run the CI
command on temporary tests that emit `FutureWarning`, `DeprecationWarning`
and `RuntimeWarning`. Each must fail for the expected reason, even without
a test-specific warning filter.

### CSV precision and parameter ranking

**Reading stored scores.** `0.1` and `0.10000000000000002` are adjacent
float64 values. Treating them as a tie can change the winning parameter
and the ordering of experiments. The [sweep regression](tests/test_cli_comparison.py)
puts the higher score on candidate 2 of the older run. After a CSV reload,
candidate 2 wins and the older run ranks first. With an exact tie,
[walk-forward selection](tests/test_walk_forward_report.py) gives the
candidates the same rank and selects the first in `--values` order, even
when the CSV rows are reversed. An undefined Sharpe stays blank.

**Tied sweep returns.** The in-sample sweep uses Sharpe, mean IC and
then the smaller parameter value to break ties. The comparison used to
pick the first CSV row with the highest return. In the regression case
with two 10% returns and Sharpe ratios of 0.7 and 1.1, the summary now
selects candidate 2 in either row order, matching the saved metadata.

**Cash-only candidates.** With the ten dates in `momentum_example.toml`,
lookbacks `12 11` both returned zero. Candidate 11 won the final tie.
Sharpe, mean IC and `ic_ir` remained undefined. A second sweep with
lookbacks `10 2 1` selected 2. After ZIP export, verified import, index
relocation and reversing the candidate rows, the installed and archived
code both verified each sweep. Ranking the two runs by return succeeded.
Ranking by Sharpe or mean IC stopped because the first run lacked both
scores.

Run this check from the repository root. The hexadecimal comparison also
distinguishes positive and negative zero.

```python
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from alphaforge.common.csv_io import read_csv_round_trip

scores = [0.1, math.nextafter(0.1, math.inf), 0.0, -0.0]
with TemporaryDirectory() as directory:
    path = Path(directory) / "scores.csv"
    pd.DataFrame({"score": scores}).to_csv(path, index=False)
    loaded = read_csv_round_trip(path)["score"]
    assert [x.hex() for x in loaded] == [x.hex() for x in scores]
    assert loaded.idxmax() == 1
```

**Appending runs.** The [mixed index test](tests/test_cli_artifacts.py)
alternates sweeps and walk-forward runs. It checks the original cell text,
the position of a new path column, empty fields and agreement with
`registry.json`. One earlier SPY index stored `0.0471694090421452` for
the mean IC run. Its `metadata.json` retained `0.04716940904214528`.
The [writer](README.md#csv-precision-and-experiment-indexes) now preserves
existing fields. It cannot recover digits missing from an older index.

For a migration check, four successive imports into a copy of that index
used pandas 3.1.2, 2.3.3, 3.0.2 and 3.1.2. The index grew from three to
seven rows and gained four columns for the lock and snapshots. Every prior
cell kept its text after each import. The three SPY runs remained comparable.
The three new Stage 4 runs had identical returns but `compare-runs` still
flagged their different environments.

**Recomputing results.** On pandas 2.3.3, 3.0.2 and 3.1.2, the
[three SPY runs](#comparing-training-rules) loaded all 90 candidate
scores exactly as recorded. Replaying the runs with the updated code
preserved all 30 decisions and every candidate rank. The daily returns,
positions and trades matched byte for byte. All eight tables per run
passed the numerical checks in `verify-run`. In the Python 3.13.18 environment,
the largest absolute difference in recomputed IC, turnover or cost
fields in `results.csv` and `candidate_folds.csv` was about `2.22e-16`.
The saved code fingerprints predate the change, so the historical runs report
`results_status=matched` with an overall `mismatch`.

### Walk-forward training replay benchmark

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

**Local measurements.** The two source trees shared the same correctness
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

**Equality checks.** Every trial, including warm-ups, compares with the
first reference run for the same case. The script checks the fold results,
candidate grid, parameter summary, daily test ledger, positions, trades,
attribution and cost sensitivity plus the overall summary. It uses exact
pandas comparisons with the original row order, column order and dtypes.
All four cases passed, including the warm-ups and all 40 measured runs.

In a separate CLI check, both source trees ran the
[three US selection rules](#comparing-training-rules). All 24 CSV files
matched byte for byte, as did the HTML, text, chart and chart manifest
for each run. Only the code fingerprint in `metadata.json` changed.
`verify-run` verified all three optimized bundles. The eight replayed
CSVs for each also matched the originals byte for byte.

**Reproduce.** From the repository root with the project installed, run

```sh
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg \
  ./.venv/bin/python -W error scripts/benchmark_walk_forward.py \
  --case us synthetic16 synthetic64 daily --repeats 5 \
  --output artifacts/walk_forward_training_benchmark/local.json
```

The [script](scripts/benchmark_walk_forward.py) defaults to the independent
per-window evaluator in the current checkout. To compare source trees as
in these measurements, add `--baseline-src /path/to/pre-change/src`.
The reference driver matches `76cdeab:src/alphaforge/cli/walk_forward.py`.
Keep the rest of the package identical. The JSON records individual
samples, environment, input hashes and both driver hashes. For a shorter
check, use `--case us --repeats 1`.

### Daily walk-forward reconciliation

The [weekly walk-forward example](README.md#export-daily-walk-forward-holdings-and-trades)
uses `stage2_execution_example.toml`. It produces 6 daily rows, 24 position
rows across four symbols and 4 trades. The selected lookback changes from
1 to 2 on January 10. AAPL starts that day at the previous close's weight
of 0.381627 and carries it through the rebalance check without trading.

| Return date | Fold | AAPL starting weight | AAPL trade | AAPL post-return weight | Portfolio turnover | Portfolio trading cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024-01-08 | 1 | 0.000000 | +0.375794 | 0.378743 | 0.750000 | 0.00037500 |
| 2024-01-09 | 1 | 0.378743 | 0 | 0.381627 | 0 | 0 |
| 2024-01-10 | 2 | 0.381627 | 0 | 0.382289 | 0 | 0 |
| 2024-01-15 | 3 | 0.387816 | +0.116065 | 0.505703 | 0.237449 | 0.00011872 |

On January 15, the portfolio buys 0.116065 of AAPL and 0.121384 of XOM.
Their total turnover of 0.237449 costs about 0.00011872 at 5 bps. These
figures are fractions of portfolio value. The daily NAV continues through
all three windows and ends at 1.067112.

The [HTML report](README.md#read-a-walk-forward-html-report) shows **6.71%**
net return, **98.74%** total turnover and **4.94 bp** of costs. The only
marker connects the January 9 decision close to the January 10 test date,
when the lookback changed from 1 to 2. There is no bar on that date.
The January 15 bars show turnover and costs without a parameter change.

After running the example, the following check reconciles all six daily rows,
including the four dates with no trades.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward")
daily = read_csv_round_trip(root / "oos_daily.csv").set_index("date")
positions = read_csv_round_trip(root / "oos_positions.csv").groupby("date")
trades = read_csv_round_trip(root / "oos_trades.csv").groupby("date")
executed = trades[["turnover", "trading_cost"]].sum().reindex(daily.index, fill_value=0)
gross = positions["position_return_contribution"].sum()
cost = executed["trading_cost"] + positions["borrow_cost_contribution"].sum()
np.testing.assert_allclose(executed["turnover"], daily["turnover"], atol=1e-12)
np.testing.assert_allclose(cost, daily["transaction_cost"], atol=1e-12)
np.testing.assert_allclose(gross - cost, daily["net_return"], atol=1e-12)
```

### Tracing a trade across folds

Run the two [Quick Start commands](README.md#quick-start), then open
`artifacts/aapl_walk/index.html#cross-fold-trades`. The example rebalances
weekly, spreads trades over three periods and applies a monthly turnover
budget. Its 60 test dates produce 240 position rows and 63 weight changes.
Five trades cross a fold boundary. The table includes the ten earlier
trades from those same decisions for context.

In `oos_trades.csv`, filter for `symbol = AAPL` and `decision_date = 2026-02-27`.
Fold 3 set a target weight of 48.4851%. Each day's price movement changes
how much of the target remains to be bought.

| Return date | Decision fold | Return fold | Starting weight | Weight change (pp) | Trading cost (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026-03-02 | 3 | 3 | 0.7706% | +15.9048 | 0.4771 |
| 2026-03-03 | 3 | 3 | 16.5297% | +15.9777 | 0.4793 |
| 2026-03-04 | 3 | 4 | 32.6145% | +15.8706 | 0.4761 |

**Which fold pays?** The March 4 row covers the March 3 close through the
March 4 close, the first return interval of fold 4. The original decision
stays in fold 3. Under the [example fees](configs/alpha_vantage_us_equities_example.toml),
the last buy costs `0.158706 × (1 bp commission + 2 bp slippage) = 0.4761 bp`.
The other trades that day are an MSFT sale and an XOM purchase. Summing
all three unrounded fees gives **0.9957 bp** in `oos_daily.csv`.
Fold 4 spans March 4–11 and records **3.9982 bp** in `results.csv`.
Net returns already include these fees.

To check the figures from the repository root, run this in the project
Python environment.

```python
from pathlib import Path
from alphaforge.common.csv_io import read_csv_round_trip

run = Path("artifacts/aapl_walk")
trades = read_csv_round_trip(run / "oos_trades.csv")
daily = read_csv_round_trip(run / "oos_daily.csv").set_index("date")
folds = read_csv_round_trip(run / "results.csv").set_index("fold_index")
day = trades.loc[trades.date == "2026-03-04"]
last_buy = day.loc[day.symbol == "AAPL"].iloc[0]
assert last_buy.decision_date == "2026-02-27"
assert (last_buy.decision_fold_index, last_buy.fold_index) == (3, 4)
assert abs(day.trading_cost.sum() - daily.loc["2026-03-04", "trading_cost"]) < 1e-12
fees = daily.loc[daily.fold_index == 4, "transaction_cost"].sum()
assert abs(fees - folds.loc[4, "test_transaction_cost"]) < 1e-12
print([round(float(cost) * 10_000, 4) for cost in (last_buy.trading_cost, day.trading_cost.sum(), fees)])
# [0.4761, 0.9957, 3.9982]
```

The second command prints the [replay checks](README.md#verify-a-saved-experiment).
Check the summary and all eight tables, including the decision fields in
`oos_trades.csv`. To keep a copy, append `--artifact-dir artifacts/aapl_replay`
to that command. Choose a new or empty directory for each saved verification.
It contains `report.txt`, `verification.json` and the replayed CSV files.

Across ten folds, net NAV ends at **0.989417** from 1.0,
turnover sums to **600%** and costs sum to **18 bp**. The three switches all
fall on days with zero turnover.

| Decision close | First test date marked on the chart | Lookback | Fold |
| --- | --- | ---: | ---: |
| 2026-02-23 | 2026-02-24 | 5 → 20 | 3 |
| 2026-03-27 | 2026-03-30 | 20 → 10 | 7 |
| 2026-04-15 | 2026-04-16 | 10 → 5 | 9 |

### Fill timing and reselection

**Changing both timing rules moved cumulative net return by +6.3827 percentage
points.** Delaying execution with the original lookbacks held fixed accounts
for **+1.1015 points**. Changing the training assumption and selecting again
under that delayed execution rule accounts for the remaining **+5.2812 points**.
The split depends on which change comes first.

Reproduce the [study](README.md#separate-fill-delay-from-reselection) with
the local [US example](configs/alpha_vantage_us_equities_example.toml).
Use new or empty output directories.

```bash
./.venv/bin/python scripts/study_fill_timing.py --artifact-dir artifacts/fill_timing
./.venv/bin/python scripts/study_fill_timing.py --selection-metric mean_ic \
  --artifact-dir artifacts/fill_timing_ic
```

The first run ranks 5-, 10- and 20-day momentum by training cumulative
net return. Each 40-day training window is followed by six test days.
The four portfolios share the same 60 test dates from February 5 through
May 1, 2026. SPY returned **+5.0219%** over those dates, including days
the portfolios held cash.

| Training rule | OOS `close` | OOS `next_close` | Delay at fixed selection (pp) |
| --- | ---: | ---: | ---: |
| `close` | −1.0583% | +0.0432% | +1.1015 |
| `next_close` | +0.4402% | +5.3243% | +4.8842 |
| Reselect at fixed execution (pp) | +1.4985 | +5.2812 | |

Each cell compounds its own daily net returns from cash. The two diagonal
cells reproduce ordinary walk-forward runs. The other two reuse the exact
sequence of winners from their row with a different OOS fill rule. Fees
apply to the resulting trades. Each portfolio carries positions, pending
trades and its remaining monthly turnover budget across fold boundaries.

**Reading the table in the opposite order** gives +1.4985 points for
reselection at `close`, followed by +4.8842 points for delay. The difference
between the two delay effects is the **interaction of +3.7826 points**.
Equivalently, it is the difference between the two reselection effects.
Each two-step calculation already includes this interaction. All differences
use unrounded returns.

#### What changed in training and execution

The training runs disagreed in **7 of 10 folds**. In fold 1 the 5-day and
20-day candidates returned +11.4461% and +6.1518% in training under `close`.
With `next_close` those scores were +5.0403% and +6.1097%, reversing the
choice. All 60 candidate scores are in `training_scores.csv`.

| Training rule | Winning lookbacks in folds 1 through 10 |
| --- | --- |
| `close` | 5, 5, 20, 20, 20, 20, 10, 10, 5, 5 |
| `next_close` | 20, 20, 20, 5, 5, 5, 5, 5, 5, 5 |

With `signal_delay = 1`, `close` assumes a signal formed at close `t` can
trade at that close. A signal available only after the close cannot meet
that assumption. `next_close` adds one portfolio session. The weekly
rebalance schedule still determines when a new three-period plan starts.
The first return in each week can therefore use a different target.

For example, filter `oos_trades.csv` to `training_fill_timing = close`,
`symbol = AAPL` and `date = 2026-03-02`. Both entries use the 20-day
lookback from fold 3. The ledger date is the end of the return interval.

| OOS rule | Target date | Target weight | Starting weight | First buy (pp) |
| --- | --- | ---: | ---: | ---: |
| `close` | Feb 27 | 48.4851% | 0.7706% | +15.9048 |
| `next_close` | Feb 26 | 49.6209% | 1.4975% | +16.0411 |

Both portfolios trade one third of their respective gaps. Their starting
weights already differ because of earlier trades and price drift. Shifting
the original returns by one row would miss both effects.

The daily turnover cap is 1.0 and the monthly budget is 2.0. Commission and
slippage cost 1 and 2 bp per unit of absolute traded weight. In the
`next_close` training / `close` execution cell, turnover totaled 5.0551
and daily fees summed to 15.1652 bp. Each other portfolio used 6.0 turnover
and paid 18.0000 bp in daily fees. Those fees are already in the net returns.

#### Check the decomposition

After the first command, compound the daily ledger independently of
`results.csv` and check the two orders of changes in decimal units.

```python
from math import isclose
from pathlib import Path
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/fill_timing")
daily = read_csv_round_trip(root / "oos_daily.csv")
effects = read_csv_round_trip(root / "effects.csv").set_index("effect").return_delta
paths = daily.pivot(
    index="date", columns=["training_fill_timing", "oos_fill_timing"], values="net_return"
)
assert paths.shape == (60, 4) and paths.notna().all().all()
net = (1 + paths).prod() - 1
base = net["close", "close"]
delay = net["close", "next_close"]
reselect = net["next_close", "close"]
both = net["next_close", "next_close"]
assert isclose(delay - base, effects["delay_with_close_training"])
assert isclose(reselect - base, effects["reselection_with_close_oos"])
assert isclose(both - delay, effects["reselection_with_next_close_oos"])
assert isclose(both - reselect, effects["delay_with_next_close_training"])
assert isclose(both - base, effects["joint_change"])
assert isclose((both - reselect) - (delay - base), effects["interaction"])
```

**Control.** The second command selects by mean training IC. Fills do not
enter that score. Both training rules selected the same lookback in all ten
folds, giving identical returns within each column. The reselection effects
and interaction were zero.

**Limits.** This compares assumptions on one sample of AAPL, MSFT, NVDA and
XOM. Adjacent training windows overlap by 34 days. The paths reuse the same
test period and depend on the rebalance schedule, costs and limits. The
observed difference cannot establish that waiting earns a premium. Choosing
a trading rule from these results would require a fresh holdout.

### Four-year validation

**Rolling selection trailed both preselected baselines.** Over 1,002 test
sessions from January 4, 2021 through December 26, 2024, its compounded
net return fell **23.70 percentage points** short of equal weights and
**17.53 points** short of fixed 20-day momentum. Its maximum drawdown was
10.65 points shallower than fixed 20-day momentum. Equal weights had the
smallest drawdown of all five portfolios.

![Cumulative net return and drawdown of rolling selection, equal weights and fixed 20-day momentum on historical Dow members](artifacts/showcase_multiyear.png)

| Portfolio | Net return | Annualized | Sharpe | Max drawdown | Turnover | Cost (bp) | Days limited by monthly budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk-forward | +22.81% | +5.30% | 0.35 | −25.31% | 96.00 | 288.00 | 459 |
| Same-pool equal weight | +46.50% | +10.08% | 0.75 | −21.41% | 6.18 | 18.53 | 0 |
| Fixed 5 days | +1.10% | +0.28% | 0.12 | −30.41% | 96.00 | 288.00 | 488 |
| Fixed 10 days | +11.15% | +2.69% | 0.23 | −26.81% | 96.00 | 288.00 | 474 |
| Fixed 20 days | +40.33% | +8.90% | 0.50 | −35.96% | 96.00 | 288.00 | 445 |

SPY returned **+70.34%** on the same dates, including the first return
from the last training close. SPY is an external total-return reference
with no simulated trading charges. Annualization uses 252 sessions and
Sharpe uses the sample standard deviation and a zero risk-free rate.
Spreads use unrounded cumulative returns.

| Calendar year | Sessions | Walk-forward | Equal weight | Fixed 5 | Fixed 10 | Fixed 20 | SPY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 252 | +1.85% | +17.48% | +1.30% | +10.65% | −5.78% | +28.74% |
| 2022 | 251 | +5.29% | −6.67% | +20.09% | −3.30% | −10.96% | −18.17% |
| 2023 | 250 | +7.04% | +16.59% | +7.92% | +8.36% | +28.64% | +26.19% |
| 2024 through Dec 26 | 249 | +6.99% | +14.61% | −23.00% | −4.13% | +30.03% | +28.14% |

The rolling portfolio led fixed 20 days at the end of 2022, with wealth
of 1.0723 against 0.8389 per initial unit. Fixed 20 gained more than 28%
in each of the next two calendar slices, reversing the ranking. Each year
compounds its own daily net returns while the underlying simulation keeps
positions, pending trades and execution limits across year-end.

#### Rules fixed before the first run

The [study file](configs/studies/djia_walk_forward.toml) and [input lock](configs/studies/djia_walk_forward.lock.json)
were recorded locally before computing these results. The evaluation dates
precede the 2026 timing example and share no sessions with it. This is
retrospective rolling validation. The lock detects changes against the
saved reference and provides no independent timestamp or proof of authorship.

* **Training.** The first 40 sessions run from November 4 through December
  31, 2020. Rank the trailing 40 net returns of each fixed candidate's
  continuous training simulation by compound growth. Break ties in the order
  5, 10, 20. The first window includes signal warm-up. Each step advances
  six sessions, leaving 34 in common with the preceding training window.
  There are 167 non-overlapping six-session tests. December 27, 30 and 31,
  2024 cannot fill another window and are excluded from all returns.
* **Targets.** Rank eligible stocks by trailing total return and take two.
  Subtract the smaller selected score, add one to each, normalize and cap
  each target at 60%. The fixed portfolios keep this construction and
  use one lookback throughout. The primary fixed reference is 20 days.
  Equal weight gives every eligible stock a target of 1/30, independent
  of its score. It measures a broader, less concentrated alternative to
  stock selection. It does not replicate the price-weighted DJIA.
* **Execution.** Five independent books start OOS in cash. With
  `signal_delay = 1` and `next_close`, a decision at close `t` can first earn
  the return from `t+1` to `t+2`. Ledger dates mark the end of that interval.
  Start a plan on the first session of each week and trade toward its
  target over three sessions. Cap total absolute weight changes at 1.0
  per day and 2.0 per month. Charge 1 bp commission and 2 bp slippage per
  unit of actual turnover. Mark outstanding holdings at the final close.
  There is no forced exit or transfer from a training portfolio.

The 5-, 10- and 20-day lookbacks won 44, 49 and 74 folds. Of 38 changes,
28 had zero turnover on the new fold's first date. All four momentum
portfolios exhausted the budget in all 48 months. Their cost sums therefore
match at `48 × 2 × 3 = 288` bp. The dates, holdings and realized returns
still differ. The sum of daily charges measures fees and slippage before
compounding. It cannot be subtracted directly from cumulative gross return.

#### Historical membership and price basis

The [membership table](data/raw/djia_memberships_2020_2024.csv) starts with
the 30 names in the [October 2020 DIA holdings filed with the SEC](https://www.sec.gov/Archives/edgar/data/1041130/000119312520321524/d41971dn30d.htm).
It records three subsequent entrants as initially ineligible. S&P Dow Jones
Indices announced two sets of changes effective before the market opened.

| Effective date | Added | Removed | First eligible decision after the one-session lag |
| --- | --- | --- | --- |
| [February 26, 2024](https://press.spglobal.com/2024-02-20-Amazon-com-Set-to-Join-Dow-Jones-Industrial-Average-Uber-to-Join-Dow-Jones-Transportation-Average) | AMZN | WBA | February 27 |
| [November 8, 2024](https://press.spglobal.com/2024-11-01-NVIDIA-and-Sherwin-Williams-Set-to-Join-Dow-Jones-Industrial-Average-Vistra-to-Join-Dow-Jones-Utility-Average) | NVDA, SHW | INTC, DOW | November 11 |

Every session after the first has 30 eligible stocks. The first has no
prior session to filter on. Pre-entry prices can warm up momentum and
post-removal prices mark any residual holdings. For example, the equal-weight
plan based on February 29 adds 1.1111 percentage points of AMZN on the
March 4 ledger date. The March 6 row reaches 3.3333% AMZN and zero WBA.
Eligibility changes, decisions and executions have separate dates.

The [price release](https://github.com/Johnbrick123/sp500-data) supplies
adjusted closes for the 33 stocks and SPY. This slice labels WBA as Tiingo
and the other names as Yahoo. The [preparation step](src/alphaforge/data/total_return_panel.py)
sets each series to 100 on November 4, 2020 and rounds indexed OHLC to
six decimals. The original open, high and low retain their ratios to close.
Volume stays in source units and never sets a liquidity limit here. SPY
also needs November 3 to compute the first input return.

These levels already reflect splits and distributions. A check against
the unrounded source found three differences above `1e-10` from the simple
cash-dividend return formula. MRK on June 3, 2021, IBM on November 4, 2021
and MMM on April 1, 2024 coincide with [spin-offs recorded by the source](https://github.com/Johnbrick123/sp500-data/blob/main/spinoffs.csv).
The engine uses the supplied adjustment once. These indexed prices cannot
serve as actual fill prices.

**Limits.** The script requires complete quotes for every name across the
entire panel. A missing quote or a source flag for a carried quote stops
preparation. No member requires a delisting payoff in this interval.
Index removal alone does not
imply delisting. Public historical membership and a later adjusted-price
snapshot cannot rule out revisions or survivorship bias. The 167 tests
share training observations and execution state, so they cannot be
treated as 167 independent experiments. A new rule chosen after seeing
these results would need a fresh evaluation period.

#### Reconcile the five paths

[Run the study](README.md#run-the-frozen-four-year-study) and check the
saved ledgers. This example uses the original output directory.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_multiyear")
daily = read_csv_round_trip(root / "oos_daily.csv")
results = read_csv_round_trip(root / "results.csv").set_index("portfolio")
paths = daily.pivot(index="date", columns="portfolio", values="net_return")
assert paths.shape == (1002, 5) and paths.notna().all().all()
net = (1 + paths).prod() - 1
np.testing.assert_allclose(net, results.loc[net.index, "cumulative_return"], atol=1e-12, rtol=0)
monthly = daily.groupby(["portfolio", "turnover_budget_period"]).turnover.sum()
assert len(monthly) == 5 * 48
np.testing.assert_allclose(monthly.drop("equal_weight"), 2.0, atol=1e-12, rtol=0)
np.testing.assert_allclose(daily.transaction_cost, daily.turnover * 0.0003, atol=1e-12, rtol=0)
for baseline in ["equal_weight", "fixed_20"]:
    print(baseline, round(100 * (net.walk_forward - net[baseline]), 2), "pp")
```

On CPython 3.14.4 with NumPy 2.4.4 and PyArrow 24.0.0, the original
Parquet snapshot and the prepared inputs produced identical CSVs under
pandas 3.0.2. The SHA-256 of `results.csv` was
`abc14c5e9edfcf14f310663d164c4a1f3c5809d83bc316c48fbd6d96ea8870e3`.
The same local run under pandas 2.3.3 matched all eight tables byte for
byte. With pandas 3.1.2 only the mean IC columns in the training and fold
tables differed, by at most `1.39e-16`. All training choices, returns,
positions and trades matched exactly.

### Four-year return gap attribution

**The monthly budget helped both momentum portfolios, but helped fixed
20-day momentum more.** Without it, rolling beat fixed by **7.074 percentage
points**. With the original budget, rolling trailed by **17.529 points**.
The difference between those comparisons is **−24.603 points**.

![Fixed and rolling momentum before and after the monthly turnover budget, with the five contributions to the rolling versus equal-weight gap](artifacts/showcase_return_gap.png)

[Reproduce the analysis](README.md#attribute-the-four-year-return-gap)
using the [frozen study](#four-year-validation). Each cell below starts
from cash on the same test calendar and maintains its own inventory and
pending trades. Training uses the original score weights and monthly budget
once. Every rolling counterfactual then uses those same 167 winners.
The daily turnover limit stays at 1.0 in both columns.

| Target portfolio | Monthly budget off | Original monthly budget | Change (pp) | Turnover off → original |
| --- | ---: | ---: | ---: | ---: |
| All eligible stocks, equal | +46.50% | +46.50% | 0.00 | 6.18 → 6.18 |
| Fixed 20 days, top two equal | +2.78% | +39.52% | +36.74 | 215.30 → 96.00 |
| Fixed 20 days, top two by score | +2.19% | +40.33% | +38.14 | 215.39 → 96.00 |
| Rolling, top two equal | +9.01% | +22.25% | +13.24 | 283.91 → 96.00 |
| Rolling, top two by score | +9.27% | +22.81% | +13.54 | 283.76 → 96.00 |

**Selection and concentration.** Holding the original budget and 20-day
lookback fixed, moving from the full pool to the two highest-ranked stocks
at equal weights cost **6.983 points**. Score weighting those same two
stocks added **0.816 points**. This leaves the fixed portfolio **6.166
points** behind the pool. Switching to rolling lookbacks then cost another
**17.529 points**, bringing the observed shortfall to **23.695 points**.

The first step changes both the identity and number of stocks held.
It cannot isolate a universal concentration penalty. The effective number
of holdings averages 30.00 for the pool, 2.27 for fixed score and 2.45 for
rolling score with the original budget. We compute `sum(w)² / sum(w²)`
from realized long weights after trades and before each daily return,
excluding days in cash. Old positions can remain while new targets enter.

#### Separate the monthly budget from the rolling rule

To give the budget its own term, start with **fixed 20 days and no monthly
budget**. Compare every momentum portfolio with the equal-weight pool
under the same budget. The pool never reached the cap on this sample.
It is replayed under both settings so any effect on the pool is subtracted
from the budget effect on the selected portfolio.

| Component of rolling minus pool (pp) | Gross | Signed cost effect | Net |
| --- | ---: | ---: | ---: |
| Select the top two at equal weights | −38.164 | −5.554 | −43.719 |
| Weight those stocks by score | −0.602 | +0.015 | −0.587 |
| Add the budget to fixed 20 days | +35.235 | +2.905 | +38.140 |
| Switch to rolling with the budget off | +9.469 | −2.394 | +7.074 |
| Budget × rolling interaction | −26.827 | +2.224 | −24.603 |
| **Observed rolling minus pool** | **−20.890** | **−2.805** | **−23.695** |

The interaction can be checked in either direction. The rolling advantage
changed from +7.074 to −17.529 points. The budget benefit changed from
+38.140 points for fixed to +13.537 for rolling. Both differences give
−24.603 points. The first five rows sum to the observed gap. The comparison
at the original budget already includes the interaction. All differences
use unrounded values.

**Does the reversal depend on score weighting?** With both portfolios
targeting 50% in each of their two chosen stocks, rolling still went from
**+6.232** to **−17.263 points** relative to fixed. That accounts for
**−23.495 points** of the interaction. Allowing score weights changed
the interaction by a further **−1.108 points**. The reversal survives
holding target breadth and sizing constant.

The budget changed which stocks earned returns. Of the **+38.140 points**
on the fixed path, **+35.235** came from gross contributions and **+2.905**
from the cost difference. Each day we multiply the gross return and the
negative cost by that portfolio's prior net wealth relative to initial
capital. This accounts for different capital bases across paths. The
gross column includes the effect of previously paid costs on capital.
It is distinct from a separate zero-cost backtest.

#### Trace the gap across years and stocks

| Year | Selection | Sizing | Budget | Rolling | Interaction | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | −22.086 | −0.106 | −1.064 | +0.389 | +7.236 | −15.631 |
| 2022 | −3.469 | −0.006 | +0.982 | +3.530 | +12.181 | +13.217 |
| 2023 | −8.441 | −0.494 | +14.776 | +5.429 | −21.903 | −10.634 |
| 2024 through Dec 26 | −9.722 | +0.019 | +23.446 | −2.273 | −22.118 | −10.648 |

Each row measures contributions in points of **initial OOS capital**.
These add across years without resetting wealth each January. The interaction
favored rolling in 2021 and 2022, then reversed in 2023 and 2024.

The largest negative contribution to the interaction came from CAT.
The budget increased its contribution to fixed by **9.121 points** and
reduced its contribution to rolling by **4.229 points**, a **−13.350**
point difference. WMT made the largest offsetting contribution at
**+5.925 points**. These are differences in portfolio contributions,
so they depend on how much each portfolio held and when.

In `symbol_effects.csv`, NKE contributed **+18.222 points** to the
fixed portfolio's budget effect across the full period. A single
trade sequence illustrates how that happened. On December 12, 2022,
the fixed 20-day portfolio exhausted its monthly budget. Both versions
of the December 15 decision targeted zero NKE. The version with the
budget off sold over three ledger dates. The other retained its position.

| Ledger date | NKE weight with budget off | With original budget |
| --- | ---: | ---: |
| Dec 19, 2022 | 33.9867% | 49.6241% |
| Dec 20, 2022 | 16.8042% | 48.8070% |
| Dec 21, 2022 | 0.0000% | 48.5048% |

On December 21 the adjusted NKE return was **+12.1791%**. The remaining
position contributed **+5.9074 points** of that day's gross portfolio
return. This single-day figure uses the previous close's wealth. The full
symbol attribution includes all dates and trading costs on the initial
capital basis. Individual examples illustrate path dependence and cannot
justify choosing a turnover limit on the same sample.

#### Check the return gap

After [running the analysis](README.md#attribute-the-four-year-return-gap),
this check rebuilds returns from the daily ledger, verifies both
interaction calculations and ties each effect to its annual and stock totals.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_return_gap")
daily = read_csv_round_trip(root / "oos_daily.csv")
effects = read_csv_round_trip(root / "effects.csv")
symbols = read_csv_round_trip(root / "symbol_effects.csv")
full = effects.loc[effects.period.eq("full")].set_index("effect")
returns = daily.pivot(index="date", columns=["portfolio", "budget"], values="net_return")
assert returns.shape == (1002, 10) and returns.notna().all().all()
net = ((1 + returns).prod() - 1).unstack("budget")
dynamic = net.loc["rolling_score"] - net.loc["fixed_score"]
equal = net.loc["rolling_equal"] - net.loc["fixed_equal"]
budget = net["monthly"] - net["off"]
budget -= budget["pool_equal"]
delta = full.net_contribution
gap = net.at["rolling_score", "monthly"] - net.at["pool_equal", "monthly"]
np.testing.assert_allclose(
    [delta.observed_gap, delta[full.component].sum(), delta.fixed_gap + dynamic.monthly],
    gap, rtol=0, atol=1e-12,
)
np.testing.assert_allclose(
    [dynamic.monthly - dynamic.off, budget.rolling_score - budget.fixed_score],
    delta.interaction, rtol=0, atol=1e-12,
)
for setting in ("off", "monthly"):
    selection = delta[f"selection_rolling_{setting}"] - delta[f"selection_fixed_{setting}"]
    sizing = delta[f"weighting_rolling_{setting}"] - delta[f"weighting_fixed_{setting}"]
    np.testing.assert_allclose(
        [selection, selection + sizing], [equal[setting], dynamic[setting]], rtol=0, atol=1e-12,
    )
for rows in [effects.loc[effects.period.ne("full")], symbols]:
    total = rows.groupby("effect").net_contribution.sum()
    np.testing.assert_allclose(total, delta.loc[total.index], rtol=0, atol=1e-12)
print(f"Rolling minus pool {100 * gap:+.3f} pp")
```

The [reference file](configs/studies/djia_gap_reference.json) was derived
from the earlier study before these new counterfactuals ran. It checks
the study lock and SHA-256 digests of two CSV projections. The first
contains each training cutoff, test start and end, and integer winner.
The second checks each original monthly path's dates, folds, gross
returns, turnover, costs, net returns and net NAV. Both use ISO dates,
column headers, LF line endings and no row index. Changes to those inputs
or outcomes halt the run. The diagnostic paths use the same sample as
the original study and provide no fresh out-of-sample evidence.

### Selection and concentration risk

**The fixed 20-day rule finished near the middle of the random two-stock
portfolios.** At equal weights it beat 52.3% of the weekly random draws.
Rolling selection beat 32.3%. At 5, 10, 15 and 20 stocks both rules
trailed the median random portfolio of the same size. The spread between
random outcomes shrank substantially with more holdings.

![Net momentum returns relative to random selections at six portfolio sizes, and median risk for those random selections](artifacts/showcase_breadth.png)

[Reproduce this study](README.md#test-selection-at-fixed-portfolio-sizes)
with the same 1,002 historical test dates, 167 training choices and
monthly turnover budget as the [original validation](#four-year-validation).
We specified the [grid and controls](configs/studies/djia_breadth.toml)
before computing these new paths. The earlier top-two returns were already
known. All comparisons use this one history from January 4, 2021 to
December 26, 2024.

#### Does ranking beat random selection at the same size?

For each target size K, compare the top K momentum names at equal weights
with 2,048 portfolios drawn without replacement at every weekly decision.
Each portfolio starts in cash once. It carries its own positions, unfilled
slices and remaining turnover budget. The returns below include commission
and slippage.

| K | Fixed 20d | Rolling | Random median | Fixed percentile | Rolling percentile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | +39.52% | +22.25% | +37.71% | 52.3% | 32.3% |
| 5 | +13.42% | +4.21% | +40.64% | 6.5% | 1.9% |
| 10 | +16.36% | +20.42% | +42.40% | 1.2% | 3.5% |
| 15 | +26.88% | +27.01% | +42.39% | 4.3% | 4.7% |
| 20 | +36.23% | +39.44% | +42.67% | 18.4% | 32.9% |
| 30 | +46.50% | +46.50% | +46.50% | 50.0% | 50.0% |

Percentiles count draws with lower returns plus half the ties within
`1e-12`. At 30 stocks every equal-weight path matches the eligible pool,
so the 50th percentile represents a complete tie. One stock would violate
the 60% target cap at full investment.

**Link to the earlier gap.** The rolling score portfolio trailed the
equal-weight pool by **23.695 percentage points**. Using the weekly
two-stock control, the following three differences add to the same gap.

| Step | Net contribution (pp) |
| --- | ---: |
| Full pool to median random pair, equal weights | −8.792 |
| Median random pair to rolling top two, equal weights | −15.454 |
| Rolling top two to the original score weights | +0.551 |
| **Rolling score minus pool** | **−23.695** |

The first difference includes the change in trading and holdings along
with concentration. The second measures the ranking outcome relative to
the specified selection policy. The last isolates sizing on the same
target names. This is an alternative decomposition of the [earlier
shortfall](#four-year-return-gap-attribution). Keep the two decompositions
separate.

#### How much risk comes with a shorter list?

These are the weekly random portfolios alone. Each risk statistic is
the median across individually compounded books. Return endpoints use
linear empirical quantiles.

| K | Net return p05 | Net return p95 | Annualized volatility | Max drawdown | Effective stocks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | −10.06% | +114.56% | 19.41% | −28.52% | 2.73 |
| 5 | +11.50% | +79.02% | 15.88% | −23.86% | 7.12 |
| 10 | +23.11% | +63.62% | 14.70% | −22.50% | 13.98 |
| 15 | +27.19% | +59.26% | 14.47% | −22.14% | 17.42 |
| 20 | +31.36% | +54.57% | 14.27% | −21.97% | 22.00 |
| 30 | +46.50% | +46.50% | 14.07% | −21.41% | 30.00 |

Within a draw, smaller portfolios take the first K slots of the same
random order. Comparing **2 versus 20** stocks, the two-stock book had
higher volatility in **2,048 of 2,048** pairs and deeper drawdown in
**1,668**. Its 5th–95th percentile return range spanned **124.62 points**
versus **23.21** for 20 stocks. The chance to hold an unusually strong or
weak combination is visible at both ends.

Target size and actual concentration differ. A three-session rebalance
can leave old names alongside new ones, especially after a monthly budget
binds. Effective stocks use `sum(w)² / sum(w²)` after trades and before
daily returns, averaged over invested dates. The median two-stock random
book had 2.73 effective holdings, compared with 2.27 for fixed and 2.45 for
rolling momentum at equal weights. Median turnover was 96.00 for each
random size through 20 stocks and 6.18 for the full pool. Volatility uses
sample standard deviation times `sqrt(252)`. Drawdown includes opening
capital.

#### Control for repeated names and sizing

A fresh random draw can replace more names than a momentum rule. The
**persistent** control randomly maps the 30 eligible slots once per draw
and uses that mapping on every ranked list. While the pool is unchanged
it preserves name overlap and the target weight changes under relabeling.
When membership changes, surviving stocks retain their slots and sorted
entrants fill the vacant slots in order. Realized trades can still differ
because prices drift and budgets bind.

For example, in draw 0 the first two fixed 20-day targets were GS and
DIS, then GS and WBA. The persistent control kept PG as a target
while HON gave way to TRV. The weekly control drew JPM and CRM,
then UNH and VZ. These decisions came from January 7 and 14, 2021 and
first affected the January 11 and 19 return ledgers, respectively.

Each cell below is equal-weight momentum minus the corresponding random
median in percentage points.

| K | Fixed weekly | Fixed persistent | Rolling weekly | Rolling persistent |
| ---: | ---: | ---: | ---: | ---: |
| 2 | +1.81 | +3.91 | −15.45 | −13.68 |
| 5 | −27.21 | −26.18 | −36.43 | −35.81 |
| 10 | −26.04 | −25.62 | −21.99 | −21.25 |
| 15 | −15.51 | −15.43 | −15.39 | −15.34 |
| 20 | −6.44 | −6.90 | −3.23 | −3.09 |
| 30 | +0.00 | +0.00 | +0.00 | +0.00 |

The direction also holds when we keep the original capped **score
weights** and assign each rank's weight to its randomly selected name.
Here all 30 eligible stocks can still receive different weights.

| K | Fixed weekly | Fixed persistent | Rolling weekly | Rolling persistent |
| ---: | ---: | ---: | ---: | ---: |
| 2 | +2.64 | +4.53 | −14.82 | −12.99 |
| 5 | −26.31 | −25.34 | −35.36 | −34.70 |
| 10 | −25.94 | −25.51 | −22.05 | −21.32 |
| 15 | −16.25 | −16.15 | −15.72 | −15.48 |
| 20 | −7.21 | −7.67 | −3.45 | −3.33 |
| 30 | −0.48 | −0.69 | −0.05 | −0.15 |

The result varies by year. The fixed pair lagged the weekly random median
in the first two years and led in the last two. Only 2022 favored the
rolling pair. These figures compare separately compounded **calendar-year**
returns of continuous equal-weight books. Each year's median can come
from different draws.

| Two-stock gap (pp) | Fixed 20d | Rolling |
| --- | ---: | ---: |
| 2021 | −22.37 | −14.59 |
| 2022 | −2.96 | +13.72 |
| 2023 | +13.46 | −7.96 |
| 2024 through Dec 26 | +16.90 | −6.96 |

The two controls share the same market path and use paired draws across
sizes. These percentiles describe the chosen randomization and execution
rules. They cannot establish persistent ranking skill, identify a causal
penalty for holding fewer names or select an optimal K on fresh data.

#### Recheck the breadth results

After [running the study](README.md#test-selection-at-fixed-portfolio-sizes),
use the following check to recompute the control medians, paired risk counts
and the two-stock gap from the unrounded data.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_breadth")
results = read_csv_round_trip(root / "results.csv")
draws = read_csv_round_trip(root / "draws.csv")
paths = read_csv_round_trip(root / "momentum.csv")
keys = ["rule", "weighting", "holdings", "control"]
groups = draws.groupby(keys)
assert len(groups) == 48 and groups.draw.nunique().eq(2048).all()
assert groups.size().eq(2048).all()
medians = groups.cumulative_return.median()
summary = results.set_index(keys).loc[medians.index]
np.testing.assert_allclose(summary.random_return_median, medians, rtol=0, atol=1e-12)
np.testing.assert_allclose(
    summary.ranking_gap + summary.random_gap_to_pool,
    summary.momentum_return - summary.pool_return, rtol=0, atol=1e-12,
)

weekly = draws.query("rule == 'fixed' and weighting == 'equal' and control == 'weekly'")
vol = weekly.pivot(index="draw", columns="holdings", values="annualized_volatility")
dd = weekly.pivot(index="draw", columns="holdings", values="max_drawdown")
print("Higher volatility / deeper drawdown", (vol[2] > vol[20]).sum(), (dd[2] < dd[20]).sum())
net = paths.set_index(["rule", "weighting", "holdings"]).cumulative_return
pool = net["fixed", "equal", 30]
median = medians["rolling", "equal", 2, "weekly"]
pair = net["rolling", "equal", 2]
score = net["rolling", "score", 2]
steps = np.array([median - pool, pair - median, score - pair])
np.testing.assert_allclose(steps.sum(), score - pool, rtol=0, atol=1e-12)
print("Contributions (pp)", (steps * 100).round(3), "Total", round(100 * steps.sum(), 3))
```

The [permutation code](src/alphaforge/portfolio/breadth.py) starts from
symbol-sorted eligible slots. Each draw sorts raw 64-bit priorities from
`PCG64([20261217, stream, draw])`, breaking ties by slot order. Stream 0
draws 207 weekly permutations. Stream 1 draws one persistent permutation.
SHA-256 covers the resulting zero-based slot indices in draw, event,
slot order as little-endian unsigned 16-bit integers. The runner checks both
hashes and the [original references](configs/studies/djia_gap_reference.json).

There are 24 ranked portfolios, 48 control comparisons and 98,304
draw-level rows. Some paths coincide by construction. The saved target
and daily ledgers cover all ranked portfolios and draw 0 of each control.
For a random portfolio, `lookback` and `rank` identify the source of the
target weights. The random name need not have that momentum rank.

### Momentum signal diagnostics

**Momentum rankings persisted for days. Their predictive IC stayed near
zero over the first week.** Five sessions after a fixed 20-day signal,
the refreshed ranking had a mean correlation of 0.707 with the original
ranking. The original
rank's correlation with the next one-day return averaged −0.00050.
Neither the fixed nor the rolling rule showed a consistent positive
relationship with subsequent returns across the 30 stocks.

![Horizon Rank IC, quintile returns, stale-signal IC, rank persistence, SPY states and test years for fixed and rolling momentum](artifacts/showcase_momentum_diagnostics.png)

[Run the diagnostics](README.md#diagnose-the-frozen-momentum-signals)
on the same historical sample as the [portfolio comparisons](#selection-and-concentration-risk).
The earlier returns were known when we fixed the
[diagnostic protocol](configs/studies/djia_momentum_diagnostics.toml).
All 167 training choices and both sets of 207 weekly rankings matched
the earlier study. These results add evidence about the ordering of the
full stock universe before sizing, trading constraints and costs. They
reuse the same history and cannot establish performance on fresh data.

#### Does a higher score predict a higher return?

Rank the eligible stocks at close `t`. The outcome at delay `d` over
`h` trading sessions is `close[t+d+h] / close[t+d] - 1` using the locked
total-return prices. Retain each original stock even if it leaves the
index. Outcomes may cross folds. None can extend past December 26, 2024,
the final close in a complete test window.

The primary comparison starts at the **next close** (`d=1`) and measures
five sessions. The longest label needs `t+21`. Requiring it for every
horizon leaves **982 of 1,002** decision dates, from December 31, 2020
through November 25, 2024. Each day has equal weight. Rank IC is the
within-day Spearman correlation with average ranks for ties. A constant
score or outcome leaves that day's IC undefined. All 982 dates have
valid ICs here.

| Mean Rank IC | 1 day | 3 days | 5 days | 10 days | 20 days |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 5d | +0.00030 | −0.00828 | −0.00771 | −0.00909 | −0.00653 |
| Fixed 10d | −0.00090 | −0.00522 | −0.00746 | −0.01511 | −0.01804 |
| **Fixed 20d** | −0.00003 | −0.00609 | **−0.00459** | −0.01387 | −0.02006 |
| **Rolling** | −0.00096 | −0.00743 | **−0.00767** | −0.01265 | −0.03410 |

At five days the fixed and rolling means are each less than one
standard error from zero (0.01368 and 0.01378). The shares of positive
daily ICs are 48.8% and 50.9%. Restricting the same comparison to the
**203 weekly decisions** within the matched sample gives −0.01066 and
−0.02003. Keeping **all 997** eligible dates for this label gives
−0.00263 and −0.00459. Starting at the signal close (`d=0`) on the
982 matched dates gives −0.00180 and −0.00543. Weak ordering is already
visible before imposing the extra day's delay.

#### Do quintile returns increase with the signal?

Sort scores from highest to lowest, breaking ties by ascending ticker.
Assign six stocks per group, with the strongest six in Q5. Compute
equal-weight gross returns within each group, then average across
dates. A completely flat signal has no group comparison. Values below
are in basis points over five sessions starting at the next close.

| Rule | Q1 weak | Q2 | Q3 | Q4 | Q5 strong | Q5 − Q1 | Spread SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 20d | 24.19 | 28.49 | 19.85 | 26.71 | 17.65 | −6.53 | 13.10 |
| Rolling | 25.38 | 25.67 | 16.83 | 28.30 | 20.70 | −4.69 | 12.52 |

For each rule two of the four adjacent **mean** returns rise. The full
ordering `Q1 < Q2 < Q3 < Q4 < Q5` holds on **14 of 982** dates (1.43%)
for fixed 20d and **11 of 982** (1.12%) for rolling. Spreads use
unrounded returns. At 20 sessions both curves slope downward at every
step, with spreads of −58.78 and −76.23 bp. This horizon was one of
several examined. The exercise provides no independent test of a reversal
strategy. These overlapping gross spreads exclude execution and fees and
cannot be added to the [net return attribution](#four-year-return-gap-attribution).

#### How does the original signal age?

Hold the score at `t` fixed. For each age from 0 to 20, compare it with
the one-day return from `t+age` to `t+age+1`. Separately measure its
correlation with the refreshed score at `t+age` using the **original**
lookback even across a parameter change. Only this persistence calculation
re-ranks the stocks eligible at both dates.

| Age | Fixed 20d IC | Rolling IC | Fixed persistence | Rolling persistence |
| ---: | ---: | ---: | ---: | ---: |
| 0 | +0.00039 | −0.00535 | 1.000 | 1.000 |
| 1 | −0.00003 | −0.00096 | 0.928 | 0.865 |
| 5 | −0.00050 | −0.00225 | 0.707 | 0.450 |
| 10 | −0.00594 | −0.00775 | 0.453 | 0.199 |
| 20 | −0.00721 | −0.01832 | −0.018 | −0.022 |

Overlapping lookback windows help explain rank persistence. There is
little positive predictive IC at inception to decay. A predictive
half-life cannot be estimated reliably from this pattern.

#### Does market state change the picture?

Each state uses the preceding 20 SPY returns through `t−1`. Up means
positive compounded return, down includes zero. High volatility starts
at 20% annualized sample standard deviation (252 sessions). The state
belongs to the decision date, before any of the measured returns. The
table compares five-session outcomes starting at the next close.

| Prior SPY state | Dates | Fixed 20d IC | SE | Rolling IC | SE | Fixed spread (bp) | Rolling spread (bp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Up, low | 594 | −0.00327 | 0.01785 | −0.01024 | 0.01895 | −1.73 | −6.09 |
| Up, high | 70 | +0.01506 | 0.05357 | +0.05013 | 0.04482 | +6.97 | +23.43 |
| Down, low | 194 | −0.01080 | 0.02249 | −0.01861 | 0.02504 | −15.99 | −10.68 |
| Down, high | 124 | −0.01229 | 0.04523 | −0.01083 | 0.04180 | −22.38 | −4.45 |

Only the smallest cell has positive means for both rules. Its 70
overlapping observations give imprecise estimates. The annual results
also vary. Fixed and rolling five-day ICs move from −0.03440 and
−0.03942 in 2021 to +0.01791 and +0.01399 in the matched part of 2024.
The year follows the first test session after each decision. These
comparisons leave the original trading schedule and parameters intact.

Overlapping outcomes can induce serial correlation. The standard errors
of the means use a heteroskedasticity and autocorrelation consistent
(HAC) estimator with 20 Bartlett-weighted lags. Excluded sessions
contribute zero centered residuals, preserving trading-day distances
in weekly, annual and market subsets. Divide the weighted sum of
residual cross-products by the squared count of valid observations
to estimate the variance of the mean.
The chart shows one standard error on either side. The estimates do
not adjust for searching across many horizons and states. IC information
ratios in the tables use the unannualized sample standard deviation.

#### Recheck the signal diagnostics

After [running the study](README.md#diagnose-the-frozen-momentum-signals),
recompute fixed 20-day IC, its standard error, the quintile spread and
strict monotonicity from the stock-level files.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_momentum_diagnostics")

def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

dates = read("calendar").query("common").set_index("decision_date")
scores = read("scores").query("rule == 'fixed_20'")
panel = scores.merge(read("labels"), on=["decision_date", "symbol"], validate="one_to_one")
panel = panel.set_index("decision_date").loc[dates.index]
assert panel.groupby(level=0).size().eq(30).all()
ranks = panel.groupby(level=0)[["score", "d1_h5"]].rank(method="average")
ic = ranks.groupby(level=0).corr().xs("score", level=1)["d1_h5"]
groups = panel.groupby(["decision_date", "quantile"]).d1_h5.mean().unstack()
spread = groups[5] - groups[1]
strict = (np.diff(groups.to_numpy(), axis=1) > 0).all(axis=1)

row = read("results").query(
    "rule == 'fixed_20' and sample == 'common' and delay == 1 and horizon == 5"
).iloc[0]
assert len(ic) == ic.count() == 982 and strict.sum() == 14
# Bartlett weights from all zero-padded 21-session sums on the matched grid.
sums = np.convolve(ic - ic.mean(), np.ones(21), mode="full")
se = np.linalg.norm(sums) / (np.sqrt(21) * len(ic))
np.testing.assert_allclose(
    [ic.mean(), se, spread.mean(), strict.mean()],
    [row.mean_rank_ic, row.ic_hac_se, row.spread, row.strict_monotone_rate],
    rtol=0, atol=1e-12,
)
print(dates.assign(ic=ic).groupby(["trend", "volatility"]).ic.agg(["size", "mean"]))
```

### Statistical robustness of momentum

**The negative five-day estimates are small relative to the uncertainty
in this sample.** All four pointwise 95% intervals include zero. The
full-history 20-day rolling spread looks more unusual. It loses its
statistical support after accounting for the other comparisons. Only one
annual result survives the main adjustment, and it is sensitive to how
we resample.

![Intervals for fixed and rolling momentum across five horizons and rejection counts under three block lengths and a slot permutation test](artifacts/showcase_momentum_inference.png)

[Run the inference study](README.md#test-the-statistical-robustness-of-momentum)
on the original 167 training windows. The [protocol](configs/studies/djia_momentum_inference.toml)
and [lock](configs/studies/djia_momentum_inference.lock.json) fixed these
checks before resampling. We had already seen the signs and the
[earlier diagnostic results](#momentum-signal-diagnostics), so all tests
are **two-sided**. No candidate, trading rule or market filter changed.

#### The four original five-day comparisons

The sample contains 982 matched decision dates. Returns start at the next
close. The intervals use the 2.5th and 97.5th percentiles of 99,999
circular bootstrap means with 40-session blocks. The two p-value columns
are unadjusted. For these four rows every Holm-adjusted p-value is 1.00000
under both methods.

| Rule | Mean daily statistic | Estimate | Pointwise 95% interval | Bootstrap p | Permutation p |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed 20d | Rank IC | −0.00459 | [−0.02812, +0.01934] | 0.70425 | 0.68992 |
| Rolling | Rank IC | −0.00767 | [−0.03338, +0.01910] | 0.56767 | 0.48397 |
| Fixed 20d | Q5 − Q1 (bp) | −6.53 | [−31.26, +17.15] | 0.59494 | 0.55431 |
| Rolling | Q5 − Q1 (bp) | −4.69 | [−28.69, +19.74] | 0.70424 | 0.65031 |

Q5 holds the strongest six scores and Q1 the weakest six. The spread is
a gross return difference. Its interval includes economically different
outcomes on either side of zero. The data leave the sign unresolved.

#### Which apparent effects survive multiple testing?

The [earlier study](#momentum-signal-diagnostics) reported 120 overall,
84 age, 80 market and 80 annual rows. Testing daily Rank IC and Q5−Q1
on each yields 728 entries. Eight age rows repeat the one-day outcomes
at delays zero and one. Four full-availability rows at delay one and
horizon 20 have exactly the same dates as the matched sample. Removing
both statistics for those 12 repeated rows leaves **704 distinct tests**.
The family includes both signs, all four lookback rules and the weekly
subsets. Rank persistence itself measures agreement between scores and is
outside these return tests.

| Method | Raw p ≤ 0.05 | Negative among raw | Holm ≤ 0.05 | Negative after Holm | BH ≤ 0.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20-session bootstrap | 31 | 29 | 0 | 0 | 0 |
| **40-session bootstrap** | **41** | **36** | **1** | **1** | **2** |
| 60-session bootstrap | 39 | 34 | 5 | 4 | 6 |
| Persistent slot permutation | 60 | 54 | 0 | 0 | 0 |

The main assessment uses Holm at 5% across the whole family with
40-session blocks. Holm addresses the risk of at least one false
rejection when the individual p-values are valid. It allows dependent
tests. The Benjamini–Hochberg (BH) column is exploratory because the
dependence conditions for false discovery rate control have not been
established here. Each row adjusts the 704 p-values separately. The
other rows assess sensitivity and do not provide extra opportunities
to declare a finding.

Two comparisons show how the interpretation changes.

- **Whole sample, rolling, 20 sessions.** Mean Rank IC was −0.03410
  (bootstrap p = 0.10800, permutation p = 0.04070). Q5−Q1 was −76.23 bp
  with a pointwise interval of [−148.11, −3.25] bp and raw p-values
  of 0.03930 and 0.01238. All four adjusted Holm values were 1.00000.
  A pointwise interval addresses one comparison at a time.
- **2023, rolling, 20 sessions.** The spread was −140.63 bp on 250
  origins. This was the sole Holm rejection with 40-session blocks.
  The accompanying Rank IC of −0.07523 passed BH (0.04928) but missed
  Holm (0.09842). The spread changed sign to +109.21 bp in the matched
  part of 2024. Years follow the first test session after the decision,
  so some forward returns cross a year boundary.

| 2023 rolling spread | Extreme draws | Raw p | Holm p |
| --- | ---: | ---: | ---: |
| 20-session bootstrap | 60 | 0.00061 | 0.42944 |
| 40-session bootstrap | 0 | 0.00001 | 0.00704 |
| 60-session bootstrap | 0 | 0.00001 | 0.00704 |
| Persistent slot permutation | 2,274 | 0.02275 | 1.00000 |

#### Why a very small bootstrap p-value needs care

There are only six full 40-session blocks plus a ten-session tail in
a 250-date resample. With 60-session blocks there are just four full
blocks plus ten dates. For the latter design, even repeatedly selecting
the most extreme blocks gives resampled means between **−267.59 and
−9.11 bp**. The centered two-sided test requires a mean at or below
**−281.25 bp** or at or above **zero**. Neither tail is attainable.

With 40-session blocks both tails are attainable, although no such draw
occurred in the fixed simulation. The smallest reported Monte Carlo
p-value is 1/100,000 in both cases. The support check was added after
observing the zero counts. It leaves the locked tests unchanged. The
combination of a short span, block sensitivity and the permutation result
limits the case for a persistent reversal or a change to the strategy.

#### What was randomized?

- **Time blocks.** Resample consecutive decision dates with replacement
  and wrap at the end of the relevant span. Trim the last block to length.
  Reuse starts across tests with the same span and block length. Weekly
  and regime subsets carry their inclusion flags along the full 982-date
  grid. Divide by the number of included dates in each draw, excluding
  and counting empty draws. The smallest valid count was 99,991 in the
  main bootstrap. Annual and all-available tests use their own contiguous
  spans. The approach assumes local dependence is reasonably represented
  by repeated blocks of this history. It cannot simulate unseen regimes.
- **Stock assignments.** Keep scores, outcomes, dates, historical winners
  and SPY states fixed. Apply a single random bijection of the 30
  [membership slots](src/alphaforge/portfolio/breadth.py) to the outcome
  histories for each draw. Retain surviving names in their slots and
  assign sorted entrants to vacancies. The same mapping applies to
  every date, rule, horizon and subset. The conditional null treats
  assignments as exchangeable. Different sectors and risk exposures
  can weaken that assumption. This check preserves time dependence
  within each history and uses no simulated refitting.

For observed mean `m` and draw `x`, count `|x − m| ≥ |m|` for the bootstrap
and `|x| ≥ |m|` for the permutation. Count ties within `1e-12`. Both use
`(1 + extreme draws) / (1 + valid draws)`. An interval of bootstrap
estimates and a range of permuted null outcomes have different meanings.
The percentile intervals are pointwise and the p-values use absolute
tails, so the two summaries need not agree exactly near a threshold.
All results condition on the same prices and historical selections.
The study cannot establish a profitable reversal trade.

#### Recheck the inference results

After [running the study](README.md#test-the-statistical-robustness-of-momentum),
the following check uses the saved primary draws and the entire family of
p-values. It should give one Holm and two BH rejections for the 40-session
bootstrap and zero for both permutation adjustments.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_momentum_inference")
tests = read_csv_round_trip(root / "results.csv")
draws = read_csv_round_trip(root / "primary_draws.csv")
assert len(tests) == 704 and len(draws) == 99_999

for t in tests[tests.primary].itertuples():
    for method in ("boot", "perm"):
        x = draws[f"{method}_{t.rule}_{t.metric}"].to_numpy()
        center = t.observed if method == "boot" else 0.0
        hits = (np.abs(x - center) >= abs(t.observed) - 1e-12).sum()
        assert (hits + 1) / (len(x) + 1) == getattr(t, method + "_p")
        if method == "boot":
            np.testing.assert_allclose(
                np.quantile(x, [.025, .975]), [t.boot_low, t.boot_high], rtol=0, atol=1e-12,
            )

for method in ("boot", "perm"):
    ordered = tests.sort_values(method + "_p")
    p = ordered[method + "_p"].to_numpy()
    n = len(p)
    holm = np.maximum.accumulate(p * np.arange(n, 0, -1))
    scaled = p * n / np.arange(1, n + 1)
    bh = np.minimum.accumulate(scaled[::-1])[::-1]
    for label, values in [("holm", holm), ("bh", bh)]:
        adjusted = np.minimum(1, values)
        np.testing.assert_allclose(adjusted, ordered[method + "_" + label], rtol=0, atol=1e-12)
        print(method, label, (adjusted <= .05).sum())
```

### Momentum on the 2025 holdout

**Only one of the four primary estimates stayed negative.** Five-session
Rank IC for the rolling rule was −0.01083. Its 95% interval ran from
−0.06966 to +0.04575. The other three estimates changed sign. All four
intervals included zero, and none of the negative estimates had adjusted
statistical support. The new period gives little evidence of a stable
negative relationship. The wide intervals also leave room for effects
of either sign.

![The four five-day point estimates and bootstrap intervals in the earlier period and the 2025 time holdout](artifacts/showcase_momentum_holdout.png)

[Run the holdout](README.md#validate-momentum-on-the-2025-holdout).
The [protocol](configs/studies/djia_momentum_holdout.toml) keeps the
four original primary comparisons. The [earlier estimates](configs/studies/djia_momentum_prior.csv)
use 982 matched decisions. Each new estimate uses the same 172 holdout
decisions. At close `t`, rank the lagged members and measure
`close[t+6] / close[t+1] − 1` for each stock. The spread is the gross
mean return of the six strongest names less that of the six weakest.

| Rule | Five-session metric | 2021–2024 | 2025 holdout | Holdout 95% interval | Bootstrap p | Permutation p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 20d | Rank IC | −0.00459 | +0.00180 | [−0.06490, +0.06725] | 0.95802 | 0.94960 |
| Rolling | Rank IC | −0.00767 | −0.01083 | [−0.06966, +0.04575] | 0.72063 | 0.68088 |
| Fixed 20d | Q5−Q1 (bp) | −6.53 | +7.08 | [−55.43, +68.31] | 0.82620 | 0.82354 |
| Rolling | Q5−Q1 (bp) | −4.69 | +5.38 | [−61.53, +75.88] | 0.88090 | 0.85346 |

These are pointwise 40-session block bootstrap intervals and two-sided
raw holdout p-values. For both methods every primary Holm p-value was
1.00000. Rank IC measures ordering across all 30 names. A negative Rank IC
can coexist with a positive spread between just the two extreme groups.

**Secondary check.** At 20 sessions from the next close, rolling Rank IC
moved from −0.03410 to +0.04448, with a holdout interval of
[−0.04510, +0.13333]. Rolling Q5−Q1 moved from **−76.23 to +7.90 bp**
with an interval of [−219.90, +213.78] bp. The earlier −140.63 bp in
2023 was an annual subset of the earlier study. The comparison here
uses the full matched period on each side. A sign change alone does
not establish a change in the underlying effect.

#### How the sample was locked

The date rule took the full trading gap between two recorded uses of
real data. The [four-year inputs](configs/studies/djia_walk_forward.toml)
end on December 31, 2024, including the unused final tail. The bundled
[stocks](data/raw/alpha_vantage_us_equities_daily_ohlcv.csv) and
[SPY return series](data/raw/alpha_vantage_spy_benchmark_returns.csv)
both start on December 8, 2025. The earlier Parquet snapshot already
contained the intervening prices. The earlier experiments did not use
those rows for fitting or evaluation.

| Stage | Inclusive dates in 2025 | What enters |
| --- | --- | --- |
| Previous benchmark close | Jan 2 | SPY only, for the first return |
| Stock and benchmark inputs | Jan 3 – Dec 5 | 232 exchange sessions, 6,960 stock bars |
| First training window | Jan 3 – Mar 4 | 40 sessions, starting in cash |
| Completed test windows | Mar 5 – Dec 5 | 32 × 6 sessions, 192 distinct test dates |
| Matched decision closes | Mar 4 – Nov 5 | 172 dates with a full 21-session forward window, including 35 scheduled weekly origins |

We checked the [exchange calendar](https://ir.theice.com/press/news-details/2022/NYSE-Group-Announces-2023-2024-and-2025-Holiday-and-Early-Closings-Calendar/default.aspx)
including the [January 9 closure](https://ir.theice.com/press/news-details/2024/The-New-York-Stock-Exchange-Will-Close-Markets-on-January-9-to-Honor-the-Passing-of-Former-President-Jimmy-Carter-on-National-Day-of-Mourning/default.aspx).
The final 20 decision closes still contribute where shorter outcomes
are available. No label ends after December 5.

The [January 2 roster](data/raw/djia_memberships_2025.csv) carries
forward the last effective DJIA events from the [historical membership file](data/raw/djia_memberships_2020_2024.csv),
including the [November 2024 changes](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20241101-1475162/1475162_djiadjuaintcdowaes.pdf).
January 2 is the snapshot date. Individual companies joined at different
times. [DIA holdings in January 2025](https://www.sec.gov/Archives/edgar/data/1041130/000175272425067054/NPORT_J906_43164049_0125.htm),
[October 2025](https://www.sec.gov/Archives/edgar/data/1041130/000119312525337088/d55496dn30d.htm)
and [January 2026](https://www.sec.gov/Archives/edgar/data/1041130/000141036826034110/NPORT_J906_76625114_0126.htm)
provide retrospective checks only. The first stock session has no
lagged roster. Each later session has the same 30 eligible names.
For example, the [change history](https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average)
places the next substitution after this period. Verizon belongs in
the 2025 roster. [Alphabet replaced it on June 29, 2026](https://press.spglobal.com/2026-06-23-Alphabet-Set-to-Join-and-Honeywell-International-to-Remain-in-Dow-Jones-Industrial-Average).

The [October 30 spin-off notice](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20251027-1480747/1480747_djiahonspinoct2025.pdf)
kept Honeywell in the DJIA and excluded Solstice. Of 7,162 adjacent stock
and SPY returns, only HON on that date differed by more than `1e-10`
between the unrounded adjusted-close return and the simple cash-dividend
formula, by about 1.02 bp. We applied the same vendor adjustment once,
rebased levels to 100 on January 3 and retained six decimal places.

The [sample lock](configs/studies/djia_momentum_holdout.lock.json)
fixed the inputs, parent rules, earlier comparison rows and random
streams before computing holdout signals or outcomes. Its SHA-256 starts
with `9c9511bd22fa84a9`. The [replay reference](configs/studies/djia_momentum_holdout_reference.json)
was recorded after deriving the new decisions, weekly rankings and eight
diagnostic tables. It protects reruns. The original scores and winners
never enter training. The unchanged 40-session net-return rule picked
20 days in 20 windows, 10 days in 12 windows and 5 days in none.

#### What the short sample can resolve

A repeated negative sign requires two negative estimates, one in each
period. For statistical support, the holdout estimate must also pass
the original two-sided 40-session block test with Holm correction at
5%. We kept all 99,999 draws per method, the original seed, thresholds
and [resampling rules](#statistical-robustness-of-momentum). Empty
draws for sparse subsets are counted and excluded as before.

The 120 overall, 84 age, 80 market and 20 annual rows yield 608 entries
across two metrics. The [original identity rule](src/alphaforge/cli/momentum_hypotheses.py)
removes the usual 24 repetitions. In one calendar year all 40 annual
entries also reproduce the common next-close sample. This leaves **544
distinct tests**. As a sensitivity check, adding 160 p-values of one
before applying Holm restores the earlier family size of 704. The four
primary adjusted p-values stay at one under either correction.

| Method | Raw p ≤ 0.05 | Negative among raw | Holm ≤ 0.05 | Negative after Holm | BH ≤ 0.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20-session bootstrap | 20 | 15 | 1 | 1 | 1 |
| **40-session bootstrap** | **26** | **18** | **0** | **0** | **0** |
| 60-session bootstrap | 38 | 25 | 3 | 2 | 4 |
| Persistent slot permutation | 52 | 34 | 0 | 0 | 0 |

The closest result under the primary method was the ten-session spread
for fixed 5-day momentum in falling, low-volatility markets. It averaged
−340.70 bp over just 16 dates. With 40-session blocks, 9 of 99,455
valid draws reached the tail, giving a Holm p-value of **0.05470**.
With 20-session blocks, 8 of 99,556 did, giving **0.04918**. The
permutation Holm p-value was 1.00000. A borderline result based on so
few dates and tail draws gives little reason to adopt a regime filter.

**Numerical check after the run.** To separate simulation noise from
block-length sensitivity, we counted the possible paths for this one
16-date subset. We grouped starts with identical contributions and
counted combinations on either side of the centered tail cutoff,
conditioning on nonempty paths. The tail fractions at 20 and 40 sessions
were `0.00007825` and `0.00009768`. They straddle the first Holm threshold
of `0.05 / 544 ≈ 0.00009191`. The block choice matters even with exact
counting. We retained the original Monte Carlo results for every test.

At 60 sessions, a sample has two full blocks and a 52-session tail.
Across **5,072,049 nonempty paths**, the mean ranges from −614.04 to
−36.04 bp. Reaching either tail requires a mean at or below −681.39 bp
or at or above zero, up to the tie tolerance. Neither is attainable.
The small reported p-value for this row at 60 sessions reflects that
restriction. The primary five-day results are far from this boundary.

**Limits.** The holdout separates dates within this project. The same
companies and later vendor snapshot can carry common biases into both
periods. This was a local historical lock without an external timestamp.
Forward returns overlap, and a 172-date bootstrap path contains only
four full 40-session blocks and 12 additional dates. The draw count
cannot replace missing market history. The inference conditions on
realized training choices and tests gross signal statistics. It leaves
the profitability of a reversal trade unanswered. Future rule changes
need another untouched period.

#### Recheck the holdout

After [running the validation](README.md#validate-momentum-on-the-2025-holdout),
reconstruct the four means from the individual stock rows, then check
Holm on the entire holdout family. The expected counts are one repeated
negative sign and zero supported repeats.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_momentum_holdout")
calendar = read_csv_round_trip(root / "calendar.csv")
dates = calendar.loc[calendar.common, "decision_date"]
scores = read_csv_round_trip(root / "scores.csv")
labels = read_csv_round_trip(root / "labels.csv")
outcome = labels.pivot(index="decision_date", columns="symbol", values="d1_h5").loc[dates]
assert outcome.shape == (172, 30) and outcome.notna().all().all()

tests = read_csv_round_trip(root / "results.csv")
for rule in ("fixed_20", "rolling"):
    group = scores[scores.rule == rule]
    score = group.pivot(index="decision_date", columns="symbol", values="score").loc[dates]
    bucket = group.pivot(index="decision_date", columns="symbol", values="quantile").loc[dates]
    ic = score.rank(axis=1).corrwith(outcome.rank(axis=1), axis=1)
    spread = outcome.where(bucket == 5).mean(axis=1) - outcome.where(bucket == 1).mean(axis=1)
    saved = tests[tests.primary & (tests.rule == rule)].set_index("metric").observed
    np.testing.assert_allclose([ic.mean(), spread.mean()], saved.loc[["rank_ic", "spread"]],
                               rtol=0, atol=1e-12)

assert len(tests) == 544
ordered = tests.sort_values("boot_p")
holm = np.maximum.accumulate(ordered.boot_p.to_numpy() * np.arange(len(tests), 0, -1))
np.testing.assert_allclose(np.minimum(holm, 1), ordered.boot_holm, rtol=0, atol=1e-12)
pairs = read_csv_round_trip(root / "comparison.csv")
main = pairs[pairs.role == "primary"]
repeat = (main.observed_prior < 0) & (main.observed < 0)
assert len(main) == 4 and repeat.sum() == 1
assert (repeat & (main.boot_holm <= .05)).sum() == 0
```

To check the 60-session limit above, enumerate each wrapped start on
the 172-date grid. Keep ineligible dates in place with zero weight.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_momentum_holdout")
calendar = read_csv_round_trip(root / "calendar.csv").query("common")
daily = read_csv_round_trip(root / "daily.csv")
spread = daily.query("rule == 'fixed_5' and delay == 1 and horizon == 10").set_index("decision_date").spread
mask = (calendar.trend.eq("down") & calendar.volatility.eq("low")).to_numpy()
values = np.where(mask, spread.loc[calendar.decision_date], 0)
mean = values.sum() / mask.sum()
assert len(mask) == 172 and mask.sum() == 16

def blocks(length):
    rows = (np.arange(172)[:, None] + np.arange(length)) % 172
    return values[rows].sum(axis=1), mask[rows].sum(axis=1)

# Every pair of full blocks, then every possible truncated third block.
sums, counts = blocks(60)
pair_sum = np.add.outer(sums, sums)
pair_count = np.add.outer(counts, counts)
valid = hits = 0
lower = np.inf
upper = -np.inf
for last, count in zip(*blocks(52), strict=True):
    n = pair_count + count
    x = (pair_sum + last)[n > 0] / n[n > 0]
    lower, upper = min(lower, x.min()), max(upper, x.max())
    valid += len(x)
    hits += np.count_nonzero(np.abs(x - mean) >= abs(mean) - 1e-12)
assert valid == 5_072_049 and hits == 0
assert 2 * mean < lower < upper < 0
print("Support in bp", lower * 10_000, upper * 10_000)
```

### Momentum across stock universes

**The 30-stock sample makes the estimate noisy. The largest change in the
five-day spread comes from refitting the lookback.** Holding the Dow
choices fixed, the spread moved from +5.38 bp in the Dow to +4.87 bp in
the broader pool. Running the same selection procedure on S&P stocks
moved it to −17.38 bp. The paired refit difference was −22.26 bp, with
a pointwise 95% interval of **[−66.22, +10.84] bp**. This sample leaves
considerable uncertainty about the direction of that effect.

![Five-day Rank IC and gross quintile spreads for the Dow, random and size-matched panels and 500 historical S&P stocks](artifacts/showcase_sp500_momentum.png)

[Run the comparison](README.md#compare-momentum-across-stock-universes).
The [protocol](configs/studies/sp500_momentum.toml) reuses the
[2025 DJIA holdout](#momentum-on-the-2025-holdout) on the same dates.
At close `t` the stock has to be a member at `t−1`. Each primary outcome
is the total return from `t+1` through `t+6`. There are 172 common decisions
from March 4 through November 5, including 35 weekly decisions. Returns
can cross folds and stop at the last test close on December 5. Daily
Rank IC uses average ranks for ties. Q5−Q1 compares the strongest and
weakest fifths, with 6 names per end in the Dow and 100 in the S&P test.
The spreads are gross averages, before costs and portfolio construction.

| Five-session endpoint | DJIA | S&P, own rule | S&P 95% interval | Block p | Permutation p | Permutation Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 20d Rank IC | +0.00180 | −0.00016 | [−0.03289, +0.03468] | 0.99289 | 0.98071 | 1.00000 |
| Rolling Rank IC | −0.01083 | −0.02275 | [−0.05990, +0.00878] | 0.20331 | 0.00047 | 0.19364 |
| Fixed 20d Q5−Q1 (bp) | +7.08 | +12.31 | [−23.48, +50.42] | 0.52622 | 0.15151 | 1.00000 |
| Rolling Q5−Q1 (bp) | +5.38 | −17.38 | [−55.73, +13.65] | 0.33374 | 0.03142 | 1.00000 |

Only rolling Rank IC was negative in both universes. All four S&P
40-session block Holm p-values were 1.00000. The two secondary rolling
20-session estimates were positive in both pools. S&P Rank IC was
+0.03277 [−0.01235, +0.07472] and the spread was +86.38 bp
[−11.60, +177.84], compared with +0.04448 and +7.90 bp in the Dow.

#### Separating sample size, stock mix and retraining

The first five rows below use the original DJIA lookback for each
decision. The final row refits on the S&P sample. Both use 40 training
sessions, six test sessions and the same 5/10/20-day candidates, weekly
top-two portfolio, turnover rules, costs and net cumulative return
criterion. The Dow selected 5/10/20 days in 0/12/20 folds. The S&P
counts were 2/22/8. Choices differed in 14 of 32 folds and on 78 of 172
common dates. No selection takes place inside a random draw.

| Rolling path | Rank IC | Q5−Q1 (bp) | IC change vs previous row [95%] | Spread change (bp) [95%] |
| --- | ---: | ---: | ---: | ---: |
| D · DJIA | −0.01083 | +5.38 | | |
| M · Size-matched 30 | +0.01135 | +9.62 | +0.02218 [−0.02159, +0.07078] | +4.24 [−45.12, +55.75] |
| E · Random 30, same size pool | −0.00261 | +7.98 | −0.01396 [−0.03966, +0.01502] | −1.64 [−42.74, +44.18] |
| U · Random 30, full core | −0.00400 | +4.84 | −0.00140 [−0.00440, +0.00215] | −3.14 [−6.57, +0.90] |
| P · All 500 with Dow choices | −0.00434 | +4.87 | −0.00033 [−0.00159, +0.00078] | +0.03 [−2.24, +2.85] |
| R · All 500 with S&P choices | −0.02275 | −17.38 | −0.01841 [−0.05494, +0.01129] | −22.26 [−66.22, +10.84] |

The five steps add to R−D on each date before rounding. The total
rolling difference was −0.01192 [−0.06001, +0.03542] in IC and −22.76
[−82.66, +29.26] bp in spread. The intervals resample the **daily
differences** in the same 40-session blocks, conditional on the realized
winners and draws. They are descriptive, pointwise intervals. The order
of the steps matters.

- **Breadth.** P−U is small for both rules. For fixed 20d the difference
  was −0.00001 in IC and +0.13 bp in spread. But the middle 90% of
  the rolling U paths ranged from −0.05208 to +0.04517 in IC and from
  −55.11 to +69.69 bp in spread. The actual Dow lies inside both ranges.
  These percentiles measure dispersion across stock samples on fixed
  dates. They cannot measure uncertainty across market cycles. As a
  numerical check, the standard deviations across the 2,048 rolling U
  path means divided by √2,048 are 0.00065 in IC and 0.86 bp in spread.
  The P−U differences are smaller than this simulation noise.
- **Size mix.** E and M draw only from names with historical ranks outside the Dow.
  E−M removes the Dow size tilt. U−E separately restores the Dow names
  and entrants without ranks. At fixed 20d, matching size raised the
  random-panel mean IC from +0.00111 to +0.02015. The rolling change was
  also positive, with an interval spanning zero. M−D still includes sector,
  issuer and within-bin differences. The two indices both cover
  [US large caps](https://www.spglobal.com/spdji/en/research-insights/index-literacy/the-sp-500-and-the-dow/).
  This design cannot establish a small-cap effect or isolate size causally.
- **Sampling.** Each of 2,048 draws assigns a persistent random priority
  to every security, shared across dates, controls and rules. Select
  without replacement among the day's eligible names, then rerank
  signals and returns **inside each 30-stock panel**. Entrants can enter
  only after the original lag. The same date always has the same weight.
  `control_draws.csv` retains each full path mean. `panels.csv` reports
  quantiles and the fraction at or below the observed Dow mean.

#### Historical membership and size

The [event ledger](data/raw/sp500_memberships_2025.csv) starts on January 2
with 503 securities, including separate share classes. It uses the
[sp500-data](https://github.com/Johnbrick123/sp500-data) reconstruction
of start-inclusive, end-exclusive membership intervals. It retains
all 518 provider identifiers seen through December 5, including 15
subsequent additions and 15 removals. Symbols can be normalized across
renames. A provider identifier need not have been the exchange ticker
on the historical date.

| Effective dates in 2025 | Added | Removed |
| --- | --- | --- |
| [Mar 24](https://press.spglobal.com/2025-03-07-DoorDash%2C-TKO-Group-Holdings%2C-Williams-Sonoma-and-Expand-Energy-Set-to-Join-S-P-500-Others-to-Join-S-P-100%2C-S-P-MidCap-400-and-S-P-SmallCap-600) | DASH, EXE, TKO, WSM | BWA, CE, FMC, TFX |
| [May 19](https://press.spglobal.com/2025-05-12-Coinbase-Global-Set-to-Join-S-P-500/) | COIN | DFS |
| [Jul 9](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250702-1478699/1478699_jnpr5.pdf), [Jul 18](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250714-1478894/1478894_5-anss.pdf), [Jul 23](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250718-1478910/1478910_hes5.pdf) | DDOG, TTD, XYZ | JNPR, ANSS, HES |
| [Aug 28](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250825-1479699/1479699_wba5-ppbi6.pdf) | IBKR | WBA |
| [Sep 22](https://press.spglobal.com/2025-09-05-AppLovin%2C-Robinhood-Markets-and-Emcor-Group-Set-to-Join-S-P-500-Others-to-Join-S-P-100%2C-S-P-MidCap-400-and-S-P-SmallCap-600) | APP, EME, HOOD | CZR, ENPH, MKTX |
| [Oct 30–31 and Nov 3–4](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20251027-1480741/1480741_hon-dd-5-spin.pdf) | SOLS on Oct 30, Q on Nov 3 | KMX on Oct 31, EMN on Nov 4 |
| [Nov 28](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20251124-1480959/1480959_ipg-pinc-hbi-56.pdf) | SNDK | IPG |

**Relative size.** [SPY](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy)
tracks the float-adjusted index. The [size file](data/raw/spy_size_ranks_20241231.csv)
orders the 503 common stock rows of its [December 31, 2024 schedule](https://www.sec.gov/Archives/edgar/data/884394/000175272425043826/NPORT_J905_96606633_1224.htm)
by descending holding value. The [filing date](https://www.sec.gov/Archives/edgar/data/884394/000175272425043826/0001752724-25-043826-index.htm)
was February 27, before the first decision. These ranks enter only
the sampling controls, never training, signals or labels. They proxy for
relative security size at one date. They omit later changes in free float
and do not consolidate share classes.

`schedule_position` counts stock lines from one in filing order. For 475
lines the holding value divided by shares matched a unique year-end
close to the cent. The remaining 28 used issuer names to resolve price
collisions or different split bases. The 503 values sum to
$626,203,546,105. The lock hashes the integer dollar values in schedule
order with a line feed after each. Decile `1 + (rank−1) × 10 // 503`
puts 22, 4, 3 and 1 Dow stocks in the first four bins. The first bin
leaves only 29 other securities before the daily filters. All four
largest securities belong to the Dow. Even exact decile counts leave
important size differences within the first bin.

**Historical coverage.** The first SPY close is January 2. The 232 stock
sessions start January 3. Real quotes begin later for SNDK (February 13),
SOLS (October 30) and Q (November 3). Pre-distribution quotes for the
last two are excluded. A name needs a real close and a complete 21-close
history, or the full history since January 3 during initial warm-up.
The first session has no lagged pool. Eight in-index stock-days lack
quotes before formal removal. The pipeline never fills these gaps.

**Backdated valuation.** As a post-run data check, we compared 118,692
adjacent adjusted returns with `(close + dividends) / prior close − 1`.
Six differed by more than `1e−10`. The [vendor's distribution ledger](https://raw.githubusercontent.com/Johnbrick123/sp500-data/main/spinoffs.csv)
accounts for stock distributions on LEN, WDC, J, FTV, HON and DD.
In particular, the January 21 LEN adjustment uses Millrose's February 7
close of $26.74. [Lennar completed the spin-off that day](https://investors.lennar.com/press-releases/2025/02-07-2025).
The unmodified historical series contains information unavailable in
January. All test decisions and training cutoffs come after February 7.

As a separate publication check, we mask LEN scores from January 21
through February 6 and rebuild the candidate targets. Its best ranks
were 22, 5 and 191 for the 5/10/20-day rules. It had no earlier target,
and all weights matched exactly. This protects the top-two training
paths here. Training IC is a retrospective diagnostic and plays no role
in selection. The check cannot certify a point-in-time price feed.

The original five equal groups and whole-slot permutations require a
constant size divisible by five. Daily eligibility ranged from 501 to
503. We keep the first 500 in ascending SHA-256 order of `sp500-v1:`
followed by the provider symbol. Only NUE, AVY and MTB were ever left
out by this rule. Across the 172 common dates, 86,000 of 86,499 eligible
observations entered the test. The wider check keeps every eligible
name for IC and uses the strongest and weakest `floor(n/5)` for the spread.

#### Acquisitions and sensitivity checks

All 119,210 real bars use the parent adjusted-close convention, indexed
to 100 at the first retained quote and rounded to six decimals. The
[acquisition schedule](data/raw/sp500_exits_2025.csv) covers permanent
quote endings. A cohort already ranked keeps its claim, even if the
security leaves before the outcome starts. No claim is a tradable price.
The table records the first missing trading session and consideration
per target share.

| Target | Session | Cash (USD) | Shares received | Source |
| --- | --- | ---: | --- | --- |
| DFS | May 19 | 0 | 1.0192 COF | [Capital One](https://www.sec.gov/Archives/edgar/data/927628/000119312525125037/d942157dex993.htm) |
| JNPR | Jul 2 | 40.00 | — | [HPE](https://www.sec.gov/Archives/edgar/data/1645590/000164559025000101/hpe-20250731.htm) |
| ANSS | Jul 17 | 199.91 | 0.3399 SNPS | [Synopsys closing terms](https://www.sec.gov/Archives/edgar/data/883241/000114036125026139/ef20051970_8k.htm) |
| HES | Jul 18 | 0 | 1.025 CVX | [Chevron](https://www.sec.gov/Archives/edgar/data/93410/000095014225001952/eh250641115_s3.htm) |
| WBA | Aug 28 | 11.45 | — | [Walgreens closing terms](https://www.sec.gov/Archives/edgar/data/1618921/000119312525190603/d87240d8k.htm) |
| IPG | Nov 28 | 0 | 0.344 OMC | [Omnicom](https://www.sec.gov/Archives/edgar/data/29989/000002998926000006/omc-20251231.htm) |

Convert the last unrounded target index level to units per dollar
using its last nominal close. Mark stock consideration at the successor's
first close on the stated date and use its subsequent adjusted-close
ratios. Allow fractional shares and hold cash without interest. Round
the combined level to six decimals. The 525 resulting marks stay in
`claim_levels.csv`. The regular stock file contains no post-exit rows.
The base case assigns zero to WBA's contingent right, with a separate
upper scenario of $3 immediately. These conventions omit settlement
frictions and the uncertain timing and value of that right.

Among 86,000 five-day labels, five start and 30 end on a claim. The
quoted-start check excludes all five affected dates from the diagnostic
only. All four checks retain the core S&P winners, so removing the Dow
tests membership overlap in scoring while leaving training fixed.

| Sensitivity | Dates | Fixed 20d IC | Fixed spread (bp) | Rolling IC | Rolling spread (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All scoreable names | 172 | −0.00048 | +11.82 | −0.02279 | −17.97 |
| 500 seats less the Dow | 172 | −0.00038 | +12.81 | −0.02225 | −17.02 |
| WBA maximum | 172 | −0.00003 | +12.59 | −0.02279 | −17.38 |
| All starts quoted | 167 | −0.00462 | +8.80 | −0.02484 | −19.42 |

#### What survives the original statistical test?

The [lock](configs/studies/sp500_momentum.lock.json) with SHA-256 prefix
`8d9d6f1028482871` fixed the protocol, parent references, prepared slices,
membership, size, acquisition and random streams after data coverage
checks and before computing S&P signal results. The
[replay reference](configs/studies/sp500_momentum_reference.json)
records the subsequent winners, weekly ranks, daily selection mask and
eight diagnostic tables. This is a local retrospective record. It has
no external timestamp. Both universes share a provider vintage, market
dates and stocks. On the earlier November 2020 to December 2024 input
grid the same source has 24 missing in-index quotes, 330 Kaggle rows
and two patched rows. The original price-source rules exclude those
substitutes. This comparison covers 2025 only.

The [original inference procedure](#statistical-robustness-of-momentum)
uses 99,999 draws per method. The 608 aliases collapse to the same 544
distinct tests as the time holdout. Holm and BH adjustments apply to
the full family separately for each method. The prespecified decision
uses the two-sided 40-session block test with Holm at 5%.

| Method | Raw p ≤ 0.05 | Holm ≤ 0.05 | Negative after Holm | BH ≤ 0.05 |
| --- | ---: | ---: | ---: | ---: |
| 20-session blocks | 18 | 2 | 2 | 2 |
| **40-session blocks** | **25** | **0** | **0** | **2** |
| 60-session blocks | 37 | 2 | 2 | 2 |
| Persistent slot permutations | 290 | 108 | 68 | 266 |

The methods address different uncertainties. Blocks resample the
realized time series of daily statistics, preserving gaps in each
subset. There are just four full 40-session blocks plus 12 sessions per
common draw. Permutations hold those market dates and choices fixed
while reassigning entire outcome histories among 500 slots. They rely
on exchangeability across securities with different industries,
volatilities and sizes. A large cross-section can make that reference
distribution narrow even when the time-series estimate is imprecise.
None of the four focal tests passed Holm under either method.

The two rows sensitive to block length were fixed 5d momentum with
next-close 10-session outcomes in the down, low-volatility state. There
were only 16 origins, 12 clustered in the first 12 sessions. Both Holm
values were 0.04918, 0.05470 and 0.00546 for 20, 40 and 60 sessions
respectively. For 60 sessions the [same enumeration used for the Dow](#recheck-the-holdout)
gives 5,072,049 valid block triples. The possible means range from
−0.25799 to −0.03250 for IC and −467.88 to −62.57 bp for spread. Neither
range can reach zero or twice the observed mean, the two tail
boundaries for a centered draw. Zero exceedances here reflect limited
resampling support. These rows remain exploratory.

As a post-run check on simulation error, we also counted both tails of
the 40-session scheme exactly, conditional on nonempty samples. Split
each draw into two pairs of full blocks and a 12-day tail, then count
ordered sums on either side of the thresholds. The fractions for the
two sparse rows were 0.00010144 and 0.00009768, both above the first
Holm threshold of 0.05/544. For the four primary rows, in the order of
the first table, the fractions were 0.99276, 0.20188, 0.52675 and
0.33201. These checks leave the prespecified Monte Carlo procedure and
its conclusions unchanged.

#### Recheck the cross-universe comparison

After [running the study](README.md#compare-momentum-across-stock-universes),
this check reconstructs the rolling IC and spread from stock-level rows,
the control averages from the saved draws and the paired effects from
daily observations. Use the project environment from the repository root.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/sp500_momentum")
def read(key):
    return read_csv_round_trip(root / f"{key}.csv")

focal = read("comparison").query("primary")
assert len(focal) == 4 and focal.negative_repeat.sum() == 1
assert not focal.negative_supported.any() and focal.boot_holm.eq(1).all()
dates = read("calendar").query("common").decision_date
scores = read("scores").query("rule == 'rolling'")
sample = scores[scores.decision_date.isin(dates)].merge(
    read("labels")[["decision_date", "symbol", "d1_h5"]],
    on=["decision_date", "symbol"], validate="one_to_one",
)
assert len(sample) == 172 * 500 and sample.d1_h5.notna().all()
by_day = sample.groupby("decision_date")
assert by_day.symbol.nunique().eq(500).all()
ranks = by_day[["score", "d1_h5"]].rank(method="average")
centered = ranks - 250.5
cross = (centered.score * centered.d1_h5).groupby(sample.decision_date).sum()
ss = (centered ** 2).groupby(sample.decision_date).sum()
ic = cross / np.sqrt(ss.score * ss.d1_h5)
groups = sample.groupby(["decision_date", "quantile"]).d1_h5.mean().unstack()
observed = focal.query("rule == 'rolling'").set_index("metric").sp500
assert abs(ic.mean() - observed["rank_ic"]) < 1e-12
assert abs((groups[5] - groups[1]).mean() - observed["spread"]) < 1e-12

daily, draws, effects = read("panel_daily"), read("control_draws"), read("effects")
random = draws.query("panel == 'random_30' and rule == 'rolling'")
mc_se = random[["rank_ic", "spread"]].std() / np.sqrt(len(random))
print("Monte Carlo SE for U", mc_se.rank_ic, mc_se.spread * 10_000, "bp for spread")
for test in focal.itertuples():
    panel = daily[(daily.rule == test.rule) & (daily.metric == test.metric)]
    assert panel.decision_date.nunique() == len(panel) == 172
    np.testing.assert_allclose(panel[["djia", "sp500"]].mean(), [test.djia, test.sp500])
    for control in ["random_30", "eligible_30", "matched_30"]:
        paths = draws[(draws.rule == test.rule) & (draws.panel == control)]
        assert len(paths) == paths.draw.nunique() == 2048
        assert abs(paths[test.metric].mean() - panel[control].mean()) < 1e-12
    parts = effects[(effects.rule == test.rule) & (effects.metric == test.metric)]
    changes = []
    for step in parts[parts.effect != "total"].itertuples():
        delta = panel[step.left] - panel[step.right]
        assert abs(delta.mean() - step.difference) < 1e-12
        changes.append(delta)
    assert len(changes) == 5
    np.testing.assert_allclose(sum(changes), panel.sp500 - panel.djia, atol=1e-12)
print(focal[["rule", "metric", "djia", "sp500", "boot_holm", "perm_holm"]])
```

### Momentum across market caps

**The five-day spread is weaker among smaller stocks on several
comparisons. The sample does not establish a stable size effect.**
After matching industries and sample counts, rolling Rank IC was
−0.02057, −0.01942 and −0.02028 across the 500, 400 and 600.
The corresponding gross spreads fell from −17.49 to −28.84 to −55.23 bp.
Within the MidCap 400, however, the smaller half outperformed the
larger half by 23.20 bp on this measure. None of the 36 paired tests
passed the prespecified 5% Holm threshold.

![Paired market-cap differences for two lookbacks and nine size comparisons, with 40-session bootstrap intervals](artifacts/showcase_cap_momentum.png)

[Reproduce the comparison](README.md#compare-momentum-across-market-caps).
The study reuses the 172 common decisions from March 4 through November 5,
2025. At close `t`, rank eligible stocks by trailing return. Measure the
return from `t+1` through `t+6`. Each entry below averages daily
cross-sections. Rank IC is Spearman correlation. Q5−Q1 is the gross
return of the strongest fifth minus the weakest fifth. The spreads
exclude fees, slippage and portfolio constraints.

The fixed rule uses 20 sessions. The rolling rule applies the **same
S&P 500 lookback on every panel for each date**, including before any
local training interruption. This isolates changes in the cross-section
from changes in the training winner. Two [missing exit prices](#prices-settlements-and-local-training)
prevented a full independent refit in the original MidCap and SmallCap runs.
The [settlement study](#exit-settlement-and-local-retraining) completes
both paths while preserving these common-lookback results.

| Panel, large / middle / small | Fixed Rank IC | Rolling Rank IC | Fixed spread (bp) | Rolling spread (bp) |
| --- | --- | --- | --- | --- |
| Full index seats | −0.00016 / −0.00342 / −0.00662 | −0.02275 / −0.01396 / −0.01652 | +12.31 / −7.68 / −7.35 | −17.38 / −11.74 / −24.81 |
| Rated opening stocks | +0.00048 / −0.00552 / −0.00415 | −0.02067 / −0.01584 / −0.01603 | +13.66 / −4.86 / −6.57 | −14.12 / −14.06 / −30.25 |
| Equal counts | +0.00047 / −0.00576 / −0.00443 | −0.02069 / −0.01606 / −0.01634 | +14.04 / −6.68 / −7.57 | −13.65 / −15.88 / −32.66 |
| Industry-matched indices | +0.00144 / −0.00817 / −0.00086 | −0.02057 / −0.01942 / −0.02028 | +15.51 / −20.70 / −11.32 | −17.49 / −28.84 / −55.23 |
| Industry-matched cap thirds | +0.00520 / −0.00928 / +0.00272 | −0.01757 / −0.02112 / −0.01954 | +18.22 / −16.58 / −7.30 | −13.53 / −26.75 / −58.01 |

The first four rows use historical index membership. The last pools
the rated securities and uses the same opening dollar cutoffs across
indices. The fixed-rule IC ordering in the full indices disappears
after matching. The S&P 500 has 49 rated stocks in the middle third.
The SmallCap 600 has 122 there. The distinctions between index
membership and measured size matter even for the sign of small-minus-large
rolling IC.

#### How much evidence is there for a size gradient?

Each cell is **smaller minus larger** with a pointwise 95% interval from
the paired 40-session circular block bootstrap. Positive values mean the
signal response is stronger in the smaller group. Column headings refer
to the two ways of forming groups, both with identical industry counts.

| Endpoint | 600 minus 500 | Small minus large dollar-cap third |
| --- | ---: | ---: |
| Fixed Rank IC | −0.00230 [−0.03891, +0.03886] | −0.00248 [−0.04419, +0.03915] |
| Rolling Rank IC | +0.00029 [−0.04139, +0.03888] | −0.00197 [−0.04577, +0.04070] |
| Fixed spread (bp) | −26.83 [−94.41, +48.59] | −25.52 [−101.61, +50.88] |
| Rolling spread (bp) | −37.74 [−116.48, +37.23] | −44.49 [−130.51, +35.33] |

Both spread gaps were negative in each 86-date half. All four Rank IC
gaps reversed sign between March 4–July 7 and July 8–November 5.
The halves share market history and forward windows can overlap the
cut. They are descriptive checks only.

| Smaller minus larger within each industry | Fixed Rank IC | Rolling Rank IC | Fixed spread (bp) | Rolling spread (bp) |
| --- | ---: | ---: | ---: | ---: |
| Within the 500 | −0.03143 | −0.01310 | −19.21 | −13.66 |
| Within the 400 | +0.00243 | +0.01078 | +15.22 | +23.20 |
| Within the 600 | +0.00104 | −0.01428 | −26.84 | −87.31 |

The strongest individual result is **−87.31 bp** within the SmallCap
600. Its two rolling spreads are −98.62 and −11.32 bp. The difference
shrinks from −136.62 bp in the first half to −37.99 bp in the second.
The associated Rank IC difference moves from −0.03055 to +0.00200.
The spread's pointwise interval excludes zero, but its statistical
support depends on the block length and multiplicity adjustment.

| Block length | Raw two-sided p | Holm across 36 | Paired tests passing Holm |
| --- | ---: | ---: | ---: |
| 20 sessions | 0.00706 | 0.25416 | 0 |
| **40 sessions (primary)** | **0.00275** | **0.09900** | **0** |
| 60 sessions | 0.00019 | 0.00684 | 1 |

As a check on Monte Carlo error, I counted the exact two-sided tails
using sorted sums of full blocks and the last partial block. There are
172⁵ possible start sequences at 40 sessions and 172³ at 60. The
corresponding exact Holm values were 0.10288 and 0.00794. The decisions
agree with the simulation for all 36 tests at both lengths. This check
addresses simulation noise only. It does not create more market cycles.

**The stability rule failed on all four endpoints.** For each rule and
metric the [protocol](configs/studies/cap_momentum.toml) requires the same
strict direction for all nine differences. Both outer differences must
keep that sign in each half and both must pass Holm on the full sample.
All four endpoints must agree to claim an overall gradient. Even the
rolling spread, negative in eight of nine comparisons, fails the direction
test. The data leave room for economically large differences in either
direction. This is a comparison of stocks on previously studied dates,
with no new independent time period or causal identification.

#### Industry matching and inference

1. Use the historical seats at each decision. Exclude stocks without
   opening classifications from the controls only. In each industry,
   take the largest even count available in **all six groups** of the
   three indices and three cap thirds. A missing group gives a zero
   quota. This produces 190–198 stocks per group across 36–37 industries
   per day, and 95–99 stocks in each within-index half. Inference is
   conditional on this support. The highest and lowest signal groups
   can still have different industry weights.
2. Sample without replacement using [persistent symbol priorities](src/alphaforge/analytics/cap_controls.py)
   across dates, rules and groups. Draw an equal-count control from
   each rated index without industry quotas. For the within-index test,
   divide **the same selected names** by size within each industry, then
   rerank the whole lower and upper panels separately. Use average ranks
   in Spearman and ticker order on tied scores for the extreme
   `floor(n / 5)` stocks on each side.
3. Average 2,048 responses per date. Compare the two adjacent differences
   and the outer difference for both classifications, plus the three
   within-index differences. The paired unit is the date. The bootstrap
   resamples all 36 difference series together with 99,999 common draws,
   a centered absolute tail, the parent tie tolerance and plus-one
   correction. Apply Holm within each block length. The 40-session rule
   determines the outcome. BH and the other lengths are sensitivity checks.
4. The 2,048 draw paths measure stock-sampling variability. For the
   rolling spread, Monte Carlo standard errors from paired path means
   are 0.41 bp for 600−500, 0.35 bp for dollar thirds and 0.74 bp for
   the two SmallCap halves. These are much smaller than the uncertainty
   across dates. The samples share dates, and the index and cap panels
   also share many stocks.

All twelve primary rows in the three **separate** index families had
40-session bootstrap Holm p-values of 1. The MidCap family has one
other rejection, a positive fixed 20-day signal spread over a 20-session
holding period in only nine rising, high-volatility observations. This
small regime cell does not test a difference in size. Within-index slot
permutations condition on the realized path and rely on exchangeability.
Neither they nor differences between two index p-values establish
a paired size effect.

#### Reconstructing the three stock pools

The [protocol](configs/studies/cap_momentum.toml) and
[input lock](configs/studies/cap_momentum.lock.json) preserve the prior
S&P 500 design and replay reference. I had seen the Dow and S&P results
and inspected constituent records, data coverage, corporate actions,
size estimates and common industry support before freezing the new
comparison. The separate [replay reference](configs/studies/cap_momentum_reference.json)
records the resulting diagnostics and paired tables. These local hashes
detect changes. They provide no external timestamp.

- Start with the common stock schedules for iShares
  [IVV](https://www.sec.gov/Archives/edgar/data/1100663/000175272425043800/iSh_Core_SP_500_Pt_F.htm),
  [IJH](https://www.sec.gov/Archives/edgar/data/1100663/000175272425041393/252048BR123124.htm) and
  [IJR](https://www.sec.gov/Archives/edgar/data/1100663/000175272425041377/252050BR123124.htm) as of
  December 31, 2024. The funds filed on February 27, February 26 and
  February 26, 2025, respectively, before the March 4 decision. The
  common stock totals were $584,809,658,368, $94,616,879,010 and
  $85,868,820,750. Retain the prior [S&P 500 roster](data/raw/sp500_memberships_2025.csv).
  For IJR remove two $5 OmniAb earnout positions and the departing
  Revelyst line. The schedule also included [Grid Dynamics](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20241226-1475832/1475832_6gear.pdf),
  which entered on January 2. This reconstruction uses historical fund
  holdings and index notices as evidence. It is subject to manual mapping
  error and fund tracking differences.
- The [400 history](data/raw/sp400_memberships_2025.csv) begins with
  401 securities and records 25 replacements, covering 426 identifiers.
  The [600 history](data/raw/sp600_memberships_2025.csv) begins with
  602 and records 52 replacements, covering 654. The extra lines include
  share classes. Each post-opening change links to the index provider's
  announcement. The date is its effective session. The controls use the
  same one-session lag as the full panels. A transfer cannot put a name
  in two indices on one date. [IBTX](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20241230-1476018/1476018_6-ibtx.pdf)
  exited on January 3, the first input day. It remains in the opening
  audit and has no price or seat. The first session has no lagged seat.
- As in the [500 study](#momentum-across-stock-universes), require a
  quote at the decision close, prior-session eligibility and continuous
  price history through the longest lookback, using all available sessions
  during the initial warm-up. Select 500, 400 and 600 seats by the locked
  per-index symbol hashes, independent of return, size and industry.
  The rolling rule fits 5, 10 and 20 sessions on the preceding 40 sessions
  and applies the winner for six sessions. The 32-fold design retains the original
  weekly portfolio, execution, transaction cost and turnover assumptions.
  Each full pool keeps its own 544-test family and persistent-slot
  permutation check. The paired size tests share dates and do not assume
  stocks in different size groups are exchangeable.

#### What the size and industry controls measure

The [classification file](data/raw/sp1500_classification_20241231.csv)
records the position in each common stock schedule, its industry heading,
fund shares, dollars and source filing dates. The 73 industry headings
are fixed. No current sector or capitalization is applied to past dates.
Estimate December 31 issuer equity value as
`(fund dollars / fund shares) × disclosed shares outstanding × share multiplier`.
This recovers a common dollar price basis across funds. The results
approximate total equity value. They can differ from contemporaneous
shares outstanding and free-float market cap.

For the share count use the latest matched
[SEC company fact](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
for `EntityCommonStockSharesOutstanding` from the
[frozen extract](https://huggingface.co/datasets/DenyTranDFW/edgar_xbrl_companyfacts/blob/e4088db1b10363c29719508935991a851587d17c/EntityCommonStockSharesOutstanding.parquet).
Use 10-Q, 10-K or 20-F including amendments, observation dates from
July through December 2024 and filings from August 1 through December 31.
Sort by observation date, filing date and accession. Each retained line
includes the issuer CIK and accession. Bring seven disclosures to the
year-end share basis using [ANET ×4](https://investors.arista.com/Communications/Press-Releases-and-Events/Press-Release-Detail/2024/Arista-Networks-Completes-Four-for-One-Stock-Split-2024-UzV4VbnUJu/default.aspx),
[CBSH ×1.05](https://www.sec.gov/Archives/edgar/data/22356/000002235625000024/a2024commercebankannualrep.pdf#page=13), [CRVL ×3](https://www.sec.gov/Archives/edgar/data/874866/000119312524285219/d872268dex991.htm),
[ETR ×2](https://www.entergy.com/wp-content/uploads/Form-8937_2024-Stock-Split_Signed.pdf#page=1), [PANW ×2](https://investors.paloaltonetworks.com/static-files/ec55c520-746a-481c-89f5-36f78be32a87#page=11),
[PATK ×1.5](https://ir.patrickind.com/investor-news-events/press-releases/detail/271/patrick-industries-inc-announces-three-for-two-common-stock-split) and [TSCO ×5](https://ir.tractorsupply.com/investor-relations/resources/investor-faqs/default.aspx).

| Opening index | Rated / total | Median ($bn) | Large third | Middle third | Small third |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 | 459 / 503 | 36.99 | 410 | 49 | 0 |
| 400 | 358 / 401 | 6.98 | 43 | 283 | 32 |
| 600 | 544 / 602 | 2.05 | 0 | 122 | 422 |

The size controls exclude 142 names without one usable share fact
(including unmatched identifiers and share classes), two apparent unit
errors (CPK and HXL) and one pre-combination count (TTGT). These
exclusions leave 1,361 securities. The opening thirds have 454, 454 and
453 stocks from smallest to largest, with breaks near $3.39bn and
$12.67bn. Assign once by ascending size and then ticker, using
`floor(3 × zero-based rank / 1361)`. The output encodes large as 0,
middle as 1, small as 2 and unavailable as −1. A rated stock carries
its opening information across transfers. Later additions without opening
data can still enter the full-index tests. The disclosures enter only
the controls, after the full-index training and signal calculation.

#### Prices, settlements and local training

The S&P 500 data and results still come from the [prior vintage](#momentum-across-stock-universes).
For the 400 and 600 I used historical dollar OHLCV, cash dividends and
splits from [DoltHub stocks](https://www.dolthub.com/repositories/post-no-preference/stocks)
at commit `oovl8acu4pconq16mv7iflpoke2t3d27`. The four local source slices
hold 243,945 price rows, 2,357 dividends, 15 splits and 59
[secondary quotes](data/raw/sp1000_supplements_2025.csv). The last come
from the [pinned Yahoo archive](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/tree/27903a4981c9b3d7d339b186f0a5e051a14ad4b1/data/US).
They cover 43 same-session exceptions, including a zero-volume PRK
record, plus 16 [post-Nasdaq LNWO marks](https://explore.investors.lnw.com/resources/investor-faqs).
The six SNDK quotes in the supplement need an eightfold price conversion
to restore the contemporary share basis. Volumes move inversely.
The [price conventions](configs/studies/cap_prices.toml) specify the
ticker mappings, start dates, two share conversions and IAC's distribution.
The identifiers B and WOLF require explicit dates to separate unrelated
or replacement shares.

The [price builder](src/alphaforge/data/cap_prices.py) reinvests cash
and stock distributions at the ex-date close. Each return factor is
`(close × new shares per old share + cash + stock distribution value) / previous close`.
The first genuine close sets the index to 100 and published OHLC
levels use six decimals. The [cash ledger](data/raw/sp1000_cash_2025.csv)
replaces 22 amounts and adds seven missing payments. It checks the
original amount before each change. There are 97,611 MidCap and
149,462 SmallCap price rows, including pre-entry history. The two files
can contain the same stock's prices. Membership determines where it is
scored. Different vendors, subsequent revisions, when-issued quotes
and unobserved corporate actions remain sources of uncertainty.

I also checked the effect of using different price archives after the
study. The 400 and 600 share 4,640 identical historical bars for 20
symbols. Fifteen symbols have histories in both the old 500 archive
and the new one. Holding seats and lookbacks fixed, I recalculated
scores and forward returns from the 500 archive for those 1,187
MidCap or SmallCap stock-date observations. With the same 2,048 samples,
the largest change in a paired estimate was below 0.00000003 for Rank IC
and 0.00004 bp for spreads. All 36 signs and primary Holm decisions
stayed the same. This check covers only the overlap. It cannot rule out
vendor differences for the other stocks.

The [29 terminal events](data/raw/sp1000_exits_2025.csv) generate
3,090 separate label marks. Value cash at par, contingent amounts at
zero and share consideration at the successor's first applicable close,
then carry the share leg on a total return basis. These simplified marks
ignore settlement delays and trading frictions. No terminal value enters
a score, position or training return. Across the 172 primary decisions
the 400 has 9 label starts and 51 ends requiring a mark. The 600 has 12
and 72. No cohort is pruned for a future exit.

**Local retraining stops short.** The original engine replays each
candidate from inception and requires a real quote for every nonzero
holding and delayed target. These events stopped the auxiliary local
comparison, even though the two shared-path signals remain observable.

| Pool | First missing price | Evidence on the last quoted day | Last local training cutoff | Complete folds |
| --- | --- | --- | --- | ---: |
| 400 | X, June 18 | 5d and 10d held 44.64% and 44.17%. The 20d path required a June 16 target of 44.80%. | June 16 | 13 / 32 |
| 600 | TGI, July 25 | 10d still held a residual weight of 6.56 × 10⁻¹⁴. The other candidates reached the last training close. | July 22 | 17 / 32 |

The 20d check for X refers to a target. It records no fill. The TGI
balance is economically negligible. The engine's nonzero check is exact.
I retained the original guard for both. The [audit](src/alphaforge/cli/cap_training.py)
replays the prefix to verify each exposure, requires the gap to be
terminal and propagates unrelated errors. No forced liquidation, settlement
proxy, tolerance change or shortened candidate list is used. The output
keeps the 39 and 51 available trial scores. Of those complete folds,
the local winner differed from the S&P 500 winner in 6 of 13 MidCap folds
and all 17 SmallCap folds. The common lookback therefore answers a
narrower question about the same signal across stocks. It never splices
partial local choices onto the S&P 500 path. The 400 and 600 rolling
entries in the supplemental per-index families also use the S&P 500
choices. Full local rolling inference is unavailable in that run.

The prior study's decision and source hashes, the input lock and the
shared-path test definitions remain intact. Only the post-run checksum of
the auxiliary training tables rounds the unused retrospective
`train_mean_ic` field to 12 decimals. The CSV retains its full value.
Training returns, selected lookbacks, cutoffs, seat masks, diagnostic
tables and matched results keep exact checks.

Offline replays using pandas 2.3.3 and 3.0.2 produced 29 byte-identical
CSVs. With pandas 3.1.2 the only CSV differences were in `train_mean_ic`
in `candidates.csv`, `decisions.csv` and `local_decisions.csv`, at most
2.78 × 10⁻¹⁷. All three reproduced the same decisions, paired statistics,
text report and chart.

#### Recheck the size comparison

The local audit independently reconstructed the 1,152,000 stock scores
and ranks, all 7,929,000 nonempty labels and the 61,440 sampled path
means. It used partitioning by symbol priority and a separate midrank
calculation. Daily control averages agreed within 1.7 × 10⁻¹⁵. A
date-frequency calculation verified all 108 paired bootstrap rows,
including tail counts, Holm and BH. Run this from the repository root
after the study to check the paired differences, reproduce the smallest
primary p-value and count exact tails for the 40- and 60-session tests.

```bash
./.venv/bin/python - <<'PY'
from pathlib import Path
import json
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_momentum")
def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

meta = json.loads((root / "metadata.json").read_bytes())
assert meta["stable_gradient"] is False
assert meta["replay_reference"]["study_id"] == "cap_momentum_2025_v1"
tests = read("results")
assert tests.groupby("index_name").size().eq(544).all()
assert len(tests[tests.primary]) == 12 and tests.loc[tests.primary, "boot_holm"].eq(1).all()
assert tests.rolling_source.eq("SP500").all()
choices = read("local_decisions").pivot(
    index="fold_index", columns="index_name", values="selected_parameter_value",
)
assert choices.count().to_dict() == {"SP500": 32, "SP400": 13, "SP600": 17}
changed = choices.ne(choices.SP500, axis=0) & choices.notna()
assert changed.sum().to_dict() == {"SP500": 0, "SP400": 6, "SP600": 17}
counts = read("industry_counts")
names = [f"{kind}_{size}" for kind in ("index", "size") for size in ("large", "mid", "small")]
assert counts.quota.eq(2 * (counts[names].min(axis=1) // 2)).all()
sizes = counts.groupby("decision_date").quota.sum()
assert (len(sizes), sizes.min(), sizes.max()) == (172, 190, 198)
daily, draws, paired = read("panel_daily"), read("control_draws"), read("contrasts")
differences = []
assert len(paired) == 36 and paired.holm.gt(.05).all()
stability = read("stability")
assert not stability.stable.any()
assert stability.same_direction_both_halves.eq(stability.metric.eq("spread")).all()
assert len(daily) == 4 * 172 and len(draws) == 2 * 15 * 2048
for row in paired.itertuples():
    if row.contrast.startswith("within_"):
        tier = row.contrast.split("_")[1]
        left, right = f"lower_{tier}", f"upper_{tier}"
    else:
        left, tier = row.contrast.split("_minus_")
        right = f"{left.split('_')[0]}_{tier}"
    part = daily[daily.rule.eq(row.rule) & daily.metric.eq(row.metric)]
    assert part.decision_date.tolist() == sizes.index.tolist()
    delta = part[left] - part[right]
    differences.append(delta.to_numpy())
    paths = draws[draws.rule.eq(row.rule)].pivot(index="draw", columns="panel", values=row.metric)
    np.testing.assert_allclose(
        [delta.mean(), delta.iloc[:86].mean(), delta.iloc[86:].mean(), (paths[left] - paths[right]).mean()],
        [row.difference, row.first_half, row.second_half, row.difference], atol=1e-12, rtol=0,
    )
# Independently reproduce the centered two-sided tail directly from circular dates.
focus = daily.query("rule == 'rolling' and metric == 'spread'")
x = (focus.lower_small - focus.upper_small).to_numpy()
rng = np.random.default_rng([meta["inference"]["simulation"]["seed"], 7, 0, 172, 40])
starts = rng.integers(172, size=(99999, 5), dtype=np.uint16)
averages = []
for group in np.array_split(starts, 100):
    indices = (group[:, :, None] + np.arange(40)) % 172
    averages.append(x[indices.reshape(len(group), -1)[:, :172]].mean(axis=1))
boot = np.concatenate(averages)
extreme = (np.abs(boot - x.mean()) >= abs(x.mean()) - 1e-12).sum()
best = paired.loc[paired.p.idxmin()]
assert best.contrast == "within_small" and best.rule == "rolling" and best.metric == "spread"
assert best.exceedances == extreme == 274 and best.p == (1 + extreme) / 100000
np.testing.assert_allclose(best.holm, 36 * best.p)
np.testing.assert_allclose(np.quantile(boot, [.025, .975]), [best.low, best.high], atol=1e-13)
print(stability[["rule", "metric", "positive", "negative", "stable"]])
print("SmallCap rolling spread gap (bp)", x.mean() * 10000, "Holm", best.holm)

# Count exact tails with two or four full blocks and one partial block.
def exact_p(series, length):
    centered = series - series.mean()
    threshold = (abs(series.mean()) - 1e-12) * 172
    assert threshold > 0 and length in (40, 60)
    def block_sums(width):
        return centered[(np.arange(172)[:, None] + np.arange(width)) % 172].sum(axis=1)
    full = block_sums(length)
    pair = np.sort(np.add.outer(full, full).ravel())
    extra = pair if length == 40 else np.zeros(1)
    hits = 0
    for final in block_sums(172 % length):
        shift = final + extra
        hits += np.searchsorted(pair, -threshold - shift, side="right").sum()
        hits += (len(pair) - np.searchsorted(pair, threshold - shift, side="left")).sum()
    return hits / (172 * len(pair) * len(extra))

for length in (40, 60):
    block = read("paired_blocks").query("block == @length").reset_index(drop=True)
    assert block[["rule", "metric", "contrast"]].equals(paired[["rule", "metric", "contrast"]])
    p = np.array([exact_p(series, length) for series in differences])
    order = p.argsort()
    holm = np.maximum.accumulate(p[order] * np.arange(36, 0, -1)).clip(max=1)
    np.testing.assert_array_equal(holm <= .05, block.holm.to_numpy()[order] <= .05)
    assert order[0] == paired.p.idxmin()
    print("Exact minimum Holm", length, holm[0])
PY
```

### Exit settlement and local retraining

**The direction of the matched small-minus-large spread depends on which
pool chooses the lookback.** With the S&P 500 path on both pools, the
difference was −37.74 bp. With each index choosing locally, it was
+13.41 bp. The +51.15 bp change had a 40-session Holm p-value of 0.11016.
The data still do not establish a stable size gradient.

![Industry-matched differences in Rank IC and five-session gross spread, with the shared path, reselection, local paths and interaction shown separately](artifacts/showcase_cap_settlement.png)

[Run the study](README.md#settle-exits-and-separate-size-from-reselection)
with the earlier price archive. I wrote the
[protocol](configs/studies/cap_settlement.toml) and
[lock](configs/studies/cap_settlement.lock.json) after seeing the
[parent results](#momentum-across-market-caps) and the X and TGI
interruptions, before completing the new paths. The
[reference](configs/studies/cap_settlement_reference.json) records
post-run checks separately. The same 2025 sessions enter both studies.
This is a conditional comparison on a previously studied sample.

#### Settlement on a permanent exit

The [original price guard](#prices-settlements-and-local-training) remains
active by default. The [opt-in path](src/alphaforge/backtest/settlements.py)
requires a documented exit, a last genuine quote and positive consideration.
An index departure by itself changes eligibility only. The
[29 records](data/raw/sp1000_exits_2025.csv) consist of 18 cash,
9 stock and 2 mixed events. The November 26 final training cutoff excludes
HBI's December 1 event. That leaves 10 MidCap and 18 SmallCap events,
each checked for three candidates, including the flat books.

Let `d` be the first unquoted session and `P` the last dollar close.
A row dated `d` earns the interval from the preceding close to `d`.

1. Execute only the trades already due at `d−1`, with the usual limits,
   budget and fees. The upcoming consideration cannot fund those trades.
2. Mark the executed weight `w` once with gross multiplier
   `(C + q × S) / P`. Here `C` is cash per share, `q` the exchange ratio
   and `S` the successor's dollar close at `d`. A cash-only exit needs
   no successor. Terminal rows carry no OHLCV. The return index,
   nominal close and diagnostic exit marks have separate roles.
3. With portfolio gross growth `G`, move `w × C / (P × G)` to implicit
   cash and add `w × q × S / (P × G)` to the successor **after** marking
   its pre-existing inventory. Clear the old position, including any
   numerical residual. Cancel unfinished execution plans and count late
   nonzero signals. No order is redirected or turnover charged for delivery.
4. Carry the received shares into the next interval. An outside successor
   has zero target and genuine prices from receipt onward if inventory
   is possible. Its sale still requires a scheduled trade and available
   budget. Incoming shares never affect the earlier signal universe.

| Observed event | Audit of the candidate books |
| --- | --- |
| [X, June 18](https://www.sec.gov/Archives/edgar/data/876882/000087688225000016/ruleprovisionnotice.htm) | USD 55.00 on a 54.84 last close. Weights of 44.6380% and 44.1749% on the 5d and 10d books contributed +13.02 and +12.89 bp of gross portfolio return that day. |
| X, 20d | The June 16 target of 44.7989% reached an off-schedule interval with no active order. There was no fill or payout. The June 17 signal of 44.2386% required a later quote and expired. |
| [TGI, July 25](https://infomemo.theocc.com/infomemos?number=56943#page=1) | USD 26.00 on a 26.01 last close. The 10d book settled a weight of 6.5646 × 10⁻¹⁴. Its gross return contribution was −2.52 × 10⁻¹⁷ in decimal units. |
| [NVEE, August 4](https://www.sec.gov/Archives/edgar/data/1532961/000162828025037472/nvee-20250804.htm) | USD 10 plus 1.1523 TIC shares at 10.50 gives 22.09915 per old share. All three positions were zero. |

Only three of 84 event rows had nonzero exposure. No real position
received stock and no live multiday plan remained to cancel. The
[hand calculations](tests/test_exit_settlements.py) and
[synthetic replay](tests/test_study_cap_momentum.py) exercise these cases.
The model uses fractional shares, including where contractual terms
provide cash in lieu. It assumes immediate delivery, zero cash interest
and no taxes, settlement fees or contingent payments. Unknown recoveries,
zero-value bankruptcies, chains and short positions are unsupported.

<details>
<summary>Exercise all 29 real events with hypothetical holdings</summary>

This separate accounting test gives the exiting name a 40% target in
isolation. AA has a zero target and keeps the trading calendar visible.
Each run takes up to 12 sessions on either side of the event and uses
the frozen execution settings. The inputs are real prices with artificial
positions. They never enter training, attribution or inference.

All 29 books had exposure at exit. They produced 20 cash legs and 11
share deliveries, with 12 unfinished execution plans cancelled. Ten of
the successor positions sold out through ordinary trades. For HBI the
December 5 data boundary arrived before the next weekly rebalance.
The GIL shares remained in inventory. This test includes that event
even though it falls beyond the final training cutoff.

Run from the repository root after the replay.

```python
import numpy as np
import pandas as pd
from scripts import study_cap_settlement as study
from alphaforge.cli.pipeline import run_backtest_with_config
from alphaforge.common.config import parse_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip

plan = study._locked_spec()
config = parse_pipeline_config(plan.prior.config("sp400"), config_path=study.PROTOCOL)
coverage = read_csv_round_trip("artifacts/cap_settlement/coverage.csv", parse_dates=["date"])
calendar = pd.DatetimeIndex(coverage.date.unique())
quotes, terms = study._market(plan, calendar)
cash = stock = cancelled = sold = 0
remaining = []
for event in terms.itertuples():
    d = event.first_unquoted
    i = calendar.get_loc(d)
    dates = calendar[max(0, i - 12):i + 13]
    chosen = quotes.symbol.isin(["AA", event.symbol])
    if event.shares:
        chosen |= quotes.symbol.eq(event.successor) & quotes.date.ge(d)
    frame = quotes.loc[quotes.date.isin(dates) & chosen].copy()
    frame["portfolio_weight"] = np.where(frame.symbol.eq(event.symbol), .4, 0.)
    daily, panel = run_backtest_with_config(
        frame, config=config, settlements=terms.loc[terms.symbol.eq(event.symbol)], return_panel=True
    )
    old = panel.loc[panel.is_settlement].iloc[0]
    assert old.executed_weight > 0 and old.post_return_weight == 0 and old.cancelled_signal_count == 1
    ledger = panel.set_index(["date", "symbol"])
    units = old.executed_weight / ledger.loc[(calendar[i - 1], event.symbol), "raw_close"]
    money = units * event.cash
    shares = units * event.shares * ledger.loc[(d, event.successor), "raw_close"] if event.shares else 0.
    growth = 1 - old.executed_weight + money + shares
    actual = [1 + daily.set_index("date").at[d, "gross_return"], old.cash_received_weight, old.stock_delivered_weight]
    np.testing.assert_allclose(actual, [growth, money / growth, shares / growth], atol=2e-15, rtol=0)
    np.testing.assert_allclose(daily.net_return, daily.gross_return - .0003 * daily.turnover, atol=2e-15, rtol=0)
    cash += int(money > 0)
    cancelled += int(old.cancelled_plan_periods > 0)
    if event.shares:
        stock += 1
        received = ledger.xs(event.successor, level="symbol")
        assert received.at[d, "executed_weight"] == 0 and received.target_weight.eq(0).all()
        np.testing.assert_allclose(received.previous_effective_weight.iloc[1], shares / growth, atol=2e-15, rtol=0)
        sold += int(received.weight_change.lt(0).any())
        if received.post_return_weight.iloc[-1] != 0:
            remaining.append(event.symbol)
assert (cash, stock, cancelled, sold, remaining) == (20, 11, 12, 10, ["HBI"])
```

</details>

#### What the three training pools chose

All three pools use the original 40-session training window, six-session
test window and 5/10/20-session candidates. Each candidate carries one
continuous book. Only training-window cumulative **net** return selects
the winner. The frozen next-close convention, weekly schedule, three-step
execution, daily turnover limit of 1, monthly budget of 2 and 1 + 2 bp
commission and slippage remain in force. Trailing IC is descriptive.
The original 13 + 17 complete windows retained all 90 trial scores and
winners. Each new local path covers 32 folds with 96 trial scores.
Training is independent across pools. Adjacent windows share 34 training
sessions, so the 32 winners cannot be counted as 32 independent trials.

| Training index | 5d / 10d / 20d wins | Folds different from 500 | Common dates different from 500 | Full-index local Rank IC | Full-index local spread (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S&P 500 | 2 / 22 / 8 | 0 | 0 | −0.02275 | −17.38 |
| MidCap 400 | 17 / 12 / 3 | 21 | 120 | −0.00776 | −10.47 |
| SmallCap 600 | 6 / 3 / 23 | 27 | 156 | −0.00629 | −1.29 |

The two new paths differed from each other in 24 folds and on 138
common dates. Of the 192 decisions, 172 have all original evaluation
horizons. They span March 4 through November 5. The first 28 folds
contribute six common dates each, fold 29 contributes four, and the last
three still select normally. The rolling primary tests above all have
bootstrap Holm p = 1 within their separate 544-test families. The sole
40-session rejection across the three families was the already observed
400 fixed-20 spread at a 20-session horizon in the up/high-volatility
stratum. A within-index result alone cannot establish a size difference.

#### Hold one axis fixed at a time

Let `F(P,T)` denote a response in evaluation pool `P` using the lookback
chosen by training pool `T`. Each column below applies one lookback on
each date to all stocks and reranks within each sampled panel. All cells
use the same 2,048 priority paths, 190–198 stocks per matched group,
industry quotas and dates. Each cell gives **Rank IC / gross Q5−Q1 in bp**
from `t+1` to `t+6`. Trading costs enter training only.

| Matched evaluation pool | 500 path | 400 path | 600 path |
| --- | ---: | ---: | ---: |
| 500 | −0.02057 / −17.49 | −0.01314 / −9.36 | −0.00833 / −2.30 |
| 400 | −0.01942 / −28.84 | −0.01495 / −34.28 | −0.00400 / −13.44 |
| 600 | −0.02028 / −55.23 | −0.02110 / −53.31 | +0.00029 / −4.08 |

For smaller pool `S` and larger pool `L`, the common-path gap is
`F(S,500) − F(L,500)`. Reselection is the **difference between two
changes**, `[F(S,S) − F(S,500)] − [F(L,L) − F(L,500)]`. The sum equals
the local gap `F(S,S) − F(L,L)` on every date. In particular, the
600–400 contrast must account for retraining on the 400 side too.

| Pair | Metric | Common gap | Reselection | Local gap | Interaction |
| --- | --- | ---: | ---: | ---: | ---: |
| 400 − 500 | Rank IC | +0.00115 | +0.00447 | +0.00562 | −0.00296 |
| 600 − 400 | Rank IC | −0.00086 | +0.01610 | +0.01524 | +0.01044 |
| 600 − 500 | Rank IC | +0.00029 | +0.02057 | +0.02086 | +0.00833 |
| 400 − 500 | Spread (bp) | −11.35 | −5.44 | −16.79 | −13.57 |
| 600 − 400 | Spread (bp) | −26.38 | +56.59 | +30.20 | +28.39 |
| 600 − 500 | Spread (bp) | −37.74 | +51.15 | +13.41 | +35.96 |

The interaction measures how a common-path gap changes when **both**
groups switch from the larger to the smaller pool's lookback. For
600 − 500 the gap goes from −37.74 to −1.78 bp, a +35.96 bp interaction.
Switching paths improved the 600 response by 51.15 bp and the 500
response by 15.19 bp. Averaging both orders of change attributes
−19.76 bp to the matched pool and +33.17 bp to retraining, again summing
to +13.41 bp. The interaction explains why the split depends on the
chosen reference. Adding it to the two components would double count it.
Small differences in displayed sums reflect rounding.

#### Statistical evidence after reselection

The original 36 paired tests remain intact. Each block length has one
**new family of 54**. For both metrics, each new path repeats the nine
[original size comparisons](#momentum-across-market-caps). Three index
pairs add tests of the local gap, reselection and interaction. The paired
bootstrap averages samples within each date first, then resamples dates
jointly 99,999 times. It conditions on the realized winners. Intervals
are pointwise. Holm at 5% and 40 sessions is the primary decision rule.

| Selected five-session gross differences | Estimate (bp) | 95% interval (bp) | Holm 20 | **Holm 40** | Holm 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 600 − 500 interaction | +35.96 | [+17.55, +55.69] | 0.79764 | **0.01350** | 0.01938 |
| Lower − upper half within 600, using the 400 path | −54.48 | [−83.40, −23.81] | 0.61851 | **0.03498** | 0.00054 |
| 600 − 500 reselection | +51.15 | [+20.58, +85.85] | 0.72592 | 0.11016 | 0.00054 |

These are the two primary rejections and the headline reselection
comparison. **No local gap or reselection term passed the primary
correction.** The 600 − 400 and 600 − 500 spread reselection terms
both have BH q = 0.02916. They pass that sensitivity check. Across
20/40/60 sessions the Holm counts are 0/2/4 out of 54 respectively.
The short, overlapping history makes the choice of block length material.

Neither new common path passed the original stability criterion on
either metric. For example, using the 400 path, eight of nine spread
differences were negative, but the smaller half inside the 400 beat the
larger half by 4.93 bp. The 600 − 500 Rank IC gap changed from −0.00796
under the 400 path to +0.00862 under the 600 path. The pooled dollar-size
thirds gave −0.00360 and +0.00517. These controls use historical opening
size estimates and match industry counts. Index selection, time-varying
company characteristics and risk exposures can still affect the gaps.
This sample cannot isolate a causal effect of market value or validate
a tradable return premium.

#### Recheck the settled study

The local audit truncated prices, targets and exit terms at each of
the 192 candidate cutoffs. All 25,536 daily prefix rows and all scores
matched the continuous replays. Rebuilding 1,152,000 signal records
from quotes and the selected lookbacks reproduced 63,432 daily
diagnostic rows within 7 × 10⁻¹⁶. Independently sampling the two
additional paths reproduced 61,440 sampled means and every matched
daily mean within 5 × 10⁻¹⁶. Recomputing date frequencies reproduced the
tail counts and intervals for 162 paired tests. Counting all possible
block combinations at lengths 40 and 60 gave the same Holm decisions
as simulation. The archived study retains the prespecified Monte Carlo
p-values.

Offline replays on pandas 2.3.3 and 3.0.2 agreed byte for byte on all
39 CSVs. On pandas 3.1.2, only `train_mean_ic` in `candidates.csv` and
`decisions.csv` differed, by at most 2.78 × 10⁻¹⁷. Net returns alone
choose the lookback. Every selection, test, report and chart agreed.
Rerunning the earlier study with settlement disabled reproduced its
29 CSVs, report and chart byte for byte. Only the code fingerprints in
its metadata changed.

Run this smaller check from the repository root after the
[offline replay](README.md#settle-exits-and-separate-size-from-reselection).
It reconstructs the local choices from net returns, checks the terminal
multipliers and recomputes the gaps directly from daily panel values.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_settlement")
def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

folds = read("fold_comparison")
assert len(folds) == 32 and folds.common_dates.sum() == 172
daily = read("training_daily")
scores = read("candidates")
for pool in ("sp400", "sp600"):
    net = daily.loc[daily.index_name.eq(pool.upper())].pivot(
        index="date", columns="parameter_value", values="net_return"
    )
    candidates = scores.loc[scores.index_name.eq(pool.upper())].pivot(
        index="fold_index", columns="parameter_value", values="train_cumulative_return"
    )
    assert net.shape == (226, 3) and candidates.shape == (32, 3)
    for fold in folds.itertuples():
        sample = net.loc[fold.train_start:fold.train_end]
        assert len(sample) == 40 and sample.notna().all().all()
        realized = (1 + sample).prod() - 1
        np.testing.assert_allclose(realized, candidates.loc[fold.fold_index], atol=1e-14, rtol=0)
        assert realized.idxmax() == getattr(fold, pool)

events = read("settlements")
terms = read("terms").set_index("symbol")
assert len(events) == 84 and len(terms) == 29
assert events.executed_weight.ne(0).sum() == 3
assert events.post_return_weight.eq(0).all() and events.close.isna().all()
np.testing.assert_allclose(
    1 + events.asset_return, events.symbol.map(terms.gross_multiplier), atol=1e-14, rtol=0
)

panel = read("panel_daily").set_index(["metric", "decision_date", "rule"]).sort_index()
effects = read("attribution_daily")
path = {"large": "rolling", "mid": "sp400", "small": "sp600"}
for (metric, pair), rows in effects.groupby(["metric", "contrast"]):
    small, large = pair.removeprefix("index_").split("_minus_")
    def cell(pool, training):
        values = panel.loc[metric, f"index_{pool}"].xs(path[training], level="rule")
        return values.loc[rows.decision_date].to_numpy()

    local = cell(small, small) - cell(large, large)
    common = cell(small, "large") - cell(large, "large")
    np.testing.assert_allclose(rows.reselection, local - common, atol=1e-14, rtol=0)
    np.testing.assert_allclose(rows.local_gap, common + rows.reselection, atol=1e-14, rtol=0)
    np.testing.assert_allclose(local, rows.symmetric_size + rows.symmetric_reselection, atol=1e-14, rtol=0)
    interaction = cell(small, small) - cell(large, small) - cell(small, large) + cell(large, large)
    np.testing.assert_allclose(rows.interaction, interaction, atol=1e-14, rtol=0)

blocks = read("paired_blocks")
assert blocks.groupby("block").size().to_dict() == {20: 54, 40: 54, 60: 54}
assert blocks.holm.le(.05).groupby(blocks.block).sum().to_dict() == {20: 0, 40: 2, 60: 4}
assert len(read("parent_contrasts")) == 36 and not read("stability").stable.any()
```

### Size and reselection in two earlier years

**The interaction changed sign.** In the [2025 study](#exit-settlement-and-local-retraining),
switching both industry-matched panels from the S&P 500 lookbacks to
the SmallCap 600 lookbacks changed the small-minus-large spread by
+35.96 bp. In the earlier samples the change was +6.55 bp in 2018 and
−4.16 bp in 2019. Neither year met the original full-seat requirement.
The estimates below use the prespecified auxiliary comparison conditional
on observable endpoints. They provide no evidence of a stable positive
interaction. They also leave room for economically meaningful effects
in either direction.

![Point estimates and 95% intervals for the 2025 discovery, the two historical samples and their equal-weight mean](artifacts/showcase_cap_replication.png)

[Run the study](README.md#repeat-the-size-interaction-on-earlier-years).
All spreads are **gross** top-minus-bottom quintile returns over five
sessions from the next close. One basis point is 0.0001 in the output.
Portfolio costs affect which lookback wins training. The spread itself
is a signal diagnostic.

| Period | Dates | Interaction (bp) | Pointwise 95% interval (bp) | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 discovery | 172 | +35.96 | [+17.55, +55.69] | 0.00025 | 0.01350 |
| 2018 | 172 | +6.55 | [−13.74, +27.02] | 0.54368 | 1.00000 |
| 2019 | 172 | −4.16 | [−41.46, +29.65] | 0.82993 | 1.00000 |
| 2018 and 2019, equal weight | 344 | +1.19 | [−19.93, +21.00] | 0.91286 | 1.00000 |

#### What was frozen

The 2025 result and the availability of earlier archives were known.
The [protocol](configs/studies/cap_replication.toml) chose the last
two complete calendar years before the [previous price history](configs/studies/djia_walk_forward.toml)
began on November 3, 2020. It fixed the years, window lengths, comparison,
direction and decision rule. After checking gaps and corporate actions,
a [supplement](configs/studies/cap_replication_support.toml) fixed how
to describe incomplete coverage before calculating new signals,
holdings or effects. The [lock](configs/studies/cap_replication.lock.json)
binds both specifications, input projections, transcriptions, parent
rules and random streams. The [replay reference](configs/studies/cap_replication_reference.json)
was produced after estimation. This is a local record of order without
an independent timestamp.

Each year uses the earliest SPY base close that places the 40th
subsequent session strictly after publication of the prior December
fund schedules. We checked all 233 dates per grid, including the base,
against the [NYSE calendar](https://ir.theice.com/press/news-details/2017/NYSE-Group-Announces-2018-2019-and-2020-Holiday-and-Early-Closings-Calendar/default.aspx).
An early close still counts as one session.

| Year | Opening holdings | Filed | SPY base | 232 input sessions | 172 common decisions | Last training close |
| --- | --- | --- | --- | --- | --- | --- |
| 2018 | 2017-12-29 | Feb 28 | Jan 2 | Jan 3 to Dec 3 | Mar 1 to Nov 1 | Nov 23 |
| 2019 | 2018-12-31 | Mar 1 | Jan 3 | Jan 4 to Dec 4 | Mar 4 to Nov 4 | Nov 25 |

The two annual samples share no training, decision or label dates.
They can share issuers and market conditions. Each year resets cash,
positions, orders, turnover budgets and price history. Each candidate
then retains state across that year's overlapping training windows.
Only the earlier samples enter the joint estimate. The copied
[discovery table](configs/studies/cap_replication_discovery.csv)
must match the [2025 digest](configs/studies/cap_settlement_reference.json).

#### Historical evidence and coverage

The [opening table](data/raw/cap_replication/opening.csv) transcribes the
IVV, IJH and IJR holdings, dollar values, share counts and industry headings
from the [December 2017 schedules](https://www.sec.gov/Archives/edgar/data/1100663/000119312518063612/d539192dnq.htm)
and [December 2018 schedules](https://www.sec.gov/Archives/edgar/data/1100663/000119312519059323/d655820dnq.htm).
`schedule_row` counts security rows in each fund's common stock
schedule from one, before exclusions. It skips headings and subtotals.
Industry names use upper case, restore spaces lost at line breaks
and expand the shortened mortgage REIT heading. The original share
counts and dollar values give a second way to locate each row.
These portfolios are historical proxies. For the first opening we
excluded HSN, a one-share CONSOL Energy position, a residual Nabors
position in IJR and a Gerber escrow. For the second we excluded
SCANA, Green Bancorp, a Schulman claim and a one-share Lumentum
position in IJR. The [505 effective changes](data/raw/cap_replication/changes.csv)
link to dated notices. Apply all departures before admissions on the
same day, including the [January 3, 2019 substitutions](https://press.spglobal.com/2018-12-20-Arlo-Technologies-and-Care-com-Set-to-Join-S-P-SmallCap-600).
The [security map](data/raw/cap_replication/securities.csv) links each
year and symbol to a historical PERMNO using nominal closes in dated
[IVV](https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf),
[IJH](https://www.ishares.com/us/products/239763/ishares-core-sp-midcap-etf)
and [IJR](https://www.ishares.com/us/products/239774/ishares-core-sp-smallcap-etf)
holdings. It keeps separate identities for the old and new FOX and
FOXA shares. The map records how many prices matched. Some late
arrivals have only two or three such observations. A price match
helps check identity but cannot certify an official index history.

As in the parent study, multiply the holding's dollar value per share
by the latest eligible issuer share count. Look for observations in
July–December filed in August–December of the preceding year. Both lower
bounds are checked separately. The 1,376 rated securities for 2018 and
1,381 for 2019 meet both date requirements. The
[share facts](https://huggingface.co/datasets/DenyTranDFW/edgar_xbrl_companyfacts/blob/e4088db1b10363c29719508935991a851587d17c/EntityCommonStockSharesOutstanding.parquet),
[filing index](https://huggingface.co/datasets/kapilrao/SEC_filings_1994_2024/tree/6ca91ab8b1817752ad9775f4204886411724fea4/data)
and [basis exceptions](data/raw/cap_replication/basis.csv) support
the transcribed accession numbers and split factors. Rank these opening
estimates once into pooled dollar thirds. Missing or ambiguous facts,
pre-combination counts and unit anomalies exclude a name only from the
matched controls. Later additions remain eligible for training.

| Year | Opening securities (500 / 400 / 600) | Rated (500 / 400 / 600) | Matched industries per day | Names per matched panel |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 504 / 400 / 601 | 456 / 371 / 549 | 33–35 | 214–224 |
| 2019 | 505 / 400 / 601 | 456 / 369 / 556 | 35 | 210–216 |

The [quote projection](scripts/prepare_cap_replication.py) keeps only
the locked identifiers and dates. The [data checks](src/alphaforge/data/cap_replication.py)
accept a positive closing price and a separate daily total return.
The [CRSP field convention](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/#page=98)
uses negative prices for bid/ask averages. These never count as trades.
Each return series starts at 100 on the first actual observation and
is rounded to six decimals after compounding. Four [supplemental series](configs/studies/cap_replication_inputs.toml)
cover SNCR, SMCI, MDXG and TTS. Each needs a matching prior dollar
close. The overlay uses positive-volume trades on the same share basis.
The base archive lacks full OHLCV. The explicit close-only execution
path cannot verify every underlying trade's volume or simulate
participation constraints.

**Why the full-seat test was unavailable.** Retain the one-session membership
lag, the uninterrupted history requirement of up to 21 closes, the
original symbol-hash priorities and seat limits. A real shortage stays
vacant. For example, [Vectren's acquisition](https://www.sec.gov/Archives/edgar/data/48732/000113031019000041/cnp10q9302019combined.htm)
left no VVC trade on February 1, 2019. [BRX entered](https://press.spglobal.com/2019-01-31-Brixmor-Property-Group-Set-to-Join-S-P-MidCap-400)
on February 6, and the membership lag still applied. No admission was
moved forward and no date was discarded.

| Year | Vacant seat-days over the full grid¹ | Vacancies on common decisions (500 / 400 / 600) | Seated rows | Missing returns | Missing in original matched panels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 150 | 0 / 100 / 14 | 257,886 | 6 | 0 |
| 2019 | 74 | 0 / 27 / 16 | 257,957 | 6 | 6 |

¹ The first input close has no lagged decision. Each subsequent date
counts every unfilled seat separately. At least one seat was missing on
68 common dates in 2018 and 37 in 2019. The full-seat, fixed-slot
permutation families are unavailable. The vacancy-only matched
comparison is also incomplete in 2019. Conditioning on endpoints was
confined to evaluation, after seating, historical training and path
selection. It can change panel composition and bias measured effects.

#### Settlement and missing returns

[103 contractual exits](data/raw/cap_replication/exits.csv) have dated
terms and sources. The frozen [settlement sequence](#settlement-on-a-permanent-exit)
still applies. Use nominal dollars for both legs and leave every
post-exit claim out of the traded input. Cash earns no interest.
The stock leg follows the recipient's total return after delivery.
Documented cash elections, proration, guaranteed mixed consideration
and zero contingent payouts follow the [input rules](configs/studies/cap_replication_support.toml).
For example, VVC includes the [$0.41145 stub dividend](https://www.sec.gov/Archives/edgar/data/1129542/000119312519025987/d699426dex991.htm).
The [FOX cash election](https://www.sec.gov/Archives/edgar/data/1001039/000095015719000307/form8k.htm)
includes a stock fraction. The approximate LHO allocation lies beyond
both the last training close and the last five-session label.

| Year | Cash only / stock only / mixed | Exits before or on cutoff | Candidate event rows | Nonzero positions | Plans cancelled | Labels ending on claims |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 | 36 / 8 / 7 | 47 | 141 | 7 | 2 | 214 |
| 2019 | 29 / 11 / 12 | 50 | 153 | 5 | 2 | 235 |

The [BMS transfer](https://press.spglobal.com/2019-06-03-Bemis-Set-to-Join-S-P-500-Mattel-to-Join-S-P-MidCap-400)
put one issuer in two training histories, so 97 distinct exits produced
98 pool events across three candidates. All 12 nonzero holdings settled
in cash. Four plans to reduce positions to zero remained open on PAY,
SVU and two EFII paths. The engine cancelled these and settled the
residuals. No late nonzero signals or physical stock deliveries occurred
in the realized books. Of the 449 labels ending on a claim, 73 also
started on one.

Seven [unresolved quote gaps](data/raw/cap_replication/gaps.csv) remain
distinct from contractual settlements. All 21 candidate checks showed
zero exposure, no unfinished plan and no pending target. A single
nonzero residual would stop the replay. An unresolved return can still
affect the cross-sectional evaluation even when no candidate holds it.

- In 2018 the [GNCMA conversion](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-36)
  lacked a March 9 price for the preferred leg. Six returns were missing
  for a name without a qualifying share count. None entered the original
  matched panels. The June 8 SNCR zero-volume observation was outside
  the affected membership window.
- In 2019 BRS and PES left before their price stops. The [SPN move to
  OTC trading](https://www.sec.gov/Archives/edgar/data/886835/000119312519257747/d728288dex991.htm)
  lacked a verified continuation series for three labels. An [AMAG trading
  halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html)
  affected one entry and one end. The [DF bankruptcy](https://www.sec.gov/Archives/edgar/data/931336/000093133620000006/df-20191231x10k1.htm)
  left only a midpoint on November 12. The later OTC price cannot value
  that day's endpoint under the locked rule.

**What could those marks change?** On each affected date we also kept
the original draws and original rankings including every unmarked name.
For the four cells of the focal interaction we counted appearances in
the top and bottom groups, with their respective signs, before dividing
by group width, draws and dates. This gives a known contribution plus
one coefficient for each unknown return. The only nonzero coefficients
were SPN on September 19 and AMAG on October 21. In 2019 the interaction
in bp is approximately `−4.21177 + 0.26699 × R_SPN + 0.95574 × R_AMAG`
for simple returns in decimal units. The observable-endpoint comparison
recomputes the matches, which explains the small difference from the
known contribution.

| Sample | Conditional (bp) | Known contribution (bp) | Original ranks with each missing return in [−100%, +100%] |
| --- | ---: | ---: | ---: |
| 2018 | +6.55 | +6.55 | [+6.55, +6.55] |
| 2019 | −4.16 | −4.21 | [−5.43, −2.99] |
| Joint | +1.19 | +1.17 | [+0.56, +1.78] |

This is a sensitivity calculation with vacancies. It addresses neither
sampling uncertainty nor the counterfactual of filling seats. A gain
can exceed 100%. These limits are illustrative and apply only to the
focal spread. Rank IC depends on the ordering of the unknown returns.

#### What changes when the training pool changes

Each of the six pool-years runs three continuous candidate books using
the [original settings](configs/studies/djia_walk_forward.toml).
Weekly rebalancing, next-close fills, three execution steps, a daily
turnover cap of 1, a monthly budget of 2 and 3 bp of one-way costs
remain in force. Choose the largest trailing 40-session compounded
net return, keeping the first candidate on ties. Each winner covers
six test sessions. Each year has 192 test sessions, of which the first
172 decision dates meet the original common-horizon cutoff. Consecutive
training windows overlap by 34 sessions.

| Year | Training pool | Wins for 5 / 10 / 20 days | Folds different from 500 | Common decisions different from 500 |
| --- | --- | ---: | ---: | ---: |
| 2018 | S&P 500 | 7 / 16 / 9 | 0 | 0 |
| 2018 | MidCap 400 | 9 / 9 / 14 | 25 | 142 |
| 2018 | SmallCap 600 | 9 / 12 / 11 | 16 | 84 |
| 2019 | S&P 500 | 13 / 8 / 11 | 0 | 0 |
| 2019 | MidCap 400 | 9 / 15 / 8 | 23 | 126 |
| 2019 | SmallCap 600 | 7 / 8 / 17 | 27 | 148 |

Each day, use one training path across all panels before changing to
another path. The same 2,048 symbol-based priority draws enforce the
largest even industry quotas shared across all three indices and three
pooled dollar bands. Rerank within each draw. Use the strongest and
weakest `floor(n/5)` stocks, breaking score ties by ticker. Compare
the [nine matched cells](src/alphaforge/analytics/cap_attribution.py)
on Rank IC and gross spread from close d+1 to d+6.

For smaller group S and larger group L, write `F(P,T)` for the response
on panel P with training path T. The interaction is the difference of
two common-path gaps, `[F(S,S) − F(L,S)] − [F(S,L) − F(L,L)]`.
The **local gap** instead uses each panel's own trained winner.
Subtracting the common 500 gap from the local gap gives **reselection**.
Adding the interaction again would double count part of the change.

| Five-day spread in bp | Shared 500 | Reselection | Local gap | Shared 600 | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018, small minus large | −2.24 | +17.16 | +14.92 | +4.31 | +6.55 |
| 2019, small minus large | +39.69 | −6.08 | +33.61 | +35.52 | −4.16 |

The local gap was positive both years. In 2019 the gap was already
+39.69 bp under the shared large-cap path. Switching both panels to
the small-cap path narrowed that gap. The sign of the local gap alone
cannot establish a benefit from switching paths. Differences use the
unrounded estimates, so the displayed columns can differ by 0.01 bp.

#### Paired inference across years

The [comparison](src/alphaforge/analytics/cap_replication.py) averages
the draws within a decision date before resampling time. Each of
99,999 joint draws takes a separate circular history in each year,
trims only the final block and averages the two annual means. All
columns use the same dates within a draw. In particular a block never
passes from December into another year's January. The annual tables
retain the original start sequences. The joint sequences add the year
to the generator seed. Training stays fixed throughout resampling.

The primary block has 40 sessions. Center each resampled mean at its
observed estimate and count absolute deviations at least as large as
the absolute estimate, including ties to 1e−12. Add one to both counts
and denominators. Holm adjusts each complete 54-test family at 5%.
The 36 fixed-20 and common-500 tests remain a separate family. The
20- and 60-session blocks and BH results are sensitivity checks.
For the focal target, both years must be strictly positive and both
annual tests and the joint test must pass. The full coverage
requirement applies independently of those tests.

| Interaction | Discovery 2025 | 2018 | 2019 | Joint | Joint Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank IC, mid minus large | −0.00296 | −0.01425 | −0.00984 | −0.01204 | 1.00000 |
| Rank IC, small minus mid | +0.01044 | −0.01076 | +0.01076 | +0.00000¹ | 1.00000 |
| Rank IC, small minus large | +0.00833 | −0.00877 | +0.00048 | −0.00415 | 1.00000 |
| Spread, mid minus large (bp) | −13.57 | −16.60 | +12.83 | −1.89 | 1.00000 |
| Spread, small minus mid (bp) | +28.39 | −8.52 | +16.74 | +4.11 | 1.00000 |
| Spread, small minus large (bp) | **+35.96** | **+6.55** | **−4.16** | **+1.19** | **1.00000** |

¹ The unrounded value is about +1.70 × 10⁻⁷. Only the mid-minus-large
Rank IC interaction retained the discovery sign in both earlier years.
None of the six had Holm support in both years and jointly. The
focal result also changed sign between the first and second halves
within each year (+17.14 to −4.05 bp and +24.74 to −33.07 bp).
The halves overlap in forward outcomes and are descriptive.

| Block length | 2018, passes out of 54 | 2019 | Joint | Joint passes out of 36 controls |
| --- | ---: | ---: | ---: | ---: |
| 20 | 0 | 0 | 0 | 0 |
| **40** | **1** | **0** | **0** | **1** |
| 60 | 3 | 1 | 2 | 2 |

At 40 sessions the one 2018 rejection was the small-minus-mid
**reselection** component of the spread (+39.53 bp, Holm p = 0.00540).
The one joint control was the fixed 20-day lower-minus-upper size
contrast within the MidCap 400 (−41.91 bp, Holm p = 0.01476).
Neither is the prespecified interaction. No path met the parent
[nine-contrast stability rule](configs/studies/cap_momentum.toml).

Each year supplies just four full 40-day blocks and a 12-day tail per
draw. Overlapping labels, the limited number of years, different
historical quote sources, retrospective constituent reconstruction and
outcome-dependent coverage constrain generalization. A negative result
does not establish zero interaction. These years have now been examined.
Any future confirmatory change needs a new, untouched sample.

#### Replay checks

For each of the 192 training windows across the six pool-years, cut the
prices, as-of targets and settlement events at that training close.
Replaying all three books from the start of their year reproduced
76,608 daily rows across the overlapping prefixes. All 576 net scores
and 192 winners matched the continuous replay exactly.

An independent reconstruction recovered all 515,843 seats, 2,063,372
scores and 515,831 observable returns. Recomputing industry quotas,
within-draw ranks and quintiles reproduced the 245,760 path means
to within 1.4 × 10⁻¹⁶. A second implementation using date frequencies
reproduced every simulated tail count in the 810 paired tests. Counting
all combinations of circular starts for the annual 40- and 60-session
blocks gave the same 360 Holm decisions. The reported p-values still
use the frozen 99,999 draws.

The full suite passed 1,721 tests, including 60 new cases. Both examples
below and the offline study ran on pandas 2.3.3, 3.0.2 and 3.1.2.
All 31 CSVs matched byte for byte on the first two versions. On 3.1.2
only the unused training diagnostic `train_mean_ic` differed by up to
2.78 × 10⁻¹⁷. The winners, inference, reports and charts agreed.
Replaying the original 2025 study reproduced its 39 CSVs, report and
chart byte for byte.

<details>
<summary>Recheck the net winners and joint contrast from the output CSVs</summary>

Run from the repository root after the [offline replay](README.md#repeat-the-size-interaction-on-earlier-years).

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_replication")
def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

books = read("training_daily")
choices = read("fold_comparison")
for (year, pool), rows in books.groupby(["year", "pool"]):
    net = rows.pivot(index="date", columns="parameter_value", values="net_return")
    assert net.shape == (226, 3)
    for fold in choices.loc[choices.year.eq(year)].itertuples():
        window = net.loc[fold.train_start:fold.train_end]
        assert window.shape == (40, 3) and window.notna().all().all()
        assert ((1 + window).prod() - 1).idxmax() == getattr(fold, pool)

daily = read("panel_daily").query("metric == 'spread'")
gaps = (daily.index_small - daily.index_large).groupby([daily.year, daily.rule]).mean().unstack()
interaction = gaps["sp600"] - gaps["rolling"]
results = read("results")
focus = results.loc[results.focal].set_index("period")
for year in [2018, 2019]:
    np.testing.assert_allclose(interaction[year], focus.at[str(year), "difference"], atol=1e-14, rtol=0)
np.testing.assert_allclose(interaction.mean(), focus.at["joint", "difference"], atol=1e-14, rtol=0)
assert interaction[2018] > 0 > interaction[2019]
assert len(read("paired_blocks")) == 3 * 3 * 54
assert len(read("parent_paired_blocks")) == 3 * 3 * 36
assert not read("replication").formal_available.any()
assert not read("support").full_seats.any()
assert len(read("gap_checks")) == 21
assert read("missing_endpoints").annual_coefficient.ne(0).sum() == 2
```

</details>

<details>
<summary>Exercise the 103 contracts with hypothetical positions</summary>

To check the stock leg even in cases where no candidate held the target,
assign each target a 40% weight in a separate book on real historical
quotes. AAPL has a zero target and keeps the calendar visible. Give
each successor a zero target beginning on delivery. Keep the original
execution, fee and turnover rules over up to 12 sessions on each side.
These artificial positions never enter the research comparison.

All 103 exercises had exposure at settlement. They produced 84 cash
legs and 38 share deliveries, including 19 mixed transactions. There
were 42 plan cancellations. Of 38 deliveries, 36 saw at least one sale
and 33 fully cleared. For AET, COL, EGN, LHO and ORIT the observation
window ended with successor shares still held. Nothing was liquidated
just because the sample ended.

```python
import numpy as np
import pandas as pd
from scripts import study_cap_replication as study
from alphaforge.cli.pipeline import run_backtest_with_config
from alphaforge.common.config import parse_pipeline_config

plan = study.load_plan()
config = parse_pipeline_config(plan.pipeline, config_path=study.CONFIG / "djia_walk_forward.toml")
records = []
for year in plan.protocol["study"]["years"]:
    market = study.load_year(plan, year)
    grid = market.dates
    quotes = market.history
    for event in market.terms.itertuples():
        d = event.first_unquoted
        i = grid.get_loc(d)
        dates = grid[max(i - 12, 0):i + 13]
        mask = quotes.symbol.isin(["AAPL", event.symbol])
        if event.shares:
            mask |= quotes.symbol.eq(event.successor) & quotes.date.ge(d)
        frame = quotes.loc[mask & quotes.date.isin(dates)].copy()
        frame["portfolio_weight"] = np.where(frame.symbol.eq(event.symbol), .4, 0.)
        daily, panel = run_backtest_with_config(
            frame, config=config, settlements=market.terms.loc[market.terms.symbol.eq(event.symbol)],
            close_only=True, return_panel=True,
        )
        old = panel.loc[panel.is_settlement].iloc[0]
        assert old.executed_weight > 0 and old.post_return_weight == 0 and old.cancelled_signal_count == 1
        ledger = panel.set_index(["date", "symbol"])
        units = old.executed_weight / ledger.at[(grid[i - 1], event.symbol), "raw_close"]
        cash = units * event.cash
        stock = units * event.shares * ledger.at[(d, event.successor), "raw_close"] if event.shares else 0.
        growth = 1 - old.executed_weight + cash + stock
        actual = [1 + daily.set_index("date").at[d, "gross_return"], old.cash_received_weight, old.stock_delivered_weight]
        np.testing.assert_allclose(actual, [growth, cash / growth, stock / growth], atol=2e-15, rtol=0)
        np.testing.assert_allclose(daily.net_return, daily.gross_return - .0003 * daily.turnover, atol=2e-15, rtol=0)
        sold = remaining = False
        if event.shares:
            received = ledger.xs(event.successor, level="symbol")
            assert received.at[d, "executed_weight"] == 0 and received.target_weight.eq(0).all()
            np.testing.assert_allclose(received.at[d, "stock_received_weight"], stock / growth, atol=2e-15, rtol=0)
            if len(received) > 1:
                np.testing.assert_allclose(received.previous_effective_weight.iloc[1], stock / growth, atol=2e-15, rtol=0)
            sold = received.weight_change.lt(0).any()
            remaining = received.post_return_weight.iloc[-1] != 0
        records.append(dict(
            year=year, symbol=event.symbol, cash=cash > 0, stock=stock > 0, sold=sold, remaining=remaining,
            cancelled=old.cancelled_plan_periods > 0,
        ))
cases = pd.DataFrame(records)
print(cases.groupby("year").sum(numeric_only=True))
print(cases.loc[cases.remaining, ["year", "symbol"]])
assert len(cases) == 103
assert cases[["cash", "stock", "sold", "remaining", "cancelled"]].sum().tolist() == [84, 38, 36, 5, 42]
```

</details>

### Historical source checks

[Replay](README.md#cross-check-historical-inputs) ·
[Input evidence](data/raw/cap_source_check/) ·
[Runner](scripts/study_cap_source_check.py) ·
[Coverage and attribution](src/alphaforge/analytics/cap_source_check.py)

**The price source changes the sign of the joint estimate. The
evidence still falls short of stable replication.** The original
2018–2019 mean is +1.1911 bp. Repricing eligible closes brings it
to −1.9700 bp. Three changes in the 500 training path account for
nearly the entire shift. Adding three retrospective OTC end prices
alone leaves the mean positive at +1.0798 bp.

![The two annual estimates have opposite signs, and all four joint intervals include zero](artifacts/showcase_cap_source_check.png)

Gross five-session interaction, in basis points. Each joint estimate
is the mean of the two annual estimates. Intervals are pointwise.
The final two columns test the interaction against zero in that case.
They do not test differences between vendors.

| Daily closes | Evaluation endpoints | 2018 | 2019 | Joint | Change | Joint 95% interval | Raw p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original | Original | +6.5461 | −4.1639 | +1.1911 | — | [−19.9289, +21.0037] | 0.91286 | 1.00000 |
| Alternate where eligible | Original | +6.5429 | −10.4829 | −1.9700 | −3.1610 | [−22.1420, +17.0603] | 0.84814 | 1.00000 |
| Original | Add OTC marks | +6.5461 | −4.3864 | +1.0798 | −0.1113 | [−20.1608, +20.9887] | 0.92165 | 1.00000 |
| Alternate where eligible | Add OTC marks | +6.5429 | −10.7054 | −2.0812 | −3.2723 | [−22.3801, +17.0425] | 0.84092 | 1.00000 |

The change with both inputs differs from the sum of the two
individual changes by +0.000006 bp before display rounding.
All four cases retain opposite annual signs. Each has 150 vacant
seat-days in 2018 and 74 in 2019. This blocks the original formal
test. The conditional estimates cannot establish either a stable
positive effect like the 2025 finding or an effect of exactly zero.

#### What was fixed before changing a price

The [source protocol](configs/studies/cap_source_check.toml) was written
after the historical results and a source-availability review. The
[input lock](configs/studies/cap_source_check.lock.json) fixes the
protocol, evidence tables, nominal price projection and both original
digests. The [output reference](configs/studies/cap_source_check_reference.json)
was created separately after the first comparison. These are repeated
measurements of the same two years. There are no new independent years.

Each year has 172 common decisions. The three pools each select 32
lookbacks using net training returns. The focal interaction is the
change in the industry-matched SmallCap 600 minus S&P 500 spread
when **both** panels switch from the 500 to the 600 training path.
Spreads measure gross Q5 minus Q1 returns from the close at d+1 to
the close at d+6. Keep the same 2,048 matching draws, 99,999 circular
block replicates and year-specific starting points. Each period and
case retains the original 54 comparisons and a separate 36 controls.
The 40-session block is primary. The 20- and 60-session blocks are
sensitivity checks. No selection among cases enters a significance claim.

At 40 sessions every case has the same Holm rejection set at 5%.
Across 2018, 2019 and the joint sample there are respectively
1, 0 and 0 rejections in the 54, and 0, 3 and 1 in the 36 controls.
The focal Holm p is 1 in every period, case and block length.
One secondary finding changes at 60 sessions. In 2019, the
mid-minus-large spread contribution from reselection has Holm p
0.00054 with original closes and 1 with alternate closes. Neither
passes at 40 sessions (0.05778 and 1). See `paired_blocks.csv`
and `parent_paired_blocks.csv` for all 3,240 rows.

#### Why the joint estimate crosses zero

Of 192 pool-window choices, three change, all from 10 to 20
sessions in the 2019 S&P 500. The 400 and 600 keep their choices.
Each affected fold supplies six common decision dates. For each
date let G be the matched small-minus-large spread with a given
lookback applied to **both** panels. The focal quantity is
G(600 path) − G(500 path).

The original run already has a fixed 20-session panel. On the 18
affected days, G(original 500 path) − G(fixed 20) measures the
change from switching paths at original prices. It is zero by
construction on the other days, where the path stays fixed. Subtract
this term from the observed shift to obtain the effect of repricing
at the new choices, including any changes to signal ranks. This
retrospective split depends on order. It uses no new parameter or test.

| 2019 fold | First test close | Original training margin | Alternate training margin | Path contribution to 2019 |
| --- | --- | ---: | ---: | ---: |
| 1 | Mar 5 | −41.67 | +170.68 | −2.4345 |
| 4 | Mar 29 | −191.60 | +153.18 | −1.3292 |
| 9 | May 13 | −90.20 | +13.96 | −2.5675 |

Margins are net cumulative training returns for 20 minus 10 sessions
in bp. Contributions are gross spread changes divided by all 172
annual decisions. The 2019 shift of −6.31895 bp splits into −6.33121
from the path and +0.01226 from repricing. In 2018 the entire
−0.00314 bp is repricing. Across years the path contributes
**−3.16560 bp** and repricing **+0.00456 bp**. The [path audit](scripts/verify_cap_paths.py)
reconstructs the alternate candidate books, checks their digests and
publishes the decomposition by decision date.

**A training divergence.** On February 14, 2019 the 20-session
candidate in the 500 ranked COTY first. Compared with January 16,
HBI scored +35.48% and MAT +35.28%. The alternate archive repeated
their previous closes at $18.82 and $17.07. Both passed the
one-percent check. Their scores became +36.28% and +36.56%,
so the second target switched from HBI to MAT. The next settlement
record supports the original $18.71 for HBI. A [dated account of
Mattel prices](https://www.accessnewswire.com/newsroom/en/business-and-professional-services/lead-plaintiff-deadline-alert-faruqi-and-faruqi-llp-encourages-in-541327)
supports $16.91 for MAT. Seven late prints in the supplemental feed
have a median of $16.915. These observations cast doubt on the
alternate closes. Both prices remain in the locked comparison.

The February 14 targets first enter the February 19 rebalance.
Turnover for that candidate rises from 0.3605 to 0.6667. Its monthly
budget runs out on February 20 instead of February 21.
The training books carry positions across overlapping folds. This
explains how early prices can matter beyond a single window. The
paired runs change many prices together, so they do not identify
the effect of changing just HBI or MAT.

#### Historical members and disclosure timing

[Forty portfolio snapshots](data/raw/cap_source_check/reports.csv)
from 34 filings cover the three indices at both openings and each
March, June and September. The 400 and 600 have February, May, August
and November observations too. Great-West, Vanguard and SPDR provide
a check on the original iShares opening lists and the S&P change log.

| Sample | Roster rows | Other fund rows | Shared | Only on roster | Only in fund |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 10,027 | 10,050 | 10,019 | 8 | 31 |
| 2019 | 10,028 | 10,047 | 10,025 | 3 | 22 |
| Both | 20,055 | 20,097 | 20,044 | 11 | 53 |

Each observation compares the effective roster **before** the trading
lag to the last session covered by the report. A later filing can
check an identity, never supply an earlier seat. Compare the 2018
December snapshot first, then apply the [January 3 changes](https://press.spglobal.com/2018-12-20-Arlo-Technologies-and-Care-com-Set-to-Join-S-P-SmallCap-600)
to the 2019 base. Starting the change log with the first return on
January 4 would miss the FRAN and CLD removals and ARLO and CRCM
additions while preserving the pool count. Of the 11 names
missing from a fund, ten left the index the following session. For
the other, the [QS portfolio](https://www.sec.gov/Archives/edgar/data/880366/000119312518054362/d515288dnq.htm)
shows both News Corp classes, including 933 Class B shares.
Seven discrepancies reached a common decision after the lag.
Only VAC and TREX had nonzero coefficients in the focal spread.
Their direct annual contributions were about −0.071 and +0.013 bp.
These contributions hold existing ranks fixed. They cannot describe
all the reassignments that changing a roster might cause.

Among the 53 extra rows, 20 precede additions (19 by one session),
seven follow removals and two left before the 2019 base. Six are
other share classes and ten are contingent rights. Eight other
positions, including very small balances, lack support as index
changes. [Reconciliation notes](data/raw/cap_source_check/membership_notes.csv)
record exceptions. No discrepancy justified revising an effective date.

There are 224 vacant seat-days, 157 on common decisions. Match
each fund-only row to **just** the next session in that pool and
cap the count by actual vacancies. Even allowing every extra row,
including rights, gives only seven overlaps, three on common dates.
This deliberately generous count tests direct overlap only. It
makes no assumption about eligibility or intervening dates.

The closest same-year fund snapshots bracket 443 of the 505 changes
in the expected direction. Another 23 already reflect the new state
before the change. Seven still disagree at the first later snapshot
and 30 have no subsequent snapshot in that year's comparison.
A [follow-up](data/raw/cap_source_check/later_holdings.csv) including
six additional year-end checks agrees on the later state in all 37
cases. The S&P 500 entry and exit of Bemis on June 7 and 11, 2019
both fall between reports. A [separate edit history](https://raw.githubusercontent.com/lawcal/sp500-components-history/main/data/CHANGELOG.txt)
records both dates but may rely on the same announcements. Fund
snapshots cannot independently establish every daily constituent.

**Audit trail.** In [holdings.csv](data/raw/cap_source_check/holdings.csv),
a nonempty cell is a one-based HTML table row in the full filing or an
XML `invstOrSec` position. Match the issuer and class across securities,
using CUSIPs where available and contemporaneous per-share values as
an aid. Some checks use the original dollar series, so the mapping is
partly dependent on the source under review. Reconcile positive
positions and reported currency totals in their original units. Retain
fractional shares and positive quantities with rounded zero values.
Count the repeated three-row block in the September 2019 SPY filing
once. The verifier compares a per-report digest of ticker, locator,
quantity, reported value and available CUSIP. The digest protects the
reviewed mapping against changes. It cannot prove the human mapping.

**Cross-checking the share units.** As a follow-up, divide each
verified position value by its reported shares. Allow half a cent
per share plus half the reporting unit on the total, using one cent
as the reporting unit for XML. Allow for rounding on both sides when
comparing two funds. This is an arithmetic check on the mapped
positions, with no changes to the historical price rule.

- All 3,010 shared opening positions agree with the implied iShares
  marks within this allowance. Of 17,034 shared positions later in
  the year, 17,032 agree with the original close. The alternate
  archive has 16,445 prices on those dates and 16,438 agree.
- Five of the seven alternate discrepancies are old TCF shares
  in 2018. On March 29 the [Great-West position](https://www.sec.gov/Archives/edgar/data/356476/000119312518175054/d588468dnq.htm)
  implies $22.81, matching the original. The alternate $54.68
  failed the original price tolerance. All five are already excluded.
- The two remaining differences are shared by both feeds. The
  [March 2018 SPDR report](https://www.sec.gov/Archives/edgar/data/884394/000119312518176552/d483307dn30d.htm)
  implies $56.55015 for AEE against $56.63. The
  [August 2019 Vanguard report](https://www.sec.gov/Archives/edgar/data/891190/000110465919058106/a19-19415_2ncsr.htm)
  implies $1,297.70873 for CABO against $1,297.62. Rounded quantities
  and fund valuation policies can matter. These observations alone
  cannot establish a pricing error.

<details>
<summary>Reconcile the 20,044 shared positions from the archived filings</summary>

Run from the repository root with the optional evidence directory
and the four-case study in place. All comparisons use report dates.

```python
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import prepare_cap_source_check as prep, verify_cap_sources

lock, _, plan = prep.inputs()
quotes = prep.CACHE / "quotes.csv"
prep.parent.prepare.require_file(quotes, lock["cache"][quotes.name])
positions = verify_cap_sources.verify(prep.CACHE / "evidence")
results = Path("artifacts/cap_source_check")
diff = pd.read_csv(results / "membership_differences.csv")
keys = ["report", "symbol"]
extra = diff.loc[diff.side.eq("fund_only"), keys]
matched = positions.merge(extra, on=keys, how="left", indicator=True, validate="one_to_one")
matched = matched.loc[matched._merge.eq("left_only")].copy()
assert len(matched) == 20_044
matched["price"] = matched.amount * matched.unit / matched.shares
unit = np.where(matched.form.eq("NPORT-P"), .01, matched.unit)
matched["allowance"] = .005 + .5 * unit / matched.shares
opening = matched.as_of.str[:4].astype(int).ne(matched.year)
first = matched.loc[opening].merge(
    pd.read_csv(prep.parent.RAW / "opening.csv"), on=["year", "symbol", "as_of"], validate="one_to_one"
)
gap = (first.price - first.fund_value_usd / first.fund_shares).abs()
assert len(first) == 3_010 and gap.le(first.allowance + .5 / first.fund_shares).all()

frames = [prep.parent.load_year(plan, y).history for y in (2018, 2019)]
original = pd.concat(frames)[["symbol", "date", "raw_close"]]
later = matched.loc[~opening].assign(date=pd.to_datetime(matched.loc[~opening, "as_of"]))
for table in (original, pd.read_csv(quotes, parse_dates=["date"])):
    later = later.merge(table, on=["symbol", "date"], how="left", validate="many_to_one")
assert len(later) == 17_034 and later.raw_close.notna().all() and later.dollars.count() == 16_445
for series in (later.raw_close, later.dollars):
    outside = later.loc[(series - later.price).abs().gt(later.allowance)]
    print(series.name, outside[["as_of", "symbol", "price", "raw_close", "dollars"]])
    expected = ["AEE", "CABO"] + ["TCF"] * (5 if series.name == "dollars" else 0)
    assert sorted(outside.symbol) == expected
rejected = pd.read_csv(results / "price_exclusions.csv", parse_dates=["date"])
old_issue = later.loc[later.symbol.eq("TCF") & (later.dollars - later.price).abs().gt(later.allowance)]
check = old_issue.merge(rejected, on=["symbol", "date"], validate="one_to_one")
assert len(check) == 5 and check.status.eq("outside_band").all()
```

</details>

#### Which prices changed

The [alternate archive](https://www.dolthub.com/repositories/post-no-preference/stocks)
supplies daily closes treated as nominal prices at the [specified revision](configs/studies/cap_source_check.toml).
The 691,389 downloaded rows include off-panel dates for individual
securities and extra names used to check gaps. Join each of the
717,530 original price rows by exact ticker and session. Require a
positive alternate close and volume, and a dollar difference at most
the greater of one cent and 1% of the original price. Require the
same checks one trading session earlier. An earlier trade before a
gap cannot qualify the current price.

| Outcome on original price rows | 2018 | 2019 |
| --- | ---: | ---: |
| Equal and usable | 312,251 | 330,473 |
| Replaced | 17,874 | 21,337 |
| No alternate row | 23,056 | 4,319 |
| Outside price tolerance | 1,406 | 567 |
| No original observation on prior session | 1,332 | 1,567 |
| Prior comparison failed | 1,505 | 1,843 |
| Total | 357,424 | 360,106 |

For the 39,211 replacements, multiply the **unrounded** return index
by alternate dollars divided by original dollars, then round at the
original six-decimal boundary. Revalue both legs of stock settlements
where applicable. Rebuild all candidate books and scores. Preserve
the original adjustment factors, share identifiers and set of
traded dates. Missing or incompatible prices keep the original.
This tests a vendor change on comparable closes. It leaves the
quality of the original distribution and split adjustments open.

**How much can be compared?** Of 515,843 occupied stock-days,
449 depend on contract values and 12 lack an entry or exit.
For the other 515,382, check d, both lookback starts under the
original 500 and 600 paths, d+1 and d+6. The alternate feed passes
on every required price for 481,786 rows (93.48% of these direct
returns). This does not test every intervening daily trade or
the adjustment factors. The stricter overlap rule also leaves
the largest price conflicts outside the sensitivity. It cannot
rule out a material error in an excluded series.

| Year | Index | Direct returns | All required prices comparable | At least one prior-close flag used |
| --- | --- | ---: | ---: | ---: |
| 2018 | 500 | 85,947 | 80,556 | 460 |
| 2018 | 400 | 68,622 | 62,486 | 280 |
| 2018 | 600 | 103,097 | 93,881 | 488 |
| 2019 | 500 | 85,963 | 81,866 | 0 |
| 2019 | 400 | 68,702 | 65,544 | 0 |
| 2019 | 600 | 103,051 | 97,453 | 5 |

The last column scans all seated rows, including those with
contractual or missing endpoints. It counts each row once.
Of 1,973 out-of-band prices, 1,688 resemble prior closes.
Among the other 285, TCF accounts for 174 and AM for 46.
Exact ticker matches alone cannot ensure a common share basis.

Only 1,728 replacements differ by more than half a cent. Of these,
1,699 equal the previous session's original close at four decimals.
[All 3,389 such flags](data/raw/cap_source_check/prior_copies.csv)
include rejected prices too. The [SEC fails-to-deliver files](https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data)
supply a previous-close field on the following settlement date only
for reported issues. These fields can be stale and a missing row
says nothing about whether a security traded.

| Date | Possible copies | Used | With a third price | Third price within half a cent of original |
| --- | ---: | ---: | ---: | ---: |
| 2018-10-31 | 23 | 12 | 6 | 6 |
| 2018-11-01 | 584 | 160 | 286 | 286 |
| 2018-11-06 | 1,488 | 726 | 590 | 590 |
| 2019-02-14 | 1,293 | 800 | 593 | 593 |
| 2019-08-12 | 1 | 1 | 1 | 0 |

Among the 1,699 flags actually used, 732 third prices support the
original, one supports the alternative and 966 are unavailable.
The exception is CBM on August 12 ($59.99 versus $60.00). This
is why the flag alone is insufficient proof of a stale quote.
The check never vetoes an otherwise eligible replacement.

On six common decision dates in 2018 and five in 2019 a flag
appears directly at one of the required prices above. Summing
the daily change on those dates and dividing by 172 gives
0.00000 and +0.00186 bp respectively. This count misses prices
that change training before a decision, including February 14.
It cannot isolate a causal contribution from the flags.

#### Trading halts, OTC transfers and missing returns

The [seven gaps](data/raw/cap_replication/gaps.csv) have 24 dated
[observations](data/raw/cap_source_check/gap_observations.csv).
The [daily FINRA files](https://www.finra.org/sites/default/files/2020-12/short-sale-volume-user-guide.pdf)
provide **total** reported volume at specific facilities. They do
not cover the entire market.
Check the [halt archive](https://github.com/Quant-Lodge/ticker-reference-data/blob/759799f54131686a2d3d5d6f0e168d20a85e59a1/history/halts/2019.csv)
against dated announcements. Times below are New York time.

| Security and first missing date | Evidence and treatment |
| --- | --- |
| GNCMA, Mar 9, 2018 | The [OCC adjustment](https://www.miaxglobal.com/sites/default/files/alert-files/GNCMA_Merger_42741.pdf) specifies 0.63 GLIBA and 0.20 GLIBP. No usable pair on March 9. Neither the $1 field for GLIBP nor March 12 trades value both legs on March 9. Keep all six missing returns. |
| SNCR, Jun 8, 2018 | The original supplement has zero volume. The alternate reports $6.03 on 279,880 shares and the OTC facility reports 271,593 shares. The missing original row stays absent. |
| BRS, May 13, 2019 | A repeated $0.29 field has no corresponding volume in the checked file. BRSWQ observations start the next day. |
| PES, Aug 14, 2019 | A $0.1589 trade-day close and 205,304 reported shares contradict a blanket no-trading interpretation. No price is inserted. |
| SPN, Sep 27, 2019 | After the Sep 26 halt at 14:20:44, the [issuer reported OTC trading as SPNV](https://www.sec.gov/Archives/edgar/data/886835/000088683519000017/spn-20190930x10q.htm). Only the three missing end labels below enter the sensitivity. |
| AMAG, Oct 29, 2019 | [Trading halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html) from 06:59:48 to Oct 30 at 07:10. The alternate lists ten shares at the prior $13.33. Both the missing start and missing end stay open. |
| DF, Nov 12, 2019 | [NYSE suspension](https://ir.theice.com/press/news-details/2019/NYSE-to-Suspend-Trading-Immediately-in-Dean-Foods-Company-DF-and-Commence-Delisting-Proceedings/default.aspx). The negative midpoint indicator and a zero-volume $0.80 close cannot value the missing end. DFODQ trades on Nov 13 cannot be backdated. |

At every gap all three candidate books show zero residual holdings,
no live plan and no pending target. SNCR, BRS and PES affect no seated return.
On nine dates with vacancies, AMAG is unquoted or lacks a fresh
uninterrupted history after the halt. DF appears on five and GNCMA
on one. These overlaps do not establish a recoverable seat. No check extends a trading history or grants a seat.

For SPN the CUSIP remains 868157108, including the first day when the
settlement ticker still says SPN. The overlap is $0.1501 versus $0.15.
The [reverse split](https://www.sec.gov/Archives/edgar/data/886835/000088683520000004/spn-20191231x10k.htm)
came in December. Use $0.09, $0.13 and $0.21 as retrospective marks
on September 27, September 30 and October 1 respectively.
[OTC volume](https://cdn.finra.org/equity/regsho/daily/FORFshvol20190927.txt)
on those dates totals 75,126,395, 25,825,436 and 20,519,245 shares
respectively. Each return retains its original entry and end.
Of 37 distinct series in the [N-PORT check](data/raw/cap_source_check/fund_marks.csv)
after four amendments, 34 reported Level 1 marks of $0.13 on September
30 and three Level 3 marks of $0.1501. The [filing mirror](https://huggingface.co/datasets/trader298/sec-nport/tree/a9ace4083d364415e6e558c3514d9e6aa3519519)
checks one date. Fund valuations and short-sale prints cannot establish
an official executable closing price.

**Endpoint sensitivity.** The three SPN outcomes are −70.53%,
−57.56% and +5.00%. They reduce the missing count from 12 to 9
and the number of missing returns inside the matched draws from
six to three. With original prices, rebuilding the conditional
matched panels changes 2019 by −0.22251 bp.

Holding the original ranks, quotas and signed coefficients fixed
answers a different question. Leave all missing names in the
rankings and sum only their known contributions as prices become
available. The known 2019 total moves from −4.21177 to −4.40008 bp.
Only the first SPN endpoint has a nonzero coefficient. Its direct
contribution is −0.18831 bp. Varying each OTC price by half a cent
puts the known total in [−4.40445, −4.39571] bp.

In `fixed_ranks.csv` the original illustrative −100% to +100%
scenario on the remaining returns, combined with the rounding
range, gives [−5.3602, −3.4400] bp for 2019 and [+0.5929, +1.5531]
for the joint estimate at original closes. Only one AMAG endpoint
still has a nonzero coefficient. With alternate closes the joint
range is [−2.5700, −1.6065] bp. These are scenarios at fixed ranks.
They are neither confidence intervals nor guaranteed bounds on a
missing return or a changed roster.

**Could the remaining gaps alone reverse the sign?** At fixed ranks,
only the October 21 AMAG decision, entering October 22 and ending
on the October 29 halt, has a nonzero coefficient after the OTC
marks. Write its unknown simple return as R, where 1 means +100%.
At the recorded OTC prices, the two-year totals in bp are
`1.07300 + 0.47787 × R` and `−2.08820 + 0.47956 × R` for original
and alternate closes. Including the half-cent range, the first
would require a loss exceeding 224% to reach zero, impossible for
this long share. The second would require a gain of about 435% to
436%. These are break-even calculations on the original ranks in
each price run. They supply no price for the halt and do not bound
the effect of reassigning industry slots or changing training.

#### Can the exit returns be checked independently?

[Secondary documents](data/raw/cap_source_check/contracts.csv) cover
all 103 contracts. The 42 OCC notices, 17 Nasdaq notices and 44
other filings or releases have distinct URLs from the corresponding
originals. They can share an underlying issuer announcement. Hold
the original cash elections, proration, LHO approximation and zero
contingent-right payouts fixed. The two sources can agree on the
documented terms without establishing the exact proceeds of an
individual investor.

For each exit, verify the last target close and, for the 38
share deliveries, the successor close on the first unquoted day.
The [leg table](data/raw/cap_source_check/event_quotes.csv)
distinguishes names that were changed, reused and left stale.
Six deliveries have separate rows for the old ticker and the
renamed security. A TCF record at $42.04 identifies the successor
(CUSIP 872307103). It cannot replace the old issue at $21.38.
On October 8, 2018 and November 11, 2019 the archive contains no
settlement record for the entire session. Do not jump over a
trading day to get a previous-close field.

| Complete price comparison | Exits | Nonzero candidate settlements | Affected end labels |
| --- | ---: | ---: | ---: |
| Both NSCC and alternate closes | 38 | 5 | 142 |
| NSCC only | 29 | 5 | 140 |
| Alternate closes only | 17 | 2 | 79 |
| Neither source covers every leg by itself | 19 | 0 | 88 |

All 67 usable target and 36 delivery NSCC prices agree within half
a cent. On the 67 complete events the maximum absolute change in
`(cash + shares × successor price) / last price − 1` is 0.000701 bp.
A different issue appears in the alternate data. On February 14,
2019, AHL has an eligible repeat of $42.51 against $42.74 in both
the original and NSCC. With $42.75 cash its terminal return rises
from +2.34 to +56.46 bp. No candidate held AHL and no common
decision required its exit value.

Combining evidence across legs covers two more events, for 86 in
total. The 12 nonzero candidate settlements in nine securities
are **all cash**. Each legal amount has a separate source below.
NSCC confirms eight of the nine final prices. The alternate
archive confirms five, including EFII, the one without an NSCC
price. The per-share terminal returns are unchanged across the
two price runs. A candidate can hold a tiny residual, and multiple
candidates can hold the same stock. These counts do not represent
12 independent trades. Share exchanges still affect evaluation
labels even without a nonzero delivery in these training books.

| Terms | First unquoted | Nonzero settlements | Cash per share, USD | Last price, USD | Terminal return, bp |
| --- | --- | ---: | ---: | ---: | ---: |
| [BIVV](https://www.miaxglobal.com/sites/default/files/alert-files/BIVV_Merger_42734.pdf) | 2018-03-09 | 2 | 105.00 | 104.98 | 1.9051 |
| [CSRA](https://infomemo.theocc.com/infomemos?number=42856) | 2018-04-04 | 1 | 41.25 | 41.23 | 4.8508 |
| [QCP](https://www.miaxglobal.com/sites/default/files/alert-files/QCP_Merger_43425.pdf) | 2018-07-27 | 1 | 20.75 | 20.74 | 4.8216 |
| [PAY](https://www.miaxglobal.com/sites/default/files/alert-files/PAY_Merger_43544.pdf) | 2018-08-20 | 1 | 23.04 | 23.03 | 4.3422 |
| [SVU](https://www.sec.gov/Archives/edgar/data/1020859/000102085919000116/f1910-k.htm) | 2018-10-22 | 1 | 32.50 | 32.49 | 3.0779 |
| [LPNT](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-188) | 2018-11-16 | 1 | 65.00 | 64.99 | 1.5387 |
| [EFII](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-135) | 2019-07-23 | 2 | 37.00 | 36.97 | 8.1147 |
| [BKS](https://www.miaxglobal.com/sites/default/files/alert-files/BKS_Merger_45459.pdf) | 2019-08-07 | 2 | 6.50 | 6.49 | 15.4083 |
| [WAGE](https://www.sec.gov/Archives/edgar/data/1428336/000142833619000026/hqy-2019x10x3110q.htm) | 2019-08-30 | 1 | 51.35 | 51.34 | 1.9478 |

The 17 incomplete events have 76 affected end labels,
including 13 where the entry was also a claim. In the original
matched ranks, only three CCC rows and one SHLM row have nonzero
coefficients. Together they contribute −0.000045 bp in 2018.
The [August 2018 portfolio](https://www.sec.gov/Archives/edgar/data/891190/000093247118007306/admiral_final.htm)
values 71,146 SHLM rights at about $136,000 at month-end. This
illustrates why a zero payout assumption matters even if its
direct contribution here is small. A later valuation cannot be
used at the earlier exchange. The contributions in `exit_exposure.csv`
measure exposure under the original ranks. They do not bound a pricing error.

#### Additional evidence after the input lock

**A conversion with a gap before trading.** [Nasdaq's notice](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-36)
dates GNCMA's suspension to March 9 and the first regular trades in
both delivered securities to March 12. One missing observation ends
on March 9 and another starts then. The other four start before
the conversion and end after trading begins. As a separate arithmetic
check, combine the alternate GLIBA close and the GLIBP previous
close reported on the next settlement day. Assume fractional shares
and use only 0.63 GLIBA + 0.20 GLIBP. This is a price comparison
without distributions or cash in lieu of fractions.

| March 2018 entry → end | Old close | GLIBA | GLIBP | Value per old share | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 → 12 | 37.86 | 54.73 | 22.75 | 39.0299 | +3.09% |
| 6 → 13 | 37.31 | 53.87 | 22.55 | 38.4481 | +3.05% |
| 7 → 14 | 37.59 | 52.84 | 23.14 | 37.9172 | +0.87% |
| 8 → 15 | 36.28 | 52.23 | 22.80 | 37.4649 | +3.27% |

Both new issues have regular-session prints at the FINRA/NYSE
facility on each of those four end dates. The new claims have
different identifiers and share units. They cannot enter the
same-security OTC rule. All six GNCMA rows remain missing in the
four runs. GNCMA lacks a qualifying opening size observation and
has zero matched slots on all six dates.

<details>
<summary>Recheck the fractional values with the two March SEC archives</summary>

Run the [raw evidence check](README.md#cross-check-historical-inputs)
first to verify the archives. No value below goes back into a study.

```python
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

root = Path("artifacts")
inputs = root / "cap_source_check_inputs"
holdings = pd.read_csv(root / "cap_replication/missing_endpoints.csv")
missing = holdings.loc[holdings.symbol == "GNCMA"]
assert len(missing) == 6 and missing.matched_slots.eq(0).all()
legs = []
for half in ("a", "b"):
    with ZipFile(inputs / f"evidence/sec/201803{half}.zip") as file:
        with file.open(file.namelist()[0]) as stream:
            frame = pd.read_csv(stream, sep="|", encoding="latin1", header=0, dtype=str,
                                names=["day", "id", "ticker", "count", "issuer", "price"])
    legs.append(frame.loc[(frame.id == "36164V503") & (frame.ticker == "GLIBP")])
preferred = pd.concat(legs).set_index("day").price
common = pd.read_csv(inputs / "quotes.csv").query("symbol == 'GLIBA' and volume > 0")
prices = pd.read_csv(root / "cap_replication_inputs/market.csv", usecols=["date", "permno", "price"])
entry = prices.loc[prices.permno == 12173].set_index("date").price
rows = pd.read_csv(root / "cap_replication/evaluation.csv",
                   usecols=["decision_date", "symbol", "entry_date", "end_date"])
rows = rows.loc[rows.symbol.eq("GNCMA")].copy()
days = pd.Index(pd.read_csv(root / "cap_replication/coverage.csv").date.unique()).sort_values()
next_day = pd.Series(days, index=days).shift(-1).str.replace("-", "", regex=False)
rows["entry"] = rows.entry_date.map(entry)
settlement = rows.end_date.map(next_day)
rows["common"] = rows.end_date.map(common.set_index("date").dollars)
rows["preferred"] = settlement.map(preferred).where(rows.end_date >= "2018-03-12").astype(float)
rows["value"] = .63 * rows.common + .20 * rows.preferred
rows["price_change"] = rows.value / rows.entry - 1
assert rows.price_change.notna().sum() == 4
assert rows.loc[rows.price_change.isna(), "decision_date"].tolist() == ["2018-03-01", "2018-03-08"]
np.testing.assert_allclose(rows.value.iloc[1:5], [39.0299, 38.4481, 37.9172, 37.4649])
print(rows[["entry_date", "end_date", "entry", "common", "preferred", "value", "price_change"]])
```

</details>

A separate [trade audit](scripts/verify_cap_prints.py) followed
inspection of coverage. It reads all 24 [monthly archives](configs/studies/cap_source_check_prints.json)
from the FINRA/NYSE trade reporting facility. [FINRA's description](https://www.finra.org/sites/default/files/2019-07/information-notice-051019.pdf)
limits the monthly records to reported off-exchange short sales
of exchange-listed stocks. Restrict times to regular trading hours,
excluding the close itself. The last five minutes end at 16:00
New York time, or 13:00 on [early closes](https://ir.theice.com/press/news-details/2017/NYSE-Group-Announces-2018-2019-and-2020-Holiday-and-Early-Closings-Calendar/default.aspx).
No intraday print enters any of the four runs.

- Of 3,389 possible prior-close copies, 1,667 have prints in
  the last five minutes. Their median trade price is closer to
  the original in 1,598 cases and to the alternative in 63,
  with six ties. Among 762 such replacements the counts are
  694, 62 and six. A late median need not equal the official close.
- All 17 targets lacking a comparable close have session prints,
  nine also in the final five minutes. Only eight original closes
  fall inside this facility's session range. This sparse evidence
  does not resolve their closing prices. On March 19, 2019 the
  [temporary tickers](https://www.nasdaqtrader.com/TraderNews.aspx?id=dtn2019-05)
  TFCF and TFCFA identify the old shares. The new FOX and FOXA
  were outside the price tolerance and had already been excluded.
- No regular-session print appears for AMAG or DF on the halt dates
  in this feed. PES has 77, all before the final five minutes.
  The monthly files cannot verify the OTC marks for SPNV.

**Later close lookups.** A separate check used the original issuer,
historical ticker and exact session to find all 17 outstanding
closes. Every [recorded value](configs/studies/cap_source_check_prints.json)
matches the original. Thirteen are from ChartExchange, including
[SHLM](https://chartexchange.com/symbol/nasdaq-shlm/historical/),
[TFCF](https://chartexchange.com/symbol/nasdaq-tfcf/historical/) and
[TFCFA](https://chartexchange.com/symbol/nasdaq-tfcfa/historical/).
Check the others against [CCC](https://6ix.com/stock/nyse-ccc/calgon-carbon-corp),
[DEL](https://www.chartmill.com/stock/quote/DEL/technical-analysis),
[DST](https://www.investing.com/equities/dst-systems-inc-historical-data)
and [SNI](https://www.chartmill.com/stock/quote/SNI/profile). The
last three have conflicting company names on other ticker-based pages.
The supplementary verifier compares the recorded observations with
the outstanding legs. It cannot authenticate changing web pages or
guarantee independent upstream vendors. The original coverage of 86
stays unchanged.

#### Reconcile the four runs

Follow the [replay instructions](README.md#cross-check-historical-inputs).
From the repository root the following check uses only published tables.
It verifies that no case drops a day, rebuilds all twelve point estimates
and checks both family sizes. The three OTC marks cannot change a
single training or selection digest.

```python
from pathlib import Path
import json

import numpy as np
import pandas as pd

root = Path("artifacts/cap_source_check")
effects = pd.read_csv(root / "results.csv").pivot(
    index="period", columns="case", values="difference"
)
daily = pd.read_csv(root / "daily.csv").pivot(
    index=["year", "decision_date"], columns="case", values="interaction"
)
assert daily.shape == (344, 4) and not daily.isna().any().any()
assert daily.groupby(level="year").size().to_dict() == {2018: 172, 2019: 172}
means = daily.groupby(level="year").mean()
means.index = means.index.astype(str)
means.loc["joint"] = means.mean()
np.testing.assert_allclose(effects, means.loc[effects.index, effects.columns], atol=1e-15, rtol=0)
print((effects * 10_000).round(5))

for file, size in (("paired_blocks", 54), ("parent_paired_blocks", 36)):
    checks = pd.read_csv(root / f"{file}.csv")
    families = checks.groupby(["case", "period", "block"])
    assert len(families) == 4 * 3 * 3 and families.size().eq(size).all()
    assert checks.valid_draws.eq(99_999).all()
    for _, family in families:
        ranked = family.sort_values("p")
        adjusted = (ranked.p * np.arange(size, 0, -1)).cummax().clip(upper=1)
        np.testing.assert_allclose(ranked.holm, adjusted, atol=1e-12, rtol=0)

digests = pd.read_csv(root / "digests.csv").pivot(index="table", columns="case", values="sha256")
parent = json.loads(Path("configs/studies/cap_replication_reference.json").read_text())
assert digests.original.to_dict() == parent["tables_sha256"]
for table in ("coverage", "training_daily", "inventory", "candidates", "local_decisions", "settlements"):
    line = digests.loc[table]
    assert line.original == line.marks and line.closes == line.both
assert not pd.read_csv(root / "replication.csv").formal_available.any()

limits = pd.read_csv(root / "fixed_ranks.csv")
missing = pd.read_csv(root / "missing_endpoints.csv")
for row in limits.loc[limits.period.eq("joint")].itertuples():
    active = missing.loc[missing.case.eq(row.case) & missing.joint_coefficient.ne(0)]
    assert active.symbol.tolist() == ["AMAG"] and active.decision_date.item() == "2019-10-21"
    slope = active.joint_coefficient.item()
    assert slope > 0
    roots = -np.array([row.rounding_high, row.rounding_low]) / slope
    expected = {"marks": [-2.24993, -2.24079], "both": [4.34984, 4.35896]}
    np.testing.assert_allclose(roots, expected[row.case], atol=5e-6, rtol=0)
    print(row.case, "AMAG break-even return range in percent", (100 * roots).round(2))
```

For the direct vacancy overlap, also run the [original two-year study](README.md#repeat-the-size-interaction-on-earlier-years).
The following counts keep the observed fund dates separate from their
publication dates. No holding is added to the historical panels.

```python
from pathlib import Path
import pandas as pd

root = Path("artifacts")
coverage = pd.read_csv(root / "cap_replication/coverage.csv")
diff = pd.read_csv(root / "cap_source_check/membership_differences.csv")
extras = diff.loc[diff.side.eq("fund_only")].rename(columns={"lagged_decision": "date"})
counts = extras.groupby(["pool", "date"]).size().rename("extra").reset_index()
hits = coverage.merge(counts, on=["pool", "date"], validate="one_to_one")
overlap = hits[["vacancies", "extra"]].min(axis=1)
assert (overlap.sum(), overlap[hits.common].sum()) == (7, 3)
assert (coverage.vacancies.sum(), coverage.loc[coverage.common, "vacancies"].sum()) == (224, 157)
```

Use the original decision calendar to check signal and return coverage.
Only missing outcomes and post-conversion claims can lack a direct
traded price on the required dates. Each rejected comparison is in
`price_exclusions.csv`. The tier order is 500, 400 and 600.

```python
from pathlib import Path
import numpy as np
import pandas as pd

base = Path("artifacts/cap_replication")
source = Path("artifacts/cap_source_check")
columns = ["decision_date", "entry_date", "end_date", "symbol", "year", "tier", "outcome"]
seats = pd.read_csv(base / "evaluation.csv", usecols=columns)
choices = pd.read_csv(base / "calendar.csv").pivot(
    index="decision_date", columns="pool", values="selected_parameter_value"
)
dates = pd.Index(pd.read_csv(base / "coverage.csv").date.unique()).sort_values()
d = dates.get_indexer(seats.decision_date)
assert (d >= 20).all()
keys = ["date", "symbol"]
excluded = pd.read_csv(source / "price_exclusions.csv").set_index(keys).index
copies = pd.read_csv(source / "prior_copies.csv").query("status == 'replaced'").set_index(keys).index
claims = pd.read_csv(source / "exit_exposure.csv").set_index(["decision_date", "symbol"]).index
seat_index = pd.MultiIndex.from_frame(seats[["decision_date", "symbol"]])
direct = seats.outcome.notna() & ~seat_index.isin(claims)
covered = direct.copy()
flagged = np.zeros(len(seats), dtype=bool)
needed = [seats.decision_date, seats.entry_date, seats.end_date]
for path in ("sp500", "sp600"):
    lag = seats.decision_date.map(choices[path]).to_numpy(dtype=int)
    needed.append(dates[d - lag])
for day in needed:
    prices = pd.MultiIndex.from_arrays([day, seats.symbol])
    covered &= ~prices.isin(excluded)
    flagged |= prices.isin(copies)
print(seats.assign(covered=covered, direct=direct, flagged=flagged)
      .groupby(["year", "tier"])[["direct", "covered", "flagged"]].sum())
assert (direct.sum(), covered.sum(), flagged.sum()) == (515_382, 481_786, 1_233)
assert seats[flagged].groupby("year").decision_date.nunique().to_dict() == {2018: 6, 2019: 5}
daily = pd.read_csv(source / "daily.csv").pivot(
    index="decision_date", columns="case", values="interaction"
)
hits = daily.index.isin(seats.loc[flagged, "decision_date"])
shift = (daily.closes - daily.original).where(hits, 0.)
print(shift.groupby(shift.index.str[:4]).mean() * 10_000)
```

The [training path check](scripts/verify_cap_paths.py) also recovers the
alternate ledgers. Reconstruct the two accounting terms independently
using only the initial studies below. Assign the switch to the decision
that determines a test close, even across a weekend.

```python
from pathlib import Path
import numpy as np
import pandas as pd

base = Path("artifacts/cap_replication")
source = Path("artifacts/cap_source_check")
choices = pd.read_csv(source / "decisions.csv").query("changed")
assert set(choices.pool) == {"sp500"} and set(choices.year) == {2019}
assert choices.selected_parameter_value.eq(10).all()
assert choices.selected_parameter_value_alternate.eq(20).all()
calendar = pd.read_csv(base / "calendar.csv").query("common and pool == 'sp500'")
keys = ["year", "pool", "fold_index"]
switched = calendar.merge(choices[keys], on=keys, validate="many_to_one")
assert len(switched) == 18 and switched.decision_date.is_unique
panels = pd.read_csv(base / "panel_daily.csv").query("metric == 'spread'")
gap = panels.assign(gap=panels.index_small - panels.index_large).pivot(
    index="decision_date", columns="rule", values="gap"
)
daily = pd.read_csv(source / "daily.csv").pivot(
    index="decision_date", columns="case", values="interaction"
)
np.testing.assert_allclose(gap.sp600 - gap["rolling"], daily.original, atol=1e-15, rtol=0)
delta = daily.closes - daily.original
path = (gap["rolling"] - gap.fixed_20).where(gap.index.isin(switched.decision_date), 0.)
by_fold = pd.DataFrame({"total": delta, "selection": path, "pricing": delta - path})
by_fold["fold"] = switched.set_index("decision_date").fold_index
print(by_fold.groupby("fold")[["total", "selection", "pricing"]].sum() * 10_000 / 172)
print(by_fold[["total", "selection", "pricing"]].mean() * 10_000)
assert np.isclose(path.mean() * 10_000, -3.165604, atol=1e-6, rtol=0)
assert np.isclose((delta - path).mean() * 10_000, .004558, atol=1e-6, rtol=0)
```

### Closing prices and independent returns

[Replay and source verification](README.md#check-closing-prices-and-returns) ·
[Estimates](artifacts/showcase_cap_official.csv) ·
[Protocol](configs/studies/cap_official.toml) ·
[Source manifest](configs/studies/cap_official_evidence.json)

**One MAT observation explains the three changed lookbacks.**
Restoring that price moves the two-year estimate by +3.1657 bp.
The annual signs still disagree in all ten cases, all joint
intervals contain zero and none meets the replication conditions.
The data support a conclusion about sensitivity to measurement.
The estimated direction of the size interaction remains uncertain.

![S&P 500 lookbacks in three folds and annual and joint spread interactions for ten paired price cases](artifacts/showcase_cap_official.png)

Each number below is the change in the industry-matched small-minus-large
Q5 minus Q1 spread when **both** panels switch from the 500's training
path to the 600's. Returns run from the close at d+1 to the close at
d+6 after ranking at d. Spreads are gross. Candidate selection retains
the original costs, delays and budgets. Each year gets half the weight.
The intervals are pointwise 95% intervals with 40-session blocks.
Changes in the last two columns count pool windows and their common
ranking dates relative to `marks`. A changed decision can have no
overlap with the evaluation period.

| Case | 2018 bp | 2019 bp | Joint bp | Joint interval, bp | Raw p | Changed / 192 | Common dates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `marks` | +6.5461 | −4.3864 | +1.0798 | [−20.16, +20.99] | 0.92165 | 0 | 0 |
| `both` | +6.5429 | −10.7054 | −2.0812 | [−22.38, +17.04] | 0.84092 | 3 | 18 |
| `hbi` | +6.5429 | −10.7054 | −2.0812 | [−22.38, +17.04] | 0.84092 | 3 | 18 |
| `mat` | +6.5429 | −4.3740 | +1.0845 | [−20.15, +20.98] | 0.92111 | 0 | 0 |
| `pair` | +6.5429 | −4.3740 | +1.0845 | [−20.15, +20.98] | 0.92111 | 0 | 0 |
| `stale_pair` | +6.5461 | −10.7177 | −2.0858 | [−22.40, +17.05] | 0.84068 | 3 | 18 |
| `nominal` | +6.5600 | −4.3694 | +1.0953 | [−20.12, +20.97] | 0.92039 | 0 | 0 |
| `total` | +6.5757 | −4.2044 | +1.1856 | [−19.96, +21.02] | 0.91364 | 1 | 0 |
| `cta` | +6.5429 | −10.7054 | −2.0812 | [−22.38, +17.04] | 0.84092 | 3 | 18 |
| `actions` | +6.6006 | −4.2716 | +1.1645 | [−20.03, +21.02] | 0.91526 | 0 | 0 |

The [initial lock](configs/studies/cap_official.lock.json) covers
the first eight cases, specified after the previous results and
availability review. The [two additional cases](configs/studies/cap_official_checks.toml)
were specified after examining the price discrepancies. They are
exploratory. The [replay reference](configs/studies/cap_official_reference.json)
records results separately. All cases use the same 172 dates per
year, 2,048 matching paths and 99,999 annual and joint bootstrap
draws with independent blocks inside each year. Each keeps the
three retrospective SPN marks after training. Both original-price
`marks` and alternate-price `both` reproduce all 31 table digests
from the [previous comparison](#historical-source-checks). The 2025
discovery stays outside the estimates. There are 224 vacant seat-days,
157 of them on the common dates. The full-seat test is unavailable.
Each estimate uses the observable outcomes. Its interval measures
uncertainty in the interaction for that case. No paired test of the
difference between vendors was added.

The focal Holm p is 1 for every period and block length. Each
case repeats the original family of 54 comparisons and the separate
36 controls. Across the 8,100 test rows, a single secondary comparison
changes its 5% decision across cases. With 60-session blocks the
2019 mid-minus-large spread contribution from reselection has Holm p
1 in `both`, `hbi`, `stale_pair` and `cta`, and 0.00054 otherwise.
The 40-session rejection sets agree. These checks share one sample
and cannot supply ten independent confirmations.

#### Which price changes the book?

The [CTA file description](https://www.ctaplan.com/files) identifies
the published daily summary. The [extractor](scripts/verify_cap_closes.py)
uses each security's historical listing venue. It keeps the final
positive-volume participant and consolidated reports separately,
excludes carried closes and retains publication counts. A listing
market's last price is evidence from the exchange feed. The
[CTS specification](https://www.ctaplan.com/publicdocs/ctaplan/notifications/trader-update/CTS_BINARY_OUTPUT_SPECIFICATION.pdf)
defines the participant summary separately from the Market Center
Official Close sale condition. The daily files contain no such
condition or auction identifier.

| Feb 14, 2019 | Original | Dolt | Yahoo, rounded | CTA listing | CTA consolidated |
| --- | ---: | ---: | ---: | ---: | ---: |
| HBI | $18.71 | $18.82 | $18.71 | $18.71 | $18.71 |
| MAT | $16.91 | $17.07 | $16.91 | unavailable | unavailable |

Both Dolt values equal the previous day's original close. The
[February 14 CTA file](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20190214.csv)
has four NYSE and four consolidated publications for HBI, each at
$18.71. COTY closed at $11.08 and remains the first pick.

Under [NYSE Rule 123C(1)(e)](https://www.nyse.com/publicdocs/nyse/regulation/nyse/NYSE_Rules.pdf#page=401),
a qualifying round-lot closing transaction takes precedence.
The ordinary fallback is the exchange's last eligible sale, with
provisions for no sales and market disruptions. The
[legacy CTS definition](https://www.ctaplan.com/publicdocs/ctaplan/notifications/trader-update/cts%20output%20spec%20v%2076a_042215.pdf)
describes a participant close as the last qualifying trade. HBI's
NYSE price was already $18.71 in the 16:15 ET summary and stayed
there through 20:04. The summaries support that closing level but
do not identify a particular auction execution or an official
close message.

**MAT on Nasdaq.** The [historical quotes page](https://www.nasdaq.com/market-activity/stocks/mat/historical?page=20&rows_per_page=100&timeline=y10)
shows `Close/Last` of $12.50 on January 16, $17.07 on February 13
and $16.91 on February 14. Its daily prices give a 20-session
price gain of 35.28%, versus 36.56% using the prior close. Each
price agrees with Yahoo to the cent. February 14 volume differs
across Nasdaq (6,967,532), Yahoo (6,968,400) and Dolt (6,920,081).
A [contemporaneous account](https://www.accessnewswire.com/newsroom/en/business-and-professional-services/lead-plaintiff-deadline-alert-faruqi-and-faruqi-llp-encourages-in-541327)
also gives $16.91.

The [three dated rows](data/raw/cap_official_nasdaq.csv) were
transcribed after the replay. The page number changes as sessions
roll forward. Select the ten-year view and look up each date.
The [separate official close page](https://www.nasdaq.com/market-activity/stocks/mat/historical-nocp)
offered at most one year when checked. The Nasdaq Official Closing
Price (NOCP) for February 14, 2019 remains unverified.

On the Dolt history, restore only HBI (`hbi`), only MAT (`mat`),
or both (`pair`). Reverse the two observations on original prices
in `stale_pair`. A separate training-only diagnostic injects each
repeated quote on its own into the original 500 panel. Only MAT
can reproduce the three changes on its own. `injections.csv`
contains the 64 training choices from that diagnostic.

- In the 20-day book, HBI and MAT score 35.48% and 35.28% on the
  original prices. They score 36.28% and 36.56% with the repeats.
  The second slot switches from HBI to MAT.
- Holding other inputs fixed, the MAT price that ties HBI is
  approximately `MAT price × (1 + HBI score) / (1 + MAT score)`.
  Using `trace.csv` gives $16.9352 at the original HBI price and
  $17.0347 at the repeated HBI price, before six-decimal rounding.
  On the cent grid MAT first outranks HBI at $16.94 or $17.04,
  respectively. The two observed MAT prices fall on opposite
  sides of both thresholds. These thresholds describe the rank
  on this date only.
- Comparing `both` with `mat`, only February 14 has different
  equity targets. February 19 turnover is 66.67% versus 35.94%.
  The monthly budget runs out on February 20 versus 21.
  On March 15, the start of fold 9, the sum of absolute differences
  in executed equity weights is still 39.81 percentage points.
  The candidate books carry holdings and remaining budgets across
  windows. This is visible in `trace.csv` and `carry.csv`. For the
  latter, align the union of positions by date and symbol, treating
  absent positions as zero. Sum absolute differences in symbol order
  with Kahan compensation to reproduce the recorded precision.
- The first, fourth and ninth 500 windows switch from 20 to 10
  sessions after restoring MAT. Exactly 18 daily interactions change.
  With equal year weights the three contributions are +1.2173,
  +0.6646 and +1.2839 bp before summing the unrounded values.
  This intervention holds the rest of the Dolt history fixed.
  The [earlier attribution](#why-the-joint-estimate-crosses-zero)
  switched paths at original prices.

**Does crossing the rank boundary change the training winner?**
A separate check keeps every other Dolt observation fixed. Change
only MAT's February 14 dollars, scale its unrounded level by the
same ratio and round the quoted level to six decimals. Rerun all
32 S&P 500 windows. Under either HBI quote, $16.90 and $16.92
give the same 32 choices as $16.91. The adjacent cent prices on
opposite sides of each rank threshold give the following results.

| HBI | Lower MAT price · second pick | Upper MAT price · second pick | Windows changing from 10 to 20 days |
| ---: | --- | --- | --- |
| $18.71 | $16.93 · HBI | $16.94 · MAT | 1, 4, 9 |
| $18.82 | $17.03 · HBI | $17.04 · MAT | 1, 4, 9 |

These eight training checks are hypothetical. They establish
sensitivity near the switch and give no bound on an unknown NOCP.
They add no outcomes to the joint comparison.

<details>
<summary>Reproduce the training checks on either side of the threshold</summary>

```python
from dataclasses import replace
from pathlib import Path

from alphaforge.common.csv_io import read_csv_round_trip
from scripts import cap_official_replay as replay

prep = replay.prepare
lock, study, rules, plan = prep.inputs()
_, checks = prep.evidence_manifest(lock)
files = prep.market_inputs(lock, Path("artifacts/cap_source_check"))
market = prep.parent.load_year(plan, 2019)
cases, _ = replay.scenarios(plan, study, rules, checks, market, 2019, files)
saved = read_csv_round_trip(Path("artifacts/cap_official/decisions.csv"))
saved = saved.loc[saved.year.eq(2019) & saved.pool.eq("sp500")]
for anchor, below in [("pair", 1693), ("mat", 1703)]:
    prior = saved.loc[saved.case.eq(anchor)].set_index("fold_index").selected_parameter_value
    for cents in [1690, 1692, below, below + 1]:
        panel = cases[anchor].copy()
        row = panel.symbol.eq("MAT") & panel.date.eq(study["quotes"]["date"])
        assert panel.loc[row, "raw_close"].item() == 16.91
        panel.loc[row, "raw_close"] = cents / 100
        panel.loc[row, "level"] *= (cents / 100) / 16.91
        panel.loc[row, "close"] = panel.loc[row, "level"].round(6)
        modified = replace(market, history=panel)
        origins, pools, _, _ = prep.parent.audit_year(plan, modified, 2019)
        _, _, books = prep.parent._fit(plan, modified, origins, {"sp500": pools["sp500"]})
        trace = replay.training_trace(panel, books, study["quotes"]).set_index("symbol")
        picked = trace.loc[trace.target_weight.gt(0)].sort_values("score", ascending=False)
        changed = cents > below
        assert picked.index.tolist() == ["COTY", "MAT" if changed else "HBI"]
        actual = books["local_decisions"].set_index("fold_index").selected_parameter_value
        assert len(actual) == 32 and actual.index.equals(prior.index)
        assert actual[actual != prior].to_dict() == ({1: 20, 4: 20, 9: 20} if changed else {})
        print(anchor, cents, picked.index[1], (actual != prior).sum())
```

</details>

**Broader quote check.** Of 3,389 suspected repeats, the previous
overlap gate admitted 1,699. Of those, 934 have CTA evidence.
Within half a cent all 934 consolidated prices and 933 listing
prices support the original. The [August 12, 2019 file](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20190812.csv)
reports CBM at $59.99 on the consolidated tape, with BATS as the
last venue, and $60.00 on NYSE. The latter supports Dolt.
[Nasdaq reported](https://www.nasdaqtrader.com/TraderNews.aspx?id=fpnews2019-24)
an upstream file problem that day and used consolidated closes
for Tape A and B in its index calculations. CBM is the only
admitted repeat on that date. Keep both fields visible.
`cta` uses all 934 listing prices on top of `both`, including
CBM. Its main estimate remains negative. The other 765 trades
are Nasdaq names, including MAT. Admitted Yahoo closes support
the original on 686 of those and 1,553 of the 1,699 overall.
The other 146 lack an admitted Yahoo comparison.

#### Separating closing prices from return adjustments

The archived [Stock Market Dataset v2](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset/versions/2)
was collected from Yahoo via yfinance through April 2020. Its
universe was screened at collection. It supplies an independent
check on available pairs, with survivorship and revision risk.
The file labels Close as split-adjusted. Only comparable prices
enter the dollar check. Adj Close ratios are a vendor total-return
proxy. They cannot establish delisting proceeds.

- `nominal` starts from the original panel. It applies the previous
  positive-volume, current-and-prior overlap gate, within the larger
  of 1% and one cent. It retains each original unrounded level's
  adjustment factor. The projection excludes reused symbols CCC, FOX,
  FOXA, GCI and TCF and security-years already supplemented by Yahoo.
  No seat depends on vendor availability.
- `total` changes the one-day gross return to Adj Close(t) divided by
  Adj Close(t−1) only when both observations were admitted on adjacent
  sessions. It chains the ratio of that gross return to the nominal
  gross return within each security-year. Other daily factors and
  all delivery dollars remain unchanged. Rounding to six decimals
  occurs only at the existing level boundary.
- Of 717,530 traded rows, 3,152 start a series and two follow missing
  sessions. Of 714,376 adjacent pairs, 645,878 (90.41%) receive the
  vendor ratio. The current price is excluded on 65,653 and the
  prior price alone on 2,845. The two missing sessions remain gaps.
  The original listing panel supplies all fallbacks.

| Year | Traded rows | Comparable closes | Adjusted pairs | Mean absolute return gap to original, bp |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 357,424 | 312,093 | 310,719 | 0.0442 |
| 2019 | 360,106 | 336,630 | 335,159 | 0.1402 |

Switching closes alone adds 0.0155 bp to the joint estimate.
Switching return factors then adds 0.0903 bp. The only new lookback
change is the 2019 S&P 500's fold 31, from 20 to 5 sessions.
Its first test close is November 18. The last common decision
was November 4, so that change contributes no evaluation dates.

**Coverage on the actual ranking dates.** The [return check](scripts/verify_cap_returns.py)
starts with all 515,843 seat observations. It sets aside 449 whose
entry or end involves a contract, the three retrospective SPN marks
and the nine missing outcomes. The 515,382 remaining observations
have regular same-security endpoints. For `total`, build a daily
calendar grid. A vendor factor requires three consecutive comparable
prices because each of its two endpoints must pass the prior-day
check. Count a path only if **every** factor is available. Compare
the end-to-start adjusted price ratio with the corresponding
unrounded index ratio. A gap inside the window breaks coverage even
if both endpoints are quoted.

| Year and tier | Direct observations | Both signal lookbacks | Five-day return | All three | Mean absolute five-day gap, bp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 large | 85,947 | 77,458 | 77,543 | 77,446 | 0.1247 |
| 2018 mid | 68,622 | 60,036 | 60,077 | 60,030 | 0.0526 |
| 2018 small | 103,097 | 88,789 | 88,852 | 88,777 | 0.2697 |
| 2019 large | 85,963 | 81,935 | 81,992 | 81,929 | 0.4925 |
| 2019 mid | 68,702 | 65,487 | 65,578 | 65,475 | 0.0970 |
| 2019 small | 103,051 | 95,462 | 95,524 | 95,458 | 0.2097 |

The two signal lookbacks are the S&P 500 and 600 choices applied to
the same security. The gap column compares `total` with original
returns among the covered five-day returns. Of 469,566 covered
returns, 469,115 also have both lookbacks covered. This is 91.02% of
the 515,382 direct observations. Coverage ranges from 87.81% across
tiers in 2018 to 94.24% in 2019. Small caps have the lowest coverage
in each year. All original seats stay in the study regardless of
coverage. The largest five-day gaps are 2,992 bp for BH in 2018
and 6,944 bp for ETN in 2019.

**How much weight is independently covered?** At the observed
`total` ranks, count signed appearances in the four matched spreads
for each security and date. Offset opposing appearances before
taking absolute values. Retain securities with no net exposure.
For each row, multiply the signed coefficient by its five-day
return and apply the original equal-year weights. The contributions
reproduce the interaction on all 344 dates to within 1e−14 in
decimal returns. The nine unavailable outcomes stay out of the
conditional matching step.

| Type of observation | Rows | Nonzero coefficients | Sum of absolute coefficients | Joint contribution, bp |
| --- | ---: | ---: | ---: | ---: |
| Direct with all three paths covered | 469,115 | 92,048 | 2.439338 | +0.547069 |
| Direct with at least one incomplete path | 46,267 | 7,614 | 0.202199 | +0.890815 |
| Contract at one or both endpoints | 449 | 60 | 0.000920 | −0.158111 |
| Retrospective SPN mark | 3 | 1 | 0.000013 | −0.094153 |

Fully covered direct observations carry 92.35% of absolute direct
exposure. The remaining direct observations contribute more to the
signed point estimate than the covered ones. There is substantial
cancellation across securities and years. The sum of absolute
coefficients can exceed one because the interaction combines
multiple spreads. This accounting holds ranks fixed. Deleting a
group could change breadth, matches and ranks.

**Review of large adjustments.** The exploratory `actions` case
rebuilds all [23 observations](data/raw/cap_official/actions.csv)
where the absolute difference between vendor and nominal returns
exceeds one percentage point. The threshold was chosen after
examining the inputs. Value the stock retained, additional class
delivered and same-day distributions per prior share. Divide by the
previous price. Use listing prices for 21 pairs and admitted Yahoo
dollars for CTRE and CBSH. Where the ordinary-share record does
not support a distribution on the flagged date, the stress uses
zero additional cash. It does not establish that every distribution
in the archive is complete.

| Date and issuer | Vendor return | Rebuilt | Evidence |
| --- | ---: | ---: | --- |
| Mar 28, 2018 · BEN | −8.7480% | −0.7179% | [Regular and special dividend](https://investors.franklintempleton.com/news-center/press-releases/press-release-details/2018/Franklin-Resources-Inc-Announces-Special-Dividend-of-300-Per-Share/default.aspx) of $3.23 on top of $34.11, versus $37.61. |
| May 1, 2018 · BH | −29.0919% | +5.2539% | [One B plus 0.1 A](https://www.sec.gov/Archives/edgar/data/1726173/000119312518143824/d570442d8k12b.htm). ($242.69 + 0.1 × $1,175.52) / $342.26 − 1. |
| Aug 15, 2019 · ETN | +67.9796% | +0.9576% | $75.19 to $75.91. The [quarterly dividend](https://www.eaton.com/lv/lv-lv/company/news-insights/news-releases/2019/eaton-declares-quarterly-dividend-payable-august-16--2019.html) had an August 2 record date and August 16 payment date. No matching August 15 distribution was found. |

For 22 rebuilt observations the difference from the original is
under 0.01 bp. For BH it is 0.94 bp. Replacing the 23 factors moves
the joint estimate by −0.0211 bp versus `total` and restores the
original fold 31 choice. From September 23 to November 15 the net
training return of the 20-day candidate is 6.0467% in `total` and
10.1558% in `actions`. The five-day candidate earns 7.3984% in both.
These targeted checks cannot validate smaller discrepancies or
unobserved securities.

**Which adjustment changes fold 31?** The August 15 ETN record
alone accounts for the switch in the 2019 S&P 500 training book.
The archived adjusted close jumps from $44.43858 to $74.64777.
The [dividend history](https://www.slickcharts.com/symbol/ETN/dividend)
places the $0.71 ex-date on August 1. No August 15 cash distribution
in the review explains that jump.

In `total` the 20-day candidate targets ETN on 20 sessions from
August 15 to September 12, with no position on the jump date.
It holds ETN from September 3 through October 1. When fold 31
starts training on September 23, ETN still represents 58.57%
of its book. Rebuilding the ETN factor removes that position.
The effect on this training window comes through carried holdings.
None of the common evaluation dates uses that window's choice.

<details>
<summary>Reproduce the two training-only ETN swaps</summary>

This is a retrospective diagnostic using the same caches and
output directory as the replay. Swap only ETN's return index in
each direction. It has one reviewed event, so carrying the whole
series keeps subsequent daily factors intact. Check 32 selections
and 96 cumulative training returns in each direction. There is no
additional inference or change to the ten cases.

```python
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.common.csv_io import read_csv_round_trip
from scripts import cap_official_replay as replay

prep = replay.prepare
lock, study, rules, plan = prep.inputs()
_, checks = prep.evidence_manifest(lock)
files = prep.market_inputs(lock, Path("artifacts/cap_source_check"))
market = prep.parent.load_year(plan, 2019)
cases, audit = replay.scenarios(plan, study, rules, checks, market, 2019, files)
events = audit["actions"].loc[lambda frame: frame.symbol.eq("ETN")]
assert events.date.item() == pd.Timestamp("2019-08-15")
root = Path("artifacts/cap_official")
choices = read_csv_round_trip(root / "decisions.csv")
choices = choices.loc[choices.year.eq(2019) & choices.pool.eq("sp500")]
for base, donor in [("total", "actions"), ("actions", "total")]:
    panel = cases[base].copy()
    columns = ["level", "close"]
    assert panel[["date", "symbol", "raw_close"]].equals(cases[donor][["date", "symbol", "raw_close"]])
    mask = panel.symbol.eq("ETN")
    panel.loc[mask, columns] = cases[donor].loc[mask, columns].to_numpy()
    modified = replace(market, history=panel)
    origins, pools, _, _ = prep.parent.audit_year(plan, modified, 2019)
    _, _, fit = prep.parent._fit(plan, modified, origins, {"sp500": pools["sp500"]})
    got = fit["local_decisions"].set_index("fold_index")
    expected = choices.loc[choices.case.eq(donor)].set_index("fold_index")
    assert len(got) == 32 and got.index.equals(expected.index)
    np.testing.assert_array_equal(got.selected_parameter_value, expected.selected_parameter_value)
    returns = fit["candidates"].pivot(
        index="fold_index", columns="parameter_value", values="train_cumulative_return",
    )
    np.testing.assert_array_equal(returns[[5, 10, 20]], expected[["return_5", "return_10", "return_20"]])
    path = fit["inventory"]
    etn = path.loc[path.symbol.eq("ETN") & path.parameter_value.eq(20)]
    held = etn.loc[etn.executed_weight.gt(0)]
    if donor == "actions":
        assert held.empty and got.at[31, "selected_parameter_value"] == 20
    else:
        assert len(held) == 21 and got.at[31, "selected_parameter_value"] == 5
        assert held.date.min() == pd.Timestamp("2019-09-03") and held.date.max() == pd.Timestamp("2019-10-01")
    print(donor, got.at[31, "selected_parameter_value"], len(held))
```

</details>

#### Nine outcomes that stay missing

The [audit](scripts/cap_official_evidence.py) keeps price-only
calculations separate from outcomes. It never feeds post-event
records into training, eligibility or the gross-return panel.

| Decisions | Missing endpoint and public evidence | Effect at fixed ranks |
| --- | --- | --- |
| GNCMA · March 1, 2, 5, 6, 7 and 8, 2018 | [Nasdaq suspension](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-36) on March 9. Regular trading in both [delivered classes](https://www.sec.gov/Archives/edgar/data/808461/000110465918015901/a18-7767_38k.htm) began March 12. GLIBP has zero volume on March 9. | Six missing ends including one missing start. All six have zero matched slots. |
| AMAG · October 21 and 28, 2019 | October 29 [halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html). The reference $13.33 has zero Yahoo volume. The other vendor's ten shares do not reopen the listing. | Missing end, then missing entry. Only the first affects the signed interaction. |
| DF · November 4, 2019 | [NYSE suspension](https://ir.theice.com/press/news-details/2019/NYSE-to-Suspend-Trading-Immediately-in-Dean-Foods-Company-DF-and-Commence-Delisting-Proceedings/default.aspx). The November 11 price was $0.80. The [November 12 CTA summary](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20191112.csv) has no DF row. [Cancellation without a distribution](https://www.finra.org/sites/default/files/2023-02/UPC-08-2023-DFODQ.pdf#page=1) became effective May 28, 2021. | Missing end, zero signed coefficient. Neither a midpoint, the first DFODQ trade nor the final cancellation is a November 12 fill. |

**Orders and trades on halt days.** The [SEC MIDAS files by security
and exchange](https://www.sec.gov/data-research/sec-markets-data/market-structure-data-security-exchange)
contain separate fields for orders, cancellations and executions.
The [extract](data/raw/cap_official_activity.csv) preserves 63 venue
rows plus five requested dates and symbols without rows. It converts
volumes from thousands of shares. The [SEC methodology](https://www.sec.gov/featured-topics/market-structure-analytics/market-activity-report-methodology)
filters the first five minutes. The [coverage notes](https://www.sec.gov/securities-topics/market-structure-analytics/midas-feedback)
limit the comparison to covered exchange feeds during continuous
trading. This cannot verify an auction or exclude an off-exchange
or premarket report.

- For AMAG on October 29 the Nasdaq row shows 9,923 shares of
  order volume and 42 cancellations, with zero trades and zero
  shares traded. Across reporting venues the October 28 and 30
  trade counts were 7,846 and 16,769. The ten shares in the
  alternate daily file remain unexplained.
- For DF on November 12 the NYSE row has 6,037,831 shares of
  order volume. Arca, NYSE and Nasdaq report 2,721 cancellations
  in aggregate and no trades. The prior session has 9,404 trades.
- There are no March 9 venue rows for GNCMA, GLIBA or GLIBP.
  GLIBP also lacks a March 12 row despite evidence of trading from
  [other sources](#additional-evidence-after-the-input-lock).
  Keep these cells blank. A recorded zero has a different meaning.

For GNCMA the independent archive reproduces the four prior
[price-only baskets](#additional-evidence-after-the-input-lock) to
four decimals. They require two different securities, fractional
shares and no distributions. One other interval ends on March 9
and the last starts then. None qualifies for the frozen same-share
OTC rule.

Keep the matched ranks and let R be the unobserved AMAG return from
October 22 to 29 in decimal units. Under `total` the joint result
in bp is **1.178775 + 0.479562 × R**. The inherited −100% to +100%
stress gives [+0.6992, +1.6583] bp. Under `both` it gives
[−2.5678, −1.6086]. No case crosses zero within its own stress range.
These ranges condition on fixed ranks and the three SPN marks.
They differ from the observable-only estimates, which recompute
the available groups. Gains can exceed 100%.

Solving the same linear equations at zero shows what would have
to change outside this range. In the six positive cases the
joint value would require a loss of more than 100% on a long
share. In the four negative cases the required gain is at least
435.44%. The smallest gain that would move **2019** to zero across
the ten cases is 439.79%, in `total`. These are algebraic thresholds
at fixed ranks. They attach no probability or assumed fill to the
halt.

**Would the missing outcomes change the inference?** Holding the
original matches and ranks fixed, allow each missing return to
vary independently between −100% and +100%. For all ten cases
and all three block lengths the joint 95% interval still covers
zero. In `total` with 40-session blocks, the lower endpoint can
rise at most to −19.14 bp, the upper endpoint can fall at most to
+20.88 bp and the raw p-value is at least 0.84548. Across the
30 combinations those three bounds are −19.14 bp, +16.17 bp and
0.76484. The extrema can come from different paths and cases.
They do not form a new confidence interval.

The [check](scripts/verify_cap_gaps.py) restores the known
contributions on each affected date, even when the signed missing
weight cancels. It bounds each unknown term by the sign of its
coefficient. The same locked 99,999 draws per block length use
nonnegative frequencies within each year. Thus the 2.5th percentile
of the upper path bounds the lower endpoint from above. The 97.5th
percentile of the lower path bounds the upper endpoint from below.
For an estimate m and bootstrap mean b, a draw with b below
min(0, 2m) or above max(0, 2m) is in the centered two-sided tail.
Count only draws satisfying one of those inequalities for every
feasible b and m, omit ties and apply the same plus-one correction.
This is a conservative lower bound for the simulated p-value, with
no change to the test families. The calculation leaves vacant seats,
alternative ranks and gains above 100% outside its scope.

#### Settlement evidence and actual payments

Use [the issuer and class locators](data/raw/cap_official/dispositions.csv)
with the [SEC Form 4 archives](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets).
For each transaction the verifier checks the accession, issuer,
security title, filing and transaction dates, disposition code,
units, literal price field and references to the linked notes.
It verifies the text digest and numeric tokens. Determining the
applicable election, unit of account and meaning of a note is a
manual step.

Of 103 exits, 101 have a dated common-share disposition. Of those,
39 state cash in the price field and 55 support a comparison via
notes, including elections, a stub and a consolidation. Six establish
only the transaction, and one reports a rounded lot. BEL and DPS
have no selected disposition. The [21 supplemental disclosures](data/raw/cap_official/payments.csv)
include those nine, the held exits and special cases. Some reuse
a closing filing. The coverage refers to the recorded payment basis.
Evidence of actual receipts varies by transaction.

**Two dated prices can be needed for one exit.** CTA covers
58 of 103 last trades and 27 of 38 stock delivery marks. It supplies
all necessary prices for 55 contracts, comprising 34 cash exits
and 21 with shares. The largest absolute difference from the
original terminal return is 0.00071 bp or less, holding the
contract terms fixed. The other 48 lack at least one Nasdaq leg.
Price agreement cannot validate a payment amount.

Keep the research identifier separate from the trade-date ticker.
Six successor lookups use new tickers, including NANO → ONTO,
FRAC → NEX and NEWM → GCI. On March 19, 2019, old FOX and FOXA
traded as [TFCF and TFCFA](https://www.nasdaqtrader.com/TraderNews.aspx?id=dtn2019-05).
Those last two lookups remain unpriced by CTA. The DF lookup
on November 13 checks for a trade on the former NYSE listing.
The contemporaneous OTC symbol was DFODQ.

Each replay has 294 candidate settlement rows. The same 12 nonzero
positions span nine cash deals. The table separates the last share
price, gross consideration and the scope of the post-close disclosure.

| Exit | Held rows | Last price | USD per share | Evidence |
| --- | ---: | ---: | ---: | --- |
| BIVV | 2 | 104.98 | 105.00 | [Bioverativ](https://www.sec.gov/Archives/edgar/data/1681689/000110465918015757/a18-7726_18k.htm) reports about $11.6 billion paid in the offer and merger. [Sanofi](https://www.sanofi.com/assets/dotcom/content-app/publications/half-year-financial-reports/2018-01-01-sanofi-half-year-financial-report-2018-en.pdf#page=28) reported a €8.932 billion net acquisition outflow |
| CSRA | 1 | 41.23 | 41.25 | [General Dynamics](https://www.sec.gov/Archives/edgar/data/40533/000119312518106365/d512528d8k.htm) paid on April 3 for validly tendered shares. Its $9.76 billion total includes awards and debt |
| QCP | 1 | 20.74 | 20.75 | [Welltower](https://www.sec.gov/Archives/edgar/data/766704/000076670418000044/a991qcpproforma.htm) reports cash received by holders before the step-up |
| PAY | 1 | 23.03 | 23.04 | [Closing filing](https://www.sec.gov/Archives/edgar/data/1312073/000119312518253049/d611857d8k.htm) reports about $2.6 billion in cash paid to stockholders |
| SVU | 1 | 32.49 | 32.50 | [UNFI](https://www.sec.gov/Archives/edgar/data/1020859/000102085918000142/unfi10q102718.htm) reports about $1.3 billion paid to shareholders and $1 billion used for debt. See also the [purchase allocation](https://www.sec.gov/Archives/edgar/data/1020859/000102085919000055/unfi10q42719.htm) |
| LPNT | 1 | 64.99 | 65.00 | [Closing filing](https://www.sec.gov/Archives/edgar/data/1301611/000119312518329058/d654482d8k.htm) reports the conversion right. The approximately $6 billion used includes debt and fees. An [AHLA transaction review](https://www.bradley.com/-/media/files/insights/publications/2019/04/pe-year-in-review-2018--ahla.pdf#page=5) reports holders received $65 per share before withholding |
| EFII | 2 | 36.97 | 37.00 | [Closing filing](https://www.sec.gov/Archives/edgar/data/867374/000119312519200006/d780278d8k.htm) reports about $1.7 billion paid for all equity securities |
| BKS | 2 | 6.49 | 6.50 | [Closing filing](https://www.sec.gov/Archives/edgar/data/890491/000119312519214770/d764069d8k.htm) reports about $488.3 million paid for equity, subject to payments for dissenting shares |
| WAGE | 1 | 51.34 | 51.35 | [HealthEquity](https://www.sec.gov/Archives/edgar/data/1428336/000142833619000026/hqy-2019x10x3110q.htm) reports about $2 billion paid in cash to stockholders |

These disclosures use different denominators. Company-wide cash flows
can include debt or equity awards, or deduct acquired cash. Use the
stated per-share amounts for the reconciliation. Dividing acquisition
funding by a historical share count can materially misstate proceeds.

BKS, QCP, SVU and WAGE have directly comparable Form 4 prices.
LPNT has a zero field, and BIVV, CSRA, PAY and EFII have blanks.
The notes support the cash terms in all five. EFII's F2 uses a
definition in F1. No zero payoff is inferred. All six held NYSE
last prices agree with the participant summaries. The [BIVV](https://chartexchange.com/symbol/nasdaq-bivv/historical/),
[LPNT](https://chartexchange.com/symbol/nasdaq-lpnt/historical/) and
[EFII](https://chartexchange.com/symbol/nasdaq-efii/historical/)
daily histories agree on $104.98, $64.99 and $36.97 respectively.
Those three checks use a secondary source. All three NOCPs remain
unverified.

For a simulated pre-return weight w, prior traded dollars P, cash c,
stock ratio s, delivery price S and gross portfolio return r, the
cash and stock weights are w × c / P / (1+r) and w × s × S / P / (1+r).
The asset return is (c+s×S)/P−1. The [independent reconstruction](src/alphaforge/data/cap_payments.py)
checks both deliveries and the gross contribution for every row,
including unheld securities. The gross per-share terms agree with
the filings. Some holders' reported proceeds differ, as detailed below.

The simulation still marks on the first unquoted session. Neither
the actual date a broker credits the simulated portfolio nor its
withholding, fractional liquidation or election is known.
For [CELG](https://www.bms.com/investors/shareholder-services/shareholder-faq.html)
the milestone right expired without contractual payment. Any
separate legal recovery is outside the test. For
[SHLM](https://www.sec.gov/Archives/edgar/data/1489393/000119312518254058/d598622d8k.htm)
eventual net proceeds on the contingent right remain unverified.
The protocol keeps both rights at zero without using later information.

**Following the SHLM right.** The $42 cash leg is separate from
the contingent right. SilverPepper's [June 2019 accounts](https://www.sec.gov/Archives/edgar/data/1318342/000139834419016314/fp0045034_ncsr.htm)
and [March 2020 schedule](https://www.sec.gov/Archives/edgar/data/1318342/000114554920032011/fp0054306_nportex.htm)
show 10,316 rights valued at $5,392. Its [June 2020 accounts](https://www.sec.gov/Archives/edgar/data/1318342/000139834420018219/fp0057352_ncsr.htm)
remove that carrying amount as expired rights in the Level 3
reconciliation. A different fund, [The Arbitrage Fund](https://www.sec.gov/Archives/edgar/data/1105076/000110465920091877/tm2018857d1_ncsr.htm),
reports an aggregate sales amount for rights. Neither disclosure
isolates a payment per SHLM right. A carrying value, its removal
or a pooled sale amount cannot establish a holder's receipt.

TIAA's [2018 statement](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=128)
records 1,122 rights from the exchange and another four acquired
in December. The same identifier, `808CVR104`, appears with 1,126
units at both 2018 and [2019 year ends](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=107).
The [February 4, 2019 distribution](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=158)
has $1,630 of consideration and zero units disposed. On
[March 31, 2020](https://www.tiaa.org/public/pdf/tiaa-annual-statement-investment-schedules.pdf#page=170)
Schedule D, Part 4 shows 1,126 units and $1,024 of consideration.
That last disposition implies **$0.9094 of reported consideration
per right** for this holder. The prior year-end carrying value
was $488. The disposal-date book value ($484) and total gain
($536) add to $1,020, leaving a $4 difference from consideration.
The 2019 distribution lists $1,663 of book value and leaves the
gain field blank. Neither row confirms the net amount credited.
These two right transactions are outside the common-share
[statement comparison](#what-did-holders-report) below.
An [April 1 disposal](https://apps.irs.gov/pub/epostcard/cor/461591168_202012_990PF_2022042119925848.pdf#page=16)
in a different holder's tax schedule shows $197 of gross sales
without a unit count. These reports cannot establish a common net
payment rate or a settlement date for every holder.

Of six SHLM contract observations in `total`, only the August 17,
2018 decision has nonzero exposure. Its entry was $44 on August 20.
It contributes −0.000015 bp to the joint result. At that coefficient,
an additional dollar at the endpoint would contribute about
+0.0000075 bp before rounding. This is a unit sensitivity only.
No future payment has been moved into August.

#### What did holders report?

The [77 dispositions](data/raw/cap_official_holders.csv) are an
additional check after the replay. For all 65 exits modeled with
cash and no stock, locate the security in the [2018](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=137)
and [2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=145)
TIAA separate-account statements. The disposal year, identifier
and PDF page identify each record. For 41 names the earlier
[SEC price lookup](data/raw/cap_source_check/event_quotes.csv)
also has a matching identifier. Use the merger cash leg alone.
For VVC the separate $0.41145 dividend stays outside the comparison.

| Records | Within reported precision | Different | Excluded |
| --- | ---: | ---: | ---: |
| TIAA 2018 Schedule D Part 4 | 22 | 2 | 16 |
| TIAA 2018 Schedule D Part 5 | 2 | 0 | 1 |
| TIAA 2019 Schedule D Part 4 | 0 | 21 | 9 |
| Allstate Q1 2018 Schedule D Part 4 | 0 | 0 | 1 |
| Fidelity 2019 Form 1099-B | 3 | 0 | 0 |

The [comparison](scripts/verify_cap_holders.py) checks each lot
against shares times base cash. Allow half a dollar for Schedule D
and half a cent for the tax statement. Read shares and consideration
from columns 6 and 7 in Part 4 and columns 8 and 10 in [Part 5](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=165).
Keep exchanges, spin-offs and rows marked `Various` out of the
per-share comparison. All 47 Schedule D corporate-action rows
cover 43 issuers. EDR's two Part 4 amounts exceed $41.50 per share,
while its separate Part 5 lot gives $667,569 / 16,086 = $41.50.
No candidate held EDR at exit.

**The nine held deals.** In 2018 CSRA, LPNT, PAY, QCP and SVU agree
within whole-dollar precision. For example, [LPNT](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=151)
has $93,730 for 1,442 shares, or $65. Its disposal date was three
calendar days after the first unquoted session. CSRA's was two days
earlier. BIVV is marked `Various` by TIAA and
[Allstate](https://www.allstatecorporation.com/resources/allstate/attachments/about/2018-1q-aic.pdf#page=109).
The [Wayne Mutual statement](https://legacy.insurance.ohio.gov/FRAnnuals/2018/annual/IS/16799A2018IS.pdf#page=38)
separately lists $9,135 for 87 shares on March 9, or $105.
This broker row is additional context from the publicly indexed
text. A fresh PDF download was unavailable. It is outside the 77 rows.

All 21 TIAA corporate actions for 2019 show 97.987% to 98.004%
of base consideration. The held names imply **$6.3701 for BKS,
$36.2601 for EFII and $50.3232 for WAGE**. The source does not
explain the common difference. The Lockheed Martin retirement
trust's [BKS](https://www.lockheedmartin.com/content/dam/lockheed-martin/eo/documents/benefit-plans/benefit-plans-4q20/Defined%20Contribution%20Master%20Trust%20Form%205500%20-%202019.pdf#page=66),
[EFII](https://www.lockheedmartin.com/content/dam/lockheed-martin/eo/documents/benefit-plans/benefit-plans-4q20/Defined%20Contribution%20Master%20Trust%20Form%205500%20-%202019.pdf#page=72)
and [WAGE](https://www.lockheedmartin.com/content/dam/lockheed-martin/eo/documents/benefit-plans/benefit-plans-4q20/Defined%20Contribution%20Master%20Trust%20Form%205500%20-%202019.pdf#page=93)
entries label the cash mergers at $6.50, $37 and $51.35. Its
annual totals lack share counts. The
[Negaunee Foundation's Fidelity schedule](https://apps.irs.gov/pub/epostcard/cor/363555046_201912_990PF_2021101919106231.pdf#page=126)
shows August 30 merger proceeds of $44,674.50, $71,890 and
$209,764.75 on 870, 1,400 and 4,085 WAGE shares. All three equal
$51.35 per share. Neither a universal 2% deduction nor a change
to the contractual gross rate follows from these reports.

**Do the statement columns reconcile?** For the 45 TIAA Part 4
corporate actions, subtract the book value at disposal (column 16)
and signed total gain or loss (19) from consideration (7). This
arithmetic check uses only the report, with no merger price input.
Allow $1.50 for three fields each rounded to whole dollars. All
24 rows in 2018 balance exactly, including the two EDR discrepancies
against the contract. In 2019 **all 21 residuals exceed rounding**,
with absolute values from $8 to $22,210.

| TIAA Part 4 lot | Consideration | Disposal book | Total gain or loss | Residual |
| --- | ---: | ---: | ---: | ---: |
| [LPNT, 2018](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=151) | $93,730 | $47,021 | +$46,709 | $0 |
| [BKS, 2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=145) | $13,753 | $31,010 | −$15,517 | −$1,740 |
| [EFII, 2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=149) | $64,833 | $37,678 | +$26,031 | +$1,124 |
| [WAGE, 2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=161) | $73,019 | $57,265 | +$15,762 | −$8 |

The residuals have both signs. These rows cannot establish a
holder's net credit or the cause of the discrepancy. Preserve the
reported numbers, including losses. Do not derive a replacement
merger price from the other two columns.

**Stock deliveries.** Nine stock or mixed deals carry nonzero
coefficients in `total`. The [paired records](data/raw/cap_official_deliveries.csv)
link both security identifiers to the earlier price lookup. Compare
Part 4 shares disposed with Part 3 shares acquired. Require both
dates to equal the first unquoted session and a separate acquisition
lot. AFAM, APC, LION, LLL, LTXB and TSS meet those conditions.
All six counts differ by less than half a share from the contract
calculation. For example, 2,804 LLL shares × 1.3 gives 3,645.2
versus [3,645 LHX recorded](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=129).
This comparison leaves cash in lieu of fractions unresolved.

The 2019 amount difference extends to stock-only exchanges.
For LION, LLL and TSS, Part 4 consideration is about 98% of
the incoming Part 3 cost even though the listed consideration
is stock. For AFAM in 2018 both amounts are $16,775. Those columns
are unsuitable for inferring cash distributions on stock mergers.

- CJ and RTEC have pre-existing Keane and Nanometrics holdings
  alongside the targets. The reported NexTier and Onto quantities
  cannot be attributed solely to the targets. CJ's acquisition row
  also falls on November 20, after the October 31 conversion.
- The [FNSR disposal](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=150)
  and the acquisition of 947 II-VI shares are dated July 15, the
  [election deadline](https://www.sec.gov/Archives/edgar/data/820318/000119312519202675/d778671dex991.htm).
  That date precedes the September 24 closing. The report cannot
  establish that the holder took the frozen mixed election.

**Effect at fixed ranks.** For each directly comparable TIAA
2019 action, take the difference between reported cash per share
and base cash. Divide by the frozen terminal cash, including any
stub, and multiply by one plus the observed return and the joint
coefficient. Only 13 nonzero observations in `total` cross a
conversion from a traded share. With both endpoints already in
cash, the amount cancels. The net effect is **−0.00211 bp** and
the sum of absolute effects is 0.03368 bp. This calculation keeps
the original ranks and ignores rounding of the revalued index.

**Does the size of this discrepancy matter for selection?**
A separate, retrospective stress reduces the base merger cash
by 2% on **all 29** cash-only exits in 2019, including those
without a comparable TIAA row. It leaves the VVC stub, mixed
transactions and 2018 alone. Use the same `total` prices, run the
candidate books again and recompute matches and both test families.
This is a hypothetical change of payment amounts. No holder's
late report or disposal date enters the trading inputs.

- All 192 selections agree with `total`. The largest change in a
  selected training return is −1.0883 bp in S&P 600 fold 20 of 2019.
- The annual estimates are +6.5757 and −4.2197 bp. The joint estimate
  is **+1.1780 bp**, down 0.00762 bp. The 40-session joint interval is
  [−20.00, +21.03] bp, raw p = 0.91423. All nine focal Holm p values
  remain 1. A separate calculation from the 20 nonzero cash crossings
  agrees with the full change to within 0.00000001 bp.
- One secondary decision changes among the 810 comparisons.
  With 40-session blocks, the joint lower-minus-upper spread
  within mid caps under the S&P 400 choices moves from −31.49
  to −31.57 bp. Its Holm p moves from 0.05346 to 0.04968.
  The two simulations share 91 tail draws. Seven additional draws
  are extreme only in `total`. In both runs this is the smallest raw
  p in the family of 54, so the adjusted values are 54 × 99/100,000
  and 54 × 92/100,000.

**Check on simulation error.** For that secondary comparison, enumerate
all 172 starts for each circular block. In each year take four 40-day
blocks and a 12-day remainder, centering contributions on that year's
mean and dividing by 344. Convolve their discrete distributions
across the two years. On a grid of 4,194,304 points, move the absolute
tail cutoff in both directions by half a grid step per block to allow
for rounding. The 54-fold adjusted tail frequencies lie near
0.05137–0.05138 in `total` and 0.04923–0.04925 in the stress.
The estimates remain on opposite sides of 5% but very close to it.
These numerical checks omit the finite simulation's plus-one correction
and leave the reported decisions unchanged. The payment reduction is
hypothetical, so this marginal result carries no replication claim.

The same check covers both test families across all ten cases and
the cash stress. For the 3,960 annual rows with 40- or 60-day blocks,
count ordered combinations using sorted pairs of block sums and
the last 12 or 52 days. For the other 4,950 rows use a 262,144-point
convolution grid. Reapply Holm separately to the lower and upper
tail frequencies within each family. All 8,910 decisions agree with
the fixed simulation at both ends of the numerical ranges.

<details>
<summary>Reproduce the separate cash stress without writing to the ten-case bundle</summary>

Run from the repository root with the original projections and
completed replay. The two evaluations and 99,999-draw procedures
can take several minutes.

```python
from dataclasses import replace
from pathlib import Path

from alphaforge.common.csv_io import read_csv_round_trip
from scripts import cap_official_replay as replay

prep = replay.prepare
lock, study, rules, plan = prep.inputs()
_, checks = prep.evidence_manifest(lock)
files = prep.market_inputs(lock, Path("artifacts/cap_source_check"))
root = Path("artifacts/cap_official")
saved = read_csv_round_trip(root / "decisions.csv")
runs = {}
for year in (2018, 2019):
    market = prep.parent.load_year(plan, year)
    variants, _ = replay.scenarios(plan, study, rules, checks, market, year, files)
    terms = market.terms.copy()
    if year == 2019:
        cash = terms.shares.eq(0)
        assert cash.sum() == 29 and terms.loc[terms.symbol.eq("VVC"), "cash"].item() == 72.41145
        base = terms.cash.where(terms.symbol.ne("VVC"), 72.)
        terms.loc[cash, "cash"] -= .02 * base[cash]
    challenge = replace(market, terms=terms, history=variants["total"])
    fit = replay.marked_fit(plan, challenge, year, rules["marks"]["half_cent"])
    priorities = prep.parent.priority_paths(plan, market, year)
    runs[year] = prep.parent.evaluate_year(plan, challenge, priorities, fit)
    keys = ["pool", "fold_index"]
    actual = fit.books["local_decisions"].set_index(keys)
    control = saved.loc[saved.year.eq(year) & saved.case.eq("total")].set_index(keys)
    assert len(actual) == 96 and actual.index.equals(control.index)
    assert actual.selected_parameter_value.equals(control.selected_parameter_value)
    changes = actual.train_cumulative_return - control.train_cumulative_return
    print("largest shift in selected training return, bp", changes.abs().max() * 1e4)
tables = prep.parent.combine(plan, runs, prep.parent.discovery_table())
blocks = tables["paired_blocks"]
target = blocks.query("rule == 'interaction' and metric == 'spread' and contrast == 'index_small_minus_large'")
assert len(target) == 9
print(target[["period", "block", "difference", "low", "high", "p", "holm"]].to_string(index=False))
assert target.holm.eq(1).all() and not tables["replication"].query("focal == True").replicated.item()
keys = ["period", "block", "rule", "metric", "contrast"]
for name in ("paired_blocks", "parent_paired_blocks"):
    saved_blocks = read_csv_round_trip(root / (name + ".csv"))
    old = saved_blocks.loc[saved_blocks.case.eq("total")].set_index(keys).holm
    new = tables[name].set_index(keys).holm
    assert old.index.is_unique and old.index.equals(new.index)
    print(name, new.loc[new.le(.05).ne(old.le(.05))])
```

</details>

#### Which settlements matter to the measured interaction?

The nine issuers held by a training candidate and the 21 contributing
to the `total` interaction overlap only at SVU and BKS. The latter
set includes every issuer with a nonzero coefficient on a contract
observation, even if the return was zero. An [additional review of
28 closing filings](data/raw/cap_official_claims.csv) covers their
union. Each row links to the target issuer's Form 8-K. The filing
dates come from SEC submissions histories. Six of these links also
appear in earlier evidence for the same exit.

The [verifier](scripts/verify_cap_claims.py) checks the exact union
of names, SEC issuer identifier, gross dollars, share ratio, delivered
trading symbol and the transaction date from Form 4. The filing text
was read manually. All 28 per-share comparisons agree on the
applicable basis, including the mixed election for
[Finisar](https://www.sec.gov/Archives/edgar/data/1094739/000119312519253634/d761174d8k.htm)
and the exclusion of rollover shares for [Perry Ellis](https://www.sec.gov/Archives/edgar/data/900349/000092189518002850/form8k11576002_10222018.htm).
Eight transactions closed on the last traded date and 18 on
the first unquoted session. AFAM and LLL closed over a weekend.
CCC, PERY, LTXB and TSS filed after the first unquoted session.
None of those publication dates can determine an earlier trade.

Read the disclosure field within the linked filing. QCP reports a
per-share receipt. CSRA confirms payment on valid tenders. Five
filings quantify aggregate payments, five give aggregate terms or
equity value and three describe transaction funding. The other
13 support the conversion terms used here. Other buyer filings can
give more detail, as for SVU and WAGE above. These categories
describe the evidence reviewed. A later report does not put cash
into the research account on a known date.

**Dollar endpoint check.** Of 449 contract observations, 60 have
nonzero coefficients. After fixing these ranks, check 80 distinct
ticker, venue and date combinations. They include 29 NYSE entry
quotes before conversion, 19 delivery or later prices for six
NYSE successors and 32 unavailable Nasdaq quotes. The
[follow-up manifest](configs/studies/cap_official_claims.json)
adds 20 CTA files to 22 already used here. This review is separate
from the 117-file replay. Before conversion use the target's traded
price. At or after conversion use cash plus the stock ratio times
the delivered security's listing price at that endpoint. This is
a price-only comparison that holds terms fixed and omits any
intervening distributions.

| Evidence for the observed five-day return | Count | Contribution in `total`, bp |
| --- | ---: | ---: |
| Every traded endpoint supported by CTA | 32 | −0.172053 |
| Both endpoints already fixed in cash | 6 | 0.000000 |
| At least one Nasdaq price unavailable from CTA | 22 | +0.013942 |

All 32 listed comparisons differ by less than 0.0151 bp. The largest
gap is BKS, from $6.52 on July 31 to $6.50 on August 7, 2019.
Weighting the differences by the original coefficients gives less
than 0.000001 bp in aggregate. The 22 comparisons without a complete
set of CTA prices have outcomes in the original research data.
They are separate from the nine missing returns.

**Checking the other 22.** The [secondary price table](data/raw/cap_official_secondary.csv)
contains 22 target entry prices and the three last trades for the
held Nasdaq names. Check the issuer as well as the ticker. For
example, [LION](https://www.investing.com/equities/fidelity-southern-historical-data)
refers to Fidelity Southern. The three delivered Nasdaq stocks
LHCG, ABCB and IIVI have ten distinct prices in the archived
Yahoo file. Use those closes to cents, keeping the NYSE prices
for PB and checking the first marks against the deliveries.
Some providers may share upstream data. This comparison reuses
the same Yahoo archive as the adjusted-return check. None of the
32 Nasdaq observations gains official status.

The `secondary_*` columns record the comparison separately.
In 21 cases the absolute difference is under 0.008 bp. For the
October 4, 2019 entry in [Monotype](https://chartexchange.com/symbol/nasdaq-type/historical/),
the published close is $19.84. The original daily file has $19.835
for PERMNO 92210. With [$19.85 cash](https://www.sec.gov/Archives/edgar/data/1385292/000119312519266384/d805632d8k.htm)
on October 11 the cent-based comparison differs by −2.518727 bp.
Using $19.835 reduces that gap to +0.003340 bp. The two entry
prices differ by half a cent. A price displayed to cents cannot
resolve the last digit.

Across all 60 nonzero contract coefficients, the signed change to
the joint estimate is **−0.000115 bp** at the original ranks.
The sum of the absolute weighted changes is under 0.000119 bp.
This is an endpoint comparison. It does not impute payment dates,
confirm broker receipts or change any training price.

**The largest contract contribution is CJ at −0.176632 bp across
four dates.** [NexTier](https://www.sec.gov/Archives/edgar/data/1688476/000168847619000050/R24.htm)
confirms 1.6149 shares per C&J share. The
[special dividend](https://www.sec.gov/Archives/edgar/data/1688476/000168847619000053/exhibit991cjes09301910.htm)
of $1 was a separate distribution paid on October 30. The research
index includes the adjustment on [October 24](https://www.investing.com/equities/c-j-energy-services-inc-dividends).
For 1,777 CJ shares, [TIAA Part 4, column 20](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=163)
shows $1,777 of dividends received during the year, separate from
consideration. That annual amount is consistent with $1 per share.
All four entries are on or after the ex-date. Adding $1 at delivery
would count it again. For the first observation, buying at the
[October 24 close](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20191024.csv)
of $8.75 and valuing the shares at the
[October 31 NEX price](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20191031.csv)
gives 1.6149 × $4.32 / $8.75 − 1 = −20.2701%.

#### Reconcile the price and return experiments

Run the [replay](README.md#check-closing-prices-and-returns)
and its two verifiers. The price verifier uses 117 CTA files
and eight SEC quarterly archives. The return verifier needs the
local quote projections and the result bundle. It maps the first
executable session to each trained lookback, reconstructs the
four momentum scores and prices both ends of each five-session
return. In a stock acquisition the delivery-day dollar value of
the shares grows with the successor's return index. Cash stays
fixed. The resulting 515,843 rows per case, including the missing
observations, match the stored evaluation digests.

<details>
<summary>Rebuild the interaction, fold changes, signed stress and gross payments from the CSVs</summary>

Run from the repository root. The 344-day divisor is valid here
because the two annual calendars have the same length.

```python
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("artifacts/cap_official")
annual = pd.read_csv(root / "results.csv")
joint = annual.loc[annual.period.eq("joint")].set_index("case")
daily = pd.read_csv(root / "daily.csv")
yearly = daily.groupby(["case", "year"]).interaction.agg(["size", "mean"])
assert yearly["size"].eq(172).all() and len(yearly) == 20
means = yearly["mean"].unstack()
np.testing.assert_allclose(means.mean(axis=1), joint.difference.reindex(means.index), rtol=0, atol=1e-14)
assert means[2018].gt(0).all() and means[2019].lt(0).all()
assert joint.low.lt(0).all() and joint.high.gt(0).all() and joint.holm.eq(1).all()

choices = pd.read_csv(root / "decisions.csv")
changed = choices.loc[choices.case.eq("mat") & choices.step_changed]
assert changed.year.eq(2019).all() and changed.pool.eq("sp500").all()
assert changed.fold_index.tolist() == [1, 4, 9]
assert changed.previous.eq(20).all() and changed.selected_parameter_value.eq(10).all()
paths = daily.pivot(index=["year", "fold_index", "decision_date"], columns="case", values="interaction")
delta = paths.mat - paths.both
assert delta.abs().gt(1e-14).sum() == 18
by_fold = delta.groupby(level=["year", "fold_index"]).sum() * 1e4 / 344
np.testing.assert_allclose(by_fold.sum(), joint.at["mat", "increment"] * 1e4, rtol=0, atol=1e-10)
print(by_fold[by_fold.abs() > 1e-10])

gaps = pd.read_csv(root / "missing_endpoints.csv")
assert gaps.groupby("case").size().eq(9).all()
active = gaps.loc[gaps.joint_coefficient.ne(0)]
assert active.case.nunique() == len(active) == 10
assert active.symbol.eq("AMAG").all() and active.decision_date.eq("2019-10-21").all()
limits = pd.read_csv(root / "sensitivity.csv").query('period == "joint"').set_index("case")
slopes = active.set_index("case").joint_coefficient.reindex(limits.index)
for side, sign in [("low", -1), ("high", 1)]:
    np.testing.assert_allclose(limits.known + sign * slopes.abs(), limits[side], atol=1e-14, rtol=0)
assert (limits.low * limits.high > 0).all()
crossings = -limits.known / slopes
assert (crossings < -1).sum() == 6
assert crossings[crossings > 0].min() > 4.35
second = pd.read_csv(root / "sensitivity.csv").query('period == "2019"').set_index("case")
annual_slopes = active.set_index("case").annual_coefficient.reindex(second.index)
assert annual_slopes.gt(0).all() and second.high.lt(0).all()
print("Smallest AMAG return to reach zero in 2019", (-second.known / annual_slopes).min())

exits = pd.read_csv(root / "exits.csv").set_index("symbol")
cash = pd.read_csv(root / "settlements.csv").query("executed_weight != 0")
assert cash.groupby("case").size().eq(12).all() and cash.symbol.nunique() == 9
assert cash.shares.eq(0).all() and exits.tape_return.count() == 55
per_share = cash.cash_received_weight * (1 + cash.gross_return) * cash.last_price / cash.executed_weight
np.testing.assert_allclose(per_share, cash.symbol.map(exits.disclosed_cash), rtol=0, atol=1e-10)
np.testing.assert_allclose(per_share, cash.symbol.map(exits.filing_cash), rtol=0, atol=1e-10)
```

After the [optional contract export](README.md#check-closing-prices-and-returns)
with `--claim-prices`, continue in the same session.

```python
claims = pd.read_csv(root.with_name("cap_official_claims.csv"))
live = claims.loc[claims.joint_coefficient.ne(0)]
assert len(claims) == 449 and len(live) == 60
assert set(live.symbol) & set(cash.symbol) == {"SVU", "BKS"}
closing = pd.read_csv("data/raw/cap_official_claims.csv")
assert set(closing.symbol) == set(live.symbol) | set(cash.symbol)
assert live.basis.value_counts().to_dict() == {"listing": 32, "cash_only": 6, "unpriced": 22}
assert live.loc[live.basis.eq("unpriced"), "price_only"].isna().all()
assert live.outcome.notna().all()
listed = live.loc[live.basis.eq("listing")]
gap = (listed.end_usd / listed.entry_usd - 1 - listed.outcome) * 1e4
assert gap.abs().max() < .0151
assert abs(gap @ listed.joint_coefficient) < 1e-6
other = live.loc[live.basis.eq("unpriced")]
assert live.secondary_price_only.notna().equals(live.basis.eq("unpriced"))
secondary = (other.secondary_end_usd / other.secondary_entry_usd - 1 - other.outcome) * 1e4
np.testing.assert_allclose(secondary, other.secondary_gap_bp, rtol=0, atol=1e-10)
largest = secondary.abs().idxmax()
assert other.at[largest, "symbol"] == "TYPE" and other.at[largest, "entry_date"] == "2019-10-04"
assert secondary.drop(largest).abs().max() < .008
weighted = live.gap_bp.fillna(live.secondary_gap_bp) * live.joint_coefficient
assert weighted.notna().all() and weighted.abs().sum() < .000119
np.testing.assert_allclose(weighted.sum(), -.000114919, rtol=0, atol=1e-9)
print(live.groupby("symbol").joint_bp.sum().sort_values())
```

</details>

### Historical seat shortfalls

**The vacancies do not change the finding on replication.** With observed
contracts or security prices as proxies, every price history keeps its
own sign. All ten are positive in 2018 and negative in 2019. Under
much wider assumptions even the joint sign is uncertain. The evidence
for a stable size interaction remains weak under either assumption.
The original full-seat validation remains unavailable.

[Reproduce](README.md#attribute-historical-seat-shortfalls) ·
[Study rules](configs/studies/cap_vacancies.toml) ·
[Member ledger](artifacts/showcase_cap_vacancy_ledger.csv) ·
[Decisions](artifacts/showcase_cap_vacancy_days.csv) ·
[Admission subsets](artifacts/showcase_cap_vacancy_subsets.csv) ·
[Annual and joint estimates](artifacts/showcase_cap_vacancies.csv)

![Historical vacancies by decision date and two sensitivity ranges for each of ten price histories](artifacts/showcase_cap_vacancies.png)

This is retrospective attribution. The historical gaps and the
[price comparison](#closing-prices-and-independent-returns) were known
when the scenarios were specified. The [lock](configs/studies/cap_vacancies.lock.json)
precedes the new calculations. The [source checks](configs/studies/cap_vacancies_evidence.json)
and [output hashes](configs/studies/cap_vacancies_reference.json) are separate.
No rule, signal direction, training window, endpoint, trading cost or
index effective date changed. The 2025 discovery sample stays out.

#### Why 181 blocked security-days leave 157 vacancies

A seat-day is one unused slot in one index on one decision date. Replay
the previous session's membership and count uninterrupted quotes through
the current close. Each common date requires 21 consecutive closes, including
the current one, even if the winning lookback is shorter. Keep up to
500, 400 and 600 eligible securities in the original per-index hash order.
This recovers the original masks across 1,392 pool-days. There are 224
vacancies on the full calendar. The following counts cover only the
common decisions in pools with a deficit.

| Year and pool | Short pool-days | No current quote | New history | Interrupted | Excess lines | Vacancies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 MidCap 400 | 61 | 26 | 75 | 0 | 1 | 100 |
| 2018 SmallCap 600 | 12 | 8 | 18 | 0 | 12 | 14 |
| 2019 MidCap 400 | 26 | 22 | 5 | 0 | 0 | 27 |
| 2019 SmallCap 600 | 11 | 21 | 4 | 2 | 11 | 16 |
| **Total** | **110** | **77** | **102** | **2** | **24** | **157** |

The S&P 500 has no vacancy on a common date. Five 2018 dates have both
other pools short, leaving **68 + 37 = 105 distinct dates**. Each still
has weight 1/344, regardless of the number of holes. The 181 blocked
security-days involve 52 names. There is no unique list of 157 missing
stocks. In particular, a member may be ineligible even when its pool
is full.

- On 23 short small-cap days the lagged list has 601 securities.
  Both CENT and CENTA are present at both [openings](data/raw/cap_replication/opening.csv)
  and in all 16 [small-cap fund snapshots](data/raw/cap_source_check/holdings.csv).
  These are distinct [share classes](https://ir.central.com/sec-filings/all-sec-filings/content/0000887733-18-000016/cent-2018x10k.htm).
- On June 4, 2018, the lagged mid-cap list still includes GME alongside
  WH. [S&P added WH on June 1 and removed GME on June 4](https://press.spglobal.com/2018-05-25-ABIOMED-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600).
  The one-session lag preserves that overlap.
- For a reproducible example, allocate the first `k` blocked names
  by the same hash order when there are `k` empty seats. This assigns
  64 unquoted, 92 recent and one interrupted observation. The ledger
  records all alternatives with `common` and `allocated` flags.

<details>
<summary>Which absences have historical support?</summary>

The [announcement crosswalk](data/raw/cap_vacancy_notices.csv) checks
94 dated S&P releases against 505 security changes. The 500 in-scope
table rows map to 501 changes. One Bard deletion falls outside the
opening roster after the [December acquisition](https://investors.bd.com/news-events/press-releases/detail/352/bd-completes-bard-acquisition-creating-new-global-health-care-leader).
Two Fox rows each cover two classes. The four entries for PX to LIN and
BMS to AMCR are issuer continuations outside those rows. On the short
common dates, 42 releases link all 77 unquoted rows to a deletion
and 102 short histories to an admission. The two remaining rows are
AMAG after its [October 29 halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html).
A filing or later notice never moves a membership change earlier.

The 102 short histories come from ten recent issues. Their
[regular-way starts](data/raw/cap_vacancy_starts.csv) agree with the
first observed prices. In the [FINRA extract](data/raw/cap_vacancy_activity.csv),
all ten have activity on that date and none on the previous session.
All 41 departing names have activity on their last quote date. AMAG has
activity on October 28 and 30, with no record on the 29th. We use
total reported volume. [The files cover specified reporting facilities](https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files),
so an absent row alone cannot establish a market-wide halt.

| Check on the 77 unquoted security-days | Result |
| --- | --- |
| Two alternate daily archives and FINRA | The only positive-volume ticker match is TCF on August 1, 2019. [Nasdaq identifies the new issue](https://www.nasdaqtrader.com/TraderNews.aspx?id=dtn2019-15). The former CHFC's trades cannot price the departing NYSE security. |
| 40 NYSE security-days | No fresh positive-volume listing or consolidated record in the [CTA checks](data/raw/cap_vacancy_cta.csv). Previous closes and when-issued lines are excluded. |
| 37 Nasdaq security-days | The [timeline](data/raw/cap_vacancy_suspensions.csv) pairs the [initial timing references](data/raw/cap_vacancy_nasdaq.csv) with 18 exchange alerts for 19 names. All eight explicit last trading dates agree. The [MSCC clearing memo](https://www.miaxglobal.com/sites/default/files/alert-files/MSCC_Merger_43134.pdf) records a pre-open merger. |

For LNCE, the [issuer filing](https://www.sec.gov/Archives/edgar/data/57528/000117494718000477/tv489462_8k.htm)
requests suspension after the March 26 close. The updated
[Nasdaq alert](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-52)
reports completion before that day's open and suspension effective
March 27. Neither date supplies a March 26 trade. Assuming LNCE had
qualified would alter 451 of 2,048 mid-cap draws but leave quotas,
large and small panels and the focal interaction unchanged.
[MBFI's notice](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-212)
gives an anticipated date. [ULTI requested a halt](https://www.sec.gov/Archives/edgar/data/1016125/000089968119000074/p19-0060_8k.htm)
before the May 3 open. These qualifications remain visible.

**Additional manual checks after the replay.** In the SEC submission
histories of the 22 NYSE issuers, 21 have a NYSE Form 25-NSE filing on
the first unquoted session. The exchange filed for GXP a day later. The exchange notice
gives the suspension date as June 5, 2018. A filing date alone cannot
settle timing or share class. For example, [legacy TCF](https://data.sec.gov/submissions/CIK0000814184.json)
has three filings on August 1, 2019. The following sources describe the
event for each security. None supplies an extra closing price.

- The eight NYSE notices give suspension dates that agree with the
  first unquoted dates for [BID](https://www.sec.gov/Archives/edgar/data/823094/000087666119001019/ruleprovisionnotice.htm),
  [EDR](https://www.sec.gov/Archives/edgar/data/876661/000087666118001017/ruleprovisionnotice.htm),
  [GXP](https://www.sec.gov/Archives/edgar/data/876661/000087666118000661/ruleprovisionnotice.htm),
  [HF](https://www.sec.gov/Archives/edgar/data/876661/000087666119000710/ruleprovisionnotice.htm),
  [NCI](https://www.sec.gov/Archives/edgar/data/1019737/000087666119001039/ruleprovisionnotice.htm),
  [NRE](https://www.sec.gov/Archives/edgar/data/876661/000087666119001009/ruleprovisionnotice.htm),
  [OA](https://www.sec.gov/Archives/edgar/data/866121/000087666118000683/ruleprovisionnotice.htm),
  [TVPT](https://www.sec.gov/Archives/edgar/data/876661/000087666119000517/ruleprovisionnotice.htm).
- Four issuer reports confirm a stop before the open for
  [CJ](https://www.sec.gov/Archives/edgar/data/1615817/000119312519280636/d827402d8k.htm),
  [CVG](https://www.sec.gov/Archives/edgar/data/1062047/000114036118040187/s002461x2_8k.htm),
  [RDC](https://www.sec.gov/Archives/edgar/data/85408/000114420419019311/tv518654_8k.htm),
  [VSM](https://www.sec.gov/Archives/edgar/data/1660690/000119312519263471/d814588d8k.htm).
- Five reports describe requested timing for
  [PAY](https://www.sec.gov/Archives/edgar/data/1312073/000119312518253049/d611857d8k.htm),
  [RTEC](https://www.sec.gov/Archives/edgar/data/1094392/000119312519275424/d788394d8k.htm),
  [SVU](https://www.sec.gov/Archives/edgar/data/95521/000110465918063194/a18-36878_128k.htm),
  [TCF](https://www.sec.gov/Archives/edgar/data/814184/000081418419000113/form8-kxmergerclose.htm),
  [WGL](https://www.sec.gov/Archives/edgar/data/1103601/000119312518216872/d458192d8k.htm).
  WGL requested a stop after the July 6 close. The next session was
  July 9. The former TCF also reports that its common shares ceased trading.
- The remaining five confirm merger or delisting steps for
  [CCC](https://www.sec.gov/Archives/edgar/data/812701/000119312518077676/d463605d8k.htm),
  [DCT](https://www.sec.gov/Archives/edgar/data/1170991/000119312518254519/d611997d8k.htm),
  [DST](https://www.sec.gov/Archives/edgar/data/714603/000114420418020618/tv491125_8-k.htm),
  [ESL](https://www.sec.gov/Archives/edgar/data/33619/000003361919000003/eslform8-kxmergerclosing.htm),
  [QCP](https://www.sec.gov/Archives/edgar/data/1677203/000110465918047710/a18-16302_98k.htm).
  We infer no exact halt time from these filings.

Fund-only discrepancies overlap deficits on just three common dates
when checked at the next decision after each snapshot. VAC, TREX,
BLMN and RLGY precede lagged eligibility. SHLM-CVR is a contingent
right. The filings documenting all five positions arrived later. No proxy
holding, suspended price or extra quote enters the historical run.

</details>

#### From membership to cross-sectional ranks

The focal statistic compares matched small and large panels. For each
panel, subtract its Q5 minus Q1 spread using the S&P 500 lookback from
the same spread using the SmallCap 600 lookback. Subtract the large
panel change from the small panel change. The score is known at close
`d`. Both rules use the same gross return from `d+1` through `d+6`.
Average across 2,048 paired draws and 172 decisions per year, then give
the two years equal weight.

A mid-cap vacancy can affect both panels. Each industry contributes the
minimum count across the three index tiers and three opening market-cap
bands, rounded down to an even number. Classification and size stay at
the opening snapshot. Only rated, observable names enter the match.
Of the 157 priority additions, 63 have an opening rating. On 11 dates,
one industry would add two places to **every** matched panel.

| Industry | Limiting stratum before the change | Quota | Dates | Members |
| --- | --- | ---: | ---: | --- |
| Semiconductors and equipment | MidCap 400, 11 → 12 | 10 → 12 | 6 | MSCC, IDTI, VSM |
| Equity REITs | Small size band, 27 → 28 | 26 → 28 | 4 | QCP |
| Software | Small size band, 7 → 8 | 6 → 8 | 1 | TYPE |

QCP belongs to the MidCap 400 but falls in the small opening size
band. Adding it would raise the mid-cap index count from 35 to 36.
The increase from 27 to 28 in the small size band is what changes
the common quota. On the three MSCC dates, both lookbacks equal
10 sessions, so even a larger quota cannot change the interaction.

Across 215,040 draws per tier on the 105 dates, 22,528 large, 60,364 mid
and 27,096 small panels change membership. Using the original-price
case (`marks`), apply the following checks in order.

| First applicable condition under the priority allocation | Dates | Vacancies |
| --- | ---: | ---: |
| No addition has a usable opening classification | 49 | 75 |
| The matched index panels still have identical members | 9 | 13 |
| Only the mid-cap draws change | 29 | 40 |
| The 500 and 600 lookbacks coincide, cancelling the contrast | 5 | 11 |
| **A focal panel changes and the lookbacks differ** | **13** | **18** |

Rank incumbents by descending score with ticker ties. An incumbent with
`j` observed names ahead can have `j` through `j+u` names ahead after
`u` entrants of unknown rank. Recompute each tail size as `floor(n/5)`.
A change is forced if the old rank or group is outside the attainable
set, possible if any position would change it. Count only names retained
in a given panel. Newly sampled incumbents with scores stay in the
ordering. Lost members count separately.

| Priority case, both signal paths | Retained observations | Rank must change | Rank can change | Tail status must change | Tail status can change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Index seats before outcome filtering | 314,686 | 0 | 96,886 | 0 | 628 |
| Matched S&P 500 | 93,028,352 | 6,484,564 | 6,484,564 | 36,266 | 36,266 |
| Matched MidCap 400 | 92,951,134 | 5,432,516 | 25,352,270 | 15,407 | 243,675 |
| Matched SmallCap 600 | 93,015,470 | 6,153,623 | 8,667,718 | 31,430 | 62,561 |
| **All matched** | **278,994,956** | **18,070,703** | **40,504,552** | **83,103** | **342,502** |

The matched counts repeat names across draws, dates and both paths.
The implied fractions are **6.48%–14.52%** for rank and **0.030%–0.123%**
for switching between Q5, the interior and Q1. Changes can be possible
individually without being jointly attainable. The S&P 500 has no
missing seats, yet wider quotas still move 36,266 of its retained
observations across a tail boundary.

#### How much of the estimate can change?

At the original weights, the 105 affected dates contribute +1.113152 bp
and the other 239 dates −0.033337 bp. Mid-only shortage days contribute
+2.308861 bp, small-only days −0.503754 bp and simultaneous days
−0.691955 bp. These subtotals describe where the observed signal falls.
A difference in returns between dates cannot identify what the missing
stocks would have earned.

For a direct comparison, put any additional names between the two
tails, keeping the selected lookbacks and random priorities fixed.
First resample at the old industry quotas. Then let the quotas change.
With the original closes the joint effect moves by **−0.002842 bp**
from changing members and a further **−0.000666 bp** from changing
quotas. Equivalently, the small panel changes by −0.013780 bp and the
large panel by −0.010272 bp. On October 7, 2019, VSM alone would move
the daily interaction by −7.857 bp, or −0.02284 bp at its joint weight.
Opposing changes across days and panels explain the small net effect.

| Original closes, bp | Observed | Fixed quotas, change | Recomputed quotas, additional change | Interior example | All subsets, claim | All subsets, free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 | +6.5461 | −0.0053 | +0.0414 | +6.5822 | +6.417 to +6.717 | +3.520 to +9.614 |
| 2019 | −4.3864 | −0.0004 | −0.0427 | −4.4296 | −5.087 to −3.378 | −20.087 to +11.628 |
| Joint | +1.0798 | −0.0028 | −0.0007 | +1.0763 | +0.665 to +1.670 | −8.284 to +10.621 |

The two ranges address the unknown ranks and returns. In the **claim**
case, use observable values of the delivered contract or traded security
on `d+1` and `d+6` for the 76 rated blocked observations. A claim value
does not show that a new trade could have been filled. In the **free**
case, let the missing return vary from −100% to +100%. Larger gains
are possible in reality. Neither exercise fills any of the nine missing
outcomes among existing members.

Only October 28, 2019 appears both among the 105 decision dates and
among the [nine missing outcomes](#closing-prices-and-independent-returns).
AMAG still occupied a seat that day. Its October 29 entry price is
missing. The two blocked members were RTEC and PNTG, offset by one
excess line. On October 31 and November 1, AMAG itself failed the
21-close rule with streaks of two and three. No symbol and decision
date is counted in both sets. Filling both kinds of gaps could change
the same matched draw, so the two sensitivity ranges cannot be added.
The [joint check](#vacant-seats-and-missing-returns-together) measures
the interaction by changing both inputs on that date.

Enumerate the subsets of blocked members separately on each date,
crossing pools on the five overlapping dates. Reapply the seat caps and
original priority order before matching. The counts below sum daily
options. They are neither independent observations nor a count of
entire two-year histories.

| Joint interaction under original closes | Daily options | Affected dates that can move it | Claim range, bp | Free range, bp |
| --- | ---: | ---: | ---: | ---: |
| First `k` by priority | 105 | 13 | +0.836 to +1.332 | −3.634 to +5.804 |
| Every way to fill exactly `k` holes | 136 | 17 | +0.737 to +1.453 | −7.692 to +9.863 |
| Admit all before reapplying caps | 105 | 19 | +0.787 to +1.622 | −8.162 to +10.573 |
| Every subset, including the empty set | 404 | 19 | +0.665 to +1.670 | −8.284 to +10.621 |

Admitting all displaces 24 actual incumbents. Across all subsets,
only 11 of the 19 sensitive dates widen further when labels become
free. A given stock and date share one return across both rules and
all 2,048 draws. For a fixed tail assignment the spread is linear in
the unknown returns, so their extrema occur at the corners. Unknown
ranks can vary by draw when the lookbacks differ, making these outer
bounds. Equal lookbacks cancel exactly.

**Which pool matters?** Filter the same 404 options by the pool of
the attempted admissions. Leave all other members and every date in
place. Each row below recomputes the **whole** joint estimate. This
breakdown uses the existing scenarios, with no additional hypothesis test.

| Pools with hypothetical additions in `marks` | Vacancies | Priority quota changes, days | Priority interior change, bp | All subsets, claim bp | All subsets, free bp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mid only | 127 | 10 | −0.003804 | +1.038 to +1.118 | +1.038 to +1.118 |
| Small only | 30 | 1 | +0.000530 | +0.707 to +1.632 | −8.242 to +10.584 |
| Both | 157 | 11 | −0.003508 | +0.665 to +1.670 | −8.284 to +10.621 |

Mid caps drive ten quota changes. Their own returns never enter
the small-minus-large interaction. Small-cap absences alone produce
**92.13% of the claim width and 99.58% of the free width**. These ratios
compare ranges, so they need not sum to one across pools. Repeating
the calculation on each of the ten price histories puts the small-only
ratios at 91.72%–92.14% for claims and 99.56%–99.58% for free returns.
Across all ten histories, mid-only admissions can move seven daily
estimates and small-only admissions can move 13. One date overlaps.

On August 1, 2018, admitting QCP expands the matched size from 216 to
218. Admitting ABAX alone changes 1,231 small panels at size 216.
The interior changes are +0.016931 bp and −0.002654 bp at joint weight.
Together they give +0.014043 bp. The difference of −0.000234 bp is the
only nonzero overlap in this decomposition across the five shared dates.

It is also possible to admit one blocked member at a time using the
same subset table. Of 157 allocated observations, 51 individually
change a matched draw, 11 change a quota and 16 can move the focal
interaction. Six more of the 24 unallocated observations can move it.
This is why the analysis keeps the entire ledger.

| One admission at a time in `marks` | Security-days | Change a matched draw | Change a quota | Can move the interaction |
| --- | ---: | ---: | ---: | ---: |
| Recent issues | 102 | 0 | 0 | 0 |
| Unquoted mid caps | 48 | 40 | 10 | 7 |
| Unquoted small caps | 29 | 17 | 1 | 13 |
| AMAG after the halt | 2 | 2 | 0 | 2 |
| **All candidates** | **181** | **59** | **11** | **22** |

The 22 individually influential observations span 17 dates. The other
two sensitive dates, September 27 and 30, 2019, require several admissions.
Reapplying the cap then removes EBS and changes 684 small-cap draws on
each day. Individual effects therefore cannot be summed. Neither MBFI
nor ULTI falls on any of the 19 sensitive dates.

The sign ambiguity survives a common ordering across draws. In the
priority example, move every unknown name from the bottom under the
500 rule to the top under the 600 rule wherever lookbacks differ.
A common return of −100% gives −3.5343 bp and +100% gives +5.7123 bp.
These are mathematical examples within the stated model. They do not
construct a coherent price history across overlapping dates.

**Which dates could flip the sign on their own?** Of the 157 holes,
only 25 fall on the 19 sensitive dates in `marks`. The 11 dates for
which free returns widen the range account for 99.61% of its total
width. Keep the other 343 dates unchanged. Substituting just one daily
estimate can turn the joint estimate negative on only two dates.

| 2019 decision and assumed admissions | Effect on matching | Joint bp at −100% | Return at zero joint effect | Joint bp with claim values |
| --- | --- | ---: | ---: | ---: |
| October 11, TYPE and NCI | Software quota 6 → 8, matched size 212 → 214 | −0.204 | −83.80% | +1.044 to +1.145 |
| November 1, CJ, AMAG and LTXB | EBS displaced, 1,646 of 2,048 small panels change | −0.213 | −83.85% | +1.009 to +1.166 |

The first two numeric columns use the same bottom-to-top ordering
above and a single return shared by the indicated entrants. The zero
crossings are specific to those examples. The last column lets the
ranks vary for the **same subsets** using each entrant's own valuation.

- Over October 14–21, both cash claims are flat, [TYPE at USD 19.85](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-198)
  and [NCI at USD 28](https://www.sec.gov/Archives/edgar/data/1019737/000087666119001039/ruleprovisionnotice.htm).
- Over November 4–11, the [shares delivered for CJ](https://boxoptions.com/assets/BOXOnnMemo204564.pdf)
  return +13.49%, AMAG trades down 1.18% and [LTXB's cash and shares](https://www.sec.gov/Archives/edgar/data/1068851/000119312519282223/d822606d8k.htm)
  return +0.75%. Only the November example admits more names than holes.

For Dolt closes the joint estimate of −2.0812 bp stays in a claim
range of −2.4950 to −1.4864 bp. For the adjusted Yahoo case, +1.1856 bp
stays in +0.7712 to +1.7762 bp. The all-subset claim ranges keep each
of the ten signs. The choice of price history still matters.

#### Can uncertainty make the joint test significant?

The endpoint ranges above measure missing information. Sampling
uncertainty is separate. The original 40-session joint bootstrap
interval for `marks` is −20.161 to +20.989 bp, with raw p = 0.92165.
For every admissible path, the original bootstrap's nonnegative weights
place each resampled mean between resampled daily lower and upper
limits. This also bounds both percentile endpoints.

| Block length | Largest upper bound on 2.5th percentile, bp | Smallest lower bound on 97.5th percentile, bp | Lowest raw p floor |
| --- | ---: | ---: | ---: |
| 20 | −10.251 | +9.051 | 0.15378 |
| **40** | **−9.202** | **+9.818** | **0.14913** |
| 60 | −10.339 | +10.579 | 0.16252 |

Each column takes the least favorable bound across all ten joint
comparisons with free returns and all subsets. Every resulting interval
includes zero. The raw two-sided p-value cannot reach 5%, even before
Holm correction. This result covers fixed lookbacks and the stated
returns, with the original nine missing outcomes left out. It makes
no claim about a different joint history that could change training.

<details>
<summary>How to bound the centered bootstrap tails</summary>

Use the same 99,999 paired circular draws per block. Draw separately
within each year, then average the two means. For observed mean
`m ∈ [L, H]` and draw `b ∈ [l, h]`, the original centered statistic
counts `|b − m| ≥ |m|`, allowing the original numerical tie tolerance.
A positive mean guarantees a tail whenever `h < 0` or `l > 2H`.
A negative mean guarantees one whenever `l > 0` or `h < 2L`.
A zero mean counts every draw. Take the smallest count over feasible
signs **after** summing over draws, then add one to both numerator
and denominator. Strict inequalities only omit possible ties.
For `marks` at 40 sessions this guarantees 15,251 tails and p ≥ 0.15252.
The table reports conservative lower bounds on the original p-values.

</details>

#### Withhold occupied seats and rerun training

As a separate check on observable data, remove the last `k` occupied
seats by the existing priority on each already short pool-day. Only the
eligibility mask changes. Quotes, exits, transaction costs and subsequent
price histories stay intact. This is an additional shortage concentrated
in six securities, led by BLKB (87 days) and FIVE (33). It cannot
recover the effect of the original absent names.

- In `marks`, the matched quotas stay unchanged. There are 19,861,313
  rank changes and 195,289 tail changes among 278,685,224 retained
  matched observations. The joint Rank IC interaction moves from
  −0.004162 to −0.004116.
- Holding lookbacks fixed, the spread interaction moves from +1.079815
  to **+1.190776 bp**. Replaying the affected training books changes
  57 candidate scores by more than 1e−14 across 2018 mid-cap folds
  13–32. All original choices survive. The refitted joint estimate
  is also +1.190776 bp, raw p = 0.91290 and Holm p = 1.
- Each price case keeps all 192 choices. Both original comparison
  families (54 and 36) are recomputed separately. Across the ten
  cases, two modes, two years and joint period, and three block lengths,
  none of the 16,200 paired rows crosses the 5% Holm threshold relative
  to its own prior result. Many comparisons share paths. The row count
  is a check on coverage.

**Why can scores change while the winners stay the same?** In the
original-price case, fold 17 has the largest change. The MidCap 400
20-session candidate falls from +17.5947% to +14.8022% net over its
40 training sessions. It still beats the next choice by 1,968.7 bp.
The closest race among the 20 affected folds is fold 23, where the
lead shrinks from 152.5 to 91.9 bp. Both folds keep the 20-session
lookback.

As a separate check in `marks`, truncate prices, membership changes
and exits at each of the 128 mid- and small-cap training cutoffs.
Rebuild eligibility and top-two targets from the information available
then. Run the original execution and settlement engine from each
year's cash start, reusing a path if the targets are identical.
All 768 training scores (three lags, with and without the extra shortage)
agree to within 9 × 10⁻¹⁶ in decimal return. All winners match.

The only changes in daily targets are 19 combinations of date and
lookback involving FIVE in June 2018. There are four at 5 sessions,
eight at 10 and seven at 20. These counts precede weekly execution.
Candidate portfolios retain positions across training windows, so
net returns can differ after the last target change.

The evaluation effect comes entirely from 11 small-cap decisions
in 2019. With the original closes, withholding EBS alone on six days
adds +0.041578 bp at the joint weight. Withholding EBS and FF together
on five days adds +0.069384 bp. There is no estimate of FF's effect
alone in this experiment. The same 11 dates account for the change
under all ten price histories.

<details>
<summary>Check the published counts and joint estimates without the market caches</summary>

The first example needs only the three small CSVs in the repository.
The 239 complete dates are invariant under every admission scenario.

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("artifacts")
ledger = pd.read_csv(root / "showcase_cap_vacancy_ledger.csv", parse_dates=["date"])
days = pd.read_csv(root / "showcase_cap_vacancy_days.csv", parse_dates=["date"]).set_index("date")
common = ledger.loc[ledger.common]
holes = common.groupby(["date", "pool"]).vacancies.first()
assert (len(common), len(holes), holes.sum(), len(days)) == (181, 110, 157, 105)
assert holes.groupby(level="date").sum().equals(days.vacancies)
assert common.loc[common.allocated].groupby("date").size().equals(days.vacancies)
assert days.index.is_unique and days.changed_quotas.sum() == 11
print(days.groupby("priority_channel").vacancies.agg(["size", "sum"]))

summary = pd.read_csv(root / "showcase_cap_vacancies.csv")
joint = summary.loc[summary.period.eq("joint")].set_index("case")
row = joint.loc["marks"]
np.testing.assert_allclose(days.observed_bp.sum() / 344, row.affected_bp, atol=1e-12, rtol=0)
delta = days.small_delta_bp - days.large_delta_bp
np.testing.assert_allclose(delta, days.membership_delta_bp + days.quota_delta_bp, atol=1e-10, rtol=0)
np.testing.assert_allclose(row.observed_bp + delta.sum() / 344, row.interior_bp, atol=1e-12, rtol=0)
for kind in ("claim", "free"):
    for end in ("low", "high"):
        field = f"{kind}_{end}_bp"
        combined = row.complete_bp + days["any_" + field].sum() / 344
        np.testing.assert_allclose(combined, row[field], atol=1e-12, rtol=0)
assert (joint.claim_low_bp * joint.claim_high_bp > 0).all()
assert joint.p_floor.min() == .14913 and not joint.formal_available.any()
width = (days.any_free_high_bp - days.any_free_low_bp) / 344
claim_width = (days.any_claim_high_bp - days.any_claim_low_bp) / 344
sensitive = width.gt(1e-12)
wider = (width - claim_width).gt(1e-12)
assert (sensitive.sum(), days.loc[sensitive, "vacancies"].sum(), wider.sum()) == (19, 25, 11)
print(width[wider].sum() / width.sum())
one_day_low = row.observed_bp + (days.any_free_low_bp - days.observed_bp) / 344
assert one_day_low[one_day_low < 0].index.strftime("%Y-%m-%d").tolist() == ["2019-10-11", "2019-11-01"]
extra_delta = (days.extra_bp - days.observed_bp) / 344
changed = extra_delta.abs().gt(1e-10)
assert changed.sum() == 11 and (days.index[changed].year == 2019).all()
np.testing.assert_allclose(row.observed_bp + extra_delta.sum(), row.extra_fixed_bp, atol=1e-12, rtol=0)
```

The next two examples also work offline. The [404-row view](artifacts/showcase_cap_vacancy_subsets.csv)
joins the original-price effects to each attempted subset on date and
layout, before applying any date weight. The empty string denotes an
empty set. Spread columns are decimal returns. The file omits the
separate extra-shortage experiment.

To isolate one pool, allow attempts only in that pool, keeping the
empty option on every affected date. The two-pool result recovers the
original all-subset bounds. The final line isolates the overlap.

```python
from pathlib import Path
import pandas as pd
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts")
ledger = pd.read_csv(root / "showcase_cap_vacancy_ledger.csv")
rows = read_csv_round_trip(root / "showcase_cap_vacancy_subsets.csv", na_filter=False)
base = rows.loc[rows.attempted.eq("")].set_index("date").interior
summary = read_csv_round_trip(root / "showcase_cap_vacancies.csv")
blocked = ledger.loc[ledger.common]
joint = summary.loc[summary.case.eq("marks") & summary.period.eq("joint")].iloc[0]
fields = {"claim_low": "min", "claim_high": "max", "free_low": "min", "free_high": "max"}
changes = {}
for pools in ({"sp400"}, {"sp600"}, {"sp400", "sp600"}):
    # Keep the empty set on every date, including dates with no shortage in these pools.
    names = blocked.loc[blocked.pool.isin(pools)]
    allowed = set(zip(names.date, names.symbol))
    keep = [all((d, s) in allowed for s in attempt.split(",") if s)
            for d, attempt in zip(rows.date, rows.attempted)]
    subset = rows.loc[keep]
    bounds = subset.groupby("date").agg(fields)
    assert bounds.index.equals(base.index)
    impact = bounds.sub(base, axis=0) * 1e4 / joint.dates
    chosen = names.loc[names.allocated].groupby("date").symbol.agg(set).to_dict()
    selected = [set(filter(None, attempt.split(","))) == chosen.get(d, set())
                for d, attempt in zip(subset.date, subset.attempted)]
    priority = subset.loc[selected].set_index("date").sort_index()
    assert priority.index.equals(base.index)
    key = "+".join(sorted(pools))
    changes[key] = (priority.interior - base) * 1e4 / joint.dates
    print(key, priority.changed_quotas.sum(), changes[key].sum(), joint.observed_bp + impact.sum())
overlap = changes["sp400+sp600"] - changes["sp400"] - changes["sp600"]
print(overlap[overlap.abs() > 1e-10])
```

The one-member comparisons use existing options with a single attempted
admission. Every delta below is in joint bp after the date weight. A
zero means no direct effect at the fixed choices under that scenario.

```python
from pathlib import Path
import pandas as pd
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts")
ledger = pd.read_csv(root / "showcase_cap_vacancy_ledger.csv")
rows = read_csv_round_trip(root / "showcase_cap_vacancy_subsets.csv", na_filter=False)
base = rows.loc[rows.attempted.eq("")].set_index("date").interior
summary = read_csv_round_trip(root / "showcase_cap_vacancies.csv")
alone = rows.loc[rows.attempted.str.fullmatch("[^,]+")]
assert alone.displaced.eq("").all() and alone.attempted.eq(alone.added).all()
one = ledger.loc[ledger.common].merge(
    alone.rename(columns={"attempted": "symbol"}), on=["date", "symbol"], validate="one_to_one"
)
one["draw_change"] = one[["index_large_changed", "index_mid_changed", "index_small_changed"]].gt(0).any(axis=1)
for col in ["interior", "claim_low", "claim_high", "free_low", "free_high"]:
    one[col + "_joint_delta_bp"] = (one[col] - one.date.map(base)) * 1e4 / 344
one["can_move"] = one[["free_low_joint_delta_bp", "free_high_joint_delta_bp"]].abs().max(axis=1).gt(1e-10)
assert len(one) == 181 and one.allocated.sum() == 157
assert one.can_move.sum() == 22 and one.loc[one.can_move, "date"].nunique() == 17
assert one.loc[one.allocated, "can_move"].sum() == 16
print(one.groupby(["allocated", "reason"])[["draw_change", "changed_quotas", "can_move"]].sum())

# Keep every other date unchanged and move new names from Q1 to Q5.
examples = rows.loc[rows.attempted.isin(["TYPE,NCI", "CJ,AMAG,LTXB"])].copy()
observed = summary.loc[summary.case.eq("marks") & summary.period.eq("joint"), "observed_bp"].item()
for col in ("bottom_to_top_negative", "bottom_to_top_positive", "claim_low", "claim_high"):
    examples[col] = observed + (examples[col] - examples.date.map(base)) * 1e4 / 344
lo, hi = examples.bottom_to_top_negative, examples.bottom_to_top_positive
assert len(examples) == 2 and (lo < 0).all() and (examples.claim_low > 0).all()
examples["zero_return"] = -(lo + hi) / (hi - lo)
print(examples[["date", "attempted", "zero_return", "claim_low", "claim_high"]])
```

After the [full replay](README.md#attribute-historical-seat-shortfalls),
verify the 404 rows against the original options and effects. The
remainder of this example checks the underlying rank and inference tables.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_vacancies")
options = pd.read_csv(root / "options.csv", na_filter=False)
effects = read_csv_round_trip(root / "effects.csv")
subsets = options.loc[~options.extra].drop(columns="extra").merge(
    effects.loc[effects.case.eq("marks")], on=["date", "layout"], how="left", validate="many_to_one"
)
subsets = subsets[["date", "case", *[c for c in subsets if c not in ("date", "case")]]]
assert len(subsets) == 404 and not subsets.isna().any().any()
published = read_csv_round_trip("artifacts/showcase_cap_vacancy_subsets.csv", na_filter=False)
pd.testing.assert_frame_equal(subsets, published, check_exact=True)

ranks = pd.read_csv(root / "ranks.csv")
example = ranks.loc[ranks.case.eq("marks") & ranks.scenario.eq("priority")]
fields = ["retained", "rank_forced", "rank_possible", "tail_forced", "tail_possible"]
print(example.groupby(["layer", "pool"])[fields].sum())
tests = pd.read_csv(root / "stress_tests.csv")
assert len(tests) == 16200 and tests.holm.le(.05).equals(tests.holm_prior.le(.05))
choices = pd.read_csv(root / "stress_choices.csv")
changes = np.column_stack([
    (choices[f"return_{n}"] - choices[f"stress_{n}"]).abs() > 1e-14 for n in (5, 10, 20)
])
assert not choices.changed.any()
print(choices.loc[changes.any(axis=1)].groupby(["case", "year", "pool"]).fold_index.agg(["min", "max", "size"]))
affected = choices.loc[changes.any(axis=1) & choices.case.eq("marks")].set_index("fold_index")
assert affected.pool.eq("sp400").all() and affected.year.eq(2018).all()
for prefix in ("return", "stress"):
    scores = np.sort(affected[[f"{prefix}_{n}" for n in (5, 10, 20)]].to_numpy(), axis=1)
    margins = pd.Series((scores[:, -1] - scores[:, -2]) * 1e4, index=affected.index)
    print(prefix, margins.idxmin(), margins.min(), margins.loc[17])
removed = pd.read_csv(root / "removed.csv").groupby("date").symbol.agg(",".join)
dates = read_csv_round_trip(root / "days.csv").set_index("date")
delta = (dates.extra_bp - dates.observed_bp) / 344
print(delta[delta.abs() > 1e-10].groupby(removed).agg(["size", "sum"]))
bounds = pd.read_csv(root / "bounds.csv")
broad = bounds.loc[bounds.period.eq("joint") & bounds.scenario.eq("any") & bounds["values"].eq("free")]
print(broad.groupby("block").agg({"max_lower_bp": "max", "min_upper_bp": "min", "p_floor": "min"}))
```

</details>

### Vacant seats and missing returns together

**The interaction between the two gaps is small enough to leave the
replication decision unchanged.** With observed values for hypothetical
additions, all ten price histories still give a positive interaction
between size and parameter selection in 2018 and a negative one in
2019. Under the wider return assumptions
either sign is possible jointly. Even then, the original two-sided test
cannot reject at 5% for any of the ten histories.

[Run the study](README.md#cross-vacant-seats-with-missing-returns) ·
[Rules](configs/studies/cap_joint_gaps.toml) ·
[Estimates](artifacts/showcase_cap_joint_gaps.csv) ·
[Dates](artifacts/showcase_cap_joint_days.csv) ·
[Incumbents](artifacts/showcase_cap_joint_endpoints.csv) ·
[Shared day](artifacts/showcase_cap_joint_overlap.csv)

![Joint estimates under four missing-data treatments and the interaction contributed by the one overlapping date](artifacts/showcase_cap_joint_gaps.png)

#### What stays fixed

This is a retrospective check. The [single-gap results](#historical-seat-shortfalls)
and identities on the shared date were known when the
[comparison was locked](configs/studies/cap_joint_gaps.lock.json).
The [output hashes](configs/studies/cap_joint_gaps_reference.json)
were recorded separately after the run.

For each price history, keep the actual 32 training choices per
pool-year. Compare the five-session Q5 minus Q1 spread using the
600 lookback against that using the 500 lookback, then subtract
the large-panel change from the small-panel change. The signal uses
information through close `d` and the gross return spans `d+1` to
`d+6`. Both years have 172 common decisions and equal weight. The
2025 discovery period stays outside this estimate.

The 157 vacant seat-days affect 105 dates. The nine remaining
[unpriced outcomes](#closing-prices-and-independent-returns) affect nine
dates. In all 344 decisions there are **104 vacancy-only, eight
outcome-only, one shared and 231 unaffected dates**. The shared
decision has weight 1/344. The two types of gaps never describe the
same security on the same decision.

| Cell | Admission before matching | Incumbents with missing returns | Original closes, joint bp |
| --- | --- | --- | ---: |
| Observed | Actual seats | Excluded from evaluation match | +1.079815 |
| Vacancies | Vary blocked candidates | Excluded from evaluation match | +0.665385 to +1.669675 |
| Endpoints | Actual seats | Retain known scores | +0.595123 to +1.550868 |
| Combined | Vary blocked candidates | Retain known scores if still seated | **+0.180991 to +2.142004** |

The table uses the 404 daily admission subsets, including the empty
set. Reapply the original cap and ticker priority **before** deciding
which endpoints to include. An incumbent excluded from matching still
uses a seat. An incumbent displaced by the cap cannot return through
the endpoint check. Use opening classifications, the same six-way even
industry quotas and the same 2,048 priority draws. Compute both tails
at the new width in every draw.

For the nine incumbents, each unknown simple return varies from −100%
to +100% with a known score. For blocked additions with an unknown
score, **claim** uses the observed value of the traded security or
delivered contract at both endpoints. **Free** lets these returns
vary from −100% to +100% too. No hypothetical observation, zero-volume
reference or new trade enters the historical books. The three SPN
marks still apply only to the original evaluation labels.

#### Where the gaps interact

On **October 28, 2019**, AMAG has a momentum score but lacks the next
session's entry price. The SmallCap 600 has one vacancy and two blocked
candidates. PNTG lacks an opening classification. RTEC has one and
its delivered position changes by +0.8339% over the evaluation span
under the original prices. Admitting both displaces EBS by the original
priority order. EBS and AMAG share the biotechnology industry.

| Assumed admissions | Displaced | Small draws with AMAG | With RTEC | With both | Paired effect on joint estimate, claim bp |
| --- | --- | ---: | ---: | ---: | ---: |
| None | — | 712 | 0 | 0 | 0 |
| PNTG (original priority) | — | 712 | 0 | 0 | 0 |
| RTEC | — | 712 | 1,158 | 377 | −0.008110 to +0.009003 |
| PNTG and RTEC | EBS | 771 | 1,158 | 405 | −0.008118 to +0.010485 |

The industry quotas and 214-stock matched width stay fixed in these
four comparisons. AMAG's own signed return weight cancels on the
shared day, even after reranking. Its presence still changes which
incumbents reach the tails. With no vacancy admissions, restoring
AMAG changes the two-year estimate by −0.002251 bp on that date.

Only **October 21, 2019, AMAG** has a nonzero direct return weight among
the nine original missing observations. Its unknown return and the
change in other stocks' contributions enter separately. With actual
seats and original closes, the change from restoring one observation
is `(known_daily − conditional_daily + daily_coefficient × return) × 10,000 / 344`
in joint bp. The six GNCMA observations have no matched slots.

| Missing observation | Change from other stocks, bp | Unknown return contribution, bp |
| --- | ---: | ---: |
| GNCMA, six dates in March 2018 | 0 | 0 |
| AMAG, October 21, 2019 | −0.012506 | ±0.477872 |
| AMAG, October 28, 2019 | −0.002251 | 0 |
| DF, November 4, 2019 | +0.007938 | 0 |

#### Measure the interaction with paired scenarios

For a fixed price history, admission subset, scores and returns, compute

```text
gap interaction = (combined − endpoints) − (vacancies − observed)
```

The two vacancy cells use the same proposed admissions and the same
entrant score for a given lookback and draw. A security's return on a
decision date is shared across cells, rules and draws. On dates with
only one kind of gap the two differences cancel. Reuse the verified
single-gap results on those dates and rematch all four cells directly
on the shared day.

For each lookback, sweep RTEC past the marginal stocks in both vacancy
cells, including exact score ties resolved by ticker. Each time it enters
a tail, that tail loses its nearest incumbent at the cutoff. Conditional
on the ranks, each contrast is affine in the two unknown returns, so
checking the corners suffices. The [paired calculation](src/alphaforge/analytics/joint_gaps.py)
takes the difference within each placement before optimizing it.

| Original closes, joint bp | Claim | Free |
| --- | ---: | ---: |
| Both gaps, all subsets | +0.180991 to +2.142004 | −8.767327 to +11.093309 |
| Gap interaction, score can vary by draw | −0.008118 to +0.010485 | −0.126991 to +0.129410 |
| Gap interaction, one score per lookback across draws | −0.000353 to +0.002175 | −0.013765 to +0.015921 |
| Combined lower endpoint minus additive approximation | +0.000297 | +0.000887 |
| Combined upper endpoint minus additive approximation | +0.001276 | +0.001072 |

The last two rows answer a different question. Adding the two
separately optimized changes to the original estimate gives a claim
range of +0.180694 to +2.140728 bp. The actual paired contrast can
have either sign, even though that shortcut understates both endpoints.

The main limits let an unknown score vary by draw, as in the vacancy
study. The common-score check tightens only the shared day's paired
contrast. The wider sign ambiguity also has concrete examples. Use
the original priority admissions and move each unknown name from
the 500 path's bottom tail to the 600 path's top tail when the
lookbacks differ. Setting all unknown returns to −100% gives
−4.019018 bp, and +100% gives +6.183374 bp. Each ordering is shared
across draws. The return boxes allow different decision dates to vary
independently, even if two labels touch the same missing market price.
They need not describe a single attainable price history. A real gain
can exceed the assumed cap.

#### Does the replication decision change?

| Prices and period | Observed, bp | Both gaps under claim, bp | Both gaps under free, bp |
| --- | ---: | ---: | ---: |
| Original, 2018 | +6.546 | +6.417 to +6.717 | +3.520 to +9.614 |
| Original, 2019 | −4.386 | −6.055 to −2.433 | −21.055 to +12.572 |
| Original, joint | +1.080 | +0.181 to +2.142 | −8.767 to +11.093 |
| Dolt closes, joint | −2.081 | −2.981 to −1.013 | −11.930 to +7.939 |
| Yahoo adjusted, joint | +1.186 | +0.285 to +2.250 | −8.664 to +11.201 |

Each of the ten histories keeps its own joint sign under claim. The
histories disagree on that sign. The price source still matters.

The [original paired bootstrap](#can-uncertainty-make-the-joint-test-significant)
uses 99,999 circular draws per block, with separate yearly streams
combined at equal weight. The table gives the least favorable limits
across all ten joint estimates under free returns and all subsets.
The first column of bounds is an upper bound on the lower 95% interval
endpoint. The second is a lower bound on the upper endpoint.

| Block length | Largest lower-end bound, bp | Smallest upper-end bound, bp | Minimum raw p floor |
| --- | ---: | ---: | ---: |
| 20 | −9.668 | +8.882 | 0.14345 |
| **40** | **−8.616** | **+9.727** | **0.13647** |
| 60 | −9.665 | +10.519 | 0.14888 |

Every admissible 95% interval covers zero. In the 40-session test,
allowing for the nine missing returns as well as vacancies lowers
the minimum raw p-value bound across the ten histories from
[0.14913](artifacts/showcase_cap_vacancies.csv) to
[0.13647](artifacts/showcase_cap_joint_gaps.csv) under free returns.
The change measures how much the guarantee weakens. The true p-value
for a completed history remains unknown.

For the original prices the 40-session raw p-value is at least
0.13993 under free returns and 0.77769 under claim. A raw p-value
above 5% cannot pass the original
54-test Holm correction. The calculation gives a bound for the focal
test, without assigning a new adjusted p-value to an unknown history.
The original full-seat and outcome requirements still fail. The
conditional comparisons provide no evidence of stable replication.

Directly averaging the matched tails at five test returns per missing
observation reproduced all 90 price and date combinations to within
2 × 10⁻¹⁶ in decimal returns. Direct rank insertion on the shared
date agreed with all 960 cutoff bounds
to within 3 × 10⁻¹⁶ in decimal returns. Counting each date's
appearances in the resampled blocks reproduced all 720 tail counts
and p-value floors. The largest interval endpoint difference was
below 5 × 10⁻¹⁴ bp.

<details>
<summary>Reproduce the daily accounting, paired interaction and bootstrap bounds</summary>

Run the first two examples from the repository root using the installed
package and published tables. The daily CSV stores returns as decimals.
Convert to basis points once after aggregation.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip as read

root = Path("artifacts")
days = read(root / "showcase_cap_joint_days.csv", parse_dates=["decision_date"])
shared = read(root / "showcase_cap_joint_overlap.csv", na_filter=False)
shared = shared.loc[shared.case.eq("marks")]
short = days.vacancies.gt(0)
assert days.decision_date.is_unique and len(days) == 344
assert (days.vacancies.sum(), short.sum(), days.missing.sum()) == (157, 105, 9)
assert (short | days.missing).sum() == 113
assert days.loc[short & days.missing, "decision_date"].dt.strftime("%Y-%m-%d").tolist() == ["2019-10-28"]

labels = read(root / "showcase_cap_joint_endpoints.csv")
labels = labels.loc[labels.case.eq("marks")]
known = (labels.known_daily - labels.conditional_daily) * 1e4 / len(days)
radius = labels.daily_coefficient.abs() * 1e4 / len(days)
assert len(labels) == 9 and radius.gt(0).sum() == 1
for side, sign in (("low", -1), ("high", 1)):
    estimate = days.interaction.mean() * 1e4 + (known + sign * radius).sum()
    np.testing.assert_allclose(estimate, days["endpoint_" + side].mean() * 1e4, rtol=0, atol=1e-12)

for scale, rows in shared.groupby("values"):
    assert set(rows.option) == {0, 1, 2, 3}
    for side, op in (("low", "min"), ("high", "max")):
        seats = days[f"vacancy_any_{scale}_{side}"]
        labels = days["endpoint_" + side]
        both = days[f"combined_any_{scale}_{side}"]
        np.testing.assert_array_equal(both[~days.missing], seats[~days.missing])
        np.testing.assert_array_equal(both[~short], labels[~short])
        assert both[short & days.missing].item() == rows["combined_" + side].agg(op)
        additive = seats + labels - days.interaction
        print(scale, side, "joint bp", both.mean() * 1e4, "endpoint error bp", (both - additive).mean() * 1e4)
    for column in ("cross", "cross_shared"):
        pair = np.array([rows[column + "_low"].min(), rows[column + "_high"].max()])
        print(scale, column, pair * 1e4 / len(days))
```

This second example reproduces all 18 bounds for the original prices
and all subsets, including the 40-session count of 13,992 guaranteed
tails under free returns.

```python
from alphaforge.common.csv_io import read_csv_round_trip as read
from scripts import study_cap_joint_gaps as study

study.protocol()
plan = study.parent.load_plan()
daily = read("artifacts/showcase_cap_joint_days.csv", parse_dates=["decision_date"])
limits = {"scenarios": ["any"], "values": ["claim", "free"]}
bounds = study.summary.inference_bounds(plan, daily, limits)
assert len(bounds) == 18
assert bounds.max_lower_bp.lt(0).all() and bounds.min_upper_bp.gt(0).all()
print(bounds.loc[bounds.period.eq("joint"), ["block", "values", "certain_tails", "p_floor"]])
```

After a [full replay](README.md#cross-vacant-seats-with-missing-returns),
check every price case, annual and joint period, admission policy,
payoff assumption and block length. The 720 rows share observations.

```python
from alphaforge.common.csv_io import read_csv_round_trip as read

bounds = read("artifacts/cap_joint_gaps/bounds.csv")
assert len(bounds) == 720
assert bounds.p_floor.gt(.05).all()
assert bounds.max_lower_bp.lt(0).all() and bounds.min_upper_bp.gt(0).all()
joint = bounds.loc[bounds.period.eq("joint") & bounds.scenario.eq("any") & bounds["values"].eq("free")]
print(joint.groupby("block").agg({"max_lower_bp": "max", "min_upper_bp": "min", "p_floor": "min"}))
```

</details>

### Walk-forward performance against SPY

The [benchmark example](README.md#compare-walk-forward-results-with-a-benchmark)
uses the same ten test folds. The strategy and SPY both start at 1.0 before
the February 5, 2026 return and end on May 1. SPY falls 1.25% on the first
test date while the portfolio is still in cash. That first return is included.

| Metric | 60 test days |
| --- | ---: |
| Ending strategy net NAV | 0.989417 |
| Ending SPY NAV | 1.050219 |
| Strategy net return | −1.06% |
| SPY return | +5.02% |
| Cumulative excess return | −5.79% |
| Maximum relative drawdown | −11.55% |
| Paired daily returns | 60 |
| Annualized tracking error | 21.25% |
| Annualized information ratio | −1.15 |

![Net NAV versus SPY, cumulative excess return, relative drawdown, turnover and costs across 60 test days](artifacts/showcase_walk_forward_spy.png)

The net NAV ratio ended at `0.989417 / 1.050219 ≈ 0.942105`. Its highest
value was 1.054347 on March 30 in fold 7. It fell to 0.932559 on April 30
in fold 10, a decline of 11.55%. The worst drawdown measured within a single
fold was 6.39% in fold 8. Resetting the peak at each split would hide part
of the decline.

The mean daily net return minus SPY was **−9.71 bp**, with a sample standard
deviation of **1.3384%**. Across all 60 paired returns, the annualized
information ratio was **−1.15**. Averaging the ten six-day ratios would
give **+0.34**. Each fold divides by a different estimate of volatility,
so averaging ratios can reverse the conclusion. These short windows are
useful for checking the calculation and give little evidence of persistence.

Run the [SPY commands](README.md#compare-walk-forward-results-with-a-benchmark)
from the repository root, then check the NAV ratio and the daily return spread.

```python
import json
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
daily = read_csv_round_trip(root / "oos_daily.csv")
ratio = daily["net_nav"] / daily["benchmark_nav"]
drawdown = ratio / ratio.cummax().clip(lower=1.0) - 1.0
np.testing.assert_allclose(daily["excess_cumulative_return"], ratio - 1.0, atol=1e-12)
np.testing.assert_allclose(daily["relative_drawdown"], drawdown, atol=1e-12)

summary = json.loads((root / "metadata.json").read_text())["overall_summary"]
active = daily["net_return"] - daily["benchmark_return"]
assert np.isfinite(active).all() and len(active) == summary["active_observations"] == 60
sigma = active.std(ddof=1)
np.testing.assert_allclose(summary["tracking_error"], sigma * np.sqrt(252))
np.testing.assert_allclose(summary["information_ratio"], active.mean() / sigma * np.sqrt(252))
folds = read_csv_round_trip(root / "results.csv")
print(round(summary["information_ratio"], 2), round(folds["test_information_ratio"].mean(), 2))
# -1.15 0.34
```

#### Reading the fold table

The [Performance by fold table](README.md#compare-performance-by-fold) in
`artifacts/example_walk_forward_spy/index.html` shows where the strategy lost
ground. These three consecutive windows each contain six trading days in 2026.

| Fold | Test dates | Lookback | Net return | SPY | Excess | Turnover | Cost (bp) | Ann. TE | Ann. IR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | Mar 30 – Apr 7 | 10 | −0.68% | +3.96% | −4.47% | 96.84% | 2.91 | 25.99% | −7.39 |
| 8 | Apr 8 – Apr 15 | 10 | +0.62% | +6.18% | −5.24% | 103.16% | 3.09 | 26.11% | −8.67 |
| 9 | Apr 16 – Apr 23 | 5 | +1.48% | +1.22% | +0.26% | 0.00% | 0.00 | 15.16% | 0.85 |

Fold 8 had the lowest cumulative excess return of all ten windows. The
portfolio gained 0.62% after costs, while SPY gained 6.18%. Comparing their
growth factors gives `1.006182 / 1.061770 − 1 ≈ −5.24%`. Fold 8 retained the
previous lookback and traded over 100% of portfolio value. Fold 9 changed
the lookback and recorded no trades. The diamond tracks the training
decision. Check executed weights before attributing costs to a switch.

To verify the rows, group the saved daily returns and charges by window.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
daily = read_csv_round_trip(root / "oos_daily.csv")
folds = read_csv_round_trip(root / "results.csv").set_index("fold_index")
growth = (1 + daily[["net_return", "benchmark_return"]]).groupby(daily["fold_index"]).prod()
excess = growth["net_return"] / growth["benchmark_return"] - 1
charges = daily.groupby("fold_index")[["turnover", "transaction_cost"]].sum()
assert excess.index.equals(folds.index) and excess.idxmin() == 8
np.testing.assert_allclose(excess, folds["test_excess_cumulative_return"], atol=1e-12)
np.testing.assert_allclose(charges["turnover"], folds["test_total_turnover"], atol=1e-12)
np.testing.assert_allclose(charges["transaction_cost"], folds["test_transaction_cost"], atol=1e-12)
```

#### Parameter stability across test windows

The [parameter stability tables](README.md#check-parameter-stability) show
how often each lookback won the 40-day training window and what it earned
when held fixed for all ten 6-day test windows. The three rows use the same
60 test dates and execution settings as the switching portfolio.

| lookback | Selected | Scored | Avg. rank | Train (bp/day) | Test (bp/day) | Gap (bp/day) | Fixed return |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 4/10 (40.0%) | 10/10 | 1.80 | +9.66 | +0.54 | −9.12 | +0.29% |
| 10 | 2/10 (20.0%) | 10/10 | 2.40 | +3.13 | −3.25 | −6.38 | −1.94% |
| 20 | 4/10 (40.0%) | 10/10 | 1.80 | +11.23 | +1.02 | −10.21 | +0.60% |

The winners averaged **+13.92 bp/day** in training. The portfolio that
followed those decisions earned **−1.75 bp/day** on average in testing.
The gap averaged **−15.66 bp/day** before display rounding. The test rate
fell below the training rate in six windows. Adjacent training samples
share 34 days, so the ten comparisons provide limited independent evidence.
Picking a new lookback from these results would require a fresh holdout.

**Fold 3 explains why the two paths can differ.** On February 23 the
training winner changed from 5 to 20. On February 24 the switching
portfolio still held 48.34% in MSFT, with a target of zero. It made no
trades until March 2. Over the six days ending March 3, it turned over
64.91% and earned **+1.99%**. The portfolio that had used 20 throughout
started the window with no MSFT, turned over 3.30% and earned **−0.07%**.
To reproduce the switching portfolio's **−1.06%** total, compound its own
returns in the bottom row of the matrix. The check marks identify training
decisions.

To check the inherited weights, run a single candidate in a separate
directory. Compare `starting_weight` and `delayed_target_weight` for MSFT
on 2026-02-24 in the two `oos_positions.csv` files.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/alpha_vantage_us_equities_example.toml \
  --parameter lookback --values 20 --train-periods 40 --test-periods 6 \
  --selection-metric cumulative_return --artifact-dir artifacts/example_walk_forward_spy_fixed20
```

The following check uses the two new CSVs and the original fold results.
It converts each window to an equivalent geometric daily rate before
averaging the gaps, and compounds only non-overlapping test windows.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
rows = read_csv_round_trip(root / "candidate_folds.csv", keep_default_na=False, na_values=[""])
summary = read_csv_round_trip(root / "parameter_stability.csv").set_index("parameter_value")
folds = read_csv_round_trip(root / "results.csv").set_index("fold_index")
by_value = rows["parameter_value"]
train = (1 + rows["train_cumulative_return"]) ** (1 / 40) - 1
fixed = (1 + rows["fixed_test_cumulative_return"]) ** (1 / 6) - 1
frequency = rows["selected"].groupby(by_value).mean()
gap = (fixed - train).groupby(by_value).mean()
growth = (1 + rows["fixed_test_cumulative_return"]).groupby(by_value).prod()
np.testing.assert_allclose(frequency, summary["selection_frequency"])
np.testing.assert_allclose(gap, summary["mean_daily_return_gap"], atol=1e-12)
np.testing.assert_allclose(growth - 1, summary["fixed_oos_cumulative_return"], atol=1e-12)

winners = rows.loc[rows["selected"]].set_index("fold_index")
assert winners.index.equals(folds.index)
np.testing.assert_array_equal(winners["parameter_value"], folds["selected_parameter_value"])
realized = (1 + folds["test_cumulative_return"]) ** (1 / 6) - 1
diff = realized - winners["train_daily_return"]
np.testing.assert_allclose(diff, winners["realized_daily_return_gap"], atol=1e-12)
print(round(diff.mean() * 10_000, 2), int((diff < 0).sum()))
# -15.66 6
```

#### Symbol contributions across test windows

The [symbol tables](README.md#trace-returns-to-symbols) explain the portfolio's
**−1.06% net return** over the same 60 test days. The numbers below are
basis points of starting portfolio value. The sample held long positions
and paid no borrow fees. Each cell is rounded after aggregation.

| Symbol | Gross (bp) | Trading (bp) | Borrow (bp) | Net (bp) |
| --- | ---: | ---: | ---: | ---: |
| NVDA | +177.39 | 1.43 | 0.00 | +175.96 |
| AAPL | +125.87 | 7.30 | 0.00 | +118.58 |
| XOM | +68.17 | 3.06 | 0.00 | +65.11 |
| MSFT | −459.82 | 5.67 | 0.00 | −465.49 |
| **Portfolio** | **−88.38** | **17.45** | **0.00** | **−105.83** |

MSFT contributed the largest loss over all ten windows. In fold 8 it
contributed zero. Select **8** in the performance table to see AAPL
(+246.54 bp), NVDA (+194.12 bp) and XOM (−378.84 bp) combine for **+61.82 bp**
of that window's starting NAV. To include this window in the all-days
total, multiply by its opening NAV ratio of 0.960285.

The daily trading fee rates sum to **18.00 bp**. Their value against initial
capital is **17.45 bp** because the portfolio's value changed between trades.
Gross contribution uses the same realized capital base. The zero-fee
scenario below compounds on its own capital base.

After running the [SPY example](README.md#compare-walk-forward-results-with-a-benchmark),
use the prior close's NAV to check both the window totals and the full period.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
rows = read_csv_round_trip(
    root / "oos_attribution.csv", dtype={"symbol": "string"}, keep_default_na=False,
)
daily = read_csv_round_trip(root / "oos_daily.csv")
folds = read_csv_round_trip(root / "results.csv").set_index("fold_index")
net = rows.groupby("fold_index")["net_return_contribution"].sum()
np.testing.assert_allclose(net, folds["test_cumulative_return"], atol=1e-12)

prior_nav = daily["net_nav"].shift(fill_value=1.0)  # SPY example starts at 1.
opening = prior_nav.groupby(daily["fold_index"]).first()
np.testing.assert_allclose(rows["fold_start_growth"], rows["fold_index"].map(opening))
linked = rows["net_return_contribution"] * rows["fold_start_growth"]
by_symbol = linked.groupby(rows["symbol"]).sum()
np.testing.assert_allclose(by_symbol.sum(), daily["net_nav"].iloc[-1] - 1, atol=1e-12)
fees = rows["trading_cost_contribution"] * rows["fold_start_growth"]
np.testing.assert_allclose(fees.sum(), (daily["trading_cost"] * prior_nav).sum(), atol=1e-12)
print(round(daily["trading_cost"].sum() * 10_000, 2), round(fees.sum() * 10_000, 2))
# 18.0 17.45
```

#### Cost sensitivity on the fixed path

The [cost table](README.md#stress-trading-and-borrow-costs) reprices the
same 60 test days across ten windows. The strategy lost **0.88% even with
all fees removed**. Fees explain part of the loss. The remaining loss
comes from the returns on the positions held.

| Scenario | Net return | Change (bp) | Sharpe (ann.) | Max drawdown | Cost (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | −1.06% | 0.00 | −0.14 | −7.60% | 18.00 |
| No costs | −0.88% | +17.84 | −0.10 | −7.48% | 0.00 |
| Half costs | −0.97% | +8.92 | −0.12 | −7.54% | 9.00 |
| Double costs | −1.24% | −17.81 | −0.18 | −7.72% | 36.00 |
| Commission +1 bp | −1.12% | −5.94 | −0.16 | −7.64% | 24.00 |
| Slippage +5 bp | −1.36% | −29.67 | −0.21 | −7.80% | 48.00 |
| Borrow +100 bp/yr | −1.06% | 0.00 | −0.14 | −7.60% | 18.00 |
| Combined increases | −1.41% | −35.59 | −0.22 | −7.84% | 54.00 |

Executed turnover summed to 600%. Adding 6 bp per unit traded increased
the fee sum by 36 bp. The annual borrow increase had no effect because
the portfolio held no shorts. The combined scenario reduced compounded
return by 35.59 bp. Changes use unrounded returns.

Three numbers describe the baseline fees. **18.00 bp** sums daily fee
rates. **17.45 bp** measures fees paid as a fraction of starting NAV.
**17.84 bp** measures the return recovered by removing fees and letting
each saving earn subsequent returns. The drawdowns here use the strategy's
own NAV. The relative drawdown above uses the strategy-to-SPY NAV ratio.

To reproduce the comparison, run the [SPY example](README.md#compare-walk-forward-results-with-a-benchmark)
and check the daily ledger against the exported scenarios.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
daily = read_csv_round_trip(root / "oos_daily.csv")
costs = read_csv_round_trip(root / "oos_cost_sensitivity.csv").set_index("scenario")
baseline = (1 + daily["net_return"]).prod() - 1
for name, row in costs.iterrows():
    fees = row["cost_multiplier"] * daily["transaction_cost"]
    fees += daily["turnover"] * (row["commission_add_bps"] + row["slippage_add_bps"]) / 10_000
    fees += daily["short_exposure"] * row["annual_borrow_add_bps"] / 10_000 / 252
    net = daily["gross_return"] - fees
    nav = (1 + net).cumprod()
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    expected = [
        fees.sum(), nav.iloc[-1] - 1, nav.iloc[-1] - 1 - baseline,
        net.mean() / net.std(ddof=1) * np.sqrt(252), drawdown.min(),
    ]
    fields = ["total_transaction_cost", "cumulative_return", "return_delta", "sharpe_ratio", "max_drawdown"]
    np.testing.assert_allclose(row[fields].astype(float), expected, atol=1e-12, err_msg=name)
```

## Reproducibility

Run from the repository root. Use a fresh experiment directory to compare just the two runs below.

```bash
./.venv/bin/alphaforge validate-data --config configs/stage1_universe_example.toml
./.venv/bin/alphaforge build-dataset --config configs/stage1_universe_example.toml
./.venv/bin/alphaforge run-backtest --config configs/stage3_benchmark_example.toml
./.venv/bin/alphaforge report --config configs/stage4_flagship_example.toml --artifact-dir artifacts/example_stage4_report
./.venv/bin/alphaforge plot-report --config configs/stage4_flagship_example.toml --output-dir artifacts/example_stage4_charts
./.venv/bin/alphaforge sweep-signal --config configs/momentum_example.toml --parameter lookback --values 1 2 3 --experiment-root artifacts/example_runs
./.venv/bin/alphaforge walk-forward-signal --config configs/momentum_example.toml --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 2 --experiment-root artifacts/example_runs
./.venv/bin/alphaforge walk-forward-signal --config configs/stage2_execution_example.toml --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 2 --artifact-dir artifacts/example_walk_forward
./.venv/bin/alphaforge report --config configs/stage2_execution_example.toml --walk-forward-dir artifacts/example_walk_forward --artifact-dir artifacts/example_report_with_walk_forward
./.venv/bin/alphaforge walk-forward-signal --config configs/alpha_vantage_us_equities_example.toml --parameter lookback --values 5 10 20 --train-periods 40 --test-periods 6 --artifact-dir artifacts/example_walk_forward_spy
./.venv/bin/alphaforge compare-runs --experiment-root artifacts/example_runs --limit 2 --artifact-dir artifacts/example_compare_report
./.venv/bin/python -m pytest -q -W error
```

The [testing section](README.md#testing) links to the CI runs and their test counts.
