# Results

This page summarizes representative outputs from the bundled example configs. The tables use the current backtest engine. Daily weights drift with prices, and the walk-forward test windows share one portfolio that starts in cash.

Most examples use ten synthetic trading dates. The cross-window trade check uses the bundled 100-date Alpha Vantage sample. Both datasets illustrate accounting and reproducibility. Neither establishes tradable alpha.

## Overview

The strongest signals in the current outputs are:

- lagged and auditable universe filtering
- explicit execution and benchmark-relative accounting
- full report packaging with text, metadata, charts, and HTML
- [data, code, runtime and universe checks](#experiment-fingerprint-controls) before ranking saved experiments
- [historical replay](#replaying-a-saved-experiment) with a controlled price revision
- [portable archive verification](#verifying-a-portable-archive) with input hashes and a dependency lock
- [a complete experiment round trip](#round-trip-a-complete-experiment) including archived source and an installed-code comparison
- [GitHub Actions verification](#github-actions-verification) of the pandas matrix and Ubuntu-to-macOS migration
- [local replay controls](#cross-environment-replay-checks) with separate Python, NumPy, indirect dependency and source changes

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
It predates the daily ledgers. Use the bundled TOML to locate inputs on the
current machine. This example should exit with code 1.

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
on Python 3.13. Only the pinned job guarantees coverage of 3.1.2 when
newer releases become available.

#### Replay across runners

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

The [CI replay workflow](README.md#cross-environment-replay-in-ci) transfers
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
The CI criterion uses the verifier's keyed comparisons and numerical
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

#### Local test matrix

The [CI matrix](README.md#pandas-compatibility-in-ci) has five Python
jobs with floating dependencies. Its three [additional combinations](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations#expanding-or-adding-matrix-configurations)
use Python 3.13 and an exact pandas version. They keep coverage of the
old CSV parser even when a new pandas release becomes the default.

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

Run the bundled four-stock example with weekly rebalancing, a three-period
execution horizon and a monthly turnover budget.

```bash
./.venv/bin/alphaforge walk-forward-signal --config configs/alpha_vantage_us_equities_example.toml --parameter lookback --values 5 10 20 --train-periods 40 --test-periods 6 --experiment-root artifacts/walk_forward_audit_runs
```

The run contains 60 test dates, 240 position rows and 63 executed weight
changes. Five trades have `decision_fold_index` different from `fold_index`.
In `oos_trades.csv`, filter for AAPL with `decision_date = 2026-02-27`.
The plan starts in fold 3 with a target weight of 0.484851.

| Return date | Decision fold | Return fold | Executed weight change |
| --- | ---: | ---: | ---: |
| 2026-03-02 | 3 | 3 | +0.159048 |
| 2026-03-03 | 3 | 3 | +0.159777 |
| 2026-03-04 | 3 | 4 | +0.158706 |

The last slice affects fold 4's turnover and costs. It still belongs to the
February 27 decision. Price drift between trades changes the weight remaining
to reach the target.

Open the indexed run's `index.html` to see how parameter changes line up
with those trades. Across ten folds, net NAV ends at **0.989417** from 1.0,
turnover sums to **600%** and costs sum to **18 bp**. The three switches all
fall on days with zero turnover.

| Decision close | First test date marked on the chart | Lookback | Fold |
| --- | --- | ---: | ---: |
| 2026-02-23 | 2026-02-24 | 5 → 20 | 3 |
| 2026-03-27 | 2026-03-30 | 20 → 10 | 7 |
| 2026-04-15 | 2026-04-16 | 10 → 5 | 9 |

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

The [testing section](README.md#testing) records the latest local test count.
