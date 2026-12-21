[AlphaForge](../README.md) / [Documentation](README.md)

# Comparing experiments

Use `compare-runs` to check whether runs share inputs and dates before
ranking them. Use [`verify-run`](reproducibility.md#verify-a-saved-experiment)
to replay one saved experiment.

[Commands](#compare-walk-forward-experiments) · [Compatibility](#what-the-checks-cover) · [Ranking](#ranking-compatible-runs) · [Example](#comparing-training-rules)

## Compare walk-forward experiments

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
follow the order of `results.csv`. See the [worked comparison](#comparing-training-rules)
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

### What the checks cover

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

### Ranking compatible runs

For an in-sample sweep, `best_candidate`, the comparison summary and the
top-candidate table use the same order. Higher cumulative return wins.
Break exact ties by higher Sharpe, then higher mean IC, then smaller
parameter value. A defined score ranks ahead of a blank at that step.
Reloading or reordering the CSV preserves this choice. Walk-forward
selection uses its [training rule and candidate order](walk-forward.md#export-daily-walk-forward-holdings-and-trades).

A sweep can stay in cash when the lookback exceeds the available history.
It still has a return. Undefined Sharpe, mean IC and IC information ratio
(`ic_ir`) use blank CSV cells and JSON `null`. Missing cumulative returns,
non-finite numbers and text such as `N/A` in numeric fields are invalid.
See the [replay checks](verification.md#csv-precision-and-parameter-ranking).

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

## Comparing training rules

The [three-run example](#compare-walk-forward-experiments) changes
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

![Daily return gap and the change in cumulative return under two fee scenarios](../artifacts/showcase_compare_walk_forward.png)

Top share is the fraction of folds won by the most frequently selected
lookback. The daily gap uses the selected training return and the realized
test return of the continuing portfolio, with one vote per fold. Differences
use unrounded inputs. Base charges are 1 bp commission and 2 bp slippage
per unit of turnover. The combined scenario adds 1 bp commission, 5 bp
slippage and 100 bp annualized borrow. All three paths are long-only.

R2 chose 5 days six times and 20 days four times. The 10-day candidate
still appears in `parameter_stability.csv` with zero wins. R2 turned over
505.51% against 600% for each of R1 and R3, so the same fee increase cost
it less. It ranks first on both metrics in the [weighted example](#ranking-compatible-runs).
Its net return still trails SPY's +5.02%, with a relative wealth change of
−0.29%. Choosing a training rule after seeing these numbers would require a
fresh holdout to evaluate that choice.

**A control with mismatched fees.** Repeat R3 twice in a fresh experiment
root, adding `--cost-shocks-bps 2 3 252` only to the second invocation.
Both baseline returns are −1.06%. Combined returns are −1.41% and −1.36%.
The report flags `cost_shocks` and gives the comparison a `partial` status.
Baseline ranking still works. Ranking by combined return or using
`--require-comparable` fails even when the ranking limit is one.

### Reconcile the comparison with the source runs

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

from alphaforge.experiments.artifacts import load_run_index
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
