[AlphaForge](../README.md) / [Documentation](README.md)

# From a closing price to a portfolio return

The walk-forward workflow separates **training candidates** from the
**portfolio under test**. Each training window chooses a lookback.
The test portfolio inherits the previous day's holdings, open execution
plans and remaining turnover budget, even when the lookback changes.

```mermaid
flowchart TD
    A["TOML configuration and dated inputs"] --> B["Aligned features and eligibility"]
    B --> C["Signals and target weights per candidate"]
    B --> L["Forward labels"]
    C --> D["Score each training window"]
    L -->|"Mature labels for diagnostics"| D
    D --> E["Select a target for each decision date"]
    E --> F["Run one continuous test portfolio"]
    F --> G["Daily portfolio, positions and trades"]
    G --> H["Attribution, costs and report"]
```

## Follow a run in Python

| Step | Implementation | What to check |
| --- | --- | --- |
| Load | [Configuration](../src/alphaforge/common/config.py) and [pipeline](../src/alphaforge/cli/pipeline.py) | `load_experiment_inputs` resolves the data, reference tables and benchmark for the run. |
| Align | [Research dataset](../src/alphaforge/features/research_dataset.py) and [fundamentals](../src/alphaforge/features/fundamentals_join.py) | Membership can be lagged. A reported fundamental first becomes usable in the next session after release. |
| Rank | [Factor definitions](../src/alphaforge/signals/definitions.py), [transforms](../src/alphaforge/signals/cross_sectional.py) and [weights](../src/alphaforge/portfolio/weights.py) | Transform scores within the decision date and apply portfolio constraints. |
| Select | [Walk-forward evaluation](../src/alphaforge/cli/walk_forward.py) | `run_walk_forward_with_details` prepares candidates, scores training periods and evaluates the selected path. |
| Execute | [Daily engine](../src/alphaforge/backtest/engine.py) and [settlements](../src/alphaforge/backtest/settlements.py) | Apply execution delays and limits, mark positions to market, and transfer cash or successor shares on documented exits. |
| Reconcile | [Ledger exports](../src/alphaforge/cli/walk_forward_exports.py) and [attribution](../src/alphaforge/analytics/attribution.py) | Connect each weight change to its original decision and to the window that earned the return. |
| Verify | [Fingerprints](../src/alphaforge/cli/experiment_fingerprints.py), [replay](../src/alphaforge/cli/verify_run.py) and [table comparisons](../src/alphaforge/cli/verification_tables.py) | Compare settings, active inputs, package sources and runtime alongside the numbers. |

## Two paths through the same dates

**Training.** In the [four-stock example](aapl.md), the three candidates
start from cash on the same date. Each history runs through the last training
close once. A window reads only its own training slice. Forward returns
that mature later stay out of its IC and coverage calculations. Some schedules
require a separate warm-up for each window. The [training benchmark](benchmarks.md#walk-forward-training-replay-benchmark)
measures both cases.

**Testing.** The first test window starts from cash. Training inventories
stay with their candidates. The selected test path gets the target from
the final training close, subject to the [fill rule](backtesting.md).
Subsequent windows inherit the test portfolio. That is why a decision in
one window can generate a transaction cost in the next.

**Daily execution.** The [engine](../src/alphaforge/backtest/engine.py)
indexes rows by session once. Each symbol keeps its own weight and unfinished
order across sessions. The engine processes dates in order, applies constraints
across that day's symbols, then marks holdings and settles exits. It records
each result at the original row position, including terminal rows appended
after the quotes. [Time and memory measurements](benchmarks.md#daily-execution)
cover both single-session and three-session orders.

## Check the boundaries

| Change to the inputs or ledger | Regression test |
| --- | --- |
| Change a future quote and check earlier weights. | [Feature and label isolation](../tests/test_label_isolation.py) |
| Compare shared training against independent histories. | [Training replay](../tests/test_walk_forward_training.py) |
| Block a slice of a staggered plan or deliver two exits to one buyer. | [Daily execution replay](../tests/test_daily_execution_replay.py) |
| Alter both ledgers to agree on an incorrect opening position. | [Trade continuity](../tests/test_walk_forward_trade_demo.py) |
| Deliver merger consideration with a partially executed plan. | [Exit settlement](../tests/test_exit_settlements.py) |
| Change source code while preserving numerical outputs. | [Installed experiment replay](../tests/test_ci_experiment_replay.py) |

## Evidence on disk

A walk-forward run writes CSV tables, `metadata.json`, a text report, charts
and `index.html`. An [experiment archive](reproducibility.md#export-and-import-a-complete-experiment)
can also carry input files and Python sources. Run saved code only from a
trusted source.

The [historical studies](research/README.md) add their own protocols,
input locks and study runners. Matching a replay establishes consistency
with those files. Assessing the original data still requires checking
[historical membership, prices and missing returns](../RESULTS.md#how-to-read-the-estimates).
