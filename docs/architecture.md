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

The [CLI](../src/alphaforge/cli/main.py) and the study scripts use the
[research package](../src/alphaforge/research/__init__.py). From the repository
root, run the [bundled example](../README.md#quick-start) without writing files.

```python
from alphaforge.common import load_pipeline_config
from alphaforge.research import load_experiment_inputs, run_walk_forward_with_details

config = load_pipeline_config("configs/alpha_vantage_us_equities_example.toml")
inputs = load_experiment_inputs(config)
options = dict(
    parameter_name="lookback", values=[5, 10, 20],
    train_periods=40, test_periods=6, inputs=inputs,
)
run = run_walk_forward_with_details(config, **options)
print(len(run.fold_results), len(run.oos_daily), len(run.oos_trades))  # 10 60 63
```

To isolate execution timing, keep `config` and `options` above and replace the
last two lines with these steps. Train once and inspect the choices before
running either test portfolio. Only the second portfolio delays execution.

```python
from dataclasses import replace
from alphaforge.research import walk_forward

design = walk_forward.prepare_walk_forward(config, **options)
selection = walk_forward.select_walk_forward_candidates(config, design)
print([row["selected_parameter_value"] for row in selection.fold_rows])

delayed = replace(config, backtest=replace(config.backtest, fill_timing="next_close"))
same_close = walk_forward.evaluate_selected_path(config, selection)
next_close = walk_forward.evaluate_selected_path(delayed, selection)
for path in (same_close, next_close):
    print(f"{path.overall_summary['cumulative_return']:.4%}")
```

The two net returns are **−1.0583%** and **+0.0432%** on the same 60
sessions. Both use the ten choices from same-close training. The
[full timing study](research/timing.md) also repeats training.

The selection retains the candidate panels and calendar. Treat them as
read-only. Prepare a new design when inputs, signals or target weights
change. Each evaluation starts with its own cash balance. For fixed-candidate
comparisons, request `collect_scores=True` at selection and
`include_stability=True` at evaluation. The single-call example includes both.

## Where each calculation lives

| Step | Implementation | What to check |
| --- | --- | --- |
| Load | [Configuration](../src/alphaforge/common/config.py) and [pipeline](../src/alphaforge/research/pipeline.py) | `load_experiment_inputs` resolves the data, reference tables and benchmark for the run. |
| Align | [Research dataset](../src/alphaforge/features/research_dataset.py) and [fundamentals](../src/alphaforge/features/fundamentals_join.py) | Membership can be lagged. A reported fundamental first becomes usable in the next session after release. |
| Rank | [Factor definitions](../src/alphaforge/signals/definitions.py), [transforms](../src/alphaforge/signals/cross_sectional.py) and [weights](../src/alphaforge/portfolio/weights.py) | Transform scores within the decision date and apply portfolio constraints. |
| Select | [Walk-forward workflow](../src/alphaforge/research/walk_forward.py) and [training](../src/alphaforge/research/training.py) | Score the candidates at each cutoff. An exact tie keeps the first value in caller order. |
| Replay | [Out-of-sample portfolio](../src/alphaforge/research/out_of_sample.py) | Join the winners' targets by decision date and run one continuous portfolio. |
| Execute | [Daily engine](../src/alphaforge/backtest/engine.py) and [settlements](../src/alphaforge/backtest/settlements.py) | Apply delays and limits, mark positions and deliver exit proceeds. |
| Reconcile | [Position ledger](../src/alphaforge/backtest/ledger.py) and [attribution](../src/alphaforge/analytics/attribution.py) | Connect each weight change to its original decision and to the window that earned the return. |
| Verify | [Fingerprints](../src/alphaforge/experiments/fingerprints.py), [replay](../src/alphaforge/cli/verify_run.py) and [table comparisons](../src/alphaforge/cli/verification_tables.py) | Compare settings, active inputs, package sources and runtime alongside the numbers. |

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

**Daily execution.** The [schedule](../src/alphaforge/backtest/schedule.py)
maps delayed targets to portfolio dates. The [position loop](../src/alphaforge/backtest/positions.py)
indexes rows by session once, carries inventory and open plans, applies
[trading limits](../src/alphaforge/backtest/constraints.py), marks positions
and settles exits. It writes results at the original row positions, including
terminal rows appended after quotes. [Costs](../src/alphaforge/backtest/costs.py)
use realized trades and short exposure. The daily engine aggregates those
rows. [Order diagnostics](../src/alphaforge/backtest/execution.py) and the
position ledger use the same execution logic.
The optional [reference ledger](reference-ledger.md) has a separate
[order book](../src/alphaforge/audit/orders.py) and
[cash journal](../src/alphaforge/audit/book.py). It reads the reported
tables only at the comparison step.
[Time and memory measurements](benchmarks.md#daily-execution) cover both
single-session and three-session orders.

## Check the boundaries

| Change to the inputs or ledger | Regression test |
| --- | --- |
| Run without CLI or plotting imports, then compare the staged and single-call results. | [Research API](../tests/test_research_api.py) |
| Change a future quote and check earlier weights. | [Feature and label isolation](../tests/test_label_isolation.py) |
| Compare shared training against independent histories. | [Training replay](../tests/test_walk_forward_training.py) |
| Block a slice of a staggered plan or deliver two exits to one buyer. | [Daily execution replay](../tests/test_daily_execution_replay.py) |
| Alter both ledgers to agree on an incorrect opening position. | [Trade continuity](../tests/test_walk_forward_trade_demo.py) |
| Swap two symbols in both ledgers while preserving daily returns. | [Independent fill reconciliation](../tests/test_walk_forward_ledger.py) |
| Exchange some cash for shares without changing total merger consideration. | [Cash and inventory](../tests/test_reference_ledger.py) |
| Deliver merger consideration with a partially executed plan. | [Exit settlement](../tests/test_exit_settlements.py) |
| Change source code while preserving numerical outputs. | [Installed experiment replay](../tests/test_ci_experiment_replay.py) |

## Evidence on disk

The Python API returns in-memory results. The CLI can use the
[artifact writers](../src/alphaforge/experiments/artifacts.py) to save CSV
tables, `metadata.json`, a text report, charts and `index.html`. An
[experiment archive](reproducibility.md#export-and-import-a-complete-experiment)
can also carry input files and Python sources. Run saved code only from a
trusted source.

The [historical studies](research/README.md) add their own protocols,
input locks and study runners. Matching a replay establishes consistency
with those files. Assessing the original data still requires checking
[historical membership, prices and missing returns](../RESULTS.md#how-to-read-the-estimates).
