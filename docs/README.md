# AlphaForge documentation

[Project home](../README.md) · [Install](../README.md#installation) · [Research results](../RESULTS.md) · [Data requirements](research/README.md)

## Trace a result

Start with the [four-stock example](../README.md#quick-start). It runs
offline after installation. Run commands from the repository root.

| Question | Guide |
| --- | --- |
| Can I explore the saved results without installing Python? | [Open the demo](https://pengzzzzz.github.io/AlphaForge/) · [Check the data behind it](demo.md) |
| Which window paid for the AAPL buy? | [Check the decision, return date and fees](aapl.md#tracing-a-trade-across-folds) |
| Can a separate calculation reproduce the trades and cash? | [Inspect the March 4 ledger](https://pengzzzzz.github.io/AlphaForge/#ledger/2026-03-04) · [Audit a saved run or a Python backtest](reference-ledger.md) |
| How do I reuse the same training decisions in Python? | [Select candidates and replay the portfolio](architecture.md#follow-a-run-in-python) |
| What can the strategy know at each close? | [Timing, execution and portfolio drift](backtesting.md) |
| Why did a parameter change produce no trades? | [Read the walk-forward report](walk-forward.md#check-parameter-stability) |
| What changed when I reran an experiment? | [Inspect the verification report](verification.md#replaying-a-saved-experiment) |
| How do I compare two runs fairly? | [Compatibility checks and ranking](comparison.md) |

## Run an experiment

1. Choose a [configuration](configuration.md). Use the [command reference](cli-reference.md)
   to validate data, build features and run a backtest.
2. Inspect [small worked examples](examples.md) or the [walk-forward ledgers](walk-forward.md).
3. [Archive inputs and replay a run](reproducibility.md) to check the results elsewhere.

The [research guide](research/README.md) lists inputs and commands for each
historical study. The [results index](../RESULTS.md) covers findings, sample
limitations and checks that work with published tables alone.

## Inspect the implementation

- [Architecture](architecture.md) maps a run to the Python modules and tests.
- [Capabilities and limits](capabilities.md) covers data contracts, features,
  portfolio constraints, execution and reporting.
- [Benchmarks](benchmarks.md) compare daily execution time and peak memory,
  then measure how much faster a full walk-forward run becomes.
- [Current tests](reproducibility.md#testing) run on Python 3.14.
  [Earlier CI and compatibility results](ci-history.md) record past matrix runs.
