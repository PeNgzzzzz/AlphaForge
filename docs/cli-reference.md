[AlphaForge](../README.md) / [Documentation](README.md)

# Command reference

Run these commands from the repository root after [installation](../README.md#installation).
Use `alphaforge --help` to list commands and `alphaforge <command> --help` to inspect options.

[Commands](#commands) · [Examples](#cli-examples) · [Outputs](#results-and-artifacts) · [CSV precision](#csv-precision-and-experiment-indexes) · [Run the examples](#reproducibility)

## Commands

| Command | Purpose | Example or output |
| --- | --- | --- |
| `validate-data` | Inspect input schemas, dates and eligibility. | [Universe filtering](examples.md#data-and-universe-filtering) |
| `build-dataset` | Combine dated inputs with features and forward labels. | [Configuration](configuration.md) |
| `run-backtest` | Apply the configured signal, weights and execution rules. | [Accounting](backtesting.md) |
| `report` | Write metrics, tables and an HTML report. | [Report bundle](examples.md#full-report-artifact) |
| `plot-report` | Export charts and a manifest. | [Chart example](#cli-examples) |
| `sweep-signal` | Compare parameters on one sample. | [Sweep and window comparison](examples.md#research-workflow-and-run-comparison) |
| `walk-forward-signal` | Select on rolling training dates and carry one test portfolio. | [Daily ledgers](walk-forward.md) |
| `list-runs` | Read the experiment index. | [Index format](#csv-precision-and-experiment-indexes) |
| `compare-runs` | Check dates, inputs and assumptions before ranking. | [Comparison guide](comparison.md) |
| `verify-run` | Replay and compare a saved experiment. | [Verification](reproducibility.md#verify-a-saved-experiment) |
| `export-run` | Package a run captured with `--snapshot-source`. | [Export](reproducibility.md#export-and-import-a-complete-experiment) |
| `import-run` | Check and restore an exported ZIP. | [Round trip](verification.md#round-trip-a-complete-experiment) |

## CLI examples

Validate data and build a research report.

```bash
./.venv/bin/alphaforge validate-data --config configs/stage4_flagship_example.toml
./.venv/bin/alphaforge report --config configs/stage4_flagship_example.toml
```

Write a full report to a directory.

```bash
./.venv/bin/alphaforge report --config configs/stage4_flagship_example.toml --artifact-dir artifacts/example_stage4_report
```

Write charts only.

```bash
./.venv/bin/alphaforge plot-report --config configs/stage4_flagship_example.toml --output-dir artifacts/example_stage4_charts
```

Index a parameter sweep and a walk-forward evaluation in the same directory.

```bash
./.venv/bin/alphaforge sweep-signal --config configs/momentum_example.toml --parameter lookback --values 1 2 3 --experiment-root artifacts/example_runs
./.venv/bin/alphaforge walk-forward-signal --config configs/momentum_example.toml --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 2 --experiment-root artifacts/example_runs
```

Inspect the two most recent runs. This example mixes an in-sample sweep and
an out-of-sample portfolio. The report shows both and labels the selection
`mixed_scope`. It leaves the overall winners blank.

```bash
./.venv/bin/alphaforge compare-runs --experiment-root artifacts/example_runs --limit 2 --artifact-dir artifacts/example_compare_report
```

## Results and artifacts

Inspect the [example outputs](../RESULTS.md#what-can-be-replayed) or open the following files in a saved run.

- `results.csv` stores tabular outputs
- Optional archives add `requirements.lock` and, with `--snapshot-inputs`,
  `inputs/`. Indexed runs record `dependency_lock_sha256` in lineage and
  `dependency_lock_path` and any `snapshot_dir` in their artifact paths.
  With `--snapshot-source` the additional `source_snapshot_dir` points to
  `source/alphaforge/`. The source hashes remain in the code fingerprint.
- Walk-forward bundles also list the three daily ledgers, symbol attribution,
  cost sensitivity, candidate folds, parameter stability and their row counts
  under `metadata.json` → `additional_tables`. Indexed runs record their paths
  in `runs.csv` and their experiment-root-relative paths in `registry.json`.
- `report.txt` stores the plain-text report
- `metadata.json` stores the workflow snapshot, input, code, environment and universe fingerprints, summaries, feature provenance, signal pipeline and cache metadata
- `report` and `walk-forward-signal` bundles include `index.html`. When present,
  `metadata.json` → `walk_forward` stores the OOS metrics in return units and
  `parameter_switches` records the decision and first test dates. Indexed
  runs also record `html_path`, `chart_dir` and `chart_manifest_path`.
- `charts/manifest.json` plus `charts/*.png` store static visual outputs
- `runs.csv` provides a minimal experiment index for repeated sweeps and walk-forward runs
- `registry.json` provides a structured file-based experiment registry with run lineage, summaries, and artifact paths while keeping `runs.csv` compatibility

### CSV precision and experiment indexes

Use `read_csv_round_trip` from [alphaforge.common.csv_io](../src/alphaforge/common/csv_io.py)
to reload numerical results. On pandas 2.3 and 3.0 it requests
`float_precision="round_trip"`. [pandas 3.1](https://pandas.pydata.org/docs/whatsnew/v3.1.0.html)
unified float parsing and deprecated that option, so the reader uses the
default parser there. This keeps adjacent training scores distinct.
The same reader handles prices, benchmark returns, borrow fees, corporate
actions, fundamentals and shares outstanding. Older pandas defaults could
round the last digit of high-precision inputs.

When adding a run, AlphaForge reads existing `runs.csv` cells as text.
It preserves the row and column order, adds new columns at the end and
leaves missing fields blank. Use `load_run_index` from `alphaforge.experiments.artifacts`
for typed queries. It keeps labels such as `00017` and `NA` as text.
The index is a single-writer file. To check a return already rounded by
an older writer, consult that run's `metadata.json`. Appending a row cannot
recover missing digits. See the [ranking and replay checks](verification.md#csv-precision-and-parameter-ranking).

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

See the [current test command](reproducibility.md#testing) and [archived matrix results](ci-history.md).
