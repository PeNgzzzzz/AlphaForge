[AlphaForge](../README.md) / [Documentation](README.md)

# Replaying an experiment

A saved sweep or walk-forward run contains its settings, fingerprints
and result tables. To check one locally, start with [verify-run](#verify-a-saved-experiment).
For a historical study, follow its [input lock and study runner](research/README.md).

[Fingerprints](#experiment-fingerprints) · [Snapshots](#archive-experiment-inputs-and-dependencies) · [Export and import](#export-and-import-a-complete-experiment) · [Tests](#testing) · [Worked examples](verification.md)

## Experiment fingerprints

Save a `sweep-signal` or `walk-forward-signal` run with `--experiment-root`.
Use `list-runs --experiment-root PATH` to see the first 12 hexadecimal
characters of each SHA-256. `compare-runs` compares all 64 characters.
[Four controlled runs](verification.md#experiment-fingerprint-controls) illustrate
how equal returns can hide different inputs.

| Fingerprint | What determines it |
| --- | --- |
| `data_sha256` | File role, raw bytes, byte count, price adjustment and column mappings. Includes OHLCV, the configured benchmark, corporate actions for split adjustments and the reference files the dataset loads. |
| `code_sha256` | Every `.py` file under the installed `alphaforge` package, keyed by its relative path. Includes local edits and new source files. Excludes caches, tests outside the package, documentation and outputs. |
| `environment_sha256` | Python implementation and version, OS family, machine architecture and installed versions of NumPy, pandas, PyArrow and Matplotlib. |
| `universe_sha256` | Effective screening rules plus the sorted eligible symbols on every input date, including dates with zero eligible names. Without a filter, every observed date and symbol pair qualifies. |

The data and universe checks cover the **full input sample**, including
training history and any incomplete final window. Eligibility is measured
after the configured lag, before signal warm-up, portfolio construction or
trading. Selecting a new lookback can change holdings while leaving all four
fingerprints unchanged. A file move is harmless. Rewriting a CSV in a different
row order changes the file fingerprint even if daily eligibility stays the same.

The environment digest covers the sorted, compact JSON version map.
It omits hostnames, paths and environment variables. It cannot establish
identical native libraries, build flags or transitive dependencies. Use
the [archive options](#archive-experiment-inputs-and-dependencies) to save
input copies and exact package versions.

The workflow checks input file state before loading and after hashing and
stops on a detected change. It reuses the prepared dataset for evaluation
and metadata. Python callers should pass the same `inputs` from
`alphaforge.research.load_experiment_inputs(config)` to both the runner
and the artifact metadata builder. Building metadata from results alone
leaves their versions unverified.

- In a run's `metadata.json`, `research_context.experiment_fingerprints`
  stores version 2 manifests with per-file hashes, `environment.versions`,
  the membership digest and coverage counts. Standalone `--artifact-dir`
  runs also store the manifests.
  A standalone `report` stores `experiment_fingerprints` at the top level
  for its own inputs. A results-only CSV carries no manifest.
- The index columns in `runs.csv` and `runs[].lineage` in `registry.json`
  record the four hashes, schema version, Git commit and package edit status.
  Git fields can be missing outside a checkout. Identical package sources
  match across different commits. A shared commit alone cannot establish
  equality when local files differ.
- Compare from the saved evidence alone. The command validates the manifests
  and checks index entries against them. Invalid manifests, conflicting
  digests and mixed bundle paths stop the comparison. Version 1 manifests
  retain their data, source and universe checks. Their environment is
  `unverified`. Older runs without any manifests remain inspectable. The
  current installation cannot supply missing evidence for a past run.

## Archive experiment inputs and dependencies

Use these options on `sweep-signal` or `walk-forward-signal` with
`--artifact-dir` or `--experiment-root`. A standalone archive needs a new
or empty directory. The options apply when the experiment runs. They do
not backfill earlier runs.

| Option | Saved with the results | Inputs used by `verify-run` by default |
| --- | --- | --- |
| No archive flags | Effective configuration and the four fingerprints | Original file paths |
| `--lock-dependencies` | Also `requirements.lock` | Original file paths |
| `--snapshot-inputs` | Also `requirements.lock` and the active files under `inputs/` | Copies inside the run |
| `--snapshot-source` | Also the input snapshot, lock and Python sources for [ZIP export](#export-and-import-a-complete-experiment) | Copies inside the run |

For a portable synthetic example, run the following from the project root.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage4_flagship_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 3 \
  --cost-shocks-bps 2 3 252 --snapshot-inputs --artifact-dir artifacts/example_snapshot_walk

./.venv/bin/alphaforge verify-run --run-dir artifacts/example_snapshot_walk \
  --artifact-dir artifacts/example_snapshot_verified
```

**Moving the run.** Copy the complete run directory to another location
and point `--run-dir` there. To retain the index, copy the entire experiment
root and use `--experiment-root NEW_ROOT --run-id ID`. The CLI locates
each child under the new root after checking its recorded paths. The
[relocation example](verification.md#verifying-a-portable-archive) needs no
separate TOML or market data on the receiving side.

**Data.** Each copy retains the original CSV or Parquet bytes. The file
name comes from its role, such as `inputs/data.csv` or
`inputs/benchmark.parquet`. This avoids collisions between sources with the
same file name. `metadata.json` records the relative paths in
`input_snapshot.files` and the effective configuration. The working set
includes training data, the benchmark, split adjustments and every active
reference input. Unused reference sections are omitted. Review file sizes
and redistribution rights before enabling snapshots or sharing archives.

The writer stages the complete bundle, compares each copy's byte count
and SHA-256 with the data used for evaluation, then publishes the run
before updating the index. Verification repeats those checks before reading
the ledgers. A missing file, path substitution, symlink or damaged lock
stops replay even when the original data are available. An explicit
`--config` can supply alternate inputs for an intact archive.

**Packages.** The lock contains sorted `name==version` pins for the active
direct and transitive runtime dependencies. `packaging` evaluates the
installed dependency metadata, platform conditions and requested extras.
The lock excludes the AlphaForge source, development extras and unrelated
packages. `dependency_lock` records the package map and lock file SHA-256.
The version 2 environment fingerprint still describes the interpreter,
platform and core packages.

Check a trusted lock against the current installation without downloading
or installing packages.

```bash
./.venv/bin/python -m pip install --dry-run --no-index \
  -r artifacts/example_snapshot_walk/requirements.lock
```

To rebuild the environment, start with the recorded Python version and a
compatible platform. In a clean virtual environment, run
`python -m pip install -r RUN_DIR/requirements.lock`, then install the
matching AlphaForge checkout with `python -m pip install --no-deps -e .`.
Run `verify-run` there to check the recorded versions and results.
Pins describe one installation. The lock omits the interpreter, wheels
and native libraries. Availability and numerical behavior can vary across
platforms.

## Export and import a complete experiment

Capture sources when launching a new sweep or walk-forward experiment.
`--snapshot-source` includes the active inputs and dependency lock. It also
assigns a run ID before rendering the report, even with `--artifact-dir`.
Older runs without this snapshot can still use [verify-run](#verify-a-saved-experiment).
`export-run` requires the recorded sources so today's checkout cannot be
mistaken for historical code.

Use fresh paths for this example with the bundled synthetic data. The final
command executes Python from the run you just created. **Only use
`--use-snapshot-source` with trusted code.**

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage4_flagship_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 3 \
  --cost-shocks-bps 2 3 252 --snapshot-source --artifact-dir artifacts/example_portable_walk

./.venv/bin/alphaforge export-run --run-dir artifacts/example_portable_walk \
  --output artifacts/alphaforge_portable_example.zip

./.venv/bin/alphaforge import-run --input artifacts/alphaforge_portable_example.zip \
  --artifact-dir artifacts/example_portable_imported --verify

./.venv/bin/alphaforge verify-run --run-dir artifacts/example_portable_imported \
  --use-snapshot-source --artifact-dir artifacts/example_portable_verified
```

For a shared experiment root, replace `--artifact-dir` on import with
`--experiment-root artifacts/example_portable_runs`. The importer preserves
the ID and UTC creation time, creates the run directory, and records local
paths in `runs.csv` and relative paths in `registry.json`. Use `list-runs` to
look up the ID. Both `export-run` and `verify-run` accept
`--experiment-root ROOT --run-id ID` in place of `--run-dir PATH`.
Imported experiments participate in `compare-runs` under the same
comparability rules as local experiments.

| Step | Checks and behavior |
| --- | --- |
| `--snapshot-source` | Copies the Python package to `source/alphaforge/`. Checks the file list and each SHA-256 against `experiment_fingerprints.code.files`. Includes local edits and untracked package modules. Linked source directories stop capture. |
| `export-run` | Writes a new ZIP outside the run. Includes only declared inputs, package sources, pins, metadata with effective settings, CSVs and reports. Walk-forward exports include the HTML and chart. Omits the old output directory, other experiments and unrelated files. |
| `import-run` | Checks the file list, sizes and digests in `manifest.json`, validates the inner snapshots and lock, then publishes the staged directory. Requires a new or empty standalone destination, or an unused ID in a consistent experiment root. |
| `import-run --verify` | Also replays with installed code before publication. On a mismatch or incomplete verification, the CLI identifies the failing checks and cancels import. No import mode executes the archived Python. |
| `verify-run --use-snapshot-source` | Validates the snapshots, then loads the archived AlphaForge in a fresh `python -I -B` process with the current interpreter and installed dependencies. Fails if the snapshot is missing or damaged. |

**When versions differ.** To inspect a run from a different checkout, omit
`--verify` on import. Run `verify-run` with installed code first, then use
the explicit source option after reviewing the package. The [round-trip
example](verification.md#round-trip-a-complete-experiment) shows a change to one
source file with all numerical results unchanged.

**Integrity and trust.** The ZIP holds `manifest.json` (format
`alphaforge.run`, schema 1) and ordinary files under `run/`. SHA-256 detects
changes against a given manifest. Anyone able to replace the package can
also replace the manifest. Authenticate the sender separately before
executing code, opening HTML or installing packages. Python isolated mode
still permits file and network access. Review data redistribution rights,
uncommitted source and report contents before sharing.

The reader accepts up to 4,096 payload files, 4 GiB uncompressed including
the manifest and 8 MiB per JSON file. It rejects unsafe paths, links,
duplicates, ambiguous JSON fields and encrypted entries. Version 1 expects the standard AlphaForge
package layout with ASCII module names. Exports use a temporary file and a
hard link on the destination filesystem to prevent overwrites. Use one
writer per experiment root. Import rolls back ordinary index write failures.
A crash during the separate file replacements can require recovery.

## Verify a saved experiment

By default `verify-run` repeats a saved experiment with the installed
AlphaForge package. A run saved without data copies needs access to its input
files. For a small example, use fresh directories and the bundled synthetic data.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/stage4_flagship_example.toml \
  --parameter lookback --values 1 2 3 --train-periods 4 --test-periods 3 \
  --cost-shocks-bps 2 3 252 --artifact-dir artifacts/example_verify_source

./.venv/bin/alphaforge verify-run \
  --run-dir artifacts/example_verify_source --artifact-dir artifacts/example_verified
```

For an indexed experiment, use `--experiment-root` and a single `--run-id`
instead of `--run-dir`. Copy an ID from `list-runs`. This also checks the
index against the run and the replay, including candidate values, result row
count and the walk-forward cumulative return.

```bash
./.venv/bin/alphaforge list-runs --experiment-root artifacts/example_runtime_walk_forward_runs
./.venv/bin/alphaforge verify-run \
  --experiment-root artifacts/example_runtime_walk_forward_runs --run-id RUN_ID
```

The command reads `research_context.workflow_configuration` from the saved
`metadata.json`. It revalidates the effective settings without reopening the
original TOML. If the inputs moved, pass `--config PATH` with equivalent
settings and updated file paths. A change to a recorded research setting
stops the replay. A run without a configuration snapshot requires an explicit
config and cannot receive `verified`. The command never checks out historical code,
installs dependencies or fetches missing data.

The replay evaluates the saved grid and training rule again. Each fold
selects a winner from its training window. The reconstructed portfolio
carries positions across test windows and applies the original cost shocks.
Saved winners, holdings and trades are used only for comparison.

| Saved command | Evidence checked |
| --- | --- |
| `sweep-signal` | Each candidate in `results.csv` by parameter value, best candidate and top candidates. Sweeps have no saved daily holdings or trades. |
| `walk-forward-signal` | Selection and performance summaries, fold results, daily OOS returns and NAV, holdings, trades, candidate folds, parameter stability, attribution and cost sensitivity. |

The [worked replay](verification.md#replaying-a-saved-experiment) shows all eight
walk-forward tables and a controlled price revision. Every column is checked.
Daily rows use the date. Holdings and trades use the date and symbol.
Reordering rows or columns is harmless. Duplicate keys, missing or extra
rows and changed fields fail the check. Where unique keys are available,
the report still compares shared rows and columns to expose differences
in [older archives](verification.md#replay-the-historical-showcase). Empty
trade ledgers still need headers. Each record must contain one cell per
header, including the trailing comma for an empty final cell. The same
structural checks apply to `--verify-only` for the closing-price, vacancy
and joint sensitivity studies. Counts, choices, flags and labels must
match exactly. Floating-point comparisons use `rtol=1e-9` and `atol=1e-12`. Blank numeric cells match only
undefined replay values.

Without `--artifact-dir` the command prints a report. A new or empty directory
outside the source run receives `report.txt`, `verification.json` and the
recalculated CSVs under `replay/`. The report records separate configuration,
version and result checks, changed fields and up to five cell examples per
table. Verification leaves the source and experiment index untouched.

`code_source` identifies `installed` or `snapshot`. For complete runs,
`source_snapshot` reports the integrity of the saved files independently
of the `code` fingerprint comparison with the executing package.
`input_source` identifies `snapshot`, `saved_paths` or an explicit `config`.
When present, `input_snapshot` lists the verified files. `dependency_lock`
reports the number of pins and any differing or missing installed packages.
Version differences still allow a replay when the current installation can
execute the experiment. A run that never requested a lock keeps its original
verification rules.

| Overall status | Exit code | Interpretation |
| --- | ---: | --- |
| `verified` | 0 | The configuration, fingerprints, any archived inputs, sources and package pins, summaries and applicable tables all match. |
| `mismatch` | 1 | At least one known difference, including a changed version or a missing declared file. See `results_status` to tell whether the numbers still match. |
| `unverified` | 1 | Evidence is incomplete with no known mismatch. Examples include an absent runtime manifest or a ledger never exported by an older run. |

Moving training from the CLI to `alphaforge.research` changes the source
manifest even when all eight walk-forward tables match. An earlier archive
can therefore report `mismatch` with `results_status: matched`. Check the
changed file list in `fingerprints.code`. If that trusted run includes a
source snapshot, `--use-snapshot-source` replays the original implementation
and still checks the runtime and inputs. Keep the original manifest intact.

Invalid metadata, conflicting index entries and unavailable inputs stop the
command with an error. A bare `--output` CSV lacks the settings for replay.
For comparisons using just the archived results, use `compare-runs`.

## Testing

The full suite runs from a clean checkout without downloading market data.
The DJIA tests bind their synthetic inputs to the four-year study settings
before validating paths. Running the [historical study](research/four-year.md#run-the-frozen-four-year-study)
itself still requires the frozen DJIA and SPY inputs.

Pull requests targeting `main` run one [required-checks job](../.github/workflows/ci.yml)
on Ubuntu 24.04. It reads Python 3.14 from [`.python-version`](../.python-version),
installs the [reference runtime](../.github/replay-requirements.txt) and runs the
full suite with warnings treated as errors. A newer commit on the same PR
cancels the previous run. Merging the PR does not rerun the suite.

To reproduce the check in a fresh Python 3.14 environment, run these commands
from the repository root.

```bash
python -m pip install --only-binary=:all: -r .github/replay-requirements.txt '.[dev]'
python -m pip check
python -m pytest -q -W error
```

### Experiment replay

The [installed CLI tests](../tests/test_ci_experiment_replay.py) export a synthetic
momentum sweep and a walk-forward run. They import both into a new directory,
move the index and compare all nine result tables. A temporary source edit must
trigger a code mismatch while the numbers still match. Replaying the saved
source must restore `verified`. These checks run inside pytest on one machine.

To inspect the reports in the same environment, use a fresh directory and only
run source snapshots you trust.

```bash
work=$(mktemp -d)
python -I -B scripts/ci_experiment_replay.py export --bundles "$work/bundles"
python -I -B scripts/ci_experiment_replay.py replay --case baseline \
  --bundles "$work/bundles" --output "$work/reports"
```

See the [latest PR runs](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml?query=event%3Apull_request)
for current results. The [archived matrix results](ci-history.md#github-actions-verification)
record earlier Python, package and operating system comparisons.

### Audit an archived matrix run

For a previously saved 15-job PR run, set `archive` to the directory holding
`run.json`, `jobs.json`, `artifacts.json` and all six original ZIP files.
Supply the recorded run ID and full PR head commit.

```bash
python scripts/audit_ci_run.py "$archive" --run-id "$run_id" --head "$head_sha"
```

The [offline auditor](../scripts/audit_ci_run.py) checks the job list, attempt,
commit, ZIP digests and 22 reports without executing archived code. It applies
only to that historical format. The current PR check writes its results to the
test log and uploads no bundles.
