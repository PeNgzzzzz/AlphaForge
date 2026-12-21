[AlphaForge](../README.md) / [Documentation](README.md)

# Verification examples

These examples change one input or environment setting at a time.
The verification report separates matching numbers from matching inputs,
code and runtime. For command syntax, see [Replaying an experiment](reproducibility.md).

[Fingerprints](#experiment-fingerprint-controls) · [Price change](#check-a-market-data-revision) · [Archive](#verifying-a-portable-archive) · [Round trip](#round-trip-a-complete-experiment) · [Precision](#csv-precision-and-parameter-ranking)

## Experiment fingerprint controls

These four synthetic runs share the same six test dates, daily benchmark
returns, base fee assumptions, stress settings, windows and IC definition. Each uses
`lookback` values 1, 2 and 3 with four training dates and three test dates
per window. All four share the same runtime fingerprint. The data and
universe checks use the [full sample](reproducibility.md#experiment-fingerprints).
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
tests cover [file and code changes](../tests/test_experiment_fingerprints.py)
and [walk-forward controls](../tests/test_walk_forward_comparison.py),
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

## Replaying a saved experiment

The [Stage 4 replay](reproducibility.md#verify-a-saved-experiment) selects a lookback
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

Each of the [three SPY runs](comparison.md#comparing-training-rules) also returned
`verified`. Their 24 replay CSVs were byte-for-byte identical to the
originals in this installation. The verifier itself permits row reordering
and small numeric rounding differences. An earlier version 1 SPY run
selected by cumulative return reproduced the same −1.06% and all eight
tables. Its source code had changed and its environment was unrecorded.
It returned `status=mismatch` with `results_status=matched`.

### Check a market data revision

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
[Replay tests](../tests/test_verify_run.py) also modify pairs of saved cells
in opposite directions to check that an unchanged total cannot hide
incorrect holdings or trades.

### Replay the historical showcase

The repository includes an [older momentum experiment](../artifacts/showcase_runs/20260422T162251814870Z-walk-forward-signal-lookback/metadata.json).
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
establish individual historical trades. The [archived sweep](../artifacts/showcase_runs/20260422T162250793801Z-sweep-signal-lookback/results.csv)
reproduces all three candidate rows, with overall status `unverified` because
the archive lacks complete settings and fingerprint evidence.

## Verifying a portable archive

The [archived Stage 4 experiment](reproducibility.md#archive-experiment-inputs-and-dependencies)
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
machine and interpreter. See the [separate hosted run](ci-history.md#replay-across-runners)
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

[Archive regression tests](../tests/test_experiment_snapshot.py) also move
the original TOML, Parquet prices and benchmark out of reach. Replacing
a single volume value with another of the same length in the archived CSV
causes a fingerprint failure before replay. In a separate test a simulated
Pillow version change leaves the core fingerprint and numerical results
unchanged. The lock check identifies the package, returns `mismatch` and
prevents performance ranking. The [dependency tests](../tests/test_dependency_lock.py)
check platform markers, requested extras, name normalization and missing pins.

## Round-trip a complete experiment

The [source snapshot example](reproducibility.md#export-and-import-a-complete-experiment)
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
comparison across scores, use the [longer SPY example](comparison.md#comparing-training-rules).

A second check used `--snapshot-source` for all three SPY runs. Each ID
was exported to a separate ZIP and imported into a common new root.
After moving both roots, `compare-runs --require-comparable` passed all ten
checks. Replaying the imported sources matched 60 daily rows and 240
positions per run, with 63, 54 and 55 trades for cumulative return, mean
IC and Sharpe respectively. All 24 replay CSVs and the three re-exported
ZIPs matched their originals byte for byte.

After running the [archive commands](reproducibility.md#export-and-import-a-complete-experiment),
check the transport and replay evidence from the project root. The file digests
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

The [bundle tests](../tests/test_run_bundle.py) cover a re-packaged daily
ledger with valid ZIP hashes and missing observations. Ordinary import
can restore this package for inspection. `import-run --verify` rejects it
before publication. The [source tests](../tests/test_source_snapshot.py)
use a local marker to check that import and installed-code replay leave
the archived Python untouched. This local check reused the same
interpreter and installed binaries.

## CSV precision and parameter ranking

**Reading stored scores.** `0.1` and `0.10000000000000002` are adjacent
float64 values. Treating them as a tie can change the winning parameter
and the ordering of experiments. The [sweep regression](../tests/test_cli_comparison.py)
puts the higher score on candidate 2 of the older run. After a CSV reload,
candidate 2 wins and the older run ranks first. With an exact tie,
[walk-forward selection](../tests/test_walk_forward_report.py) gives the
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

**Appending runs.** The [mixed index test](../tests/test_cli_artifacts.py)
alternates sweeps and walk-forward runs. It checks the original cell text,
the position of a new path column, empty fields and agreement with
`registry.json`. One earlier SPY index stored `0.0471694090421452` for
the mean IC run. Its `metadata.json` retained `0.04716940904214528`.
The [writer](cli-reference.md#csv-precision-and-experiment-indexes) now preserves
existing fields. It cannot recover digits missing from an older index.

For a migration check, four successive imports into a copy of that index
used pandas 3.1.2, 2.3.3, 3.0.2 and 3.1.2. The index grew from three to
seven rows and gained four columns for the lock and snapshots. Every prior
cell kept its text after each import. The three SPY runs remained comparable.
The three new Stage 4 runs had identical returns but `compare-runs` still
flagged their different environments.

**Recomputing results.** On pandas 2.3.3, 3.0.2 and 3.1.2, the
[three SPY runs](comparison.md#comparing-training-rules) loaded all 90 candidate
scores exactly as recorded. Replaying the runs with the updated code
preserved all 30 decisions and every candidate rank. The daily returns,
positions and trades matched byte for byte. All eight tables per run
passed the numerical checks in `verify-run`. In the Python 3.13.18 environment,
the largest absolute difference in recomputed IC, turnover or cost
fields in `results.csv` and `candidate_folds.csv` was about `2.22e-16`.
The saved code fingerprints predate the change, so the historical runs report
`results_status=matched` with an overall `mismatch`.
