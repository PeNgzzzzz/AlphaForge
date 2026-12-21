[AlphaForge](../README.md) / [Documentation](README.md)

# Historical CI and compatibility checks

The [current PR check](reproducibility.md#testing) runs once on Ubuntu
with Python 3.14. This page records past runs against earlier source,
platform and dependency combinations.

[Archived Actions runs](#github-actions-verification) · [Environment checks](#cross-environment-replay-checks) · [NumPy compatibility](#numpy-255-compatibility) · [Local matrix](#local-test-matrix)

## GitHub Actions verification

The final [check on the research PR](https://github.com/PeNgzzzzz/AlphaForge/actions/runs/50641196958/job/156261543859)
passed 2,082 tests on Python 3.14. The two earlier runs below used the
former 15-job workflow.

### Frozen research acceptance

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
the [13 pinned packages](../.github/replay-requirements.txt). The producer and test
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

After this snapshot, [12 regression cases for the audit](../tests/test_audit_ci_run.py)
and [two tolerance checks](../tests/test_ci_experiment_replay.py)
raised the local suite to **2,006 tests**, all passing. See the [PR checks](https://github.com/PeNgzzzzz/AlphaForge/pull/126/checks)
and [offline audit procedure](reproducibility.md#audit-an-archived-matrix-run).

**Historical validation ran separately.** On macOS arm64 with Python
3.14.4, pandas 3.0.2 and NumPy 2.4.4, fresh local runs of the
[four archived studies](#numpy-255-compatibility) reproduced **83 CSVs
with 4,674,354 rows**, four text reports and four figures byte for byte.
The original prices, 13 study locks and research code were unchanged.
This comparison covers those files in the same environment. The hosted
replays use synthetic inputs and compare keyed values within tolerance.

### Earlier PR verification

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
between CI #251 and #252. [Five new tests](../tests/test_ci_experiment_replay.py)
check that a valid archive preserves the bundles and that missing, duplicate,
unexpected or traversal entries are rejected before extraction.

## Cross-environment replay checks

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

To inspect all nine archived walk-forward reports, set `$py` to the Python
executable and `$work` to the directory with the four receiver outputs.
The current single-environment [replay example](reproducibility.md#experiment-replay)
produces only the baseline case.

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

### NumPy 2.5.5 compatibility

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
| An idle portfolio in a [walk-forward ledger](../src/alphaforge/research/walk_forward_baselines.py) | 1 | 0 | Keep both dates as index levels during concatenation and restore the original column order |
| Mixed timestamp precision in [quote data](../src/alphaforge/data/cap_prices.py) | 0 | 1 | Validate all three sets of session dates, then combine quotes by symbol and session |
| Missing dates in the [synthetic coverage table](../tests/test_study_cap_momentum.py) | 2 | 2 | Build coverage from the anchor's actual fixture membership and calendar |

An independent clean-checkout test on the previous source also found one
failure and 21 setup errors. Four synthetic test modules validated paths
to the ignored DJIA price cache before substituting their own data.
The [shared fixture](../tests/conftest.py) now supplies the files before
path validation. Historical runs retain the original file and hash checks.

The test inventory grew from 1,981 to 1,992 with all original cases
retained. The [quote tests](../tests/test_cap_prices.py) cover four timestamp
resolutions, invalid dates and cases where only one provider has usable
bars. The [ledger tests](../tests/test_walk_forward_baselines.py) cover an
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
| [Four-year walk-forward](research/four-year.md#four-year-validation) | 8 | 228,322 |
| [Market capitalization](research/market-cap.md#momentum-across-market-caps) | 29 | 2,183,148 |
| [Exit settlement and retraining](research/settlement.md#exit-settlement-and-local-retraining) | 39 | 2,257,940 |
| [Vacant seats and missing returns](research/joint-gaps.md#vacant-seats-and-missing-returns-together) | 7 | 4,944 |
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

**Checking research output.** Run the [four-year study](research/four-year.md#run-the-frozen-four-year-study)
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

### Local test matrix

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
failed seven parameterized cases in [the verification tests](../tests/test_verify_run.py).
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

The [workflow tests](../tests/test_project_metadata.py) also run the CI
command on temporary tests that emit `FutureWarning`, `DeprecationWarning`
and `RuntimeWarning`. Each must fail for the expected reason, even without
a test-specific warning filter.
