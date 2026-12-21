[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Signal

# Statistical robustness of momentum

[Run this study](#test-the-statistical-robustness-of-momentum) · [Data requirements](README.md#signal)

**The negative five-day estimates are small relative to the uncertainty
in this sample.** All four pointwise 95% intervals include zero. The
full-history 20-day rolling spread looks more unusual. It loses its
statistical support after accounting for the other comparisons. Only one
annual result survives the main adjustment, and it is sensitive to how
we resample.

- [The four original five-day comparisons](#the-four-original-five-day-comparisons)
- [Which apparent effects survive multiple testing?](#which-apparent-effects-survive-multiple-testing)
- [Why a very small bootstrap p-value needs care](#why-a-very-small-bootstrap-p-value-needs-care)
- [What was randomized?](#what-was-randomized)
- [Recheck the inference results](#recheck-the-inference-results)

![Intervals for fixed and rolling momentum across five horizons and rejection counts under three block lengths and a slot permutation test](../../artifacts/showcase_momentum_inference.png)

[Run the inference study](#test-the-statistical-robustness-of-momentum)
on the original 167 training windows. The [protocol](../../configs/studies/djia_momentum_inference.toml)
and [lock](../../configs/studies/djia_momentum_inference.lock.json) fixed these
checks before resampling. We had already seen the signs and the
[earlier diagnostic results](diagnostics.md#momentum-signal-diagnostics), so all tests
are **two-sided**. No candidate, trading rule or market filter changed.

## The four original five-day comparisons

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

## Which apparent effects survive multiple testing?

The [earlier study](diagnostics.md#momentum-signal-diagnostics) reported 120 overall,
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

## Why a very small bootstrap p-value needs care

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

## What was randomized?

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
  [membership slots](../../src/alphaforge/portfolio/breadth.py) to the outcome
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

## Recheck the inference results

After [running the study](#test-the-statistical-robustness-of-momentum),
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

## Test the statistical robustness of momentum

[How strong is the evidence for a negative relationship?](#statistical-robustness-of-momentum)
This follow-up uses the [frozen inputs](four-year.md#run-the-frozen-four-year-study)
and the [same signal diagnostics](diagnostics.md#diagnose-the-frozen-momentum-signals).
From the repository root, choose a new or empty directory.

```bash
./.venv/bin/python scripts/study_momentum_inference.py \
  --artifact-dir artifacts/djia_momentum_inference
```

The [runner](../../scripts/study_momentum_inference.py) uses the prepared
CSVs offline. Add `--prices artifacts/multiyear_inputs/prices.parquet`
to verify the original slice. It rebuilds the parent study and checks
eight tables against the [lock](../../configs/studies/djia_momentum_inference.lock.json).
It needs no previous results directory and accepts no statistical overrides.

- The [protocol](../../configs/studies/djia_momentum_inference.toml) fixes the
  two-sided tests, 5% threshold, seeds, block lengths and comparison family
  before resampling. The historical estimates were already known.
- [Map the earlier comparisons](../../src/alphaforge/research/momentum_hypotheses.py)
  to 704 distinct tests of mean Rank IC and gross Q5−Q1. Keep the original
  four five-day estimates in the full family.
- [Resample daily observations](../../src/alphaforge/analytics/resampling.py)
  99,999 times with circular blocks of 40 sessions. Use 20 and 60 sessions
  for sensitivity. The separate permutation test reassigns entire stock
  histories using one mapping of the 30 eligible slots per draw.
- [Check the random streams and adjust p-values](../../src/alphaforge/research/momentum_inference.py)
  across all 704 tests for each method. The main assessment uses Holm
  with 40-session blocks. Benjamini–Hochberg (BH) is exploratory.

| Output | How to read it |
| --- | --- |
| `report.txt`, `momentum_inference.png` | Primary estimates, pointwise intervals and counts before and after correction. |
| `results.csv` | Start with `primary == True`. For each test, `boot_` refers to the primary bootstrap and `perm_` to the permutation null. Spreads are decimal returns. |
| `blocks.csv` | Join to `results.csv` on `test_id` for the three block lengths. Check valid and empty draws. `support_min` and `support_max` bound all possible means on uninterrupted spans. |
| `families.csv` | Rejection counts by method before and after each correction. |
| `aliases.csv` | Maps each metric and one-based data row of the original four summary tables to a test. |
| `primary_draws.csv` | Paired bootstrap means and permutation statistics for all four primary estimates. |
| `calendar.csv`, `slots.csv`, `metadata.json` | Inspect sample membership, date-to-symbol assignments, parent checks, stream hashes and runtime. |

The [worked example](#recheck-the-inference-results) reproduces
the p-values from saved draws and applies Holm and BH to the full family.

---

Next question · [Do the four primary comparisons persist in the unused 2025 sample?](holdout.md)
