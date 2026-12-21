[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Signal

# Momentum on the 2025 holdout

[Run this study](#validate-momentum-on-the-2025-holdout) · [Data requirements](README.md#signal)

**Only one of the four primary estimates stayed negative.** Five-session
Rank IC for the rolling rule was −0.01083. Its 95% interval ran from
−0.06966 to +0.04575. The other three estimates changed sign. All four
intervals included zero, and none of the negative estimates had adjusted
statistical support. The new period gives little evidence of a stable
negative relationship. The wide intervals also leave room for effects
of either sign.

- [How the sample was locked](#how-the-sample-was-locked)
- [What the short sample can resolve](#what-the-short-sample-can-resolve)
- [Recheck the holdout](#recheck-the-holdout)

![The four five-day point estimates and bootstrap intervals in the earlier period and the 2025 time holdout](../../artifacts/showcase_momentum_holdout.png)

[Run the holdout](#validate-momentum-on-the-2025-holdout).
The [protocol](../../configs/studies/djia_momentum_holdout.toml) keeps the
four original primary comparisons. The [earlier estimates](../../configs/studies/djia_momentum_prior.csv)
use 982 matched decisions. Each new estimate uses the same 172 holdout
decisions. At close `t`, rank the lagged members and measure
`close[t+6] / close[t+1] − 1` for each stock. The spread is the gross
mean return of the six strongest names less that of the six weakest.

| Rule | Five-session metric | 2021–2024 | 2025 holdout | Holdout 95% interval | Bootstrap p | Permutation p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 20d | Rank IC | −0.00459 | +0.00180 | [−0.06490, +0.06725] | 0.95802 | 0.94960 |
| Rolling | Rank IC | −0.00767 | −0.01083 | [−0.06966, +0.04575] | 0.72063 | 0.68088 |
| Fixed 20d | Q5−Q1 (bp) | −6.53 | +7.08 | [−55.43, +68.31] | 0.82620 | 0.82354 |
| Rolling | Q5−Q1 (bp) | −4.69 | +5.38 | [−61.53, +75.88] | 0.88090 | 0.85346 |

These are pointwise 40-session block bootstrap intervals and two-sided
raw holdout p-values. For both methods every primary Holm p-value was
1.00000. Rank IC measures ordering across all 30 names. A negative Rank IC
can coexist with a positive spread between just the two extreme groups.

**Secondary check.** At 20 sessions from the next close, rolling Rank IC
moved from −0.03410 to +0.04448, with a holdout interval of
[−0.04510, +0.13333]. Rolling Q5−Q1 moved from **−76.23 to +7.90 bp**
with an interval of [−219.90, +213.78] bp. The earlier −140.63 bp in
2023 was an annual subset of the earlier study. The comparison here
uses the full matched period on each side. A sign change alone does
not establish a change in the underlying effect.

## How the sample was locked

The date rule took the full trading gap between two recorded uses of
real data. The [four-year inputs](../../configs/studies/djia_walk_forward.toml)
end on December 31, 2024, including the unused final tail. The bundled
[stocks](../../data/raw/alpha_vantage_us_equities_daily_ohlcv.csv) and
[SPY return series](../../data/raw/alpha_vantage_spy_benchmark_returns.csv)
both start on December 8, 2025. The earlier Parquet snapshot already
contained the intervening prices. The earlier experiments did not use
those rows for fitting or evaluation.

| Stage | Inclusive dates in 2025 | What enters |
| --- | --- | --- |
| Previous benchmark close | Jan 2 | SPY only, for the first return |
| Stock and benchmark inputs | Jan 3 – Dec 5 | 232 exchange sessions, 6,960 stock bars |
| First training window | Jan 3 – Mar 4 | 40 sessions, starting in cash |
| Completed test windows | Mar 5 – Dec 5 | 32 × 6 sessions, 192 distinct test dates |
| Matched decision closes | Mar 4 – Nov 5 | 172 dates with a full 21-session forward window, including 35 scheduled weekly origins |

We checked the [exchange calendar](https://ir.theice.com/press/news-details/2022/NYSE-Group-Announces-2023-2024-and-2025-Holiday-and-Early-Closings-Calendar/default.aspx)
including the [January 9 closure](https://ir.theice.com/press/news-details/2024/The-New-York-Stock-Exchange-Will-Close-Markets-on-January-9-to-Honor-the-Passing-of-Former-President-Jimmy-Carter-on-National-Day-of-Mourning/default.aspx).
The final 20 decision closes still contribute where shorter outcomes
are available. No label ends after December 5.

The [January 2 roster](../../data/raw/djia_memberships_2025.csv) carries
forward the last effective DJIA events from the [historical membership file](../../data/raw/djia_memberships_2020_2024.csv),
including the [November 2024 changes](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20241101-1475162/1475162_djiadjuaintcdowaes.pdf).
January 2 is the snapshot date. Individual companies joined at different
times. [DIA holdings in January 2025](https://www.sec.gov/Archives/edgar/data/1041130/000175272425067054/NPORT_J906_43164049_0125.htm),
[October 2025](https://www.sec.gov/Archives/edgar/data/1041130/000119312525337088/d55496dn30d.htm)
and [January 2026](https://www.sec.gov/Archives/edgar/data/1041130/000141036826034110/NPORT_J906_76625114_0126.htm)
provide retrospective checks only. The first stock session has no
lagged roster. Each later session has the same 30 eligible names.
For example, the [change history](https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average)
places the next substitution after this period. Verizon belongs in
the 2025 roster. [Alphabet replaced it on June 29, 2026](https://press.spglobal.com/2026-06-23-Alphabet-Set-to-Join-and-Honeywell-International-to-Remain-in-Dow-Jones-Industrial-Average).

The [October 30 spin-off notice](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20251027-1480747/1480747_djiahonspinoct2025.pdf)
kept Honeywell in the DJIA and excluded Solstice. Of 7,162 adjacent stock
and SPY returns, only HON on that date differed by more than `1e-10`
between the unrounded adjusted-close return and the simple cash-dividend
formula, by about 1.02 bp. We applied the same vendor adjustment once,
rebased levels to 100 on January 3 and retained six decimal places.

The [sample lock](../../configs/studies/djia_momentum_holdout.lock.json)
fixed the inputs, parent rules, earlier comparison rows and random
streams before computing holdout signals or outcomes. Its SHA-256 starts
with `9c9511bd22fa84a9`. The [replay reference](../../configs/studies/djia_momentum_holdout_reference.json)
was recorded after deriving the new decisions, weekly rankings and eight
diagnostic tables. It protects reruns. The original scores and winners
never enter training. The unchanged 40-session net-return rule picked
20 days in 20 windows, 10 days in 12 windows and 5 days in none.

## What the short sample can resolve

A repeated negative sign requires two negative estimates, one in each
period. For statistical support, the holdout estimate must also pass
the original two-sided 40-session block test with Holm correction at
5%. We kept all 99,999 draws per method, the original seed, thresholds
and [resampling rules](inference.md#statistical-robustness-of-momentum). Empty
draws for sparse subsets are counted and excluded as before.

The 120 overall, 84 age, 80 market and 20 annual rows yield 608 entries
across two metrics. The [original identity rule](../../src/alphaforge/research/momentum_hypotheses.py)
removes the usual 24 repetitions. In one calendar year all 40 annual
entries also reproduce the common next-close sample. This leaves **544
distinct tests**. As a sensitivity check, adding 160 p-values of one
before applying Holm restores the earlier family size of 704. The four
primary adjusted p-values stay at one under either correction.

| Method | Raw p ≤ 0.05 | Negative among raw | Holm ≤ 0.05 | Negative after Holm | BH ≤ 0.05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20-session bootstrap | 20 | 15 | 1 | 1 | 1 |
| **40-session bootstrap** | **26** | **18** | **0** | **0** | **0** |
| 60-session bootstrap | 38 | 25 | 3 | 2 | 4 |
| Persistent slot permutation | 52 | 34 | 0 | 0 | 0 |

The closest result under the primary method was the ten-session spread
for fixed 5-day momentum in falling, low-volatility markets. It averaged
−340.70 bp over just 16 dates. With 40-session blocks, 9 of 99,455
valid draws reached the tail, giving a Holm p-value of **0.05470**.
With 20-session blocks, 8 of 99,556 did, giving **0.04918**. The
permutation Holm p-value was 1.00000. A borderline result based on so
few dates and tail draws gives little reason to adopt a regime filter.

**Numerical check after the run.** To separate simulation noise from
block-length sensitivity, we counted the possible paths for this one
16-date subset. We grouped starts with identical contributions and
counted combinations on either side of the centered tail cutoff,
conditioning on nonempty paths. The tail fractions at 20 and 40 sessions
were `0.00007825` and `0.00009768`. They straddle the first Holm threshold
of `0.05 / 544 ≈ 0.00009191`. The block choice matters even with exact
counting. We retained the original Monte Carlo results for every test.

At 60 sessions, a sample has two full blocks and a 52-session tail.
Across **5,072,049 nonempty paths**, the mean ranges from −614.04 to
−36.04 bp. Reaching either tail requires a mean at or below −681.39 bp
or at or above zero, up to the tie tolerance. Neither is attainable.
The small reported p-value for this row at 60 sessions reflects that
restriction. The primary five-day results are far from this boundary.

**Limits.** The holdout separates dates within this project. The same
companies and later vendor snapshot can carry common biases into both
periods. This was a local historical lock without an external timestamp.
Forward returns overlap, and a 172-date bootstrap path contains only
four full 40-session blocks and 12 additional dates. The draw count
cannot replace missing market history. The inference conditions on
realized training choices and tests gross signal statistics. It leaves
the profitability of a reversal trade unanswered. Future rule changes
need another untouched period.

## Recheck the holdout

After [running the validation](#validate-momentum-on-the-2025-holdout),
reconstruct the four means from the individual stock rows, then check
Holm on the entire holdout family. The expected counts are one repeated
negative sign and zero supported repeats.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_momentum_holdout")
calendar = read_csv_round_trip(root / "calendar.csv")
dates = calendar.loc[calendar.common, "decision_date"]
scores = read_csv_round_trip(root / "scores.csv")
labels = read_csv_round_trip(root / "labels.csv")
outcome = labels.pivot(index="decision_date", columns="symbol", values="d1_h5").loc[dates]
assert outcome.shape == (172, 30) and outcome.notna().all().all()

tests = read_csv_round_trip(root / "results.csv")
for rule in ("fixed_20", "rolling"):
    group = scores[scores.rule == rule]
    score = group.pivot(index="decision_date", columns="symbol", values="score").loc[dates]
    bucket = group.pivot(index="decision_date", columns="symbol", values="quantile").loc[dates]
    ic = score.rank(axis=1).corrwith(outcome.rank(axis=1), axis=1)
    spread = outcome.where(bucket == 5).mean(axis=1) - outcome.where(bucket == 1).mean(axis=1)
    saved = tests[tests.primary & (tests.rule == rule)].set_index("metric").observed
    np.testing.assert_allclose([ic.mean(), spread.mean()], saved.loc[["rank_ic", "spread"]],
                               rtol=0, atol=1e-12)

assert len(tests) == 544
ordered = tests.sort_values("boot_p")
holm = np.maximum.accumulate(ordered.boot_p.to_numpy() * np.arange(len(tests), 0, -1))
np.testing.assert_allclose(np.minimum(holm, 1), ordered.boot_holm, rtol=0, atol=1e-12)
pairs = read_csv_round_trip(root / "comparison.csv")
main = pairs[pairs.role == "primary"]
repeat = (main.observed_prior < 0) & (main.observed < 0)
assert len(main) == 4 and repeat.sum() == 1
assert (repeat & (main.boot_holm <= .05)).sum() == 0
```

To check the 60-session limit above, enumerate each wrapped start on
the 172-date grid. Keep ineligible dates in place with zero weight.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_momentum_holdout")
calendar = read_csv_round_trip(root / "calendar.csv").query("common")
daily = read_csv_round_trip(root / "daily.csv")
spread = daily.query("rule == 'fixed_5' and delay == 1 and horizon == 10").set_index("decision_date").spread
mask = (calendar.trend.eq("down") & calendar.volatility.eq("low")).to_numpy()
values = np.where(mask, spread.loc[calendar.decision_date], 0)
mean = values.sum() / mask.sum()
assert len(mask) == 172 and mask.sum() == 16

def blocks(length):
    rows = (np.arange(172)[:, None] + np.arange(length)) % 172
    return values[rows].sum(axis=1), mask[rows].sum(axis=1)

# Every pair of full blocks, then every possible truncated third block.
sums, counts = blocks(60)
pair_sum = np.add.outer(sums, sums)
pair_count = np.add.outer(counts, counts)
valid = hits = 0
lower = np.inf
upper = -np.inf
for last, count in zip(*blocks(52), strict=True):
    n = pair_count + count
    x = (pair_sum + last)[n > 0] / n[n > 0]
    lower, upper = min(lower, x.min()), max(upper, x.max())
    valid += len(x)
    hits += np.count_nonzero(np.abs(x - mean) >= abs(mean) - 1e-12)
assert valid == 5_072_049 and hits == 0
assert 2 * mean < lower < upper < 0
print("Support in bp", lower * 10_000, upper * 10_000)
```

## Validate momentum on the 2025 holdout

[Compare the two periods](#momentum-on-the-2025-holdout) using
the unused trading dates between the four-year study and the bundled
Alpha Vantage example. Start with the local Parquet snapshot from
[the four-year study](four-year.md#run-the-frozen-four-year-study). No previous
results directory is required.

```bash
./.venv/bin/python scripts/study_momentum_holdout.py \
  --prices artifacts/multiyear_inputs/prices.parquet \
  --artifact-dir artifacts/djia_momentum_holdout
```

The [runner](../../scripts/study_momentum_holdout.py) checks the [protocol](../../configs/studies/djia_momentum_holdout.toml),
[historical DJIA roster](../../data/raw/djia_memberships_2025.csv),
[earlier estimates](../../configs/studies/djia_momentum_prior.csv) and prepared
inputs against the [pre-outcome lock](../../configs/studies/djia_momentum_holdout.lock.json).
The upstream file changes. A different vintage must reproduce the exact
prepared slice. Once `artifacts/holdout_inputs/` contains both verified CSVs,
omit `--prices` and choose a new or empty output directory for offline replay.
The date boundaries, universe and statistical settings have no CLI overrides.

- [Isolate the calendar](../../src/alphaforge/research/momentum_holdout.py) from
  January 2 through December 5, 2025, including the first SPY close and
  40 training days. Refit on each training window using the frozen rules.
  The [replay reference](../../configs/studies/djia_momentum_holdout_reference.json)
  records the resulting 32 selections, weekly ranks and diagnostic table
  hashes separately from the original sample lock.
- Start with `comparison.csv`. Pair all 40 common next-close estimates by
  rule, delay, horizon and metric. Columns ending in `_prior` refer to
  2021–2024. Use `role == "primary"` for the four five-day tests.
  `negative_repeat` requires both estimates below zero.
  `negative_supported` also requires a holdout Holm p-value at most 0.05
  for the 40-session bootstrap. Spreads are decimal returns.
- Inspect `decisions.csv`, `calendar.csv`, `scores.csv`, `labels.csv` and
  `daily.csv` to trace each estimate. The four diagnostic tables are
  `diagnostics.csv`, `decay.csv`, `regimes.csv` and `yearly.csv`.
  In `aliases.csv`, source `results` points to `diagnostics.csv`.
- The [inference outputs](inference.md#test-the-statistical-robustness-of-momentum)
  retain all 544 distinct holdout tests in `results.csv`. The one-year
  sample makes each annual row identical to its matched counterpart.
  See [the independent checks](#recheck-the-holdout) and
  `momentum_holdout.png` for the side-by-side comparison.

---

Next question · [Do the results transfer from the Dow to the S&P 500?](universes.md)
