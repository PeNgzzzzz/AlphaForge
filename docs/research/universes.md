[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Generalization

# Momentum across stock universes

[Run this study](#compare-momentum-across-stock-universes) · [Data requirements](README.md#generalization)

**The 30-stock sample makes the estimate noisy. The largest change in the
five-day spread comes from refitting the lookback.** Holding the Dow
choices fixed, the spread moved from +5.38 bp in the Dow to +4.87 bp in
the broader pool. Running the same selection procedure on S&P stocks
moved it to −17.38 bp. The paired refit difference was −22.26 bp, with
a pointwise 95% interval of **[−66.22, +10.84] bp**. This sample leaves
considerable uncertainty about the direction of that effect.

- [Separating sample size, stock mix and retraining](#separating-sample-size-stock-mix-and-retraining)
- [Historical membership and size](#historical-membership-and-size)
- [Acquisitions and sensitivity checks](#acquisitions-and-sensitivity-checks)
- [What survives the original statistical test?](#what-survives-the-original-statistical-test)
- [Recheck the cross-universe comparison](#recheck-the-cross-universe-comparison)

![Five-day Rank IC and gross quintile spreads for the Dow, random and size-matched panels and 500 historical S&P stocks](../../artifacts/showcase_sp500_momentum.png)

[Run the comparison](#compare-momentum-across-stock-universes).
The [protocol](../../configs/studies/sp500_momentum.toml) reuses the
[2025 DJIA holdout](holdout.md#momentum-on-the-2025-holdout) on the same dates.
At close `t` the stock has to be a member at `t−1`. Each primary outcome
is the total return from `t+1` through `t+6`. There are 172 common decisions
from March 4 through November 5, including 35 weekly decisions. Returns
can cross folds and stop at the last test close on December 5. Daily
Rank IC uses average ranks for ties. Q5−Q1 compares the strongest and
weakest fifths, with 6 names per end in the Dow and 100 in the S&P test.
The spreads are gross averages, before costs and portfolio construction.

| Five-session endpoint | DJIA | S&P, own rule | S&P 95% interval | Block p | Permutation p | Permutation Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 20d Rank IC | +0.00180 | −0.00016 | [−0.03289, +0.03468] | 0.99289 | 0.98071 | 1.00000 |
| Rolling Rank IC | −0.01083 | −0.02275 | [−0.05990, +0.00878] | 0.20331 | 0.00047 | 0.19364 |
| Fixed 20d Q5−Q1 (bp) | +7.08 | +12.31 | [−23.48, +50.42] | 0.52622 | 0.15151 | 1.00000 |
| Rolling Q5−Q1 (bp) | +5.38 | −17.38 | [−55.73, +13.65] | 0.33374 | 0.03142 | 1.00000 |

Only rolling Rank IC was negative in both universes. All four S&P
40-session block Holm p-values were 1.00000. The two secondary rolling
20-session estimates were positive in both pools. S&P Rank IC was
+0.03277 [−0.01235, +0.07472] and the spread was +86.38 bp
[−11.60, +177.84], compared with +0.04448 and +7.90 bp in the Dow.

## Separating sample size, stock mix and retraining

The first five rows below use the original DJIA lookback for each
decision. The final row refits on the S&P sample. Both use 40 training
sessions, six test sessions and the same 5/10/20-day candidates, weekly
top-two portfolio, turnover rules, costs and net cumulative return
criterion. The Dow selected 5/10/20 days in 0/12/20 folds. The S&P
counts were 2/22/8. Choices differed in 14 of 32 folds and on 78 of 172
common dates. No selection takes place inside a random draw.

| Rolling path | Rank IC | Q5−Q1 (bp) | IC change vs previous row [95%] | Spread change (bp) [95%] |
| --- | ---: | ---: | ---: | ---: |
| D · DJIA | −0.01083 | +5.38 | | |
| M · Size-matched 30 | +0.01135 | +9.62 | +0.02218 [−0.02159, +0.07078] | +4.24 [−45.12, +55.75] |
| E · Random 30, same size pool | −0.00261 | +7.98 | −0.01396 [−0.03966, +0.01502] | −1.64 [−42.74, +44.18] |
| U · Random 30, full core | −0.00400 | +4.84 | −0.00140 [−0.00440, +0.00215] | −3.14 [−6.57, +0.90] |
| P · All 500 with Dow choices | −0.00434 | +4.87 | −0.00033 [−0.00159, +0.00078] | +0.03 [−2.24, +2.85] |
| R · All 500 with S&P choices | −0.02275 | −17.38 | −0.01841 [−0.05494, +0.01129] | −22.26 [−66.22, +10.84] |

The five steps add to R−D on each date before rounding. The total
rolling difference was −0.01192 [−0.06001, +0.03542] in IC and −22.76
[−82.66, +29.26] bp in spread. The intervals resample the **daily
differences** in the same 40-session blocks, conditional on the realized
winners and draws. They are descriptive, pointwise intervals. The order
of the steps matters.

- **Breadth.** P−U is small for both rules. For fixed 20d the difference
  was −0.00001 in IC and +0.13 bp in spread. But the middle 90% of
  the rolling U paths ranged from −0.05208 to +0.04517 in IC and from
  −55.11 to +69.69 bp in spread. The actual Dow lies inside both ranges.
  These percentiles measure dispersion across stock samples on fixed
  dates. They cannot measure uncertainty across market cycles. As a
  numerical check, the standard deviations across the 2,048 rolling U
  path means divided by √2,048 are 0.00065 in IC and 0.86 bp in spread.
  The P−U differences are smaller than this simulation noise.
- **Size mix.** E and M draw only from names with historical ranks outside the Dow.
  E−M removes the Dow size tilt. U−E separately restores the Dow names
  and entrants without ranks. At fixed 20d, matching size raised the
  random-panel mean IC from +0.00111 to +0.02015. The rolling change was
  also positive, with an interval spanning zero. M−D still includes sector,
  issuer and within-bin differences. The two indices both cover
  [US large caps](https://www.spglobal.com/spdji/en/research-insights/index-literacy/the-sp-500-and-the-dow/).
  This design cannot establish a small-cap effect or isolate size causally.
- **Sampling.** Each of 2,048 draws assigns a persistent random priority
  to every security, shared across dates, controls and rules. Select
  without replacement among the day's eligible names, then rerank
  signals and returns **inside each 30-stock panel**. Entrants can enter
  only after the original lag. The same date always has the same weight.
  `control_draws.csv` retains each full path mean. `panels.csv` reports
  quantiles and the fraction at or below the observed Dow mean.

## Historical membership and size

The [event ledger](../../data/raw/sp500_memberships_2025.csv) starts on January 2
with 503 securities, including separate share classes. It uses the
[sp500-data](https://github.com/Johnbrick123/sp500-data) reconstruction
of start-inclusive, end-exclusive membership intervals. It retains
all 518 provider identifiers seen through December 5, including 15
subsequent additions and 15 removals. Symbols can be normalized across
renames. A provider identifier need not have been the exchange ticker
on the historical date.

| Effective dates in 2025 | Added | Removed |
| --- | --- | --- |
| [Mar 24](https://press.spglobal.com/2025-03-07-DoorDash%2C-TKO-Group-Holdings%2C-Williams-Sonoma-and-Expand-Energy-Set-to-Join-S-P-500-Others-to-Join-S-P-100%2C-S-P-MidCap-400-and-S-P-SmallCap-600) | DASH, EXE, TKO, WSM | BWA, CE, FMC, TFX |
| [May 19](https://press.spglobal.com/2025-05-12-Coinbase-Global-Set-to-Join-S-P-500/) | COIN | DFS |
| [Jul 9](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250702-1478699/1478699_jnpr5.pdf), [Jul 18](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250714-1478894/1478894_5-anss.pdf), [Jul 23](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250718-1478910/1478910_hes5.pdf) | DDOG, TTD, XYZ | JNPR, ANSS, HES |
| [Aug 28](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20250825-1479699/1479699_wba5-ppbi6.pdf) | IBKR | WBA |
| [Sep 22](https://press.spglobal.com/2025-09-05-AppLovin%2C-Robinhood-Markets-and-Emcor-Group-Set-to-Join-S-P-500-Others-to-Join-S-P-100%2C-S-P-MidCap-400-and-S-P-SmallCap-600) | APP, EME, HOOD | CZR, ENPH, MKTX |
| [Oct 30–31 and Nov 3–4](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20251027-1480741/1480741_hon-dd-5-spin.pdf) | SOLS on Oct 30, Q on Nov 3 | KMX on Oct 31, EMN on Nov 4 |
| [Nov 28](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20251124-1480959/1480959_ipg-pinc-hbi-56.pdf) | SNDK | IPG |

**Relative size.** [SPY](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy)
tracks the float-adjusted index. The [size file](../../data/raw/spy_size_ranks_20241231.csv)
orders the 503 common stock rows of its [December 31, 2024 schedule](https://www.sec.gov/Archives/edgar/data/884394/000175272425043826/NPORT_J905_96606633_1224.htm)
by descending holding value. The [filing date](https://www.sec.gov/Archives/edgar/data/884394/000175272425043826/0001752724-25-043826-index.htm)
was February 27, before the first decision. These ranks enter only
the sampling controls, never training, signals or labels. They proxy for
relative security size at one date. They omit later changes in free float
and do not consolidate share classes.

`schedule_position` counts stock lines from one in filing order. For 475
lines the holding value divided by shares matched a unique year-end
close to the cent. The remaining 28 used issuer names to resolve price
collisions or different split bases. The 503 values sum to
$626,203,546,105. The lock hashes the integer dollar values in schedule
order with a line feed after each. Decile `1 + (rank−1) × 10 // 503`
puts 22, 4, 3 and 1 Dow stocks in the first four bins. The first bin
leaves only 29 other securities before the daily filters. All four
largest securities belong to the Dow. Even exact decile counts leave
important size differences within the first bin.

**Historical coverage.** The first SPY close is January 2. The 232 stock
sessions start January 3. Real quotes begin later for SNDK (February 13),
SOLS (October 30) and Q (November 3). Pre-distribution quotes for the
last two are excluded. A name needs a real close and a complete 21-close
history, or the full history since January 3 during initial warm-up.
The first session has no lagged pool. Eight in-index stock-days lack
quotes before formal removal. The pipeline never fills these gaps.

**Backdated valuation.** As a post-run data check, we compared 118,692
adjacent adjusted returns with `(close + dividends) / prior close − 1`.
Six differed by more than `1e−10`. The [vendor's distribution ledger](https://raw.githubusercontent.com/Johnbrick123/sp500-data/main/spinoffs.csv)
accounts for stock distributions on LEN, WDC, J, FTV, HON and DD.
In particular, the January 21 LEN adjustment uses Millrose's February 7
close of $26.74. [Lennar completed the spin-off that day](https://investors.lennar.com/press-releases/2025/02-07-2025).
The unmodified historical series contains information unavailable in
January. All test decisions and training cutoffs come after February 7.

As a separate publication check, we mask LEN scores from January 21
through February 6 and rebuild the candidate targets. Its best ranks
were 22, 5 and 191 for the 5/10/20-day rules. It had no earlier target,
and all weights matched exactly. This protects the top-two training
paths here. Training IC is a retrospective diagnostic and plays no role
in selection. The check cannot certify a point-in-time price feed.

The original five equal groups and whole-slot permutations require a
constant size divisible by five. Daily eligibility ranged from 501 to
503. We keep the first 500 in ascending SHA-256 order of `sp500-v1:`
followed by the provider symbol. Only NUE, AVY and MTB were ever left
out by this rule. Across the 172 common dates, 86,000 of 86,499 eligible
observations entered the test. The wider check keeps every eligible
name for IC and uses the strongest and weakest `floor(n/5)` for the spread.

## Acquisitions and sensitivity checks

All 119,210 real bars use the parent adjusted-close convention, indexed
to 100 at the first retained quote and rounded to six decimals. The
[acquisition schedule](../../data/raw/sp500_exits_2025.csv) covers permanent
quote endings. A cohort already ranked keeps its claim, even if the
security leaves before the outcome starts. No claim is a tradable price.
The table records the first missing trading session and consideration
per target share.

| Target | Session | Cash (USD) | Shares received | Source |
| --- | --- | ---: | --- | --- |
| DFS | May 19 | 0 | 1.0192 COF | [Capital One](https://www.sec.gov/Archives/edgar/data/927628/000119312525125037/d942157dex993.htm) |
| JNPR | Jul 2 | 40.00 | — | [HPE](https://www.sec.gov/Archives/edgar/data/1645590/000164559025000101/hpe-20250731.htm) |
| ANSS | Jul 17 | 199.91 | 0.3399 SNPS | [Synopsys closing terms](https://www.sec.gov/Archives/edgar/data/883241/000114036125026139/ef20051970_8k.htm) |
| HES | Jul 18 | 0 | 1.025 CVX | [Chevron](https://www.sec.gov/Archives/edgar/data/93410/000095014225001952/eh250641115_s3.htm) |
| WBA | Aug 28 | 11.45 | — | [Walgreens closing terms](https://www.sec.gov/Archives/edgar/data/1618921/000119312525190603/d87240d8k.htm) |
| IPG | Nov 28 | 0 | 0.344 OMC | [Omnicom](https://www.sec.gov/Archives/edgar/data/29989/000002998926000006/omc-20251231.htm) |

Convert the last unrounded target index level to units per dollar
using its last nominal close. Mark stock consideration at the successor's
first close on the stated date and use its subsequent adjusted-close
ratios. Allow fractional shares and hold cash without interest. Round
the combined level to six decimals. The 525 resulting marks stay in
`claim_levels.csv`. The regular stock file contains no post-exit rows.
The base case assigns zero to WBA's contingent right, with a separate
upper scenario of $3 immediately. These conventions omit settlement
frictions and the uncertain timing and value of that right.

Among 86,000 five-day labels, five start and 30 end on a claim. The
quoted-start check excludes all five affected dates from the diagnostic
only. All four checks retain the core S&P winners, so removing the Dow
tests membership overlap in scoring while leaving training fixed.

| Sensitivity | Dates | Fixed 20d IC | Fixed spread (bp) | Rolling IC | Rolling spread (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All scoreable names | 172 | −0.00048 | +11.82 | −0.02279 | −17.97 |
| 500 seats less the Dow | 172 | −0.00038 | +12.81 | −0.02225 | −17.02 |
| WBA maximum | 172 | −0.00003 | +12.59 | −0.02279 | −17.38 |
| All starts quoted | 167 | −0.00462 | +8.80 | −0.02484 | −19.42 |

## What survives the original statistical test?

The [lock](../../configs/studies/sp500_momentum.lock.json) with SHA-256 prefix
`8d9d6f1028482871` fixed the protocol, parent references, prepared slices,
membership, size, acquisition and random streams after data coverage
checks and before computing S&P signal results. The
[replay reference](../../configs/studies/sp500_momentum_reference.json)
records the subsequent winners, weekly ranks, daily selection mask and
eight diagnostic tables. This is a local retrospective record. It has
no external timestamp. Both universes share a provider vintage, market
dates and stocks. On the earlier November 2020 to December 2024 input
grid the same source has 24 missing in-index quotes, 330 Kaggle rows
and two patched rows. The original price-source rules exclude those
substitutes. This comparison covers 2025 only.

The [original inference procedure](inference.md#statistical-robustness-of-momentum)
uses 99,999 draws per method. The 608 aliases collapse to the same 544
distinct tests as the time holdout. Holm and BH adjustments apply to
the full family separately for each method. The prespecified decision
uses the two-sided 40-session block test with Holm at 5%.

| Method | Raw p ≤ 0.05 | Holm ≤ 0.05 | Negative after Holm | BH ≤ 0.05 |
| --- | ---: | ---: | ---: | ---: |
| 20-session blocks | 18 | 2 | 2 | 2 |
| **40-session blocks** | **25** | **0** | **0** | **2** |
| 60-session blocks | 37 | 2 | 2 | 2 |
| Persistent slot permutations | 290 | 108 | 68 | 266 |

The methods address different uncertainties. Blocks resample the
realized time series of daily statistics, preserving gaps in each
subset. There are just four full 40-session blocks plus 12 sessions per
common draw. Permutations hold those market dates and choices fixed
while reassigning entire outcome histories among 500 slots. They rely
on exchangeability across securities with different industries,
volatilities and sizes. A large cross-section can make that reference
distribution narrow even when the time-series estimate is imprecise.
None of the four focal tests passed Holm under either method.

The two rows sensitive to block length were fixed 5d momentum with
next-close 10-session outcomes in the down, low-volatility state. There
were only 16 origins, 12 clustered in the first 12 sessions. Both Holm
values were 0.04918, 0.05470 and 0.00546 for 20, 40 and 60 sessions
respectively. For 60 sessions the [same enumeration used for the Dow](holdout.md#recheck-the-holdout)
gives 5,072,049 valid block triples. The possible means range from
−0.25799 to −0.03250 for IC and −467.88 to −62.57 bp for spread. Neither
range can reach zero or twice the observed mean, the two tail
boundaries for a centered draw. Zero exceedances here reflect limited
resampling support. These rows remain exploratory.

As a post-run check on simulation error, we also counted both tails of
the 40-session scheme exactly, conditional on nonempty samples. Split
each draw into two pairs of full blocks and a 12-day tail, then count
ordered sums on either side of the thresholds. The fractions for the
two sparse rows were 0.00010144 and 0.00009768, both above the first
Holm threshold of 0.05/544. For the four primary rows, in the order of
the first table, the fractions were 0.99276, 0.20188, 0.52675 and
0.33201. These checks leave the prespecified Monte Carlo procedure and
its conclusions unchanged.

## Recheck the cross-universe comparison

After [running the study](#compare-momentum-across-stock-universes),
this check reconstructs the rolling IC and spread from stock-level rows,
the control averages from the saved draws and the paired effects from
daily observations. Use the project environment from the repository root.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/sp500_momentum")
def read(key):
    return read_csv_round_trip(root / f"{key}.csv")

focal = read("comparison").query("primary")
assert len(focal) == 4 and focal.negative_repeat.sum() == 1
assert not focal.negative_supported.any() and focal.boot_holm.eq(1).all()
dates = read("calendar").query("common").decision_date
scores = read("scores").query("rule == 'rolling'")
sample = scores[scores.decision_date.isin(dates)].merge(
    read("labels")[["decision_date", "symbol", "d1_h5"]],
    on=["decision_date", "symbol"], validate="one_to_one",
)
assert len(sample) == 172 * 500 and sample.d1_h5.notna().all()
by_day = sample.groupby("decision_date")
assert by_day.symbol.nunique().eq(500).all()
ranks = by_day[["score", "d1_h5"]].rank(method="average")
centered = ranks - 250.5
cross = (centered.score * centered.d1_h5).groupby(sample.decision_date).sum()
ss = (centered ** 2).groupby(sample.decision_date).sum()
ic = cross / np.sqrt(ss.score * ss.d1_h5)
groups = sample.groupby(["decision_date", "quantile"]).d1_h5.mean().unstack()
observed = focal.query("rule == 'rolling'").set_index("metric").sp500
assert abs(ic.mean() - observed["rank_ic"]) < 1e-12
assert abs((groups[5] - groups[1]).mean() - observed["spread"]) < 1e-12

daily, draws, effects = read("panel_daily"), read("control_draws"), read("effects")
random = draws.query("panel == 'random_30' and rule == 'rolling'")
mc_se = random[["rank_ic", "spread"]].std() / np.sqrt(len(random))
print("Monte Carlo SE for U", mc_se.rank_ic, mc_se.spread * 10_000, "bp for spread")
for test in focal.itertuples():
    panel = daily[(daily.rule == test.rule) & (daily.metric == test.metric)]
    assert panel.decision_date.nunique() == len(panel) == 172
    np.testing.assert_allclose(panel[["djia", "sp500"]].mean(), [test.djia, test.sp500])
    for control in ["random_30", "eligible_30", "matched_30"]:
        paths = draws[(draws.rule == test.rule) & (draws.panel == control)]
        assert len(paths) == paths.draw.nunique() == 2048
        assert abs(paths[test.metric].mean() - panel[control].mean()) < 1e-12
    parts = effects[(effects.rule == test.rule) & (effects.metric == test.metric)]
    changes = []
    for step in parts[parts.effect != "total"].itertuples():
        delta = panel[step.left] - panel[step.right]
        assert abs(delta.mean() - step.difference) < 1e-12
        changes.append(delta)
    assert len(changes) == 5
    np.testing.assert_allclose(sum(changes), panel.sp500 - panel.djia, atol=1e-12)
print(focal[["rule", "metric", "djia", "sp500", "boot_holm", "perm_holm"]])
```

## Compare momentum across stock universes

Use the [same price snapshot](four-year.md#run-the-frozen-four-year-study) to replay
the DJIA and historical S&P 500 on the same 2025 sessions. This is a
cross-universe comparison on previously studied dates. No earlier results
directory is required.

```bash
./.venv/bin/python scripts/study_sp500_momentum.py \
  --prices artifacts/multiyear_inputs/prices.parquet \
  --artifact-dir artifacts/sp500_momentum
```

The [runner](../../scripts/study_sp500_momentum.py) checks the
[protocol](../../configs/studies/sp500_momentum.toml), the
[input and simulation lock](../../configs/studies/sp500_momentum.lock.json)
and the [replay reference](../../configs/studies/sp500_momentum_reference.json).
It verifies the earlier study and the four prepared files across
`artifacts/holdout_inputs/` and `artifacts/sp500_inputs/`. A revised
snapshot must reproduce those files exactly. For offline replay, omit
`--prices` once the verified slices exist. Each run needs a new or empty
output directory. The 500-slot permutation tables use several GB of RAM
during construction.

- Read [the results and source notes](#momentum-across-stock-universes)
  alongside `sp500_momentum.png`. Start with the four primary rows of
  `comparison.csv`. The columns `djia` and `sp500` are means for the two
  pools. Inference columns refer to the S&P sample. The full family of 544
  tests and its [diagnostic and inference tables](holdout.md#validate-momentum-on-the-2025-holdout)
  remain available. Spreads in the CSV files are decimal returns.
- Audit the [historical membership events](../../data/raw/sp500_memberships_2025.csv)
  in `coverage.csv`. Membership lags one session. The
  [selection logic](../../src/alphaforge/research/momentum_universe.py) keeps 500
  securities by a fixed, price-independent priority for equal quintiles.
  `panels.csv` also reports all eligible names and the result without Dow
  stocks. [Acquisition terms](../../data/raw/sp500_exits_2025.csv) produce
  [separate label values](../../src/alphaforge/data/exit_claims.py). Check
  `exit_exposure.csv` for missing start and end quotes in each cohort.
  `metadata.json` records a separate check of a backdated Lennar
  distribution. Publication stops if masking its affected early scores
  changes any training target or if Lennar could have been held.
- Compare `djia_decisions.csv`, `decisions.csv` and `candidates.csv` to
  trace the rolling choices. The [paired comparisons](../../src/alphaforge/research/momentum_comparison.py)
  keep the Dow lookback path through the stock-pool changes, then refit on
  S&P stocks. `effects.csv` gives the five differences and their sum,
  each with a paired 40-session block interval. `panel_daily.csv` retains
  the 172 aligned observations for each primary metric.
- The [sampling code](../../src/alphaforge/analytics/universe_controls.py)
  uses one set of persistent priorities across panels and rules. The
  [historical SPY ranks](../../data/raw/spy_size_ranks_20241231.csv) enter only
  the size controls. Inspect `control_draws.csv` for the 2,048 path means
  per rule and control. [Recheck the paired estimates](#recheck-the-cross-universe-comparison)
  from these outputs.

---

Next question · [How do the three size groups compare within industries?](market-cap.md)
