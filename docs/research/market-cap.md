[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Generalization

# Momentum across market caps

[Run this study](#compare-momentum-across-market-caps) · [Data requirements](README.md#generalization)

**The five-day spread is weaker among smaller stocks on several
comparisons. The sample does not establish a stable size effect.**
After matching industries and sample counts, rolling Rank IC was
−0.02057, −0.01942 and −0.02028 across the 500, 400 and 600.
The corresponding gross spreads fell from −17.49 to −28.84 to −55.23 bp.
Within the MidCap 400, however, the smaller half outperformed the
larger half by 23.20 bp on this measure. None of the 36 paired tests
passed the prespecified 5% Holm threshold.

- [How much evidence is there for a size gradient?](#how-much-evidence-is-there-for-a-size-gradient)
- [Industry matching and inference](#industry-matching-and-inference)
- [Reconstructing the three stock pools](#reconstructing-the-three-stock-pools)
- [What the size and industry controls measure](#what-the-size-and-industry-controls-measure)
- [Prices, settlements and local training](#prices-settlements-and-local-training)
- [Recheck the size comparison](#recheck-the-size-comparison)

![Paired market-cap differences for two lookbacks and nine size comparisons, with 40-session bootstrap intervals](../../artifacts/showcase_cap_momentum.png)

[Reproduce the comparison](#compare-momentum-across-market-caps).
The study reuses the 172 common decisions from March 4 through November 5,
2025. At close `t`, rank eligible stocks by trailing return. Measure the
return from `t+1` through `t+6`. Each entry below averages daily
cross-sections. Rank IC is Spearman correlation. Q5−Q1 is the gross
return of the strongest fifth minus the weakest fifth. The spreads
exclude fees, slippage and portfolio constraints.

The fixed rule uses 20 sessions. The rolling rule applies the **same
S&P 500 lookback on every panel for each date**, including before any
local training interruption. This isolates changes in the cross-section
from changes in the training winner. Two [missing exit prices](#prices-settlements-and-local-training)
prevented a full independent refit in the original MidCap and SmallCap runs.
The [settlement study](settlement.md#exit-settlement-and-local-retraining) completes
both paths while preserving these common-lookback results.

| Panel, large / middle / small | Fixed Rank IC | Rolling Rank IC | Fixed spread (bp) | Rolling spread (bp) |
| --- | --- | --- | --- | --- |
| Full index seats | −0.00016 / −0.00342 / −0.00662 | −0.02275 / −0.01396 / −0.01652 | +12.31 / −7.68 / −7.35 | −17.38 / −11.74 / −24.81 |
| Rated opening stocks | +0.00048 / −0.00552 / −0.00415 | −0.02067 / −0.01584 / −0.01603 | +13.66 / −4.86 / −6.57 | −14.12 / −14.06 / −30.25 |
| Equal counts | +0.00047 / −0.00576 / −0.00443 | −0.02069 / −0.01606 / −0.01634 | +14.04 / −6.68 / −7.57 | −13.65 / −15.88 / −32.66 |
| Industry-matched indices | +0.00144 / −0.00817 / −0.00086 | −0.02057 / −0.01942 / −0.02028 | +15.51 / −20.70 / −11.32 | −17.49 / −28.84 / −55.23 |
| Industry-matched cap thirds | +0.00520 / −0.00928 / +0.00272 | −0.01757 / −0.02112 / −0.01954 | +18.22 / −16.58 / −7.30 | −13.53 / −26.75 / −58.01 |

The first four rows use historical index membership. The last pools
the rated securities and uses the same opening dollar cutoffs across
indices. The fixed-rule IC ordering in the full indices disappears
after matching. The S&P 500 has 49 rated stocks in the middle third.
The SmallCap 600 has 122 there. The distinctions between index
membership and measured size matter even for the sign of small-minus-large
rolling IC.

## How much evidence is there for a size gradient?

Each cell is **smaller minus larger** with a pointwise 95% interval from
the paired 40-session circular block bootstrap. Positive values mean the
signal response is stronger in the smaller group. Column headings refer
to the two ways of forming groups, both with identical industry counts.

| Endpoint | 600 minus 500 | Small minus large dollar-cap third |
| --- | ---: | ---: |
| Fixed Rank IC | −0.00230 [−0.03891, +0.03886] | −0.00248 [−0.04419, +0.03915] |
| Rolling Rank IC | +0.00029 [−0.04139, +0.03888] | −0.00197 [−0.04577, +0.04070] |
| Fixed spread (bp) | −26.83 [−94.41, +48.59] | −25.52 [−101.61, +50.88] |
| Rolling spread (bp) | −37.74 [−116.48, +37.23] | −44.49 [−130.51, +35.33] |

Both spread gaps were negative in each 86-date half. All four Rank IC
gaps reversed sign between March 4–July 7 and July 8–November 5.
The halves share market history and forward windows can overlap the
cut. They are descriptive checks only.

| Smaller minus larger within each industry | Fixed Rank IC | Rolling Rank IC | Fixed spread (bp) | Rolling spread (bp) |
| --- | ---: | ---: | ---: | ---: |
| Within the 500 | −0.03143 | −0.01310 | −19.21 | −13.66 |
| Within the 400 | +0.00243 | +0.01078 | +15.22 | +23.20 |
| Within the 600 | +0.00104 | −0.01428 | −26.84 | −87.31 |

The strongest individual result is **−87.31 bp** within the SmallCap
600. Its two rolling spreads are −98.62 and −11.32 bp. The difference
shrinks from −136.62 bp in the first half to −37.99 bp in the second.
The associated Rank IC difference moves from −0.03055 to +0.00200.
The spread's pointwise interval excludes zero, but its statistical
support depends on the block length and multiplicity adjustment.

| Block length | Raw two-sided p | Holm across 36 | Paired tests passing Holm |
| --- | ---: | ---: | ---: |
| 20 sessions | 0.00706 | 0.25416 | 0 |
| **40 sessions (primary)** | **0.00275** | **0.09900** | **0** |
| 60 sessions | 0.00019 | 0.00684 | 1 |

As a check on Monte Carlo error, I counted the exact two-sided tails
using sorted sums of full blocks and the last partial block. There are
172⁵ possible start sequences at 40 sessions and 172³ at 60. The
corresponding exact Holm values were 0.10288 and 0.00794. The decisions
agree with the simulation for all 36 tests at both lengths. This check
addresses simulation noise only. It does not create more market cycles.

**The stability rule failed on all four endpoints.** For each rule and
metric the [protocol](../../configs/studies/cap_momentum.toml) requires the same
strict direction for all nine differences. Both outer differences must
keep that sign in each half and both must pass Holm on the full sample.
All four endpoints must agree to claim an overall gradient. Even the
rolling spread, negative in eight of nine comparisons, fails the direction
test. The data leave room for economically large differences in either
direction. This is a comparison of stocks on previously studied dates,
with no new independent time period or causal identification.

## Industry matching and inference

1. Use the historical seats at each decision. Exclude stocks without
   opening classifications from the controls only. In each industry,
   take the largest even count available in **all six groups** of the
   three indices and three cap thirds. A missing group gives a zero
   quota. This produces 190–198 stocks per group across 36–37 industries
   per day, and 95–99 stocks in each within-index half. Inference is
   conditional on this support. The highest and lowest signal groups
   can still have different industry weights.
2. Sample without replacement using [persistent symbol priorities](../../src/alphaforge/analytics/cap_controls.py)
   across dates, rules and groups. Draw an equal-count control from
   each rated index without industry quotas. For the within-index test,
   divide **the same selected names** by size within each industry, then
   rerank the whole lower and upper panels separately. Use average ranks
   in Spearman and ticker order on tied scores for the extreme
   `floor(n / 5)` stocks on each side.
3. Average 2,048 responses per date. Compare the two adjacent differences
   and the outer difference for both classifications, plus the three
   within-index differences. The paired unit is the date. The bootstrap
   resamples all 36 difference series together with 99,999 common draws,
   a centered absolute tail, the parent tie tolerance and plus-one
   correction. Apply Holm within each block length. The 40-session rule
   determines the outcome. BH and the other lengths are sensitivity checks.
4. The 2,048 draw paths measure stock-sampling variability. For the
   rolling spread, Monte Carlo standard errors from paired path means
   are 0.41 bp for 600−500, 0.35 bp for dollar thirds and 0.74 bp for
   the two SmallCap halves. These are much smaller than the uncertainty
   across dates. The samples share dates, and the index and cap panels
   also share many stocks.

All twelve primary rows in the three **separate** index families had
40-session bootstrap Holm p-values of 1. The MidCap family has one
other rejection, a positive fixed 20-day signal spread over a 20-session
holding period in only nine rising, high-volatility observations. This
small regime cell does not test a difference in size. Within-index slot
permutations condition on the realized path and rely on exchangeability.
Neither they nor differences between two index p-values establish
a paired size effect.

## Reconstructing the three stock pools

The [protocol](../../configs/studies/cap_momentum.toml) and
[input lock](../../configs/studies/cap_momentum.lock.json) preserve the prior
S&P 500 design and replay reference. I had seen the Dow and S&P results
and inspected constituent records, data coverage, corporate actions,
size estimates and common industry support before freezing the new
comparison. The separate [replay reference](../../configs/studies/cap_momentum_reference.json)
records the resulting diagnostics and paired tables. These local hashes
detect changes. They provide no external timestamp.

- Start with the common stock schedules for iShares
  [IVV](https://www.sec.gov/Archives/edgar/data/1100663/000175272425043800/iSh_Core_SP_500_Pt_F.htm),
  [IJH](https://www.sec.gov/Archives/edgar/data/1100663/000175272425041393/252048BR123124.htm) and
  [IJR](https://www.sec.gov/Archives/edgar/data/1100663/000175272425041377/252050BR123124.htm) as of
  December 31, 2024. The funds filed on February 27, February 26 and
  February 26, 2025, respectively, before the March 4 decision. The
  common stock totals were $584,809,658,368, $94,616,879,010 and
  $85,868,820,750. Retain the prior [S&P 500 roster](../../data/raw/sp500_memberships_2025.csv).
  For IJR remove two $5 OmniAb earnout positions and the departing
  Revelyst line. The schedule also included [Grid Dynamics](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20241226-1475832/1475832_6gear.pdf),
  which entered on January 2. This reconstruction uses historical fund
  holdings and index notices as evidence. It is subject to manual mapping
  error and fund tracking differences.
- The [400 history](../../data/raw/sp400_memberships_2025.csv) begins with
  401 securities and records 25 replacements, covering 426 identifiers.
  The [600 history](../../data/raw/sp600_memberships_2025.csv) begins with
  602 and records 52 replacements, covering 654. The extra lines include
  share classes. Each post-opening change links to the index provider's
  announcement. The date is its effective session. The controls use the
  same one-session lag as the full panels. A transfer cannot put a name
  in two indices on one date. [IBTX](https://www.spglobal.com/spdji/en/documents/indexnews/announcements/20241230-1476018/1476018_6-ibtx.pdf)
  exited on January 3, the first input day. It remains in the opening
  audit and has no price or seat. The first session has no lagged seat.
- As in the [500 study](universes.md#momentum-across-stock-universes), require a
  quote at the decision close, prior-session eligibility and continuous
  price history through the longest lookback, using all available sessions
  during the initial warm-up. Select 500, 400 and 600 seats by the locked
  per-index symbol hashes, independent of return, size and industry.
  The rolling rule fits 5, 10 and 20 sessions on the preceding 40 sessions
  and applies the winner for six sessions. The 32-fold design retains the original
  weekly portfolio, execution, transaction cost and turnover assumptions.
  Each full pool keeps its own 544-test family and persistent-slot
  permutation check. The paired size tests share dates and do not assume
  stocks in different size groups are exchangeable.

## What the size and industry controls measure

The [classification file](../../data/raw/sp1500_classification_20241231.csv)
records the position in each common stock schedule, its industry heading,
fund shares, dollars and source filing dates. The 73 industry headings
are fixed. No current sector or capitalization is applied to past dates.
Estimate December 31 issuer equity value as
`(fund dollars / fund shares) × disclosed shares outstanding × share multiplier`.
This recovers a common dollar price basis across funds. The results
approximate total equity value. They can differ from contemporaneous
shares outstanding and free-float market cap.

For the share count use the latest matched
[SEC company fact](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
for `EntityCommonStockSharesOutstanding` from the
[frozen extract](https://huggingface.co/datasets/DenyTranDFW/edgar_xbrl_companyfacts/blob/e4088db1b10363c29719508935991a851587d17c/EntityCommonStockSharesOutstanding.parquet).
Use 10-Q, 10-K or 20-F including amendments, observation dates from
July through December 2024 and filings from August 1 through December 31.
Sort by observation date, filing date and accession. Each retained line
includes the issuer CIK and accession. Bring seven disclosures to the
year-end share basis using [ANET ×4](https://investors.arista.com/Communications/Press-Releases-and-Events/Press-Release-Detail/2024/Arista-Networks-Completes-Four-for-One-Stock-Split-2024-UzV4VbnUJu/default.aspx),
[CBSH ×1.05](https://www.sec.gov/Archives/edgar/data/22356/000002235625000024/a2024commercebankannualrep.pdf#page=13), [CRVL ×3](https://www.sec.gov/Archives/edgar/data/874866/000119312524285219/d872268dex991.htm),
[ETR ×2](https://www.entergy.com/wp-content/uploads/Form-8937_2024-Stock-Split_Signed.pdf#page=1), [PANW ×2](https://investors.paloaltonetworks.com/static-files/ec55c520-746a-481c-89f5-36f78be32a87#page=11),
[PATK ×1.5](https://ir.patrickind.com/investor-news-events/press-releases/detail/271/patrick-industries-inc-announces-three-for-two-common-stock-split) and [TSCO ×5](https://ir.tractorsupply.com/investor-relations/resources/investor-faqs/default.aspx).

| Opening index | Rated / total | Median ($bn) | Large third | Middle third | Small third |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 | 459 / 503 | 36.99 | 410 | 49 | 0 |
| 400 | 358 / 401 | 6.98 | 43 | 283 | 32 |
| 600 | 544 / 602 | 2.05 | 0 | 122 | 422 |

The size controls exclude 142 names without one usable share fact
(including unmatched identifiers and share classes), two apparent unit
errors (CPK and HXL) and one pre-combination count (TTGT). These
exclusions leave 1,361 securities. The opening thirds have 454, 454 and
453 stocks from smallest to largest, with breaks near $3.39bn and
$12.67bn. Assign once by ascending size and then ticker, using
`floor(3 × zero-based rank / 1361)`. The output encodes large as 0,
middle as 1, small as 2 and unavailable as −1. A rated stock carries
its opening information across transfers. Later additions without opening
data can still enter the full-index tests. The disclosures enter only
the controls, after the full-index training and signal calculation.

## Prices, settlements and local training

The S&P 500 data and results still come from the [prior vintage](universes.md#momentum-across-stock-universes).
For the 400 and 600 I used historical dollar OHLCV, cash dividends and
splits from [DoltHub stocks](https://www.dolthub.com/repositories/post-no-preference/stocks)
at commit `oovl8acu4pconq16mv7iflpoke2t3d27`. The four local source slices
hold 243,945 price rows, 2,357 dividends, 15 splits and 59
[secondary quotes](../../data/raw/sp1000_supplements_2025.csv). The last come
from the [pinned Yahoo archive](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/tree/27903a4981c9b3d7d339b186f0a5e051a14ad4b1/data/US).
They cover 43 same-session exceptions, including a zero-volume PRK
record, plus 16 [post-Nasdaq LNWO marks](https://explore.investors.lnw.com/resources/investor-faqs).
The six SNDK quotes in the supplement need an eightfold price conversion
to restore the contemporary share basis. Volumes move inversely.
The [price conventions](../../configs/studies/cap_prices.toml) specify the
ticker mappings, start dates, two share conversions and IAC's distribution.
The identifiers B and WOLF require explicit dates to separate unrelated
or replacement shares.

The [price builder](../../src/alphaforge/data/cap_prices.py) reinvests cash
and stock distributions at the ex-date close. Each return factor is
`(close × new shares per old share + cash + stock distribution value) / previous close`.
The first genuine close sets the index to 100 and published OHLC
levels use six decimals. The [cash ledger](../../data/raw/sp1000_cash_2025.csv)
replaces 22 amounts and adds seven missing payments. It checks the
original amount before each change. There are 97,611 MidCap and
149,462 SmallCap price rows, including pre-entry history. The two files
can contain the same stock's prices. Membership determines where it is
scored. Different vendors, subsequent revisions, when-issued quotes
and unobserved corporate actions remain sources of uncertainty.

I also checked the effect of using different price archives after the
study. The 400 and 600 share 4,640 identical historical bars for 20
symbols. Fifteen symbols have histories in both the old 500 archive
and the new one. Holding seats and lookbacks fixed, I recalculated
scores and forward returns from the 500 archive for those 1,187
MidCap or SmallCap stock-date observations. With the same 2,048 samples,
the largest change in a paired estimate was below 0.00000003 for Rank IC
and 0.00004 bp for spreads. All 36 signs and primary Holm decisions
stayed the same. This check covers only the overlap. It cannot rule out
vendor differences for the other stocks.

The [29 terminal events](../../data/raw/sp1000_exits_2025.csv) generate
3,090 separate label marks. Value cash at par, contingent amounts at
zero and share consideration at the successor's first applicable close,
then carry the share leg on a total return basis. These simplified marks
ignore settlement delays and trading frictions. No terminal value enters
a score, position or training return. Across the 172 primary decisions
the 400 has 9 label starts and 51 ends requiring a mark. The 600 has 12
and 72. No cohort is pruned for a future exit.

**Local retraining stops short.** The original engine replays each
candidate from inception and requires a real quote for every nonzero
holding and delayed target. These events stopped the auxiliary local
comparison, even though the two shared-path signals remain observable.

| Pool | First missing price | Evidence on the last quoted day | Last local training cutoff | Complete folds |
| --- | --- | --- | --- | ---: |
| 400 | X, June 18 | 5d and 10d held 44.64% and 44.17%. The 20d path required a June 16 target of 44.80%. | June 16 | 13 / 32 |
| 600 | TGI, July 25 | 10d still held a residual weight of 6.56 × 10⁻¹⁴. The other candidates reached the last training close. | July 22 | 17 / 32 |

The 20d check for X refers to a target. It records no fill. The TGI
balance is economically negligible. The engine's nonzero check is exact.
I retained the original guard for both. The [audit](../../src/alphaforge/research/cap_training.py)
replays the prefix to verify each exposure, requires the gap to be
terminal and propagates unrelated errors. No forced liquidation, settlement
proxy, tolerance change or shortened candidate list is used. The output
keeps the 39 and 51 available trial scores. Of those complete folds,
the local winner differed from the S&P 500 winner in 6 of 13 MidCap folds
and all 17 SmallCap folds. The common lookback therefore answers a
narrower question about the same signal across stocks. It never splices
partial local choices onto the S&P 500 path. The 400 and 600 rolling
entries in the supplemental per-index families also use the S&P 500
choices. Full local rolling inference is unavailable in that run.

The prior study's decision and source hashes, the input lock and the
shared-path test definitions remain intact. Only the post-run checksum of
the auxiliary training tables rounds the unused retrospective
`train_mean_ic` field to 12 decimals. The CSV retains its full value.
Training returns, selected lookbacks, cutoffs, seat masks, diagnostic
tables and matched results keep exact checks.

Offline replays using pandas 2.3.3 and 3.0.2 produced 29 byte-identical
CSVs. With pandas 3.1.2 the only CSV differences were in `train_mean_ic`
in `candidates.csv`, `decisions.csv` and `local_decisions.csv`, at most
2.78 × 10⁻¹⁷. All three reproduced the same decisions, paired statistics,
text report and chart.

## Recheck the size comparison

The local audit independently reconstructed the 1,152,000 stock scores
and ranks, all 7,929,000 nonempty labels and the 61,440 sampled path
means. It used partitioning by symbol priority and a separate midrank
calculation. Daily control averages agreed within 1.7 × 10⁻¹⁵. A
date-frequency calculation verified all 108 paired bootstrap rows,
including tail counts, Holm and BH. Run this from the repository root
after the study to check the paired differences, reproduce the smallest
primary p-value and count exact tails for the 40- and 60-session tests.

```bash
./.venv/bin/python - <<'PY'
from pathlib import Path
import json
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_momentum")
def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

meta = json.loads((root / "metadata.json").read_bytes())
assert meta["stable_gradient"] is False
assert meta["replay_reference"]["study_id"] == "cap_momentum_2025_v1"
tests = read("results")
assert tests.groupby("index_name").size().eq(544).all()
assert len(tests[tests.primary]) == 12 and tests.loc[tests.primary, "boot_holm"].eq(1).all()
assert tests.rolling_source.eq("SP500").all()
choices = read("local_decisions").pivot(
    index="fold_index", columns="index_name", values="selected_parameter_value",
)
assert choices.count().to_dict() == {"SP500": 32, "SP400": 13, "SP600": 17}
changed = choices.ne(choices.SP500, axis=0) & choices.notna()
assert changed.sum().to_dict() == {"SP500": 0, "SP400": 6, "SP600": 17}
counts = read("industry_counts")
names = [f"{kind}_{size}" for kind in ("index", "size") for size in ("large", "mid", "small")]
assert counts.quota.eq(2 * (counts[names].min(axis=1) // 2)).all()
sizes = counts.groupby("decision_date").quota.sum()
assert (len(sizes), sizes.min(), sizes.max()) == (172, 190, 198)
daily, draws, paired = read("panel_daily"), read("control_draws"), read("contrasts")
differences = []
assert len(paired) == 36 and paired.holm.gt(.05).all()
stability = read("stability")
assert not stability.stable.any()
assert stability.same_direction_both_halves.eq(stability.metric.eq("spread")).all()
assert len(daily) == 4 * 172 and len(draws) == 2 * 15 * 2048
for row in paired.itertuples():
    if row.contrast.startswith("within_"):
        tier = row.contrast.split("_")[1]
        left, right = f"lower_{tier}", f"upper_{tier}"
    else:
        left, tier = row.contrast.split("_minus_")
        right = f"{left.split('_')[0]}_{tier}"
    part = daily[daily.rule.eq(row.rule) & daily.metric.eq(row.metric)]
    assert part.decision_date.tolist() == sizes.index.tolist()
    delta = part[left] - part[right]
    differences.append(delta.to_numpy())
    paths = draws[draws.rule.eq(row.rule)].pivot(index="draw", columns="panel", values=row.metric)
    np.testing.assert_allclose(
        [delta.mean(), delta.iloc[:86].mean(), delta.iloc[86:].mean(), (paths[left] - paths[right]).mean()],
        [row.difference, row.first_half, row.second_half, row.difference], atol=1e-12, rtol=0,
    )
# Independently reproduce the centered two-sided tail directly from circular dates.
focus = daily.query("rule == 'rolling' and metric == 'spread'")
x = (focus.lower_small - focus.upper_small).to_numpy()
rng = np.random.default_rng([meta["inference"]["simulation"]["seed"], 7, 0, 172, 40])
starts = rng.integers(172, size=(99999, 5), dtype=np.uint16)
averages = []
for group in np.array_split(starts, 100):
    indices = (group[:, :, None] + np.arange(40)) % 172
    averages.append(x[indices.reshape(len(group), -1)[:, :172]].mean(axis=1))
boot = np.concatenate(averages)
extreme = (np.abs(boot - x.mean()) >= abs(x.mean()) - 1e-12).sum()
best = paired.loc[paired.p.idxmin()]
assert best.contrast == "within_small" and best.rule == "rolling" and best.metric == "spread"
assert best.exceedances == extreme == 274 and best.p == (1 + extreme) / 100000
np.testing.assert_allclose(best.holm, 36 * best.p)
np.testing.assert_allclose(np.quantile(boot, [.025, .975]), [best.low, best.high], atol=1e-13)
print(stability[["rule", "metric", "positive", "negative", "stable"]])
print("SmallCap rolling spread gap (bp)", x.mean() * 10000, "Holm", best.holm)

# Count exact tails with two or four full blocks and one partial block.
def exact_p(series, length):
    centered = series - series.mean()
    threshold = (abs(series.mean()) - 1e-12) * 172
    assert threshold > 0 and length in (40, 60)
    def block_sums(width):
        return centered[(np.arange(172)[:, None] + np.arange(width)) % 172].sum(axis=1)
    full = block_sums(length)
    pair = np.sort(np.add.outer(full, full).ravel())
    extra = pair if length == 40 else np.zeros(1)
    hits = 0
    for final in block_sums(172 % length):
        shift = final + extra
        hits += np.searchsorted(pair, -threshold - shift, side="right").sum()
        hits += (len(pair) - np.searchsorted(pair, threshold - shift, side="left")).sum()
    return hits / (172 * len(pair) * len(extra))

for length in (40, 60):
    block = read("paired_blocks").query("block == @length").reset_index(drop=True)
    assert block[["rule", "metric", "contrast"]].equals(paired[["rule", "metric", "contrast"]])
    p = np.array([exact_p(series, length) for series in differences])
    order = p.argsort()
    holm = np.maximum.accumulate(p[order] * np.arange(36, 0, -1)).clip(max=1)
    np.testing.assert_array_equal(holm <= .05, block.holm.to_numpy()[order] <= .05)
    assert order[0] == paired.p.idxmin()
    print("Exact minimum Holm", length, holm[0])
PY
```

## Compare momentum across market caps

[Read the evidence](#momentum-across-market-caps) or open the
[paired estimates](../../artifacts/showcase_cap_momentum.png). The
[study](../../scripts/study_cap_momentum.py) reuses the 2025 dates, trading
rules and inference settings from the [S&P 500 replay](universes.md#compare-momentum-across-stock-universes).
It adds historical [MidCap 400](../../data/raw/sp400_memberships_2025.csv) and
[SmallCap 600](../../data/raw/sp600_memberships_2025.csv) rosters. The
[protocol](../../configs/studies/cap_momentum.toml) specifies the direction,
sample, industry quotas and stability criterion before evaluating the new signals.

For a first run, obtain the [parent price snapshot](four-year.md#run-the-frozen-four-year-study)
and the [pinned US stock price file](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/tree/27903a4981c9b3d7d339b186f0a5e051a14ad4b1/data/US).
The latter supplies only the [listed exceptions](../../data/raw/sp1000_supplements_2025.csv).
The commands below assume the parent snapshot is in place. The
[preparation script](../../scripts/prepare_cap_inputs.py) can build its slices
directly. No prior results directory is required.

```bash
mkdir -p artifacts/cap_inputs
alternate=artifacts/cap_inputs/stock_prices.parquet
test -f "$alternate" || curl -fL --retry 3 \
  https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/resolve/27903a4981c9b3d7d339b186f0a5e051a14ad4b1/data/US/stock_prices.parquet \
  -o "$alternate"
./.venv/bin/python scripts/prepare_cap_inputs.py \
  --prices artifacts/multiyear_inputs/prices.parquet \
  --fetch --supplement "$alternate"
./.venv/bin/python scripts/study_cap_momentum.py \
  --artifact-dir artifacts/cap_momentum
```

Only `--fetch` enables the batched [DoltHub](https://www.dolthub.com/repositories/post-no-preference/stocks)
queries through `curl`. They can take tens of minutes. Keep the four
verified CSV slices in `artifacts/cap_inputs/raw/` locally because public
archives can change or expire. With those and the prepared parent inputs
in place, run the preparation script without arguments to rebuild offline.
The [input lock](../../configs/studies/cap_momentum.lock.json) checks the
slices and derived files. The [replay reference](../../configs/studies/cap_momentum_reference.json)
checks scores, decisions and paired results. Each study run needs a new
or empty directory and several GB of RAM. Price archives and full runs
stay outside Git.

- Start with `contrasts.csv` and `stability.csv`. Every difference is the
  smaller group's estimate minus the larger group's estimate. The 36
  comparisons share one Holm correction at the primary 40-session block
  length. `paired_blocks.csv` includes 20 and 60 sessions as sensitivity checks.
- `results.csv` keeps three separate 544-test families. Read
  `rolling_source` with `index_name`. All full-period rolling series in
  this run [carry over](../../src/alphaforge/research/momentum_cap.py) the S&P 500
  lookback and rank each group's own stocks. CSV spreads are decimal
  returns, before trading costs.
- [Local training](../../src/alphaforge/research/cap_training.py) hits missing
  prices at the exits of X and TGI. Only 13 of 32 MidCap folds and 17
  SmallCap folds have full local comparisons. `local_decisions.csv`
  and `candidates.csv` retain those prefixes. `training_audit.csv`
  records the first failure per candidate. `decisions.csv` shows the
  path actually used in the full series. Missing local refits stay
  unavailable in this original run. The [settlement study](settlement.md#settle-exits-and-separate-size-from-reselection)
  completes the interrupted folds in a separate directory.
- Audit [opening disclosures](../../data/raw/sp1500_classification_20241231.csv),
  `classifications.csv`, `industry_counts.csv` and the
  [matching logic](../../src/alphaforge/analytics/cap_controls.py).
  `panel_daily.csv` contains one mean per date, rule, metric and panel.
  `control_draws.csv` keeps the 2,048 individual path means per sampled
  panel. These paths share trading dates.
- Follow corporate actions through [quote conventions](../../configs/studies/cap_prices.toml),
  [cash corrections](../../data/raw/sp1000_cash_2025.csv),
  [exit terms](../../data/raw/sp1000_exits_2025.csv), `input_audit.csv`,
  `coverage.csv` and `exit_exposure.csv`. Acquisition values enter only
  the forward labels. [Recheck the comparisons](#recheck-the-size-comparison)
  from the output files.

---

Next question · [How do cash and stock exits affect local training?](settlement.md)
