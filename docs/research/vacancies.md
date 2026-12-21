[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Data quality

# Historical seat shortfalls

[Run this study](#attribute-historical-seat-shortfalls) · [Data requirements](README.md#data-quality)

**The vacancies do not change the finding on replication.** With observed
contracts or security prices as proxies, every price history keeps its
own sign. All ten are positive in 2018 and negative in 2019. Under
much wider assumptions even the joint sign is uncertain. The evidence
for a stable size interaction remains weak under either assumption.
The original full-seat validation remains unavailable.

- [Why 181 blocked security-days leave 157 vacancies](#why-181-blocked-security-days-leave-157-vacancies)
- [From membership to cross-sectional ranks](#from-membership-to-cross-sectional-ranks)
- [How much of the estimate can change?](#how-much-of-the-estimate-can-change)
- [Can uncertainty make the joint test significant?](#can-uncertainty-make-the-joint-test-significant)
- [Withhold occupied seats and rerun training](#withhold-occupied-seats-and-rerun-training)
- [Verify the published tables](#verify-the-published-tables)

[Reproduce](#attribute-historical-seat-shortfalls) ·
[Study rules](../../configs/studies/cap_vacancies.toml) ·
[Member ledger](../../artifacts/showcase_cap_vacancy_ledger.csv) ·
[Decisions](../../artifacts/showcase_cap_vacancy_days.csv) ·
[Admission subsets](../../artifacts/showcase_cap_vacancy_subsets.csv) ·
[Annual and joint estimates](../../artifacts/showcase_cap_vacancies.csv)

![Historical vacancies by decision date and two sensitivity ranges for each of ten price histories](../../artifacts/showcase_cap_vacancies.png)

This is retrospective attribution. The historical gaps and the
[price comparison](closing-prices.md#closing-prices-and-independent-returns) were known
when the scenarios were specified. The [lock](../../configs/studies/cap_vacancies.lock.json)
precedes the new calculations. The [source checks](../../configs/studies/cap_vacancies_evidence.json)
and [output hashes](../../configs/studies/cap_vacancies_reference.json) are separate.
No rule, signal direction, training window, endpoint, trading cost or
index effective date changed. The 2025 discovery sample stays out.

## Why 181 blocked security-days leave 157 vacancies

A seat-day is one unused slot in one index on one decision date. Replay
the previous session's membership and count uninterrupted quotes through
the current close. Each common date requires 21 consecutive closes, including
the current one, even if the winning lookback is shorter. Keep up to
500, 400 and 600 eligible securities in the original per-index hash order.
This recovers the original masks across 1,392 pool-days. There are 224
vacancies on the full calendar. The following counts cover only the
common decisions in pools with a deficit.

| Year and pool | Short pool-days | No current quote | New history | Interrupted | Excess lines | Vacancies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 MidCap 400 | 61 | 26 | 75 | 0 | 1 | 100 |
| 2018 SmallCap 600 | 12 | 8 | 18 | 0 | 12 | 14 |
| 2019 MidCap 400 | 26 | 22 | 5 | 0 | 0 | 27 |
| 2019 SmallCap 600 | 11 | 21 | 4 | 2 | 11 | 16 |
| **Total** | **110** | **77** | **102** | **2** | **24** | **157** |

The S&P 500 has no vacancy on a common date. Five 2018 dates have both
other pools short, leaving **68 + 37 = 105 distinct dates**. Each still
has weight 1/344, regardless of the number of holes. The 181 blocked
security-days involve 52 names. There is no unique list of 157 missing
stocks. In particular, a member may be ineligible even when its pool
is full.

- On 23 short small-cap days the lagged list has 601 securities.
  Both CENT and CENTA are present at both [openings](../../data/raw/cap_replication/opening.csv)
  and in all 16 [small-cap fund snapshots](../../data/raw/cap_source_check/holdings.csv).
  These are distinct [share classes](https://ir.central.com/sec-filings/all-sec-filings/content/0000887733-18-000016/cent-2018x10k.htm).
- On June 4, 2018, the lagged mid-cap list still includes GME alongside
  WH. [S&P added WH on June 1 and removed GME on June 4](https://press.spglobal.com/2018-05-25-ABIOMED-Set-to-Join-S-P-500-Others-to-Join-S-P-MidCap-400-and-S-P-SmallCap-600).
  The one-session lag preserves that overlap.
- For a reproducible example, allocate the first `k` blocked names
  by the same hash order when there are `k` empty seats. This assigns
  64 unquoted, 92 recent and one interrupted observation. The ledger
  records all alternatives with `common` and `allocated` flags.

<details>
<summary>Which absences have historical support?</summary>

The [announcement crosswalk](../../data/raw/cap_vacancy_notices.csv) checks
94 dated S&P releases against 505 security changes. The 500 in-scope
table rows map to 501 changes. One Bard deletion falls outside the
opening roster after the [December acquisition](https://investors.bd.com/news-events/press-releases/detail/352/bd-completes-bard-acquisition-creating-new-global-health-care-leader).
Two Fox rows each cover two classes. The four entries for PX to LIN and
BMS to AMCR are issuer continuations outside those rows. On the short
common dates, 42 releases link all 77 unquoted rows to a deletion
and 102 short histories to an admission. The two remaining rows are
AMAG after its [October 29 halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html).
A filing or later notice never moves a membership change earlier.

The 102 short histories come from ten recent issues. Their
[regular-way starts](../../data/raw/cap_vacancy_starts.csv) agree with the
first observed prices. In the [FINRA extract](../../data/raw/cap_vacancy_activity.csv),
all ten have activity on that date and none on the previous session.
All 41 departing names have activity on their last quote date. AMAG has
activity on October 28 and 30, with no record on the 29th. We use
total reported volume. [The files cover specified reporting facilities](https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files),
so an absent row alone cannot establish a market-wide halt.

| Check on the 77 unquoted security-days | Result |
| --- | --- |
| Two alternate daily archives and FINRA | The only positive-volume ticker match is TCF on August 1, 2019. [Nasdaq identifies the new issue](https://www.nasdaqtrader.com/TraderNews.aspx?id=dtn2019-15). The former CHFC's trades cannot price the departing NYSE security. |
| 40 NYSE security-days | No fresh positive-volume listing or consolidated record in the [CTA checks](../../data/raw/cap_vacancy_cta.csv). Previous closes and when-issued lines are excluded. |
| 37 Nasdaq security-days | The [timeline](../../data/raw/cap_vacancy_suspensions.csv) pairs the [initial timing references](../../data/raw/cap_vacancy_nasdaq.csv) with 18 exchange alerts for 19 names. All eight explicit last trading dates agree. The [MSCC clearing memo](https://www.miaxglobal.com/sites/default/files/alert-files/MSCC_Merger_43134.pdf) records a pre-open merger. |

For LNCE, the [issuer filing](https://www.sec.gov/Archives/edgar/data/57528/000117494718000477/tv489462_8k.htm)
requests suspension after the March 26 close. The updated
[Nasdaq alert](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-52)
reports completion before that day's open and suspension effective
March 27. Neither date supplies a March 26 trade. Assuming LNCE had
qualified would alter 451 of 2,048 mid-cap draws but leave quotas,
large and small panels and the focal interaction unchanged.
[MBFI's notice](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-212)
gives an anticipated date. [ULTI requested a halt](https://www.sec.gov/Archives/edgar/data/1016125/000089968119000074/p19-0060_8k.htm)
before the May 3 open. These qualifications remain visible.

**Additional manual checks after the replay.** In the SEC submission
histories of the 22 NYSE issuers, 21 have a NYSE Form 25-NSE filing on
the first unquoted session. The exchange filed for GXP a day later. The exchange notice
gives the suspension date as June 5, 2018. A filing date alone cannot
settle timing or share class. For example, [legacy TCF](https://data.sec.gov/submissions/CIK0000814184.json)
has three filings on August 1, 2019. The following sources describe the
event for each security. None supplies an extra closing price.

- The eight NYSE notices give suspension dates that agree with the
  first unquoted dates for [BID](https://www.sec.gov/Archives/edgar/data/823094/000087666119001019/ruleprovisionnotice.htm),
  [EDR](https://www.sec.gov/Archives/edgar/data/876661/000087666118001017/ruleprovisionnotice.htm),
  [GXP](https://www.sec.gov/Archives/edgar/data/876661/000087666118000661/ruleprovisionnotice.htm),
  [HF](https://www.sec.gov/Archives/edgar/data/876661/000087666119000710/ruleprovisionnotice.htm),
  [NCI](https://www.sec.gov/Archives/edgar/data/1019737/000087666119001039/ruleprovisionnotice.htm),
  [NRE](https://www.sec.gov/Archives/edgar/data/876661/000087666119001009/ruleprovisionnotice.htm),
  [OA](https://www.sec.gov/Archives/edgar/data/866121/000087666118000683/ruleprovisionnotice.htm),
  [TVPT](https://www.sec.gov/Archives/edgar/data/876661/000087666119000517/ruleprovisionnotice.htm).
- Four issuer reports confirm a stop before the open for
  [CJ](https://www.sec.gov/Archives/edgar/data/1615817/000119312519280636/d827402d8k.htm),
  [CVG](https://www.sec.gov/Archives/edgar/data/1062047/000114036118040187/s002461x2_8k.htm),
  [RDC](https://www.sec.gov/Archives/edgar/data/85408/000114420419019311/tv518654_8k.htm),
  [VSM](https://www.sec.gov/Archives/edgar/data/1660690/000119312519263471/d814588d8k.htm).
- Five reports describe requested timing for
  [PAY](https://www.sec.gov/Archives/edgar/data/1312073/000119312518253049/d611857d8k.htm),
  [RTEC](https://www.sec.gov/Archives/edgar/data/1094392/000119312519275424/d788394d8k.htm),
  [SVU](https://www.sec.gov/Archives/edgar/data/95521/000110465918063194/a18-36878_128k.htm),
  [TCF](https://www.sec.gov/Archives/edgar/data/814184/000081418419000113/form8-kxmergerclose.htm),
  [WGL](https://www.sec.gov/Archives/edgar/data/1103601/000119312518216872/d458192d8k.htm).
  WGL requested a stop after the July 6 close. The next session was
  July 9. The former TCF also reports that its common shares ceased trading.
- The remaining five confirm merger or delisting steps for
  [CCC](https://www.sec.gov/Archives/edgar/data/812701/000119312518077676/d463605d8k.htm),
  [DCT](https://www.sec.gov/Archives/edgar/data/1170991/000119312518254519/d611997d8k.htm),
  [DST](https://www.sec.gov/Archives/edgar/data/714603/000114420418020618/tv491125_8-k.htm),
  [ESL](https://www.sec.gov/Archives/edgar/data/33619/000003361919000003/eslform8-kxmergerclosing.htm),
  [QCP](https://www.sec.gov/Archives/edgar/data/1677203/000110465918047710/a18-16302_98k.htm).
  We infer no exact halt time from these filings.

Fund-only discrepancies overlap deficits on just three common dates
when checked at the next decision after each snapshot. VAC, TREX,
BLMN and RLGY precede lagged eligibility. SHLM-CVR is a contingent
right. The filings documenting all five positions arrived later. No proxy
holding, suspended price or extra quote enters the historical run.

</details>

## From membership to cross-sectional ranks

The focal statistic compares matched small and large panels. For each
panel, subtract its Q5 minus Q1 spread using the S&P 500 lookback from
the same spread using the SmallCap 600 lookback. Subtract the large
panel change from the small panel change. The score is known at close
`d`. Both rules use the same gross return from `d+1` through `d+6`.
Average across 2,048 paired draws and 172 decisions per year, then give
the two years equal weight.

A mid-cap vacancy can affect both panels. Each industry contributes the
minimum count across the three index tiers and three opening market-cap
bands, rounded down to an even number. Classification and size stay at
the opening snapshot. Only rated, observable names enter the match.
Of the 157 priority additions, 63 have an opening rating. On 11 dates,
one industry would add two places to **every** matched panel.

| Industry | Limiting stratum before the change | Quota | Dates | Members |
| --- | --- | ---: | ---: | --- |
| Semiconductors and equipment | MidCap 400, 11 → 12 | 10 → 12 | 6 | MSCC, IDTI, VSM |
| Equity REITs | Small size band, 27 → 28 | 26 → 28 | 4 | QCP |
| Software | Small size band, 7 → 8 | 6 → 8 | 1 | TYPE |

QCP belongs to the MidCap 400 but falls in the small opening size
band. Adding it would raise the mid-cap index count from 35 to 36.
The increase from 27 to 28 in the small size band is what changes
the common quota. On the three MSCC dates, both lookbacks equal
10 sessions, so even a larger quota cannot change the interaction.

Across 215,040 draws per tier on the 105 dates, 22,528 large, 60,364 mid
and 27,096 small panels change membership. Using the original-price
case (`marks`), apply the following checks in order.

| First applicable condition under the priority allocation | Dates | Vacancies |
| --- | ---: | ---: |
| No addition has a usable opening classification | 49 | 75 |
| The matched index panels still have identical members | 9 | 13 |
| Only the mid-cap draws change | 29 | 40 |
| The 500 and 600 lookbacks coincide, cancelling the contrast | 5 | 11 |
| **A focal panel changes and the lookbacks differ** | **13** | **18** |

Rank incumbents by descending score with ticker ties. An incumbent with
`j` observed names ahead can have `j` through `j+u` names ahead after
`u` entrants of unknown rank. Recompute each tail size as `floor(n/5)`.
A change is forced if the old rank or group is outside the attainable
set, possible if any position would change it. Count only names retained
in a given panel. Newly sampled incumbents with scores stay in the
ordering. Lost members count separately.

| Priority case, both signal paths | Retained observations | Rank must change | Rank can change | Tail status must change | Tail status can change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Index seats before outcome filtering | 314,686 | 0 | 96,886 | 0 | 628 |
| Matched S&P 500 | 93,028,352 | 6,484,564 | 6,484,564 | 36,266 | 36,266 |
| Matched MidCap 400 | 92,951,134 | 5,432,516 | 25,352,270 | 15,407 | 243,675 |
| Matched SmallCap 600 | 93,015,470 | 6,153,623 | 8,667,718 | 31,430 | 62,561 |
| **All matched** | **278,994,956** | **18,070,703** | **40,504,552** | **83,103** | **342,502** |

The matched counts repeat names across draws, dates and both paths.
The implied fractions are **6.48%–14.52%** for rank and **0.030%–0.123%**
for switching between Q5, the interior and Q1. Changes can be possible
individually without being jointly attainable. The S&P 500 has no
missing seats, yet wider quotas still move 36,266 of its retained
observations across a tail boundary.

## How much of the estimate can change?

At the original weights, the 105 affected dates contribute +1.113152 bp
and the other 239 dates −0.033337 bp. Mid-only shortage days contribute
+2.308861 bp, small-only days −0.503754 bp and simultaneous days
−0.691955 bp. These subtotals describe where the observed signal falls.
A difference in returns between dates cannot identify what the missing
stocks would have earned.

For a direct comparison, put any additional names between the two
tails, keeping the selected lookbacks and random priorities fixed.
First resample at the old industry quotas. Then let the quotas change.
With the original closes the joint effect moves by **−0.002842 bp**
from changing members and a further **−0.000666 bp** from changing
quotas. Equivalently, the small panel changes by −0.013780 bp and the
large panel by −0.010272 bp. On October 7, 2019, VSM alone would move
the daily interaction by −7.857 bp, or −0.02284 bp at its joint weight.
Opposing changes across days and panels explain the small net effect.

| Original closes, bp | Observed | Fixed quotas, change | Recomputed quotas, additional change | Interior example | All subsets, claim | All subsets, free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 | +6.5461 | −0.0053 | +0.0414 | +6.5822 | +6.417 to +6.717 | +3.520 to +9.614 |
| 2019 | −4.3864 | −0.0004 | −0.0427 | −4.4296 | −5.087 to −3.378 | −20.087 to +11.628 |
| Joint | +1.0798 | −0.0028 | −0.0007 | +1.0763 | +0.665 to +1.670 | −8.284 to +10.621 |

The two ranges address the unknown ranks and returns. In the **claim**
case, use observable values of the delivered contract or traded security
on `d+1` and `d+6` for the 76 rated blocked observations. A claim value
does not show that a new trade could have been filled. In the **free**
case, let the missing return vary from −100% to +100%. Larger gains
are possible in reality. Neither exercise fills any of the nine missing
outcomes among existing members.

Only October 28, 2019 appears both among the 105 decision dates and
among the [nine missing outcomes](closing-prices.md#closing-prices-and-independent-returns).
AMAG still occupied a seat that day. Its October 29 entry price is
missing. The two blocked members were RTEC and PNTG, offset by one
excess line. On October 31 and November 1, AMAG itself failed the
21-close rule with streaks of two and three. No symbol and decision
date is counted in both sets. Filling both kinds of gaps could change
the same matched draw, so the two sensitivity ranges cannot be added.
The [joint check](joint-gaps.md#vacant-seats-and-missing-returns-together) measures
the interaction by changing both inputs on that date.

Enumerate the subsets of blocked members separately on each date,
crossing pools on the five overlapping dates. Reapply the seat caps and
original priority order before matching. The counts below sum daily
options. They are neither independent observations nor a count of
entire two-year histories.

| Joint interaction under original closes | Daily options | Affected dates that can move it | Claim range, bp | Free range, bp |
| --- | ---: | ---: | ---: | ---: |
| First `k` by priority | 105 | 13 | +0.836 to +1.332 | −3.634 to +5.804 |
| Every way to fill exactly `k` holes | 136 | 17 | +0.737 to +1.453 | −7.692 to +9.863 |
| Admit all before reapplying caps | 105 | 19 | +0.787 to +1.622 | −8.162 to +10.573 |
| Every subset, including the empty set | 404 | 19 | +0.665 to +1.670 | −8.284 to +10.621 |

Admitting all displaces 24 actual incumbents. Across all subsets,
only 11 of the 19 sensitive dates widen further when labels become
free. A given stock and date share one return across both rules and
all 2,048 draws. For a fixed tail assignment the spread is linear in
the unknown returns, so their extrema occur at the corners. Unknown
ranks can vary by draw when the lookbacks differ, making these outer
bounds. Equal lookbacks cancel exactly.

**Which pool matters?** Filter the same 404 options by the pool of
the attempted admissions. Leave all other members and every date in
place. Each row below recomputes the **whole** joint estimate. This
breakdown uses the existing scenarios, with no additional hypothesis test.

| Pools with hypothetical additions in `marks` | Vacancies | Priority quota changes, days | Priority interior change, bp | All subsets, claim bp | All subsets, free bp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mid only | 127 | 10 | −0.003804 | +1.038 to +1.118 | +1.038 to +1.118 |
| Small only | 30 | 1 | +0.000530 | +0.707 to +1.632 | −8.242 to +10.584 |
| Both | 157 | 11 | −0.003508 | +0.665 to +1.670 | −8.284 to +10.621 |

Mid caps drive ten quota changes. Their own returns never enter
the small-minus-large interaction. Small-cap absences alone produce
**92.13% of the claim width and 99.58% of the free width**. These ratios
compare ranges, so they need not sum to one across pools. Repeating
the calculation on each of the ten price histories puts the small-only
ratios at 91.72%–92.14% for claims and 99.56%–99.58% for free returns.
Across all ten histories, mid-only admissions can move seven daily
estimates and small-only admissions can move 13. One date overlaps.

On August 1, 2018, admitting QCP expands the matched size from 216 to
218. Admitting ABAX alone changes 1,231 small panels at size 216.
The interior changes are +0.016931 bp and −0.002654 bp at joint weight.
Together they give +0.014043 bp. The difference of −0.000234 bp is the
only nonzero overlap in this decomposition across the five shared dates.

It is also possible to admit one blocked member at a time using the
same subset table. Of 157 allocated observations, 51 individually
change a matched draw, 11 change a quota and 16 can move the focal
interaction. Six more of the 24 unallocated observations can move it.
This is why the analysis keeps the entire ledger.

| One admission at a time in `marks` | Security-days | Change a matched draw | Change a quota | Can move the interaction |
| --- | ---: | ---: | ---: | ---: |
| Recent issues | 102 | 0 | 0 | 0 |
| Unquoted mid caps | 48 | 40 | 10 | 7 |
| Unquoted small caps | 29 | 17 | 1 | 13 |
| AMAG after the halt | 2 | 2 | 0 | 2 |
| **All candidates** | **181** | **59** | **11** | **22** |

The 22 individually influential observations span 17 dates. The other
two sensitive dates, September 27 and 30, 2019, require several admissions.
Reapplying the cap then removes EBS and changes 684 small-cap draws on
each day. Individual effects therefore cannot be summed. Neither MBFI
nor ULTI falls on any of the 19 sensitive dates.

The sign ambiguity survives a common ordering across draws. In the
priority example, move every unknown name from the bottom under the
500 rule to the top under the 600 rule wherever lookbacks differ.
A common return of −100% gives −3.5343 bp and +100% gives +5.7123 bp.
These are mathematical examples within the stated model. They do not
construct a coherent price history across overlapping dates.

**Which dates could flip the sign on their own?** Of the 157 holes,
only 25 fall on the 19 sensitive dates in `marks`. The 11 dates for
which free returns widen the range account for 99.61% of its total
width. Keep the other 343 dates unchanged. Substituting just one daily
estimate can turn the joint estimate negative on only two dates.

| 2019 decision and assumed admissions | Effect on matching | Joint bp at −100% | Return at zero joint effect | Joint bp with claim values |
| --- | --- | ---: | ---: | ---: |
| October 11, TYPE and NCI | Software quota 6 → 8, matched size 212 → 214 | −0.204 | −83.80% | +1.044 to +1.145 |
| November 1, CJ, AMAG and LTXB | EBS displaced, 1,646 of 2,048 small panels change | −0.213 | −83.85% | +1.009 to +1.166 |

The first two numeric columns use the same bottom-to-top ordering
above and a single return shared by the indicated entrants. The zero
crossings are specific to those examples. The last column lets the
ranks vary for the **same subsets** using each entrant's own valuation.

- Over October 14–21, both cash claims are flat, [TYPE at USD 19.85](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-198)
  and [NCI at USD 28](https://www.sec.gov/Archives/edgar/data/1019737/000087666119001039/ruleprovisionnotice.htm).
- Over November 4–11, the [shares delivered for CJ](https://boxoptions.com/assets/BOXOnnMemo204564.pdf)
  return +13.49%, AMAG trades down 1.18% and [LTXB's cash and shares](https://www.sec.gov/Archives/edgar/data/1068851/000119312519282223/d822606d8k.htm)
  return +0.75%. Only the November example admits more names than holes.

For Dolt closes the joint estimate of −2.0812 bp stays in a claim
range of −2.4950 to −1.4864 bp. For the adjusted Yahoo case, +1.1856 bp
stays in +0.7712 to +1.7762 bp. The all-subset claim ranges keep each
of the ten signs. The choice of price history still matters.

## Can uncertainty make the joint test significant?

The endpoint ranges above measure missing information. Sampling
uncertainty is separate. The original 40-session joint bootstrap
interval for `marks` is −20.161 to +20.989 bp, with raw p = 0.92165.
For every admissible path, the original bootstrap's nonnegative weights
place each resampled mean between resampled daily lower and upper
limits. This also bounds both percentile endpoints.

| Block length | Largest upper bound on 2.5th percentile, bp | Smallest lower bound on 97.5th percentile, bp | Lowest raw p floor |
| --- | ---: | ---: | ---: |
| 20 | −10.251 | +9.051 | 0.15378 |
| **40** | **−9.202** | **+9.818** | **0.14913** |
| 60 | −10.339 | +10.579 | 0.16252 |

Each column takes the least favorable bound across all ten joint
comparisons with free returns and all subsets. Every resulting interval
includes zero. The raw two-sided p-value cannot reach 5%, even before
Holm correction. This result covers fixed lookbacks and the stated
returns, with the original nine missing outcomes left out. It makes
no claim about a different joint history that could change training.

<details>
<summary>How to bound the centered bootstrap tails</summary>

Use the same 99,999 paired circular draws per block. Draw separately
within each year, then average the two means. For observed mean
`m ∈ [L, H]` and draw `b ∈ [l, h]`, the original centered statistic
counts `|b − m| ≥ |m|`, allowing the original numerical tie tolerance.
A positive mean guarantees a tail whenever `h < 0` or `l > 2H`.
A negative mean guarantees one whenever `l > 0` or `h < 2L`.
A zero mean counts every draw. Take the smallest count over feasible
signs **after** summing over draws, then add one to both numerator
and denominator. Strict inequalities only omit possible ties.
For `marks` at 40 sessions this guarantees 15,251 tails and p ≥ 0.15252.
The table reports conservative lower bounds on the original p-values.

</details>

## Withhold occupied seats and rerun training

As a separate check on observable data, remove the last `k` occupied
seats by the existing priority on each already short pool-day. Only the
eligibility mask changes. Quotes, exits, transaction costs and subsequent
price histories stay intact. This is an additional shortage concentrated
in six securities, led by BLKB (87 days) and FIVE (33). It cannot
recover the effect of the original absent names.

- In `marks`, the matched quotas stay unchanged. There are 19,861,313
  rank changes and 195,289 tail changes among 278,685,224 retained
  matched observations. The joint Rank IC interaction moves from
  −0.004162 to −0.004116.
- Holding lookbacks fixed, the spread interaction moves from +1.079815
  to **+1.190776 bp**. Replaying the affected training books changes
  57 candidate scores by more than 1e−14 across 2018 mid-cap folds
  13–32. All original choices survive. The refitted joint estimate
  is also +1.190776 bp, raw p = 0.91290 and Holm p = 1.
- Each price case keeps all 192 choices. Both original comparison
  families (54 and 36) are recomputed separately. Across the ten
  cases, two modes, two years and joint period, and three block lengths,
  none of the 16,200 paired rows crosses the 5% Holm threshold relative
  to its own prior result. Many comparisons share paths. The row count
  is a check on coverage.

**Why can scores change while the winners stay the same?** In the
original-price case, fold 17 has the largest change. The MidCap 400
20-session candidate falls from +17.5947% to +14.8022% net over its
40 training sessions. It still beats the next choice by 1,968.7 bp.
The closest race among the 20 affected folds is fold 23, where the
lead shrinks from 152.5 to 91.9 bp. Both folds keep the 20-session
lookback.

As a separate check in `marks`, truncate prices, membership changes
and exits at each of the 128 mid- and small-cap training cutoffs.
Rebuild eligibility and top-two targets from the information available
then. Run the original execution and settlement engine from each
year's cash start, reusing a path if the targets are identical.
All 768 training scores (three lags, with and without the extra shortage)
agree to within 9 × 10⁻¹⁶ in decimal return. All winners match.

The only changes in daily targets are 19 combinations of date and
lookback involving FIVE in June 2018. There are four at 5 sessions,
eight at 10 and seven at 20. These counts precede weekly execution.
Candidate portfolios retain positions across training windows, so
net returns can differ after the last target change.

The evaluation effect comes entirely from 11 small-cap decisions
in 2019. With the original closes, withholding EBS alone on six days
adds +0.041578 bp at the joint weight. Withholding EBS and FF together
on five days adds +0.069384 bp. There is no estimate of FF's effect
alone in this experiment. The same 11 dates account for the change
under all ten price histories.

## Verify the published tables

<details>
<summary>Check the published counts and joint estimates without the market caches</summary>

The first example needs only the three small CSVs in the repository.
The 239 complete dates are invariant under every admission scenario.

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("artifacts")
ledger = pd.read_csv(root / "showcase_cap_vacancy_ledger.csv", parse_dates=["date"])
days = pd.read_csv(root / "showcase_cap_vacancy_days.csv", parse_dates=["date"]).set_index("date")
common = ledger.loc[ledger.common]
holes = common.groupby(["date", "pool"]).vacancies.first()
assert (len(common), len(holes), holes.sum(), len(days)) == (181, 110, 157, 105)
assert holes.groupby(level="date").sum().equals(days.vacancies)
assert common.loc[common.allocated].groupby("date").size().equals(days.vacancies)
assert days.index.is_unique and days.changed_quotas.sum() == 11
print(days.groupby("priority_channel").vacancies.agg(["size", "sum"]))

summary = pd.read_csv(root / "showcase_cap_vacancies.csv")
joint = summary.loc[summary.period.eq("joint")].set_index("case")
row = joint.loc["marks"]
np.testing.assert_allclose(days.observed_bp.sum() / 344, row.affected_bp, atol=1e-12, rtol=0)
delta = days.small_delta_bp - days.large_delta_bp
np.testing.assert_allclose(delta, days.membership_delta_bp + days.quota_delta_bp, atol=1e-10, rtol=0)
np.testing.assert_allclose(row.observed_bp + delta.sum() / 344, row.interior_bp, atol=1e-12, rtol=0)
for kind in ("claim", "free"):
    for end in ("low", "high"):
        field = f"{kind}_{end}_bp"
        combined = row.complete_bp + days["any_" + field].sum() / 344
        np.testing.assert_allclose(combined, row[field], atol=1e-12, rtol=0)
assert (joint.claim_low_bp * joint.claim_high_bp > 0).all()
assert joint.p_floor.min() == .14913 and not joint.formal_available.any()
width = (days.any_free_high_bp - days.any_free_low_bp) / 344
claim_width = (days.any_claim_high_bp - days.any_claim_low_bp) / 344
sensitive = width.gt(1e-12)
wider = (width - claim_width).gt(1e-12)
assert (sensitive.sum(), days.loc[sensitive, "vacancies"].sum(), wider.sum()) == (19, 25, 11)
print(width[wider].sum() / width.sum())
one_day_low = row.observed_bp + (days.any_free_low_bp - days.observed_bp) / 344
assert one_day_low[one_day_low < 0].index.strftime("%Y-%m-%d").tolist() == ["2019-10-11", "2019-11-01"]
extra_delta = (days.extra_bp - days.observed_bp) / 344
changed = extra_delta.abs().gt(1e-10)
assert changed.sum() == 11 and (days.index[changed].year == 2019).all()
np.testing.assert_allclose(row.observed_bp + extra_delta.sum(), row.extra_fixed_bp, atol=1e-12, rtol=0)
```

The next two examples also work offline. The [404-row view](../../artifacts/showcase_cap_vacancy_subsets.csv)
joins the original-price effects to each attempted subset on date and
layout, before applying any date weight. The empty string denotes an
empty set. Spread columns are decimal returns. The file omits the
separate extra-shortage experiment.

To isolate one pool, allow attempts only in that pool, keeping the
empty option on every affected date. The two-pool result recovers the
original all-subset bounds. The final line isolates the overlap.

```python
from pathlib import Path
import pandas as pd
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts")
ledger = pd.read_csv(root / "showcase_cap_vacancy_ledger.csv")
rows = read_csv_round_trip(root / "showcase_cap_vacancy_subsets.csv", na_filter=False)
base = rows.loc[rows.attempted.eq("")].set_index("date").interior
summary = read_csv_round_trip(root / "showcase_cap_vacancies.csv")
blocked = ledger.loc[ledger.common]
joint = summary.loc[summary.case.eq("marks") & summary.period.eq("joint")].iloc[0]
fields = {"claim_low": "min", "claim_high": "max", "free_low": "min", "free_high": "max"}
changes = {}
for pools in ({"sp400"}, {"sp600"}, {"sp400", "sp600"}):
    # Keep the empty set on every date, including dates with no shortage in these pools.
    names = blocked.loc[blocked.pool.isin(pools)]
    allowed = set(zip(names.date, names.symbol))
    keep = [all((d, s) in allowed for s in attempt.split(",") if s)
            for d, attempt in zip(rows.date, rows.attempted)]
    subset = rows.loc[keep]
    bounds = subset.groupby("date").agg(fields)
    assert bounds.index.equals(base.index)
    impact = bounds.sub(base, axis=0) * 1e4 / joint.dates
    chosen = names.loc[names.allocated].groupby("date").symbol.agg(set).to_dict()
    selected = [set(filter(None, attempt.split(","))) == chosen.get(d, set())
                for d, attempt in zip(subset.date, subset.attempted)]
    priority = subset.loc[selected].set_index("date").sort_index()
    assert priority.index.equals(base.index)
    key = "+".join(sorted(pools))
    changes[key] = (priority.interior - base) * 1e4 / joint.dates
    print(key, priority.changed_quotas.sum(), changes[key].sum(), joint.observed_bp + impact.sum())
overlap = changes["sp400+sp600"] - changes["sp400"] - changes["sp600"]
print(overlap[overlap.abs() > 1e-10])
```

The one-member comparisons use existing options with a single attempted
admission. Every delta below is in joint bp after the date weight. A
zero means no direct effect at the fixed choices under that scenario.

```python
from pathlib import Path
import pandas as pd
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts")
ledger = pd.read_csv(root / "showcase_cap_vacancy_ledger.csv")
rows = read_csv_round_trip(root / "showcase_cap_vacancy_subsets.csv", na_filter=False)
base = rows.loc[rows.attempted.eq("")].set_index("date").interior
summary = read_csv_round_trip(root / "showcase_cap_vacancies.csv")
alone = rows.loc[rows.attempted.str.fullmatch("[^,]+")]
assert alone.displaced.eq("").all() and alone.attempted.eq(alone.added).all()
one = ledger.loc[ledger.common].merge(
    alone.rename(columns={"attempted": "symbol"}), on=["date", "symbol"], validate="one_to_one"
)
one["draw_change"] = one[["index_large_changed", "index_mid_changed", "index_small_changed"]].gt(0).any(axis=1)
for col in ["interior", "claim_low", "claim_high", "free_low", "free_high"]:
    one[col + "_joint_delta_bp"] = (one[col] - one.date.map(base)) * 1e4 / 344
one["can_move"] = one[["free_low_joint_delta_bp", "free_high_joint_delta_bp"]].abs().max(axis=1).gt(1e-10)
assert len(one) == 181 and one.allocated.sum() == 157
assert one.can_move.sum() == 22 and one.loc[one.can_move, "date"].nunique() == 17
assert one.loc[one.allocated, "can_move"].sum() == 16
print(one.groupby(["allocated", "reason"])[["draw_change", "changed_quotas", "can_move"]].sum())

# Keep every other date unchanged and move new names from Q1 to Q5.
examples = rows.loc[rows.attempted.isin(["TYPE,NCI", "CJ,AMAG,LTXB"])].copy()
observed = summary.loc[summary.case.eq("marks") & summary.period.eq("joint"), "observed_bp"].item()
for col in ("bottom_to_top_negative", "bottom_to_top_positive", "claim_low", "claim_high"):
    examples[col] = observed + (examples[col] - examples.date.map(base)) * 1e4 / 344
lo, hi = examples.bottom_to_top_negative, examples.bottom_to_top_positive
assert len(examples) == 2 and (lo < 0).all() and (examples.claim_low > 0).all()
examples["zero_return"] = -(lo + hi) / (hi - lo)
print(examples[["date", "attempted", "zero_return", "claim_low", "claim_high"]])
```

After the [full replay](#attribute-historical-seat-shortfalls),
verify the 404 rows against the original options and effects. The
remainder of this example checks the underlying rank and inference tables.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_vacancies")
options = pd.read_csv(root / "options.csv", na_filter=False)
effects = read_csv_round_trip(root / "effects.csv")
subsets = options.loc[~options.extra].drop(columns="extra").merge(
    effects.loc[effects.case.eq("marks")], on=["date", "layout"], how="left", validate="many_to_one"
)
subsets = subsets[["date", "case", *[c for c in subsets if c not in ("date", "case")]]]
assert len(subsets) == 404 and not subsets.isna().any().any()
published = read_csv_round_trip("artifacts/showcase_cap_vacancy_subsets.csv", na_filter=False)
pd.testing.assert_frame_equal(subsets, published, check_exact=True)

ranks = pd.read_csv(root / "ranks.csv")
example = ranks.loc[ranks.case.eq("marks") & ranks.scenario.eq("priority")]
fields = ["retained", "rank_forced", "rank_possible", "tail_forced", "tail_possible"]
print(example.groupby(["layer", "pool"])[fields].sum())
tests = pd.read_csv(root / "stress_tests.csv")
assert len(tests) == 16200 and tests.holm.le(.05).equals(tests.holm_prior.le(.05))
choices = pd.read_csv(root / "stress_choices.csv")
changes = np.column_stack([
    (choices[f"return_{n}"] - choices[f"stress_{n}"]).abs() > 1e-14 for n in (5, 10, 20)
])
assert not choices.changed.any()
print(choices.loc[changes.any(axis=1)].groupby(["case", "year", "pool"]).fold_index.agg(["min", "max", "size"]))
affected = choices.loc[changes.any(axis=1) & choices.case.eq("marks")].set_index("fold_index")
assert affected.pool.eq("sp400").all() and affected.year.eq(2018).all()
for prefix in ("return", "stress"):
    scores = np.sort(affected[[f"{prefix}_{n}" for n in (5, 10, 20)]].to_numpy(), axis=1)
    margins = pd.Series((scores[:, -1] - scores[:, -2]) * 1e4, index=affected.index)
    print(prefix, margins.idxmin(), margins.min(), margins.loc[17])
removed = pd.read_csv(root / "removed.csv").groupby("date").symbol.agg(",".join)
dates = read_csv_round_trip(root / "days.csv").set_index("date")
delta = (dates.extra_bp - dates.observed_bp) / 344
print(delta[delta.abs() > 1e-10].groupby(removed).agg(["size", "sum"]))
bounds = pd.read_csv(root / "bounds.csv")
broad = bounds.loc[bounds.period.eq("joint") & bounds.scenario.eq("any") & bounds["values"].eq("free")]
print(broad.groupby("block").agg({"max_lower_bp": "max", "min_upper_bp": "min", "p_floor": "min"}))
```

</details>

## Attribute historical seat shortfalls

[Findings](#historical-seat-shortfalls) ·
[Chart](../../artifacts/showcase_cap_vacancies.png) ·
[Blocked members](../../artifacts/showcase_cap_vacancy_ledger.csv) ·
[105 dates](../../artifacts/showcase_cap_vacancy_days.csv) ·
[404 subsets](../../artifacts/showcase_cap_vacancy_subsets.csv) ·
[30 estimates](../../artifacts/showcase_cap_vacancies.csv) ·
[Protocol](../../configs/studies/cap_vacancies.toml)

**The 157 vacancies occur on 105 of 344 common decision dates.**
On short pool-days, 181 lagged members fail the price-history rule.
The historical lists have 24 more securities than the seat limits on
those dates. Subtracting that excess gives 127 mid-cap and 30 small-cap
vacant seat-days. The ledger keeps all candidates. Filter `common` and
`allocated` to see one allocation under the existing priority order.

Under that ordering, hypothetical additions change industry quotas
on 11 dates. Only 13 dates can move the main interaction at the original
lookbacks. The original-price estimate is +1.080 bp. Across all daily
subsets, using observable contract or security values for missing
members gives a range of +0.665 to +1.670 bp. Allowing returns between
−100% and +100% instead gives −8.284 to +10.621 bp. Mid caps account
for ten of the eleven quota changes. Varying just the 30 small-cap
vacancies gives 99.58% of the wider range's width. These are sensitivity
bounds. The wider assumptions allow either sign, while the paired
tests still give no evidence of a stable interaction. The original
full-seat and return-coverage requirements still fail.

**Reproduce the checks.** The small evidence extracts and four linked
CSVs support offline tests without any market downloads. The
[worked examples](#historical-seat-shortfalls) recover the
effect by pool, by member and by decision from these files.

```bash
./.venv/bin/python -m pytest -q -W error \
  tests/test_cap_vacancies.py tests/test_study_cap_vacancies.py \
  tests/test_verify_cap_vacancies.py tests/test_study_cap_replication.py
```

The full replay uses the files prepared for the
[earlier years](replication.md#repeat-the-size-interaction-on-earlier-years),
[source comparison](sources.md#cross-check-historical-inputs) and
[closing-price checks](closing-prices.md#check-closing-prices-and-returns).
Keep their input caches, including `market.csv`, `quotes.csv` and
`vendor.csv`, and the `cap_source_check` and `cap_official` bundles.
The command checks the parent tables before training. Use a new or
empty output directory. The second command checks the 22 saved CSVs
against the [result hashes](../../configs/studies/cap_vacancies_reference.json)
without loading the large caches or rerunning training.

```bash
./.venv/bin/python scripts/study_cap_vacancies.py --artifact-dir artifacts/cap_vacancies
./.venv/bin/python scripts/study_cap_vacancies.py --artifact-dir artifacts/cap_vacancies --verify-only
```

**Optional source check.** The [evidence manifest](../../configs/studies/cap_vacancies_evidence.json)
pins six extracts separately from the [study lock](../../configs/studies/cap_vacancies.lock.json).
The command below checks the linked rows of 94 S&P announcements,
18 Nasdaq alerts, 52 CTA files and 137 FINRA files.
It reads `artifacts/cap_vacancies_inputs/` and reuses matching CTA files
in `artifacts/cap_official_inputs/evidence/`. Append `--download` to
fetch missing public files. Original files are not bundled. A missing
or revised source can prevent this optional check. The Nasdaq check
reads the last trading date when listed and distinguishes anticipated
from published suspension dates. Narrative statements in issuer and
clearing notices still require manual review.

```bash
./.venv/bin/python scripts/verify_cap_vacancies.py
```

---

Next question · [Can missing constituents and missing returns change the conclusion together?](joint-gaps.md)
