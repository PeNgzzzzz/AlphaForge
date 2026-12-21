[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Data quality

# Closing prices and independent returns

[Run this study](#check-closing-prices-and-returns) · [Data requirements](README.md#data-quality)

**One MAT observation explains the three changed lookbacks.**
Restoring that price moves the two-year estimate by +3.1657 bp.
The annual signs still disagree in all ten cases, all joint
intervals contain zero and none meets the replication conditions.
The data support a conclusion about sensitivity to measurement.
The estimated direction of the size interaction remains uncertain.

[Estimates](../../artifacts/showcase_cap_official.csv) ·
[Protocol](../../configs/studies/cap_official.toml) ·
[Source manifest](../../configs/studies/cap_official_evidence.json)

- [Which price changes the book?](#which-price-changes-the-book)
- [Separating closing prices from return adjustments](#separating-closing-prices-from-return-adjustments)
- [Nine outcomes that stay missing](#nine-outcomes-that-stay-missing)
- [Settlement evidence and actual payments](#settlement-evidence-and-actual-payments)
- [What did holders report?](#what-did-holders-report)
- [Which settlements matter to the measured interaction?](#which-settlements-matter-to-the-measured-interaction)
- [Reconcile the price and return experiments](#reconcile-the-price-and-return-experiments)

![S&P 500 lookbacks in three folds and annual and joint spread interactions for ten paired price cases](../../artifacts/showcase_cap_official.png)

Each number below is the change in the industry-matched small-minus-large
Q5 minus Q1 spread when **both** panels switch from the 500's training
path to the 600's. Returns run from the close at d+1 to the close at
d+6 after ranking at d. Spreads are gross. Candidate selection retains
the original costs, delays and budgets. Each year gets half the weight.
The intervals are pointwise 95% intervals with 40-session blocks.
Changes in the last two columns count pool windows and their common
ranking dates relative to `marks`. A changed decision can have no
overlap with the evaluation period.

| Case | 2018 bp | 2019 bp | Joint bp | Joint interval, bp | Raw p | Changed / 192 | Common dates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `marks` | +6.5461 | −4.3864 | +1.0798 | [−20.16, +20.99] | 0.92165 | 0 | 0 |
| `both` | +6.5429 | −10.7054 | −2.0812 | [−22.38, +17.04] | 0.84092 | 3 | 18 |
| `hbi` | +6.5429 | −10.7054 | −2.0812 | [−22.38, +17.04] | 0.84092 | 3 | 18 |
| `mat` | +6.5429 | −4.3740 | +1.0845 | [−20.15, +20.98] | 0.92111 | 0 | 0 |
| `pair` | +6.5429 | −4.3740 | +1.0845 | [−20.15, +20.98] | 0.92111 | 0 | 0 |
| `stale_pair` | +6.5461 | −10.7177 | −2.0858 | [−22.40, +17.05] | 0.84068 | 3 | 18 |
| `nominal` | +6.5600 | −4.3694 | +1.0953 | [−20.12, +20.97] | 0.92039 | 0 | 0 |
| `total` | +6.5757 | −4.2044 | +1.1856 | [−19.96, +21.02] | 0.91364 | 1 | 0 |
| `cta` | +6.5429 | −10.7054 | −2.0812 | [−22.38, +17.04] | 0.84092 | 3 | 18 |
| `actions` | +6.6006 | −4.2716 | +1.1645 | [−20.03, +21.02] | 0.91526 | 0 | 0 |

The [initial lock](../../configs/studies/cap_official.lock.json) covers
the first eight cases, specified after the previous results and
availability review. The [two additional cases](../../configs/studies/cap_official_checks.toml)
were specified after examining the price discrepancies. They are
exploratory. The [replay reference](../../configs/studies/cap_official_reference.json)
records results separately. All cases use the same 172 dates per
year, 2,048 matching paths and 99,999 annual and joint bootstrap
draws with independent blocks inside each year. Each keeps the
three retrospective SPN marks after training. Both original-price
`marks` and alternate-price `both` reproduce all 31 table digests
from the [previous comparison](sources.md#historical-source-checks). The 2025
discovery stays outside the estimates. There are 224 vacant seat-days,
157 of them on the common dates. The full-seat test is unavailable.
Each estimate uses the observable outcomes. Its interval measures
uncertainty in the interaction for that case. No paired test of the
difference between vendors was added.

The focal Holm p is 1 for every period and block length. Each
case repeats the original family of 54 comparisons and the separate
36 controls. Across the 8,100 test rows, a single secondary comparison
changes its 5% decision across cases. With 60-session blocks the
2019 mid-minus-large spread contribution from reselection has Holm p
1 in `both`, `hbi`, `stale_pair` and `cta`, and 0.00054 otherwise.
The 40-session rejection sets agree. These checks share one sample
and cannot supply ten independent confirmations.

## Which price changes the book?

The [CTA file description](https://www.ctaplan.com/files) identifies
the published daily summary. The [extractor](../../scripts/verify_cap_closes.py)
uses each security's historical listing venue. It keeps the final
positive-volume participant and consolidated reports separately,
excludes carried closes and retains publication counts. A listing
market's last price is evidence from the exchange feed. The
[CTS specification](https://www.ctaplan.com/publicdocs/ctaplan/notifications/trader-update/CTS_BINARY_OUTPUT_SPECIFICATION.pdf)
defines the participant summary separately from the Market Center
Official Close sale condition. The daily files contain no such
condition or auction identifier.

| Feb 14, 2019 | Original | Dolt | Yahoo, rounded | CTA listing | CTA consolidated |
| --- | ---: | ---: | ---: | ---: | ---: |
| HBI | $18.71 | $18.82 | $18.71 | $18.71 | $18.71 |
| MAT | $16.91 | $17.07 | $16.91 | unavailable | unavailable |

Both Dolt values equal the previous day's original close. The
[February 14 CTA file](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20190214.csv)
has four NYSE and four consolidated publications for HBI, each at
$18.71. COTY closed at $11.08 and remains the first pick.

Under [NYSE Rule 123C(1)(e)](https://www.nyse.com/publicdocs/nyse/regulation/nyse/NYSE_Rules.pdf#page=401),
a qualifying round-lot closing transaction takes precedence.
The ordinary fallback is the exchange's last eligible sale, with
provisions for no sales and market disruptions. The
[legacy CTS definition](https://www.ctaplan.com/publicdocs/ctaplan/notifications/trader-update/cts%20output%20spec%20v%2076a_042215.pdf)
describes a participant close as the last qualifying trade. HBI's
NYSE price was already $18.71 in the 16:15 ET summary and stayed
there through 20:04. The summaries support that closing level but
do not identify a particular auction execution or an official
close message.

**MAT on Nasdaq.** The [historical quotes page](https://www.nasdaq.com/market-activity/stocks/mat/historical?page=20&rows_per_page=100&timeline=y10)
shows `Close/Last` of $12.50 on January 16, $17.07 on February 13
and $16.91 on February 14. Its daily prices give a 20-session
price gain of 35.28%, versus 36.56% using the prior close. Each
price agrees with Yahoo to the cent. February 14 volume differs
across Nasdaq (6,967,532), Yahoo (6,968,400) and Dolt (6,920,081).
A [contemporaneous account](https://www.accessnewswire.com/newsroom/en/business-and-professional-services/lead-plaintiff-deadline-alert-faruqi-and-faruqi-llp-encourages-in-541327)
also gives $16.91.

The [three dated rows](../../data/raw/cap_official_nasdaq.csv) were
transcribed after the replay. The page number changes as sessions
roll forward. Select the ten-year view and look up each date.
The [separate official close page](https://www.nasdaq.com/market-activity/stocks/mat/historical-nocp)
offered at most one year when checked. The Nasdaq Official Closing
Price (NOCP) for February 14, 2019 remains unverified.

On the Dolt history, restore only HBI (`hbi`), only MAT (`mat`),
or both (`pair`). Reverse the two observations on original prices
in `stale_pair`. A separate training-only diagnostic injects each
repeated quote on its own into the original 500 panel. Only MAT
can reproduce the three changes on its own. `injections.csv`
contains the 64 training choices from that diagnostic.

- In the 20-day book, HBI and MAT score 35.48% and 35.28% on the
  original prices. They score 36.28% and 36.56% with the repeats.
  The second slot switches from HBI to MAT.
- Holding other inputs fixed, the MAT price that ties HBI is
  approximately `MAT price × (1 + HBI score) / (1 + MAT score)`.
  Using `trace.csv` gives $16.9352 at the original HBI price and
  $17.0347 at the repeated HBI price, before six-decimal rounding.
  On the cent grid MAT first outranks HBI at $16.94 or $17.04,
  respectively. The two observed MAT prices fall on opposite
  sides of both thresholds. These thresholds describe the rank
  on this date only.
- Comparing `both` with `mat`, only February 14 has different
  equity targets. February 19 turnover is 66.67% versus 35.94%.
  The monthly budget runs out on February 20 versus 21.
  On March 15, the start of fold 9, the sum of absolute differences
  in executed equity weights is still 39.81 percentage points.
  The candidate books carry holdings and remaining budgets across
  windows. This is visible in `trace.csv` and `carry.csv`. For the
  latter, align the union of positions by date and symbol, treating
  absent positions as zero. Sum absolute differences in symbol order
  with Kahan compensation to reproduce the recorded precision.
- The first, fourth and ninth 500 windows switch from 20 to 10
  sessions after restoring MAT. Exactly 18 daily interactions change.
  With equal year weights the three contributions are +1.2173,
  +0.6646 and +1.2839 bp before summing the unrounded values.
  This intervention holds the rest of the Dolt history fixed.
  The [earlier attribution](sources.md#why-the-joint-estimate-crosses-zero)
  switched paths at original prices.

**Does crossing the rank boundary change the training winner?**
A separate check keeps every other Dolt observation fixed. Change
only MAT's February 14 dollars, scale its unrounded level by the
same ratio and round the quoted level to six decimals. Rerun all
32 S&P 500 windows. Under either HBI quote, $16.90 and $16.92
give the same 32 choices as $16.91. The adjacent cent prices on
opposite sides of each rank threshold give the following results.

| HBI | Lower MAT price · second pick | Upper MAT price · second pick | Windows changing from 10 to 20 days |
| ---: | --- | --- | --- |
| $18.71 | $16.93 · HBI | $16.94 · MAT | 1, 4, 9 |
| $18.82 | $17.03 · HBI | $17.04 · MAT | 1, 4, 9 |

These eight training checks are hypothetical. They establish
sensitivity near the switch and give no bound on an unknown NOCP.
They add no outcomes to the joint comparison.

<details>
<summary>Reproduce the training checks on either side of the threshold</summary>

```python
from dataclasses import replace
from pathlib import Path

from alphaforge.common.csv_io import read_csv_round_trip
from scripts import cap_official_replay as replay

prep = replay.prepare
lock, study, rules, plan = prep.inputs()
_, checks = prep.evidence_manifest(lock)
files = prep.market_inputs(lock, Path("artifacts/cap_source_check"))
market = prep.parent.load_year(plan, 2019)
cases, _ = replay.scenarios(plan, study, rules, checks, market, 2019, files)
saved = read_csv_round_trip(Path("artifacts/cap_official/decisions.csv"))
saved = saved.loc[saved.year.eq(2019) & saved.pool.eq("sp500")]
for anchor, below in [("pair", 1693), ("mat", 1703)]:
    prior = saved.loc[saved.case.eq(anchor)].set_index("fold_index").selected_parameter_value
    for cents in [1690, 1692, below, below + 1]:
        panel = cases[anchor].copy()
        row = panel.symbol.eq("MAT") & panel.date.eq(study["quotes"]["date"])
        assert panel.loc[row, "raw_close"].item() == 16.91
        panel.loc[row, "raw_close"] = cents / 100
        panel.loc[row, "level"] *= (cents / 100) / 16.91
        panel.loc[row, "close"] = panel.loc[row, "level"].round(6)
        modified = replace(market, history=panel)
        origins, pools, _, _ = prep.parent.audit_year(plan, modified, 2019)
        _, _, books = prep.parent._fit(plan, modified, origins, {"sp500": pools["sp500"]})
        trace = replay.training_trace(panel, books, study["quotes"]).set_index("symbol")
        picked = trace.loc[trace.target_weight.gt(0)].sort_values("score", ascending=False)
        changed = cents > below
        assert picked.index.tolist() == ["COTY", "MAT" if changed else "HBI"]
        actual = books["local_decisions"].set_index("fold_index").selected_parameter_value
        assert len(actual) == 32 and actual.index.equals(prior.index)
        assert actual[actual != prior].to_dict() == ({1: 20, 4: 20, 9: 20} if changed else {})
        print(anchor, cents, picked.index[1], (actual != prior).sum())
```

</details>

**Broader quote check.** Of 3,389 suspected repeats, the previous
overlap gate admitted 1,699. Of those, 934 have CTA evidence.
Within half a cent all 934 consolidated prices and 933 listing
prices support the original. The [August 12, 2019 file](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20190812.csv)
reports CBM at $59.99 on the consolidated tape, with BATS as the
last venue, and $60.00 on NYSE. The latter supports Dolt.
[Nasdaq reported](https://www.nasdaqtrader.com/TraderNews.aspx?id=fpnews2019-24)
an upstream file problem that day and used consolidated closes
for Tape A and B in its index calculations. CBM is the only
admitted repeat on that date. Keep both fields visible.
`cta` uses all 934 listing prices on top of `both`, including
CBM. Its main estimate remains negative. The other 765 trades
are Nasdaq names, including MAT. Admitted Yahoo closes support
the original on 686 of those and 1,553 of the 1,699 overall.
The other 146 lack an admitted Yahoo comparison.

## Separating closing prices from return adjustments

The archived [Stock Market Dataset v2](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset/versions/2)
was collected from Yahoo via yfinance through April 2020. Its
universe was screened at collection. It supplies an independent
check on available pairs, with survivorship and revision risk.
The file labels Close as split-adjusted. Only comparable prices
enter the dollar check. Adj Close ratios are a vendor total-return
proxy. They cannot establish delisting proceeds.

- `nominal` starts from the original panel. It applies the previous
  positive-volume, current-and-prior overlap gate, within the larger
  of 1% and one cent. It retains each original unrounded level's
  adjustment factor. The projection excludes reused symbols CCC, FOX,
  FOXA, GCI and TCF and security-years already supplemented by Yahoo.
  No seat depends on vendor availability.
- `total` changes the one-day gross return to Adj Close(t) divided by
  Adj Close(t−1) only when both observations were admitted on adjacent
  sessions. It chains the ratio of that gross return to the nominal
  gross return within each security-year. Other daily factors and
  all delivery dollars remain unchanged. Rounding to six decimals
  occurs only at the existing level boundary.
- Of 717,530 traded rows, 3,152 start a series and two follow missing
  sessions. Of 714,376 adjacent pairs, 645,878 (90.41%) receive the
  vendor ratio. The current price is excluded on 65,653 and the
  prior price alone on 2,845. The two missing sessions remain gaps.
  The original listing panel supplies all fallbacks.

| Year | Traded rows | Comparable closes | Adjusted pairs | Mean absolute return gap to original, bp |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 357,424 | 312,093 | 310,719 | 0.0442 |
| 2019 | 360,106 | 336,630 | 335,159 | 0.1402 |

Switching closes alone adds 0.0155 bp to the joint estimate.
Switching return factors then adds 0.0903 bp. The only new lookback
change is the 2019 S&P 500's fold 31, from 20 to 5 sessions.
Its first test close is November 18. The last common decision
was November 4, so that change contributes no evaluation dates.

**Coverage on the actual ranking dates.** The [return check](../../scripts/verify_cap_returns.py)
starts with all 515,843 seat observations. It sets aside 449 whose
entry or end involves a contract, the three retrospective SPN marks
and the nine missing outcomes. The 515,382 remaining observations
have regular same-security endpoints. For `total`, build a daily
calendar grid. A vendor factor requires three consecutive comparable
prices because each of its two endpoints must pass the prior-day
check. Count a path only if **every** factor is available. Compare
the end-to-start adjusted price ratio with the corresponding
unrounded index ratio. A gap inside the window breaks coverage even
if both endpoints are quoted.

| Year and tier | Direct observations | Both signal lookbacks | Five-day return | All three | Mean absolute five-day gap, bp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 large | 85,947 | 77,458 | 77,543 | 77,446 | 0.1247 |
| 2018 mid | 68,622 | 60,036 | 60,077 | 60,030 | 0.0526 |
| 2018 small | 103,097 | 88,789 | 88,852 | 88,777 | 0.2697 |
| 2019 large | 85,963 | 81,935 | 81,992 | 81,929 | 0.4925 |
| 2019 mid | 68,702 | 65,487 | 65,578 | 65,475 | 0.0970 |
| 2019 small | 103,051 | 95,462 | 95,524 | 95,458 | 0.2097 |

The two signal lookbacks are the S&P 500 and 600 choices applied to
the same security. The gap column compares `total` with original
returns among the covered five-day returns. Of 469,566 covered
returns, 469,115 also have both lookbacks covered. This is 91.02% of
the 515,382 direct observations. Coverage ranges from 87.81% across
tiers in 2018 to 94.24% in 2019. Small caps have the lowest coverage
in each year. All original seats stay in the study regardless of
coverage. The largest five-day gaps are 2,992 bp for BH in 2018
and 6,944 bp for ETN in 2019.

**How much weight is independently covered?** At the observed
`total` ranks, count signed appearances in the four matched spreads
for each security and date. Offset opposing appearances before
taking absolute values. Retain securities with no net exposure.
For each row, multiply the signed coefficient by its five-day
return and apply the original equal-year weights. The contributions
reproduce the interaction on all 344 dates to within 1e−14 in
decimal returns. The nine unavailable outcomes stay out of the
conditional matching step.

| Type of observation | Rows | Nonzero coefficients | Sum of absolute coefficients | Joint contribution, bp |
| --- | ---: | ---: | ---: | ---: |
| Direct with all three paths covered | 469,115 | 92,048 | 2.439338 | +0.547069 |
| Direct with at least one incomplete path | 46,267 | 7,614 | 0.202199 | +0.890815 |
| Contract at one or both endpoints | 449 | 60 | 0.000920 | −0.158111 |
| Retrospective SPN mark | 3 | 1 | 0.000013 | −0.094153 |

Fully covered direct observations carry 92.35% of absolute direct
exposure. The remaining direct observations contribute more to the
signed point estimate than the covered ones. There is substantial
cancellation across securities and years. The sum of absolute
coefficients can exceed one because the interaction combines
multiple spreads. This accounting holds ranks fixed. Deleting a
group could change breadth, matches and ranks.

**Review of large adjustments.** The exploratory `actions` case
rebuilds all [23 observations](../../data/raw/cap_official/actions.csv)
where the absolute difference between vendor and nominal returns
exceeds one percentage point. The threshold was chosen after
examining the inputs. Value the stock retained, additional class
delivered and same-day distributions per prior share. Divide by the
previous price. Use listing prices for 21 pairs and admitted Yahoo
dollars for CTRE and CBSH. Where the ordinary-share record does
not support a distribution on the flagged date, the stress uses
zero additional cash. It does not establish that every distribution
in the archive is complete.

| Date and issuer | Vendor return | Rebuilt | Evidence |
| --- | ---: | ---: | --- |
| Mar 28, 2018 · BEN | −8.7480% | −0.7179% | [Regular and special dividend](https://investors.franklintempleton.com/news-center/press-releases/press-release-details/2018/Franklin-Resources-Inc-Announces-Special-Dividend-of-300-Per-Share/default.aspx) of $3.23 on top of $34.11, versus $37.61. |
| May 1, 2018 · BH | −29.0919% | +5.2539% | [One B plus 0.1 A](https://www.sec.gov/Archives/edgar/data/1726173/000119312518143824/d570442d8k12b.htm). ($242.69 + 0.1 × $1,175.52) / $342.26 − 1. |
| Aug 15, 2019 · ETN | +67.9796% | +0.9576% | $75.19 to $75.91. The [quarterly dividend](https://www.eaton.com/lv/lv-lv/company/news-insights/news-releases/2019/eaton-declares-quarterly-dividend-payable-august-16--2019.html) had an August 2 record date and August 16 payment date. No matching August 15 distribution was found. |

For 22 rebuilt observations the difference from the original is
under 0.01 bp. For BH it is 0.94 bp. Replacing the 23 factors moves
the joint estimate by −0.0211 bp versus `total` and restores the
original fold 31 choice. From September 23 to November 15 the net
training return of the 20-day candidate is 6.0467% in `total` and
10.1558% in `actions`. The five-day candidate earns 7.3984% in both.
These targeted checks cannot validate smaller discrepancies or
unobserved securities.

**Which adjustment changes fold 31?** The August 15 ETN record
alone accounts for the switch in the 2019 S&P 500 training book.
The archived adjusted close jumps from $44.43858 to $74.64777.
The [dividend history](https://www.slickcharts.com/symbol/ETN/dividend)
places the $0.71 ex-date on August 1. No August 15 cash distribution
in the review explains that jump.

In `total` the 20-day candidate targets ETN on 20 sessions from
August 15 to September 12, with no position on the jump date.
It holds ETN from September 3 through October 1. When fold 31
starts training on September 23, ETN still represents 58.57%
of its book. Rebuilding the ETN factor removes that position.
The effect on this training window comes through carried holdings.
None of the common evaluation dates uses that window's choice.

<details>
<summary>Reproduce the two training-only ETN swaps</summary>

This is a retrospective diagnostic using the same caches and
output directory as the replay. Swap only ETN's return index in
each direction. It has one reviewed event, so carrying the whole
series keeps subsequent daily factors intact. Check 32 selections
and 96 cumulative training returns in each direction. There is no
additional inference or change to the ten cases.

```python
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.common.csv_io import read_csv_round_trip
from scripts import cap_official_replay as replay

prep = replay.prepare
lock, study, rules, plan = prep.inputs()
_, checks = prep.evidence_manifest(lock)
files = prep.market_inputs(lock, Path("artifacts/cap_source_check"))
market = prep.parent.load_year(plan, 2019)
cases, audit = replay.scenarios(plan, study, rules, checks, market, 2019, files)
events = audit["actions"].loc[lambda frame: frame.symbol.eq("ETN")]
assert events.date.item() == pd.Timestamp("2019-08-15")
root = Path("artifacts/cap_official")
choices = read_csv_round_trip(root / "decisions.csv")
choices = choices.loc[choices.year.eq(2019) & choices.pool.eq("sp500")]
for base, donor in [("total", "actions"), ("actions", "total")]:
    panel = cases[base].copy()
    columns = ["level", "close"]
    assert panel[["date", "symbol", "raw_close"]].equals(cases[donor][["date", "symbol", "raw_close"]])
    mask = panel.symbol.eq("ETN")
    panel.loc[mask, columns] = cases[donor].loc[mask, columns].to_numpy()
    modified = replace(market, history=panel)
    origins, pools, _, _ = prep.parent.audit_year(plan, modified, 2019)
    _, _, fit = prep.parent._fit(plan, modified, origins, {"sp500": pools["sp500"]})
    got = fit["local_decisions"].set_index("fold_index")
    expected = choices.loc[choices.case.eq(donor)].set_index("fold_index")
    assert len(got) == 32 and got.index.equals(expected.index)
    np.testing.assert_array_equal(got.selected_parameter_value, expected.selected_parameter_value)
    returns = fit["candidates"].pivot(
        index="fold_index", columns="parameter_value", values="train_cumulative_return",
    )
    np.testing.assert_array_equal(returns[[5, 10, 20]], expected[["return_5", "return_10", "return_20"]])
    path = fit["inventory"]
    etn = path.loc[path.symbol.eq("ETN") & path.parameter_value.eq(20)]
    held = etn.loc[etn.executed_weight.gt(0)]
    if donor == "actions":
        assert held.empty and got.at[31, "selected_parameter_value"] == 20
    else:
        assert len(held) == 21 and got.at[31, "selected_parameter_value"] == 5
        assert held.date.min() == pd.Timestamp("2019-09-03") and held.date.max() == pd.Timestamp("2019-10-01")
    print(donor, got.at[31, "selected_parameter_value"], len(held))
```

</details>

## Nine outcomes that stay missing

The [audit](../../scripts/cap_official_evidence.py) keeps price-only
calculations separate from outcomes. It never feeds post-event
records into training, eligibility or the gross-return panel.

| Decisions | Missing endpoint and public evidence | Effect at fixed ranks |
| --- | --- | --- |
| GNCMA · March 1, 2, 5, 6, 7 and 8, 2018 | [Nasdaq suspension](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-36) on March 9. Regular trading in both [delivered classes](https://www.sec.gov/Archives/edgar/data/808461/000110465918015901/a18-7767_38k.htm) began March 12. GLIBP has zero volume on March 9. | Six missing ends including one missing start. All six have zero matched slots. |
| AMAG · October 21 and 28, 2019 | October 29 [halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html). The reference $13.33 has zero Yahoo volume. The other vendor's ten shares do not reopen the listing. | Missing end, then missing entry. Only the first affects the signed interaction. |
| DF · November 4, 2019 | [NYSE suspension](https://ir.theice.com/press/news-details/2019/NYSE-to-Suspend-Trading-Immediately-in-Dean-Foods-Company-DF-and-Commence-Delisting-Proceedings/default.aspx). The November 11 price was $0.80. The [November 12 CTA summary](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20191112.csv) has no DF row. [Cancellation without a distribution](https://www.finra.org/sites/default/files/2023-02/UPC-08-2023-DFODQ.pdf#page=1) became effective May 28, 2021. | Missing end, zero signed coefficient. Neither a midpoint, the first DFODQ trade nor the final cancellation is a November 12 fill. |

**Orders and trades on halt days.** The [SEC MIDAS files by security
and exchange](https://www.sec.gov/data-research/sec-markets-data/market-structure-data-security-exchange)
contain separate fields for orders, cancellations and executions.
The [extract](../../data/raw/cap_official_activity.csv) preserves 63 venue
rows plus five requested dates and symbols without rows. It converts
volumes from thousands of shares. The [SEC methodology](https://www.sec.gov/featured-topics/market-structure-analytics/market-activity-report-methodology)
filters the first five minutes. The [coverage notes](https://www.sec.gov/securities-topics/market-structure-analytics/midas-feedback)
limit the comparison to covered exchange feeds during continuous
trading. This cannot verify an auction or exclude an off-exchange
or premarket report.

- For AMAG on October 29 the Nasdaq row shows 9,923 shares of
  order volume and 42 cancellations, with zero trades and zero
  shares traded. Across reporting venues the October 28 and 30
  trade counts were 7,846 and 16,769. The ten shares in the
  alternate daily file remain unexplained.
- For DF on November 12 the NYSE row has 6,037,831 shares of
  order volume. Arca, NYSE and Nasdaq report 2,721 cancellations
  in aggregate and no trades. The prior session has 9,404 trades.
- There are no March 9 venue rows for GNCMA, GLIBA or GLIBP.
  GLIBP also lacks a March 12 row despite evidence of trading from
  [other sources](sources.md#additional-evidence-after-the-input-lock).
  Keep these cells blank. A recorded zero has a different meaning.

For GNCMA the independent archive reproduces the four prior
[price-only baskets](sources.md#additional-evidence-after-the-input-lock) to
four decimals. They require two different securities, fractional
shares and no distributions. One other interval ends on March 9
and the last starts then. None qualifies for the frozen same-share
OTC rule.

Keep the matched ranks and let R be the unobserved AMAG return from
October 22 to 29 in decimal units. Under `total` the joint result
in bp is **1.178775 + 0.479562 × R**. The inherited −100% to +100%
stress gives [+0.6992, +1.6583] bp. Under `both` it gives
[−2.5678, −1.6086]. No case crosses zero within its own stress range.
These ranges condition on fixed ranks and the three SPN marks.
They differ from the observable-only estimates, which recompute
the available groups. Gains can exceed 100%.

Solving the same linear equations at zero shows what would have
to change outside this range. In the six positive cases the
joint value would require a loss of more than 100% on a long
share. In the four negative cases the required gain is at least
435.44%. The smallest gain that would move **2019** to zero across
the ten cases is 439.79%, in `total`. These are algebraic thresholds
at fixed ranks. They attach no probability or assumed fill to the
halt.

**Would the missing outcomes change the inference?** Holding the
original matches and ranks fixed, allow each missing return to
vary independently between −100% and +100%. For all ten cases
and all three block lengths the joint 95% interval still covers
zero. In `total` with 40-session blocks, the lower endpoint can
rise at most to −19.14 bp, the upper endpoint can fall at most to
+20.88 bp and the raw p-value is at least 0.84548. Across the
30 combinations those three bounds are −19.14 bp, +16.17 bp and
0.76484. The extrema can come from different paths and cases.
They do not form a new confidence interval.

The [check](../../scripts/verify_cap_gaps.py) restores the known
contributions on each affected date, even when the signed missing
weight cancels. It bounds each unknown term by the sign of its
coefficient. The same locked 99,999 draws per block length use
nonnegative frequencies within each year. Thus the 2.5th percentile
of the upper path bounds the lower endpoint from above. The 97.5th
percentile of the lower path bounds the upper endpoint from below.
For an estimate m and bootstrap mean b, a draw with b below
min(0, 2m) or above max(0, 2m) is in the centered two-sided tail.
Count only draws satisfying one of those inequalities for every
feasible b and m, omit ties and apply the same plus-one correction.
This is a conservative lower bound for the simulated p-value, with
no change to the test families. The calculation leaves vacant seats,
alternative ranks and gains above 100% outside its scope.

## Settlement evidence and actual payments

Use [the issuer and class locators](../../data/raw/cap_official/dispositions.csv)
with the [SEC Form 4 archives](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets).
For each transaction the verifier checks the accession, issuer,
security title, filing and transaction dates, disposition code,
units, literal price field and references to the linked notes.
It verifies the text digest and numeric tokens. Determining the
applicable election, unit of account and meaning of a note is a
manual step.

Of 103 exits, 101 have a dated common-share disposition. Of those,
39 state cash in the price field and 55 support a comparison via
notes, including elections, a stub and a consolidation. Six establish
only the transaction, and one reports a rounded lot. BEL and DPS
have no selected disposition. The [21 supplemental disclosures](../../data/raw/cap_official/payments.csv)
include those nine, the held exits and special cases. Some reuse
a closing filing. The coverage refers to the recorded payment basis.
Evidence of actual receipts varies by transaction.

**Two dated prices can be needed for one exit.** CTA covers
58 of 103 last trades and 27 of 38 stock delivery marks. It supplies
all necessary prices for 55 contracts, comprising 34 cash exits
and 21 with shares. The largest absolute difference from the
original terminal return is 0.00071 bp or less, holding the
contract terms fixed. The other 48 lack at least one Nasdaq leg.
Price agreement cannot validate a payment amount.

Keep the research identifier separate from the trade-date ticker.
Six successor lookups use new tickers, including NANO → ONTO,
FRAC → NEX and NEWM → GCI. On March 19, 2019, old FOX and FOXA
traded as [TFCF and TFCFA](https://www.nasdaqtrader.com/TraderNews.aspx?id=dtn2019-05).
Those last two lookups remain unpriced by CTA. The DF lookup
on November 13 checks for a trade on the former NYSE listing.
The contemporaneous OTC symbol was DFODQ.

Each replay has 294 candidate settlement rows. The same 12 nonzero
positions span nine cash deals. The table separates the last share
price, gross consideration and the scope of the post-close disclosure.

| Exit | Held rows | Last price | USD per share | Evidence |
| --- | ---: | ---: | ---: | --- |
| BIVV | 2 | 104.98 | 105.00 | [Bioverativ](https://www.sec.gov/Archives/edgar/data/1681689/000110465918015757/a18-7726_18k.htm) reports about $11.6 billion paid in the offer and merger. [Sanofi](https://www.sanofi.com/assets/dotcom/content-app/publications/half-year-financial-reports/2018-01-01-sanofi-half-year-financial-report-2018-en.pdf#page=28) reported a €8.932 billion net acquisition outflow |
| CSRA | 1 | 41.23 | 41.25 | [General Dynamics](https://www.sec.gov/Archives/edgar/data/40533/000119312518106365/d512528d8k.htm) paid on April 3 for validly tendered shares. Its $9.76 billion total includes awards and debt |
| QCP | 1 | 20.74 | 20.75 | [Welltower](https://www.sec.gov/Archives/edgar/data/766704/000076670418000044/a991qcpproforma.htm) reports cash received by holders before the step-up |
| PAY | 1 | 23.03 | 23.04 | [Closing filing](https://www.sec.gov/Archives/edgar/data/1312073/000119312518253049/d611857d8k.htm) reports about $2.6 billion in cash paid to stockholders |
| SVU | 1 | 32.49 | 32.50 | [UNFI](https://www.sec.gov/Archives/edgar/data/1020859/000102085918000142/unfi10q102718.htm) reports about $1.3 billion paid to shareholders and $1 billion used for debt. See also the [purchase allocation](https://www.sec.gov/Archives/edgar/data/1020859/000102085919000055/unfi10q42719.htm) |
| LPNT | 1 | 64.99 | 65.00 | [Closing filing](https://www.sec.gov/Archives/edgar/data/1301611/000119312518329058/d654482d8k.htm) reports the conversion right. The approximately $6 billion used includes debt and fees. An [AHLA transaction review](https://www.bradley.com/-/media/files/insights/publications/2019/04/pe-year-in-review-2018--ahla.pdf#page=5) reports holders received $65 per share before withholding |
| EFII | 2 | 36.97 | 37.00 | [Closing filing](https://www.sec.gov/Archives/edgar/data/867374/000119312519200006/d780278d8k.htm) reports about $1.7 billion paid for all equity securities |
| BKS | 2 | 6.49 | 6.50 | [Closing filing](https://www.sec.gov/Archives/edgar/data/890491/000119312519214770/d764069d8k.htm) reports about $488.3 million paid for equity, subject to payments for dissenting shares |
| WAGE | 1 | 51.34 | 51.35 | [HealthEquity](https://www.sec.gov/Archives/edgar/data/1428336/000142833619000026/hqy-2019x10x3110q.htm) reports about $2 billion paid in cash to stockholders |

These disclosures use different denominators. Company-wide cash flows
can include debt or equity awards, or deduct acquired cash. Use the
stated per-share amounts for the reconciliation. Dividing acquisition
funding by a historical share count can materially misstate proceeds.

BKS, QCP, SVU and WAGE have directly comparable Form 4 prices.
LPNT has a zero field, and BIVV, CSRA, PAY and EFII have blanks.
The notes support the cash terms in all five. EFII's F2 uses a
definition in F1. No zero payoff is inferred. All six held NYSE
last prices agree with the participant summaries. The [BIVV](https://chartexchange.com/symbol/nasdaq-bivv/historical/),
[LPNT](https://chartexchange.com/symbol/nasdaq-lpnt/historical/) and
[EFII](https://chartexchange.com/symbol/nasdaq-efii/historical/)
daily histories agree on $104.98, $64.99 and $36.97 respectively.
Those three checks use a secondary source. All three NOCPs remain
unverified.

For a simulated pre-return weight w, prior traded dollars P, cash c,
stock ratio s, delivery price S and gross portfolio return r, the
cash and stock weights are w × c / P / (1+r) and w × s × S / P / (1+r).
The asset return is (c+s×S)/P−1. The [independent reconstruction](../../src/alphaforge/data/cap_payments.py)
checks both deliveries and the gross contribution for every row,
including unheld securities. The gross per-share terms agree with
the filings. Some holders' reported proceeds differ, as detailed below.

The simulation still marks on the first unquoted session. Neither
the actual date a broker credits the simulated portfolio nor its
withholding, fractional liquidation or election is known.
For [CELG](https://www.bms.com/investors/shareholder-services/shareholder-faq.html)
the milestone right expired without contractual payment. Any
separate legal recovery is outside the test. For
[SHLM](https://www.sec.gov/Archives/edgar/data/1489393/000119312518254058/d598622d8k.htm)
eventual net proceeds on the contingent right remain unverified.
The protocol keeps both rights at zero without using later information.

**Following the SHLM right.** The $42 cash leg is separate from
the contingent right. SilverPepper's [June 2019 accounts](https://www.sec.gov/Archives/edgar/data/1318342/000139834419016314/fp0045034_ncsr.htm)
and [March 2020 schedule](https://www.sec.gov/Archives/edgar/data/1318342/000114554920032011/fp0054306_nportex.htm)
show 10,316 rights valued at $5,392. Its [June 2020 accounts](https://www.sec.gov/Archives/edgar/data/1318342/000139834420018219/fp0057352_ncsr.htm)
remove that carrying amount as expired rights in the Level 3
reconciliation. A different fund, [The Arbitrage Fund](https://www.sec.gov/Archives/edgar/data/1105076/000110465920091877/tm2018857d1_ncsr.htm),
reports an aggregate sales amount for rights. Neither disclosure
isolates a payment per SHLM right. A carrying value, its removal
or a pooled sale amount cannot establish a holder's receipt.

TIAA's [2018 statement](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=128)
records 1,122 rights from the exchange and another four acquired
in December. The same identifier, `808CVR104`, appears with 1,126
units at both 2018 and [2019 year ends](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=107).
The [February 4, 2019 distribution](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=158)
has $1,630 of consideration and zero units disposed. On
[March 31, 2020](https://www.tiaa.org/public/pdf/tiaa-annual-statement-investment-schedules.pdf#page=170)
Schedule D, Part 4 shows 1,126 units and $1,024 of consideration.
That last disposition implies **$0.9094 of reported consideration
per right** for this holder. The prior year-end carrying value
was $488. The disposal-date book value ($484) and total gain
($536) add to $1,020, leaving a $4 difference from consideration.
The 2019 distribution lists $1,663 of book value and leaves the
gain field blank. Neither row confirms the net amount credited.
These two right transactions are outside the common-share
[statement comparison](#what-did-holders-report) below.
An [April 1 disposal](https://apps.irs.gov/pub/epostcard/cor/461591168_202012_990PF_2022042119925848.pdf#page=16)
in a different holder's tax schedule shows $197 of gross sales
without a unit count. These reports cannot establish a common net
payment rate or a settlement date for every holder.

Of six SHLM contract observations in `total`, only the August 17,
2018 decision has nonzero exposure. Its entry was $44 on August 20.
It contributes −0.000015 bp to the joint result. At that coefficient,
an additional dollar at the endpoint would contribute about
+0.0000075 bp before rounding. This is a unit sensitivity only.
No future payment has been moved into August.

## What did holders report?

The [77 dispositions](../../data/raw/cap_official_holders.csv) are an
additional check after the replay. For all 65 exits modeled with
cash and no stock, locate the security in the [2018](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=137)
and [2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=145)
TIAA separate-account statements. The disposal year, identifier
and PDF page identify each record. For 41 names the earlier
[SEC price lookup](../../data/raw/cap_source_check/event_quotes.csv)
also has a matching identifier. Use the merger cash leg alone.
For VVC the separate $0.41145 dividend stays outside the comparison.

| Records | Within reported precision | Different | Excluded |
| --- | ---: | ---: | ---: |
| TIAA 2018 Schedule D Part 4 | 22 | 2 | 16 |
| TIAA 2018 Schedule D Part 5 | 2 | 0 | 1 |
| TIAA 2019 Schedule D Part 4 | 0 | 21 | 9 |
| Allstate Q1 2018 Schedule D Part 4 | 0 | 0 | 1 |
| Fidelity 2019 Form 1099-B | 3 | 0 | 0 |

The [comparison](../../scripts/verify_cap_holders.py) checks each lot
against shares times base cash. Allow half a dollar for Schedule D
and half a cent for the tax statement. Read shares and consideration
from columns 6 and 7 in Part 4 and columns 8 and 10 in [Part 5](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=165).
Keep exchanges, spin-offs and rows marked `Various` out of the
per-share comparison. All 47 Schedule D corporate-action rows
cover 43 issuers. EDR's two Part 4 amounts exceed $41.50 per share,
while its separate Part 5 lot gives $667,569 / 16,086 = $41.50.
No candidate held EDR at exit.

**The nine held deals.** In 2018 CSRA, LPNT, PAY, QCP and SVU agree
within whole-dollar precision. For example, [LPNT](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=151)
has $93,730 for 1,442 shares, or $65. Its disposal date was three
calendar days after the first unquoted session. CSRA's was two days
earlier. BIVV is marked `Various` by TIAA and
[Allstate](https://www.allstatecorporation.com/resources/allstate/attachments/about/2018-1q-aic.pdf#page=109).
The [Wayne Mutual statement](https://legacy.insurance.ohio.gov/FRAnnuals/2018/annual/IS/16799A2018IS.pdf#page=38)
separately lists $9,135 for 87 shares on March 9, or $105.
This broker row is additional context from the publicly indexed
text. A fresh PDF download was unavailable. It is outside the 77 rows.

All 21 TIAA corporate actions for 2019 show 97.987% to 98.004%
of base consideration. The held names imply **$6.3701 for BKS,
$36.2601 for EFII and $50.3232 for WAGE**. The source does not
explain the common difference. The Lockheed Martin retirement
trust's [BKS](https://www.lockheedmartin.com/content/dam/lockheed-martin/eo/documents/benefit-plans/benefit-plans-4q20/Defined%20Contribution%20Master%20Trust%20Form%205500%20-%202019.pdf#page=66),
[EFII](https://www.lockheedmartin.com/content/dam/lockheed-martin/eo/documents/benefit-plans/benefit-plans-4q20/Defined%20Contribution%20Master%20Trust%20Form%205500%20-%202019.pdf#page=72)
and [WAGE](https://www.lockheedmartin.com/content/dam/lockheed-martin/eo/documents/benefit-plans/benefit-plans-4q20/Defined%20Contribution%20Master%20Trust%20Form%205500%20-%202019.pdf#page=93)
entries label the cash mergers at $6.50, $37 and $51.35. Its
annual totals lack share counts. The
[Negaunee Foundation's Fidelity schedule](https://apps.irs.gov/pub/epostcard/cor/363555046_201912_990PF_2021101919106231.pdf#page=126)
shows August 30 merger proceeds of $44,674.50, $71,890 and
$209,764.75 on 870, 1,400 and 4,085 WAGE shares. All three equal
$51.35 per share. Neither a universal 2% deduction nor a change
to the contractual gross rate follows from these reports.

**Do the statement columns reconcile?** For the 45 TIAA Part 4
corporate actions, subtract the book value at disposal (column 16)
and signed total gain or loss (19) from consideration (7). This
arithmetic check uses only the report, with no merger price input.
Allow $1.50 for three fields each rounded to whole dollars. All
24 rows in 2018 balance exactly, including the two EDR discrepancies
against the contract. In 2019 **all 21 residuals exceed rounding**,
with absolute values from $8 to $22,210.

| TIAA Part 4 lot | Consideration | Disposal book | Total gain or loss | Residual |
| --- | ---: | ---: | ---: | ---: |
| [LPNT, 2018](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-seperate-account-2018.pdf#page=151) | $93,730 | $47,021 | +$46,709 | $0 |
| [BKS, 2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=145) | $13,753 | $31,010 | −$15,517 | −$1,740 |
| [EFII, 2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=149) | $64,833 | $37,678 | +$26,031 | +$1,124 |
| [WAGE, 2019](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=161) | $73,019 | $57,265 | +$15,762 | −$8 |

The residuals have both signs. These rows cannot establish a
holder's net credit or the cause of the discrepancy. Preserve the
reported numbers, including losses. Do not derive a replacement
merger price from the other two columns.

**Stock deliveries.** Nine stock or mixed deals carry nonzero
coefficients in `total`. The [paired records](../../data/raw/cap_official_deliveries.csv)
link both security identifiers to the earlier price lookup. Compare
Part 4 shares disposed with Part 3 shares acquired. Require both
dates to equal the first unquoted session and a separate acquisition
lot. AFAM, APC, LION, LLL, LTXB and TSS meet those conditions.
All six counts differ by less than half a share from the contract
calculation. For example, 2,804 LLL shares × 1.3 gives 3,645.2
versus [3,645 LHX recorded](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=129).
This comparison leaves cash in lieu of fractions unresolved.

The 2019 amount difference extends to stock-only exchanges.
For LION, LLL and TSS, Part 4 consideration is about 98% of
the incoming Part 3 cost even though the listed consideration
is stock. For AFAM in 2018 both amounts are $16,775. Those columns
are unsuitable for inferring cash distributions on stock mergers.

- CJ and RTEC have pre-existing Keane and Nanometrics holdings
  alongside the targets. The reported NexTier and Onto quantities
  cannot be attributed solely to the targets. CJ's acquisition row
  also falls on November 20, after the October 31 conversion.
- The [FNSR disposal](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=150)
  and the acquisition of 947 II-VI shares are dated July 15, the
  [election deadline](https://www.sec.gov/Archives/edgar/data/820318/000119312519202675/d778671dex991.htm).
  That date precedes the September 24 closing. The report cannot
  establish that the holder took the frozen mixed election.

**Effect at fixed ranks.** For each directly comparable TIAA
2019 action, take the difference between reported cash per share
and base cash. Divide by the frozen terminal cash, including any
stub, and multiply by one plus the observed return and the joint
coefficient. Only 13 nonzero observations in `total` cross a
conversion from a traded share. With both endpoints already in
cash, the amount cancels. The net effect is **−0.00211 bp** and
the sum of absolute effects is 0.03368 bp. This calculation keeps
the original ranks and ignores rounding of the revalued index.

**Does the size of this discrepancy matter for selection?**
A separate, retrospective stress reduces the base merger cash
by 2% on **all 29** cash-only exits in 2019, including those
without a comparable TIAA row. It leaves the VVC stub, mixed
transactions and 2018 alone. Use the same `total` prices, run the
candidate books again and recompute matches and both test families.
This is a hypothetical change of payment amounts. No holder's
late report or disposal date enters the trading inputs.

- All 192 selections agree with `total`. The largest change in a
  selected training return is −1.0883 bp in S&P 600 fold 20 of 2019.
- The annual estimates are +6.5757 and −4.2197 bp. The joint estimate
  is **+1.1780 bp**, down 0.00762 bp. The 40-session joint interval is
  [−20.00, +21.03] bp, raw p = 0.91423. All nine focal Holm p values
  remain 1. A separate calculation from the 20 nonzero cash crossings
  agrees with the full change to within 0.00000001 bp.
- One secondary decision changes among the 810 comparisons.
  With 40-session blocks, the joint lower-minus-upper spread
  within mid caps under the S&P 400 choices moves from −31.49
  to −31.57 bp. Its Holm p moves from 0.05346 to 0.04968.
  The two simulations share 91 tail draws. Seven additional draws
  are extreme only in `total`. In both runs this is the smallest raw
  p in the family of 54, so the adjusted values are 54 × 99/100,000
  and 54 × 92/100,000.

**Check on simulation error.** For that secondary comparison, enumerate
all 172 starts for each circular block. In each year take four 40-day
blocks and a 12-day remainder, centering contributions on that year's
mean and dividing by 344. Convolve their discrete distributions
across the two years. On a grid of 4,194,304 points, move the absolute
tail cutoff in both directions by half a grid step per block to allow
for rounding. The 54-fold adjusted tail frequencies lie near
0.05137–0.05138 in `total` and 0.04923–0.04925 in the stress.
The estimates remain on opposite sides of 5% but very close to it.
These numerical checks omit the finite simulation's plus-one correction
and leave the reported decisions unchanged. The payment reduction is
hypothetical, so this marginal result carries no replication claim.

The same check covers both test families across all ten cases and
the cash stress. For the 3,960 annual rows with 40- or 60-day blocks,
count ordered combinations using sorted pairs of block sums and
the last 12 or 52 days. For the other 4,950 rows use a 262,144-point
convolution grid. Reapply Holm separately to the lower and upper
tail frequencies within each family. All 8,910 decisions agree with
the fixed simulation at both ends of the numerical ranges.

<details>
<summary>Reproduce the separate cash stress without writing to the ten-case bundle</summary>

Run from the repository root with the original projections and
completed replay. The two evaluations and 99,999-draw procedures
can take several minutes.

```python
from dataclasses import replace
from pathlib import Path

from alphaforge.common.csv_io import read_csv_round_trip
from scripts import cap_official_replay as replay

prep = replay.prepare
lock, study, rules, plan = prep.inputs()
_, checks = prep.evidence_manifest(lock)
files = prep.market_inputs(lock, Path("artifacts/cap_source_check"))
root = Path("artifacts/cap_official")
saved = read_csv_round_trip(root / "decisions.csv")
runs = {}
for year in (2018, 2019):
    market = prep.parent.load_year(plan, year)
    variants, _ = replay.scenarios(plan, study, rules, checks, market, year, files)
    terms = market.terms.copy()
    if year == 2019:
        cash = terms.shares.eq(0)
        assert cash.sum() == 29 and terms.loc[terms.symbol.eq("VVC"), "cash"].item() == 72.41145
        base = terms.cash.where(terms.symbol.ne("VVC"), 72.)
        terms.loc[cash, "cash"] -= .02 * base[cash]
    challenge = replace(market, terms=terms, history=variants["total"])
    fit = replay.marked_fit(plan, challenge, year, rules["marks"]["half_cent"])
    priorities = prep.parent.priority_paths(plan, market, year)
    runs[year] = prep.parent.evaluate_year(plan, challenge, priorities, fit)
    keys = ["pool", "fold_index"]
    actual = fit.books["local_decisions"].set_index(keys)
    control = saved.loc[saved.year.eq(year) & saved.case.eq("total")].set_index(keys)
    assert len(actual) == 96 and actual.index.equals(control.index)
    assert actual.selected_parameter_value.equals(control.selected_parameter_value)
    changes = actual.train_cumulative_return - control.train_cumulative_return
    print("largest shift in selected training return, bp", changes.abs().max() * 1e4)
tables = prep.parent.combine(plan, runs, prep.parent.discovery_table())
blocks = tables["paired_blocks"]
target = blocks.query("rule == 'interaction' and metric == 'spread' and contrast == 'index_small_minus_large'")
assert len(target) == 9
print(target[["period", "block", "difference", "low", "high", "p", "holm"]].to_string(index=False))
assert target.holm.eq(1).all() and not tables["replication"].query("focal == True").replicated.item()
keys = ["period", "block", "rule", "metric", "contrast"]
for name in ("paired_blocks", "parent_paired_blocks"):
    saved_blocks = read_csv_round_trip(root / (name + ".csv"))
    old = saved_blocks.loc[saved_blocks.case.eq("total")].set_index(keys).holm
    new = tables[name].set_index(keys).holm
    assert old.index.is_unique and old.index.equals(new.index)
    print(name, new.loc[new.le(.05).ne(old.le(.05))])
```

</details>

## Which settlements matter to the measured interaction?

The nine issuers held by a training candidate and the 21 contributing
to the `total` interaction overlap only at SVU and BKS. The latter
set includes every issuer with a nonzero coefficient on a contract
observation, even if the return was zero. An [additional review of
28 closing filings](../../data/raw/cap_official_claims.csv) covers their
union. Each row links to the target issuer's Form 8-K. The filing
dates come from SEC submissions histories. Six of these links also
appear in earlier evidence for the same exit.

The [verifier](../../scripts/verify_cap_claims.py) checks the exact union
of names, SEC issuer identifier, gross dollars, share ratio, delivered
trading symbol and the transaction date from Form 4. The filing text
was read manually. All 28 per-share comparisons agree on the
applicable basis, including the mixed election for
[Finisar](https://www.sec.gov/Archives/edgar/data/1094739/000119312519253634/d761174d8k.htm)
and the exclusion of rollover shares for [Perry Ellis](https://www.sec.gov/Archives/edgar/data/900349/000092189518002850/form8k11576002_10222018.htm).
Eight transactions closed on the last traded date and 18 on
the first unquoted session. AFAM and LLL closed over a weekend.
CCC, PERY, LTXB and TSS filed after the first unquoted session.
None of those publication dates can determine an earlier trade.

Read the disclosure field within the linked filing. QCP reports a
per-share receipt. CSRA confirms payment on valid tenders. Five
filings quantify aggregate payments, five give aggregate terms or
equity value and three describe transaction funding. The other
13 support the conversion terms used here. Other buyer filings can
give more detail, as for SVU and WAGE above. These categories
describe the evidence reviewed. A later report does not put cash
into the research account on a known date.

**Dollar endpoint check.** Of 449 contract observations, 60 have
nonzero coefficients. After fixing these ranks, check 80 distinct
ticker, venue and date combinations. They include 29 NYSE entry
quotes before conversion, 19 delivery or later prices for six
NYSE successors and 32 unavailable Nasdaq quotes. The
[follow-up manifest](../../configs/studies/cap_official_claims.json)
adds 20 CTA files to 22 already used here. This review is separate
from the 117-file replay. Before conversion use the target's traded
price. At or after conversion use cash plus the stock ratio times
the delivered security's listing price at that endpoint. This is
a price-only comparison that holds terms fixed and omits any
intervening distributions.

| Evidence for the observed five-day return | Count | Contribution in `total`, bp |
| --- | ---: | ---: |
| Every traded endpoint supported by CTA | 32 | −0.172053 |
| Both endpoints already fixed in cash | 6 | 0.000000 |
| At least one Nasdaq price unavailable from CTA | 22 | +0.013942 |

All 32 listed comparisons differ by less than 0.0151 bp. The largest
gap is BKS, from $6.52 on July 31 to $6.50 on August 7, 2019.
Weighting the differences by the original coefficients gives less
than 0.000001 bp in aggregate. The 22 comparisons without a complete
set of CTA prices have outcomes in the original research data.
They are separate from the nine missing returns.

**Checking the other 22.** The [secondary price table](../../data/raw/cap_official_secondary.csv)
contains 22 target entry prices and the three last trades for the
held Nasdaq names. Check the issuer as well as the ticker. For
example, [LION](https://www.investing.com/equities/fidelity-southern-historical-data)
refers to Fidelity Southern. The three delivered Nasdaq stocks
LHCG, ABCB and IIVI have ten distinct prices in the archived
Yahoo file. Use those closes to cents, keeping the NYSE prices
for PB and checking the first marks against the deliveries.
Some providers may share upstream data. This comparison reuses
the same Yahoo archive as the adjusted-return check. None of the
32 Nasdaq observations gains official status.

The `secondary_*` columns record the comparison separately.
In 21 cases the absolute difference is under 0.008 bp. For the
October 4, 2019 entry in [Monotype](https://chartexchange.com/symbol/nasdaq-type/historical/),
the published close is $19.84. The original daily file has $19.835
for PERMNO 92210. With [$19.85 cash](https://www.sec.gov/Archives/edgar/data/1385292/000119312519266384/d805632d8k.htm)
on October 11 the cent-based comparison differs by −2.518727 bp.
Using $19.835 reduces that gap to +0.003340 bp. The two entry
prices differ by half a cent. A price displayed to cents cannot
resolve the last digit.

Across all 60 nonzero contract coefficients, the signed change to
the joint estimate is **−0.000115 bp** at the original ranks.
The sum of the absolute weighted changes is under 0.000119 bp.
This is an endpoint comparison. It does not impute payment dates,
confirm broker receipts or change any training price.

**The largest contract contribution is CJ at −0.176632 bp across
four dates.** [NexTier](https://www.sec.gov/Archives/edgar/data/1688476/000168847619000050/R24.htm)
confirms 1.6149 shares per C&J share. The
[special dividend](https://www.sec.gov/Archives/edgar/data/1688476/000168847619000053/exhibit991cjes09301910.htm)
of $1 was a separate distribution paid on October 30. The research
index includes the adjustment on [October 24](https://www.investing.com/equities/c-j-energy-services-inc-dividends).
For 1,777 CJ shares, [TIAA Part 4, column 20](https://www.tiaa.org/public/pdf/tiaa-annual-statement-of-separate-account-2019.pdf#page=163)
shows $1,777 of dividends received during the year, separate from
consideration. That annual amount is consistent with $1 per share.
All four entries are on or after the ex-date. Adding $1 at delivery
would count it again. For the first observation, buying at the
[October 24 close](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20191024.csv)
of $8.75 and valuing the shares at the
[October 31 NEX price](https://ftp.nyse.com/cts_summary_files/CTA.Summary.EODSUM.20191031.csv)
gives 1.6149 × $4.32 / $8.75 − 1 = −20.2701%.

## Reconcile the price and return experiments

Run the [replay](#check-closing-prices-and-returns)
and its two verifiers. The price verifier uses 117 CTA files
and eight SEC quarterly archives. The return verifier needs the
local quote projections and the result bundle. It maps the first
executable session to each trained lookback, reconstructs the
four momentum scores and prices both ends of each five-session
return. In a stock acquisition the delivery-day dollar value of
the shares grows with the successor's return index. Cash stays
fixed. The resulting 515,843 rows per case, including the missing
observations, match the stored evaluation digests.

<details>
<summary>Rebuild the interaction, fold changes, signed stress and gross payments from the CSVs</summary>

Run from the repository root. The 344-day divisor is valid here
because the two annual calendars have the same length.

```python
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("artifacts/cap_official")
annual = pd.read_csv(root / "results.csv")
joint = annual.loc[annual.period.eq("joint")].set_index("case")
daily = pd.read_csv(root / "daily.csv")
yearly = daily.groupby(["case", "year"]).interaction.agg(["size", "mean"])
assert yearly["size"].eq(172).all() and len(yearly) == 20
means = yearly["mean"].unstack()
np.testing.assert_allclose(means.mean(axis=1), joint.difference.reindex(means.index), rtol=0, atol=1e-14)
assert means[2018].gt(0).all() and means[2019].lt(0).all()
assert joint.low.lt(0).all() and joint.high.gt(0).all() and joint.holm.eq(1).all()

choices = pd.read_csv(root / "decisions.csv")
changed = choices.loc[choices.case.eq("mat") & choices.step_changed]
assert changed.year.eq(2019).all() and changed.pool.eq("sp500").all()
assert changed.fold_index.tolist() == [1, 4, 9]
assert changed.previous.eq(20).all() and changed.selected_parameter_value.eq(10).all()
paths = daily.pivot(index=["year", "fold_index", "decision_date"], columns="case", values="interaction")
delta = paths.mat - paths.both
assert delta.abs().gt(1e-14).sum() == 18
by_fold = delta.groupby(level=["year", "fold_index"]).sum() * 1e4 / 344
np.testing.assert_allclose(by_fold.sum(), joint.at["mat", "increment"] * 1e4, rtol=0, atol=1e-10)
print(by_fold[by_fold.abs() > 1e-10])

gaps = pd.read_csv(root / "missing_endpoints.csv")
assert gaps.groupby("case").size().eq(9).all()
active = gaps.loc[gaps.joint_coefficient.ne(0)]
assert active.case.nunique() == len(active) == 10
assert active.symbol.eq("AMAG").all() and active.decision_date.eq("2019-10-21").all()
limits = pd.read_csv(root / "sensitivity.csv").query('period == "joint"').set_index("case")
slopes = active.set_index("case").joint_coefficient.reindex(limits.index)
for side, sign in [("low", -1), ("high", 1)]:
    np.testing.assert_allclose(limits.known + sign * slopes.abs(), limits[side], atol=1e-14, rtol=0)
assert (limits.low * limits.high > 0).all()
crossings = -limits.known / slopes
assert (crossings < -1).sum() == 6
assert crossings[crossings > 0].min() > 4.35
second = pd.read_csv(root / "sensitivity.csv").query('period == "2019"').set_index("case")
annual_slopes = active.set_index("case").annual_coefficient.reindex(second.index)
assert annual_slopes.gt(0).all() and second.high.lt(0).all()
print("Smallest AMAG return to reach zero in 2019", (-second.known / annual_slopes).min())

exits = pd.read_csv(root / "exits.csv").set_index("symbol")
cash = pd.read_csv(root / "settlements.csv").query("executed_weight != 0")
assert cash.groupby("case").size().eq(12).all() and cash.symbol.nunique() == 9
assert cash.shares.eq(0).all() and exits.tape_return.count() == 55
per_share = cash.cash_received_weight * (1 + cash.gross_return) * cash.last_price / cash.executed_weight
np.testing.assert_allclose(per_share, cash.symbol.map(exits.disclosed_cash), rtol=0, atol=1e-10)
np.testing.assert_allclose(per_share, cash.symbol.map(exits.filing_cash), rtol=0, atol=1e-10)
```

After the [optional contract export](#check-closing-prices-and-returns)
with `--claim-prices`, continue in the same session.

```python
claims = pd.read_csv(root.with_name("cap_official_claims.csv"))
live = claims.loc[claims.joint_coefficient.ne(0)]
assert len(claims) == 449 and len(live) == 60
assert set(live.symbol) & set(cash.symbol) == {"SVU", "BKS"}
closing = pd.read_csv("data/raw/cap_official_claims.csv")
assert set(closing.symbol) == set(live.symbol) | set(cash.symbol)
assert live.basis.value_counts().to_dict() == {"listing": 32, "cash_only": 6, "unpriced": 22}
assert live.loc[live.basis.eq("unpriced"), "price_only"].isna().all()
assert live.outcome.notna().all()
listed = live.loc[live.basis.eq("listing")]
gap = (listed.end_usd / listed.entry_usd - 1 - listed.outcome) * 1e4
assert gap.abs().max() < .0151
assert abs(gap @ listed.joint_coefficient) < 1e-6
other = live.loc[live.basis.eq("unpriced")]
assert live.secondary_price_only.notna().equals(live.basis.eq("unpriced"))
secondary = (other.secondary_end_usd / other.secondary_entry_usd - 1 - other.outcome) * 1e4
np.testing.assert_allclose(secondary, other.secondary_gap_bp, rtol=0, atol=1e-10)
largest = secondary.abs().idxmax()
assert other.at[largest, "symbol"] == "TYPE" and other.at[largest, "entry_date"] == "2019-10-04"
assert secondary.drop(largest).abs().max() < .008
weighted = live.gap_bp.fillna(live.secondary_gap_bp) * live.joint_coefficient
assert weighted.notna().all() and weighted.abs().sum() < .000119
np.testing.assert_allclose(weighted.sum(), -.000114919, rtol=0, atol=1e-9)
print(live.groupby("symbol").joint_bp.sum().sort_values())
```

</details>

## Check closing prices and returns

[Findings](#closing-prices-and-independent-returns) ·
[Chart](../../artifacts/showcase_cap_official.png) ·
[30 estimates](../../artifacts/showcase_cap_official.csv) ·
[Protocol](../../configs/studies/cap_official.toml) ·
[Additional checks](../../configs/studies/cap_official_checks.toml)

On February 14, 2019, the alternate archive repeats the previous
close for HBI and MAT. Restoring MAT alone to $16.91 reverses all
three S&P 500 lookback changes. Restoring HBI alone leaves all three
in place. The [CTA archive](https://www.ctaplan.com/files) supports
$18.71 for HBI. [Nasdaq's MAT history](https://www.nasdaq.com/market-activity/stocks/mat/historical?page=20&rows_per_page=100&timeline=y10)
shows $17.07 on February 13 and $16.91 on February 14 under
`Close/Last`. The [market-specific NOCP](https://www.nasdaq.com/market-activity/stocks/mat/historical-nocp)
for that date remains unverified.

**Restoring MAT changes the joint estimate from −2.0812 to +1.0845 bp.**
All ten replays remain positive in 2018 and negative in 2019. All
joint intervals include zero. Independent adjusted prices cover
both signal paths and the five-day holding period for 469,115 of
515,382 direct observations. The nine unsupported returns and
224 vacant seat-days remain open. Issuer filings support the
gross terms of all nine cash deals held in training.
[Holder reports](#what-did-holders-report) give a more
qualified picture. Three WAGE tax lots show $51.35 per share,
while a separate account reports about $50.32. The simulated
account's net receipts and payment dates remain unknown.
In the separate account's 2019 report all 21 reviewed cash
actions have differences between consideration and the sum of
book value and disposal gain that exceed whole-dollar rounding.
A separate 2% reduction in all 2019 cash-only merger prices changed
none of the 192 choices. The joint estimate moved from +1.1856
to +1.1780 bp. One secondary Holm decision crossed 5%.

Start with the price projections and four-case
[source check](sources.md#cross-check-historical-inputs). Keep
`prior_copies.csv`, `events.csv` and `digests.csv` together in the
original output directory or pass its path via `--source-dir`.
The first command reads the same local `alternate.zip` as the
[earlier-years replay](replication.md#repeat-the-size-interaction-on-earlier-years).
It also accepts `--archive PATH`. The second command needs a new or
empty directory and reruns the historical training and inference.

```bash
./.venv/bin/python scripts/prepare_cap_official.py
./.venv/bin/python scripts/study_cap_official.py --artifact-dir artifacts/cap_official
./.venv/bin/python scripts/study_cap_official.py --artifact-dir artifacts/cap_official --verify-only
```

The last command checks the existing CSV tables against the
[replay reference](../../configs/studies/cap_official_reference.json)
without retraining. Follow the change from `trace.csv` through
`carry.csv`, `decisions.csv` and `fold_effects.csv`. Compare
`missing_endpoints.csv` with `sensitivity.csv` and the per-share
disclosures in `exits.csv` with the simulated deliveries in
`settlements.csv`.

To check the underlying signals and five-day returns, keep the
same input caches and use the [calendar-based verifier](../../scripts/verify_cap_returns.py).
It uses the saved choices, rebuilds all ten evaluation tables
without retraining and checks each against its recorded digest.
It compares the [three transcribed Nasdaq rows](../../data/raw/cap_official_nasdaq.csv)
with MAT's original 20-day endpoints, prior close and archived
vendor observations. The transcription is a post-replay check.
It also prints coverage by year and size tier, requiring every
daily adjustment inside the relevant windows. It reconstructs
the observed ranks and checks the signed contributions against all
344 daily interactions before grouping by coverage. It also compares
[77 disposition rows](../../data/raw/cap_official_holders.csv) against the
cash terms and measures the 2019 differences at those ranks. It checks
[nine stock deliveries](../../data/raw/cap_official_deliveries.csv)
separately, flagging pooled lots and date conflicts. Use the same
`--source-dir` as the replay if you moved the four-case tables.
The verifier also [bounds the joint intervals and raw p-values](#nine-outcomes-that-stay-missing)
using the original ranks and bootstrap draws. Leaving all nine
returns free within the frozen −100% to +100% range preserves
zero inside every joint interval. This check leaves the vacant
seats unresolved.

```bash
./.venv/bin/python scripts/verify_cap_returns.py --artifact-dir artifacts/cap_official
```

**Optional source verification.** The [evidence manifest](../../configs/studies/cap_official_evidence.json)
lists the URL prefix, original file names and hashes for 117 public
CTA daily files and eight [SEC insider transaction archives](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets).
The [archive checker](../../scripts/fetch_cap_official.py) defaults to
`artifacts/cap_official_inputs/evidence/`. Its first command
lists missing originals with their URLs and exits unsuccessfully
if the set is incomplete. The second explicitly enables downloads.
The default scope is 125 files (2.50 GB). Add `--supplemental`
for 20 additional CTA files, two MIDAS archives and seven holder
reports, bringing the total to 154 files (3.31 GB).

```bash
./.venv/bin/python scripts/fetch_cap_official.py
./.venv/bin/python scripts/fetch_cap_official.py --supplemental --download
```

Completed files are reusable. Each response must match its SHA-256
before installation. A changed local file stops the check without
being replaced. If a host blocks a request or revises a report,
keep that source unresolved until the matching edition is available.
For [SEC fair access](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data),
an optional local `ALPHAFORGE_SEC_USER_AGENT` value can identify
the requester. It applies only to direct requests to `www.sec.gov`.
Keep downloaded originals and any contact details local.

The verifier uses the original
`daily.zip` to identify historical listing venues and rebuilds
the dated price checks. It matches Form 4 transactions and linked
notes to the [transcriptions](../../data/raw/cap_official/). Reading a
contract, determining the applicable election and interpreting
payment disclosures still require review.

```bash
./.venv/bin/python scripts/verify_cap_official.py
```

To check the [activity around the nine gaps](../../data/raw/cap_official_activity.csv),
place the two [SEC MIDAS exchange archives](https://www.sec.gov/data-research/sec-markets-data/market-structure-data-security-exchange)
for 2018 Q1 and 2019 Q4 in the same evidence directory and add
`--activity` to the command above. Use the by-exchange files in
the [follow-up manifest](../../configs/studies/cap_official_claims.json).
An absent venue row stays blank. A zero trade count can coexist
with a positive order volume.

For a separate check on the exact PDF editions, place the seven
files under `holder_reports` in the same directory, using the names
in the [manifest](../../configs/studies/cap_official_claims.json). Add
`--holder-reports` to `verify_cap_official.py`. This checks the
document and CSV hashes. The table headings, security identities
and treatment of each disposition were reviewed manually. The
return verifier uses the small transcriptions without the PDFs.

```bash
./.venv/bin/python scripts/verify_cap_official.py --activity --holder-reports
```

**Contract endpoints.** The return verifier checks the [28 closing
filings](../../data/raw/cap_official_claims.csv) transcribed for the union
of held exits and nonzero contract exposures in `total`.
The optional `--claims` export keeps all 449 contract observations
from `total`, including zero coefficients.
Choose a new file outside the replay directory. To compare the
nonzero exposures with listing prices, add the 20 daily files in
the [follow-up list](../../configs/studies/cap_official_claims.json) to the
same CTA directory. Omit `--claim-prices` to skip that comparison.
Where CTA lacks a Nasdaq leg, the verifier uses [secondary prices](../../data/raw/cap_official_secondary.csv)
for the target and archived Yahoo closes for the delivered shares.
These comparisons appear only in `secondary_*` columns. They preserve
the blank CTA fields and never enter the study. [Interpreting the export](#which-settlements-matter-to-the-measured-interaction)
explains how to distinguish absent exchange corroboration from a
missing study return.

```bash
./.venv/bin/python scripts/verify_cap_returns.py \
  --artifact-dir artifacts/cap_official \
  --claims artifacts/cap_official_claims.csv \
  --claim-prices artifacts/cap_official_inputs/evidence
```

**Offline regression tests.** To check the study logic, published
results and small extracts without any downloaded archive, run

```bash
./.venv/bin/python -m pytest -q -W error \
  tests/test_cap_returns.py tests/test_cap_payments.py \
  tests/test_verify_cap_official.py tests/test_study_cap_official.py \
  tests/test_study_cap_replication.py tests/test_verify_cap_returns.py \
  tests/test_verify_cap_holders.py tests/test_fetch_cap_official.py
```

---

Next question · [How do missing constituents affect industry matching and ranks?](vacancies.md)
