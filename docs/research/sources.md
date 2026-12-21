[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Data quality

# Historical source checks

[Run this study](#cross-check-historical-inputs) · [Data requirements](README.md#data-quality)

**The price source changes the sign of the joint estimate. The
evidence still falls short of stable replication.** The original
2018–2019 mean is +1.1911 bp. Repricing eligible closes brings it
to −1.9700 bp. Three changes in the 500 training path account for
nearly the entire shift. Adding three retrospective OTC end prices
alone leaves the mean positive at +1.0798 bp.

[Input evidence](../../data/raw/cap_source_check/) ·
[Runner](../../scripts/study_cap_source_check.py) ·
[Coverage and attribution](../../src/alphaforge/analytics/cap_source_check.py)

- [What was fixed before changing a price](#what-was-fixed-before-changing-a-price)
- [Why the joint estimate crosses zero](#why-the-joint-estimate-crosses-zero)
- [Historical members and disclosure timing](#historical-members-and-disclosure-timing)
- [Which prices changed](#which-prices-changed)
- [Trading halts, OTC transfers and missing returns](#trading-halts-otc-transfers-and-missing-returns)
- [Can the exit returns be checked independently?](#can-the-exit-returns-be-checked-independently)
- [Additional evidence after the input lock](#additional-evidence-after-the-input-lock)
- [Reconcile the four runs](#reconcile-the-four-runs)

![The two annual estimates have opposite signs, and all four joint intervals include zero](../../artifacts/showcase_cap_source_check.png)

Gross five-session interaction, in basis points. Each joint estimate
is the mean of the two annual estimates. Intervals are pointwise.
The final two columns test the interaction against zero in that case.
They do not test differences between vendors.

| Daily closes | Evaluation endpoints | 2018 | 2019 | Joint | Change | Joint 95% interval | Raw p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Original | Original | +6.5461 | −4.1639 | +1.1911 | — | [−19.9289, +21.0037] | 0.91286 | 1.00000 |
| Alternate where eligible | Original | +6.5429 | −10.4829 | −1.9700 | −3.1610 | [−22.1420, +17.0603] | 0.84814 | 1.00000 |
| Original | Add OTC marks | +6.5461 | −4.3864 | +1.0798 | −0.1113 | [−20.1608, +20.9887] | 0.92165 | 1.00000 |
| Alternate where eligible | Add OTC marks | +6.5429 | −10.7054 | −2.0812 | −3.2723 | [−22.3801, +17.0425] | 0.84092 | 1.00000 |

The change with both inputs differs from the sum of the two
individual changes by +0.000006 bp before display rounding.
All four cases retain opposite annual signs. Each has 150 vacant
seat-days in 2018 and 74 in 2019. This blocks the original formal
test. The conditional estimates cannot establish either a stable
positive effect like the 2025 finding or an effect of exactly zero.

## What was fixed before changing a price

The [source protocol](../../configs/studies/cap_source_check.toml) was written
after the historical results and a source-availability review. The
[input lock](../../configs/studies/cap_source_check.lock.json) fixes the
protocol, evidence tables, nominal price projection and both original
digests. The [output reference](../../configs/studies/cap_source_check_reference.json)
was created separately after the first comparison. These are repeated
measurements of the same two years. There are no new independent years.

Each year has 172 common decisions. The three pools each select 32
lookbacks using net training returns. The focal interaction is the
change in the industry-matched SmallCap 600 minus S&P 500 spread
when **both** panels switch from the 500 to the 600 training path.
Spreads measure gross Q5 minus Q1 returns from the close at d+1 to
the close at d+6. Keep the same 2,048 matching draws, 99,999 circular
block replicates and year-specific starting points. Each period and
case retains the original 54 comparisons and a separate 36 controls.
The 40-session block is primary. The 20- and 60-session blocks are
sensitivity checks. No selection among cases enters a significance claim.

At 40 sessions every case has the same Holm rejection set at 5%.
Across 2018, 2019 and the joint sample there are respectively
1, 0 and 0 rejections in the 54, and 0, 3 and 1 in the 36 controls.
The focal Holm p is 1 in every period, case and block length.
One secondary finding changes at 60 sessions. In 2019, the
mid-minus-large spread contribution from reselection has Holm p
0.00054 with original closes and 1 with alternate closes. Neither
passes at 40 sessions (0.05778 and 1). See `paired_blocks.csv`
and `parent_paired_blocks.csv` for all 3,240 rows.

## Why the joint estimate crosses zero

Of 192 pool-window choices, three change, all from 10 to 20
sessions in the 2019 S&P 500. The 400 and 600 keep their choices.
Each affected fold supplies six common decision dates. For each
date let G be the matched small-minus-large spread with a given
lookback applied to **both** panels. The focal quantity is
G(600 path) − G(500 path).

The original run already has a fixed 20-session panel. On the 18
affected days, G(original 500 path) − G(fixed 20) measures the
change from switching paths at original prices. It is zero by
construction on the other days, where the path stays fixed. Subtract
this term from the observed shift to obtain the effect of repricing
at the new choices, including any changes to signal ranks. This
retrospective split depends on order. It uses no new parameter or test.

| 2019 fold | First test close | Original training margin | Alternate training margin | Path contribution to 2019 |
| --- | --- | ---: | ---: | ---: |
| 1 | Mar 5 | −41.67 | +170.68 | −2.4345 |
| 4 | Mar 29 | −191.60 | +153.18 | −1.3292 |
| 9 | May 13 | −90.20 | +13.96 | −2.5675 |

Margins are net cumulative training returns for 20 minus 10 sessions
in bp. Contributions are gross spread changes divided by all 172
annual decisions. The 2019 shift of −6.31895 bp splits into −6.33121
from the path and +0.01226 from repricing. In 2018 the entire
−0.00314 bp is repricing. Across years the path contributes
**−3.16560 bp** and repricing **+0.00456 bp**. The [path audit](../../scripts/verify_cap_paths.py)
reconstructs the alternate candidate books, checks their digests and
publishes the decomposition by decision date.

**A training divergence.** On February 14, 2019 the 20-session
candidate in the 500 ranked COTY first. Compared with January 16,
HBI scored +35.48% and MAT +35.28%. The alternate archive repeated
their previous closes at $18.82 and $17.07. Both passed the
one-percent check. Their scores became +36.28% and +36.56%,
so the second target switched from HBI to MAT. The next settlement
record supports the original $18.71 for HBI. A [dated account of
Mattel prices](https://www.accessnewswire.com/newsroom/en/business-and-professional-services/lead-plaintiff-deadline-alert-faruqi-and-faruqi-llp-encourages-in-541327)
supports $16.91 for MAT. Seven late prints in the supplemental feed
have a median of $16.915. These observations cast doubt on the
alternate closes. Both prices remain in the locked comparison.

The February 14 targets first enter the February 19 rebalance.
Turnover for that candidate rises from 0.3605 to 0.6667. Its monthly
budget runs out on February 20 instead of February 21.
The training books carry positions across overlapping folds. This
explains how early prices can matter beyond a single window. The
paired runs change many prices together, so they do not identify
the effect of changing just HBI or MAT.

## Historical members and disclosure timing

[Forty portfolio snapshots](../../data/raw/cap_source_check/reports.csv)
from 34 filings cover the three indices at both openings and each
March, June and September. The 400 and 600 have February, May, August
and November observations too. Great-West, Vanguard and SPDR provide
a check on the original iShares opening lists and the S&P change log.

| Sample | Roster rows | Other fund rows | Shared | Only on roster | Only in fund |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 10,027 | 10,050 | 10,019 | 8 | 31 |
| 2019 | 10,028 | 10,047 | 10,025 | 3 | 22 |
| Both | 20,055 | 20,097 | 20,044 | 11 | 53 |

Each observation compares the effective roster **before** the trading
lag to the last session covered by the report. A later filing can
check an identity, never supply an earlier seat. Compare the 2018
December snapshot first, then apply the [January 3 changes](https://press.spglobal.com/2018-12-20-Arlo-Technologies-and-Care-com-Set-to-Join-S-P-SmallCap-600)
to the 2019 base. Starting the change log with the first return on
January 4 would miss the FRAN and CLD removals and ARLO and CRCM
additions while preserving the pool count. Of the 11 names
missing from a fund, ten left the index the following session. For
the other, the [QS portfolio](https://www.sec.gov/Archives/edgar/data/880366/000119312518054362/d515288dnq.htm)
shows both News Corp classes, including 933 Class B shares.
Seven discrepancies reached a common decision after the lag.
Only VAC and TREX had nonzero coefficients in the focal spread.
Their direct annual contributions were about −0.071 and +0.013 bp.
These contributions hold existing ranks fixed. They cannot describe
all the reassignments that changing a roster might cause.

Among the 53 extra rows, 20 precede additions (19 by one session),
seven follow removals and two left before the 2019 base. Six are
other share classes and ten are contingent rights. Eight other
positions, including very small balances, lack support as index
changes. [Reconciliation notes](../../data/raw/cap_source_check/membership_notes.csv)
record exceptions. No discrepancy justified revising an effective date.

There are 224 vacant seat-days, 157 on common decisions. Match
each fund-only row to **just** the next session in that pool and
cap the count by actual vacancies. Even allowing every extra row,
including rights, gives only seven overlaps, three on common dates.
This deliberately generous count tests direct overlap only. It
makes no assumption about eligibility or intervening dates.

The closest same-year fund snapshots bracket 443 of the 505 changes
in the expected direction. Another 23 already reflect the new state
before the change. Seven still disagree at the first later snapshot
and 30 have no subsequent snapshot in that year's comparison.
A [follow-up](../../data/raw/cap_source_check/later_holdings.csv) including
six additional year-end checks agrees on the later state in all 37
cases. The S&P 500 entry and exit of Bemis on June 7 and 11, 2019
both fall between reports. A [separate edit history](https://raw.githubusercontent.com/lawcal/sp500-components-history/main/data/CHANGELOG.txt)
records both dates but may rely on the same announcements. Fund
snapshots cannot independently establish every daily constituent.

**Audit trail.** In [holdings.csv](../../data/raw/cap_source_check/holdings.csv),
a nonempty cell is a one-based HTML table row in the full filing or an
XML `invstOrSec` position. Match the issuer and class across securities,
using CUSIPs where available and contemporaneous per-share values as
an aid. Some checks use the original dollar series, so the mapping is
partly dependent on the source under review. Reconcile positive
positions and reported currency totals in their original units. Retain
fractional shares and positive quantities with rounded zero values.
Count the repeated three-row block in the September 2019 SPY filing
once. The verifier compares a per-report digest of ticker, locator,
quantity, reported value and available CUSIP. The digest protects the
reviewed mapping against changes. It cannot prove the human mapping.

**Cross-checking the share units.** As a follow-up, divide each
verified position value by its reported shares. Allow half a cent
per share plus half the reporting unit on the total, using one cent
as the reporting unit for XML. Allow for rounding on both sides when
comparing two funds. This is an arithmetic check on the mapped
positions, with no changes to the historical price rule.

- All 3,010 shared opening positions agree with the implied iShares
  marks within this allowance. Of 17,034 shared positions later in
  the year, 17,032 agree with the original close. The alternate
  archive has 16,445 prices on those dates and 16,438 agree.
- Five of the seven alternate discrepancies are old TCF shares
  in 2018. On March 29 the [Great-West position](https://www.sec.gov/Archives/edgar/data/356476/000119312518175054/d588468dnq.htm)
  implies $22.81, matching the original. The alternate $54.68
  failed the original price tolerance. All five are already excluded.
- The two remaining differences are shared by both feeds. The
  [March 2018 SPDR report](https://www.sec.gov/Archives/edgar/data/884394/000119312518176552/d483307dn30d.htm)
  implies $56.55015 for AEE against $56.63. The
  [August 2019 Vanguard report](https://www.sec.gov/Archives/edgar/data/891190/000110465919058106/a19-19415_2ncsr.htm)
  implies $1,297.70873 for CABO against $1,297.62. Rounded quantities
  and fund valuation policies can matter. These observations alone
  cannot establish a pricing error.

<details>
<summary>Reconcile the 20,044 shared positions from the archived filings</summary>

Run from the repository root with the optional evidence directory
and the four-case study in place. All comparisons use report dates.

```python
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import prepare_cap_source_check as prep, verify_cap_sources

lock, _, plan = prep.inputs()
quotes = prep.CACHE / "quotes.csv"
prep.parent.prepare.require_file(quotes, lock["cache"][quotes.name])
positions = verify_cap_sources.verify(prep.CACHE / "evidence")
results = Path("artifacts/cap_source_check")
diff = pd.read_csv(results / "membership_differences.csv")
keys = ["report", "symbol"]
extra = diff.loc[diff.side.eq("fund_only"), keys]
matched = positions.merge(extra, on=keys, how="left", indicator=True, validate="one_to_one")
matched = matched.loc[matched._merge.eq("left_only")].copy()
assert len(matched) == 20_044
matched["price"] = matched.amount * matched.unit / matched.shares
unit = np.where(matched.form.eq("NPORT-P"), .01, matched.unit)
matched["allowance"] = .005 + .5 * unit / matched.shares
opening = matched.as_of.str[:4].astype(int).ne(matched.year)
first = matched.loc[opening].merge(
    pd.read_csv(prep.parent.RAW / "opening.csv"), on=["year", "symbol", "as_of"], validate="one_to_one"
)
gap = (first.price - first.fund_value_usd / first.fund_shares).abs()
assert len(first) == 3_010 and gap.le(first.allowance + .5 / first.fund_shares).all()

frames = [prep.parent.load_year(plan, y).history for y in (2018, 2019)]
original = pd.concat(frames)[["symbol", "date", "raw_close"]]
later = matched.loc[~opening].assign(date=pd.to_datetime(matched.loc[~opening, "as_of"]))
for table in (original, pd.read_csv(quotes, parse_dates=["date"])):
    later = later.merge(table, on=["symbol", "date"], how="left", validate="many_to_one")
assert len(later) == 17_034 and later.raw_close.notna().all() and later.dollars.count() == 16_445
for series in (later.raw_close, later.dollars):
    outside = later.loc[(series - later.price).abs().gt(later.allowance)]
    print(series.name, outside[["as_of", "symbol", "price", "raw_close", "dollars"]])
    expected = ["AEE", "CABO"] + ["TCF"] * (5 if series.name == "dollars" else 0)
    assert sorted(outside.symbol) == expected
rejected = pd.read_csv(results / "price_exclusions.csv", parse_dates=["date"])
old_issue = later.loc[later.symbol.eq("TCF") & (later.dollars - later.price).abs().gt(later.allowance)]
check = old_issue.merge(rejected, on=["symbol", "date"], validate="one_to_one")
assert len(check) == 5 and check.status.eq("outside_band").all()
```

</details>

## Which prices changed

The [alternate archive](https://www.dolthub.com/repositories/post-no-preference/stocks)
supplies daily closes treated as nominal prices at the [specified revision](../../configs/studies/cap_source_check.toml).
The 691,389 downloaded rows include off-panel dates for individual
securities and extra names used to check gaps. Join each of the
717,530 original price rows by exact ticker and session. Require a
positive alternate close and volume, and a dollar difference at most
the greater of one cent and 1% of the original price. Require the
same checks one trading session earlier. An earlier trade before a
gap cannot qualify the current price.

| Outcome on original price rows | 2018 | 2019 |
| --- | ---: | ---: |
| Equal and usable | 312,251 | 330,473 |
| Replaced | 17,874 | 21,337 |
| No alternate row | 23,056 | 4,319 |
| Outside price tolerance | 1,406 | 567 |
| No original observation on prior session | 1,332 | 1,567 |
| Prior comparison failed | 1,505 | 1,843 |
| Total | 357,424 | 360,106 |

For the 39,211 replacements, multiply the **unrounded** return index
by alternate dollars divided by original dollars, then round at the
original six-decimal boundary. Revalue both legs of stock settlements
where applicable. Rebuild all candidate books and scores. Preserve
the original adjustment factors, share identifiers and set of
traded dates. Missing or incompatible prices keep the original.
This tests a vendor change on comparable closes. It leaves the
quality of the original distribution and split adjustments open.

**How much can be compared?** Of 515,843 occupied stock-days,
449 depend on contract values and 12 lack an entry or exit.
For the other 515,382, check d, both lookback starts under the
original 500 and 600 paths, d+1 and d+6. The alternate feed passes
on every required price for 481,786 rows (93.48% of these direct
returns). This does not test every intervening daily trade or
the adjustment factors. The stricter overlap rule also leaves
the largest price conflicts outside the sensitivity. It cannot
rule out a material error in an excluded series.

| Year | Index | Direct returns | All required prices comparable | At least one prior-close flag used |
| --- | --- | ---: | ---: | ---: |
| 2018 | 500 | 85,947 | 80,556 | 460 |
| 2018 | 400 | 68,622 | 62,486 | 280 |
| 2018 | 600 | 103,097 | 93,881 | 488 |
| 2019 | 500 | 85,963 | 81,866 | 0 |
| 2019 | 400 | 68,702 | 65,544 | 0 |
| 2019 | 600 | 103,051 | 97,453 | 5 |

The last column scans all seated rows, including those with
contractual or missing endpoints. It counts each row once.
Of 1,973 out-of-band prices, 1,688 resemble prior closes.
Among the other 285, TCF accounts for 174 and AM for 46.
Exact ticker matches alone cannot ensure a common share basis.

Only 1,728 replacements differ by more than half a cent. Of these,
1,699 equal the previous session's original close at four decimals.
[All 3,389 such flags](../../data/raw/cap_source_check/prior_copies.csv)
include rejected prices too. The [SEC fails-to-deliver files](https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data)
supply a previous-close field on the following settlement date only
for reported issues. These fields can be stale and a missing row
says nothing about whether a security traded.

| Date | Possible copies | Used | With a third price | Third price within half a cent of original |
| --- | ---: | ---: | ---: | ---: |
| 2018-10-31 | 23 | 12 | 6 | 6 |
| 2018-11-01 | 584 | 160 | 286 | 286 |
| 2018-11-06 | 1,488 | 726 | 590 | 590 |
| 2019-02-14 | 1,293 | 800 | 593 | 593 |
| 2019-08-12 | 1 | 1 | 1 | 0 |

Among the 1,699 flags actually used, 732 third prices support the
original, one supports the alternative and 966 are unavailable.
The exception is CBM on August 12 ($59.99 versus $60.00). This
is why the flag alone is insufficient proof of a stale quote.
The check never vetoes an otherwise eligible replacement.

On six common decision dates in 2018 and five in 2019 a flag
appears directly at one of the required prices above. Summing
the daily change on those dates and dividing by 172 gives
0.00000 and +0.00186 bp respectively. This count misses prices
that change training before a decision, including February 14.
It cannot isolate a causal contribution from the flags.

## Trading halts, OTC transfers and missing returns

The [seven gaps](../../data/raw/cap_replication/gaps.csv) have 24 dated
[observations](../../data/raw/cap_source_check/gap_observations.csv).
The [daily FINRA files](https://www.finra.org/sites/default/files/2020-12/short-sale-volume-user-guide.pdf)
provide **total** reported volume at specific facilities. They do
not cover the entire market.
Check the [halt archive](https://github.com/Quant-Lodge/ticker-reference-data/blob/759799f54131686a2d3d5d6f0e168d20a85e59a1/history/halts/2019.csv)
against dated announcements. Times below are New York time.

| Security and first missing date | Evidence and treatment |
| --- | --- |
| GNCMA, Mar 9, 2018 | The [OCC adjustment](https://www.miaxglobal.com/sites/default/files/alert-files/GNCMA_Merger_42741.pdf) specifies 0.63 GLIBA and 0.20 GLIBP. No usable pair on March 9. Neither the $1 field for GLIBP nor March 12 trades value both legs on March 9. Keep all six missing returns. |
| SNCR, Jun 8, 2018 | The original supplement has zero volume. The alternate reports $6.03 on 279,880 shares and the OTC facility reports 271,593 shares. The missing original row stays absent. |
| BRS, May 13, 2019 | A repeated $0.29 field has no corresponding volume in the checked file. BRSWQ observations start the next day. |
| PES, Aug 14, 2019 | A $0.1589 trade-day close and 205,304 reported shares contradict a blanket no-trading interpretation. No price is inserted. |
| SPN, Sep 27, 2019 | After the Sep 26 halt at 14:20:44, the [issuer reported OTC trading as SPNV](https://www.sec.gov/Archives/edgar/data/886835/000088683519000017/spn-20190930x10q.htm). Only the three missing end labels below enter the sensitivity. |
| AMAG, Oct 29, 2019 | [Trading halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html) from 06:59:48 to Oct 30 at 07:10. The alternate lists ten shares at the prior $13.33. Both the missing start and missing end stay open. |
| DF, Nov 12, 2019 | [NYSE suspension](https://ir.theice.com/press/news-details/2019/NYSE-to-Suspend-Trading-Immediately-in-Dean-Foods-Company-DF-and-Commence-Delisting-Proceedings/default.aspx). The negative midpoint indicator and a zero-volume $0.80 close cannot value the missing end. DFODQ trades on Nov 13 cannot be backdated. |

At every gap all three candidate books show zero residual holdings,
no live plan and no pending target. SNCR, BRS and PES affect no seated return.
On nine dates with vacancies, AMAG is unquoted or lacks a fresh
uninterrupted history after the halt. DF appears on five and GNCMA
on one. These overlaps do not establish a recoverable seat. No check extends a trading history or grants a seat.

For SPN the CUSIP remains 868157108, including the first day when the
settlement ticker still says SPN. The overlap is $0.1501 versus $0.15.
The [reverse split](https://www.sec.gov/Archives/edgar/data/886835/000088683520000004/spn-20191231x10k.htm)
came in December. Use $0.09, $0.13 and $0.21 as retrospective marks
on September 27, September 30 and October 1 respectively.
[OTC volume](https://cdn.finra.org/equity/regsho/daily/FORFshvol20190927.txt)
on those dates totals 75,126,395, 25,825,436 and 20,519,245 shares
respectively. Each return retains its original entry and end.
Of 37 distinct series in the [N-PORT check](../../data/raw/cap_source_check/fund_marks.csv)
after four amendments, 34 reported Level 1 marks of $0.13 on September
30 and three Level 3 marks of $0.1501. The [filing mirror](https://huggingface.co/datasets/trader298/sec-nport/tree/a9ace4083d364415e6e558c3514d9e6aa3519519)
checks one date. Fund valuations and short-sale prints cannot establish
an official executable closing price.

**Endpoint sensitivity.** The three SPN outcomes are −70.53%,
−57.56% and +5.00%. They reduce the missing count from 12 to 9
and the number of missing returns inside the matched draws from
six to three. With original prices, rebuilding the conditional
matched panels changes 2019 by −0.22251 bp.

Holding the original ranks, quotas and signed coefficients fixed
answers a different question. Leave all missing names in the
rankings and sum only their known contributions as prices become
available. The known 2019 total moves from −4.21177 to −4.40008 bp.
Only the first SPN endpoint has a nonzero coefficient. Its direct
contribution is −0.18831 bp. Varying each OTC price by half a cent
puts the known total in [−4.40445, −4.39571] bp.

In `fixed_ranks.csv` the original illustrative −100% to +100%
scenario on the remaining returns, combined with the rounding
range, gives [−5.3602, −3.4400] bp for 2019 and [+0.5929, +1.5531]
for the joint estimate at original closes. Only one AMAG endpoint
still has a nonzero coefficient. With alternate closes the joint
range is [−2.5700, −1.6065] bp. These are scenarios at fixed ranks.
They are neither confidence intervals nor guaranteed bounds on a
missing return or a changed roster.

**Could the remaining gaps alone reverse the sign?** At fixed ranks,
only the October 21 AMAG decision, entering October 22 and ending
on the October 29 halt, has a nonzero coefficient after the OTC
marks. Write its unknown simple return as R, where 1 means +100%.
At the recorded OTC prices, the two-year totals in bp are
`1.07300 + 0.47787 × R` and `−2.08820 + 0.47956 × R` for original
and alternate closes. Including the half-cent range, the first
would require a loss exceeding 224% to reach zero, impossible for
this long share. The second would require a gain of about 435% to
436%. These are break-even calculations on the original ranks in
each price run. They supply no price for the halt and do not bound
the effect of reassigning industry slots or changing training.

## Can the exit returns be checked independently?

[Secondary documents](../../data/raw/cap_source_check/contracts.csv) cover
all 103 contracts. The 42 OCC notices, 17 Nasdaq notices and 44
other filings or releases have distinct URLs from the corresponding
originals. They can share an underlying issuer announcement. Hold
the original cash elections, proration, LHO approximation and zero
contingent-right payouts fixed. The two sources can agree on the
documented terms without establishing the exact proceeds of an
individual investor.

For each exit, verify the last target close and, for the 38
share deliveries, the successor close on the first unquoted day.
The [leg table](../../data/raw/cap_source_check/event_quotes.csv)
distinguishes names that were changed, reused and left stale.
Six deliveries have separate rows for the old ticker and the
renamed security. A TCF record at $42.04 identifies the successor
(CUSIP 872307103). It cannot replace the old issue at $21.38.
On October 8, 2018 and November 11, 2019 the archive contains no
settlement record for the entire session. Do not jump over a
trading day to get a previous-close field.

| Complete price comparison | Exits | Nonzero candidate settlements | Affected end labels |
| --- | ---: | ---: | ---: |
| Both NSCC and alternate closes | 38 | 5 | 142 |
| NSCC only | 29 | 5 | 140 |
| Alternate closes only | 17 | 2 | 79 |
| Neither source covers every leg by itself | 19 | 0 | 88 |

All 67 usable target and 36 delivery NSCC prices agree within half
a cent. On the 67 complete events the maximum absolute change in
`(cash + shares × successor price) / last price − 1` is 0.000701 bp.
A different issue appears in the alternate data. On February 14,
2019, AHL has an eligible repeat of $42.51 against $42.74 in both
the original and NSCC. With $42.75 cash its terminal return rises
from +2.34 to +56.46 bp. No candidate held AHL and no common
decision required its exit value.

Combining evidence across legs covers two more events, for 86 in
total. The 12 nonzero candidate settlements in nine securities
are **all cash**. Each legal amount has a separate source below.
NSCC confirms eight of the nine final prices. The alternate
archive confirms five, including EFII, the one without an NSCC
price. The per-share terminal returns are unchanged across the
two price runs. A candidate can hold a tiny residual, and multiple
candidates can hold the same stock. These counts do not represent
12 independent trades. Share exchanges still affect evaluation
labels even without a nonzero delivery in these training books.

| Terms | First unquoted | Nonzero settlements | Cash per share, USD | Last price, USD | Terminal return, bp |
| --- | --- | ---: | ---: | ---: | ---: |
| [BIVV](https://www.miaxglobal.com/sites/default/files/alert-files/BIVV_Merger_42734.pdf) | 2018-03-09 | 2 | 105.00 | 104.98 | 1.9051 |
| [CSRA](https://infomemo.theocc.com/infomemos?number=42856) | 2018-04-04 | 1 | 41.25 | 41.23 | 4.8508 |
| [QCP](https://www.miaxglobal.com/sites/default/files/alert-files/QCP_Merger_43425.pdf) | 2018-07-27 | 1 | 20.75 | 20.74 | 4.8216 |
| [PAY](https://www.miaxglobal.com/sites/default/files/alert-files/PAY_Merger_43544.pdf) | 2018-08-20 | 1 | 23.04 | 23.03 | 4.3422 |
| [SVU](https://www.sec.gov/Archives/edgar/data/1020859/000102085919000116/f1910-k.htm) | 2018-10-22 | 1 | 32.50 | 32.49 | 3.0779 |
| [LPNT](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-188) | 2018-11-16 | 1 | 65.00 | 64.99 | 1.5387 |
| [EFII](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2019-135) | 2019-07-23 | 2 | 37.00 | 36.97 | 8.1147 |
| [BKS](https://www.miaxglobal.com/sites/default/files/alert-files/BKS_Merger_45459.pdf) | 2019-08-07 | 2 | 6.50 | 6.49 | 15.4083 |
| [WAGE](https://www.sec.gov/Archives/edgar/data/1428336/000142833619000026/hqy-2019x10x3110q.htm) | 2019-08-30 | 1 | 51.35 | 51.34 | 1.9478 |

The 17 incomplete events have 76 affected end labels,
including 13 where the entry was also a claim. In the original
matched ranks, only three CCC rows and one SHLM row have nonzero
coefficients. Together they contribute −0.000045 bp in 2018.
The [August 2018 portfolio](https://www.sec.gov/Archives/edgar/data/891190/000093247118007306/admiral_final.htm)
values 71,146 SHLM rights at about $136,000 at month-end. This
illustrates why a zero payout assumption matters even if its
direct contribution here is small. A later valuation cannot be
used at the earlier exchange. The contributions in `exit_exposure.csv`
measure exposure under the original ranks. They do not bound a pricing error.

## Additional evidence after the input lock

**A conversion with a gap before trading.** [Nasdaq's notice](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-36)
dates GNCMA's suspension to March 9 and the first regular trades in
both delivered securities to March 12. One missing observation ends
on March 9 and another starts then. The other four start before
the conversion and end after trading begins. As a separate arithmetic
check, combine the alternate GLIBA close and the GLIBP previous
close reported on the next settlement day. Assume fractional shares
and use only 0.63 GLIBA + 0.20 GLIBP. This is a price comparison
without distributions or cash in lieu of fractions.

| March 2018 entry → end | Old close | GLIBA | GLIBP | Value per old share | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 → 12 | 37.86 | 54.73 | 22.75 | 39.0299 | +3.09% |
| 6 → 13 | 37.31 | 53.87 | 22.55 | 38.4481 | +3.05% |
| 7 → 14 | 37.59 | 52.84 | 23.14 | 37.9172 | +0.87% |
| 8 → 15 | 36.28 | 52.23 | 22.80 | 37.4649 | +3.27% |

Both new issues have regular-session prints at the FINRA/NYSE
facility on each of those four end dates. The new claims have
different identifiers and share units. They cannot enter the
same-security OTC rule. All six GNCMA rows remain missing in the
four runs. GNCMA lacks a qualifying opening size observation and
has zero matched slots on all six dates.

<details>
<summary>Recheck the fractional values with the two March SEC archives</summary>

Run the [raw evidence check](#cross-check-historical-inputs)
first to verify the archives. No value below goes back into a study.

```python
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

root = Path("artifacts")
inputs = root / "cap_source_check_inputs"
holdings = pd.read_csv(root / "cap_replication/missing_endpoints.csv")
missing = holdings.loc[holdings.symbol == "GNCMA"]
assert len(missing) == 6 and missing.matched_slots.eq(0).all()
legs = []
for half in ("a", "b"):
    with ZipFile(inputs / f"evidence/sec/201803{half}.zip") as file:
        with file.open(file.namelist()[0]) as stream:
            frame = pd.read_csv(stream, sep="|", encoding="latin1", header=0, dtype=str,
                                names=["day", "id", "ticker", "count", "issuer", "price"])
    legs.append(frame.loc[(frame.id == "36164V503") & (frame.ticker == "GLIBP")])
preferred = pd.concat(legs).set_index("day").price
common = pd.read_csv(inputs / "quotes.csv").query("symbol == 'GLIBA' and volume > 0")
prices = pd.read_csv(root / "cap_replication_inputs/market.csv", usecols=["date", "permno", "price"])
entry = prices.loc[prices.permno == 12173].set_index("date").price
rows = pd.read_csv(root / "cap_replication/evaluation.csv",
                   usecols=["decision_date", "symbol", "entry_date", "end_date"])
rows = rows.loc[rows.symbol.eq("GNCMA")].copy()
days = pd.Index(pd.read_csv(root / "cap_replication/coverage.csv").date.unique()).sort_values()
next_day = pd.Series(days, index=days).shift(-1).str.replace("-", "", regex=False)
rows["entry"] = rows.entry_date.map(entry)
settlement = rows.end_date.map(next_day)
rows["common"] = rows.end_date.map(common.set_index("date").dollars)
rows["preferred"] = settlement.map(preferred).where(rows.end_date >= "2018-03-12").astype(float)
rows["value"] = .63 * rows.common + .20 * rows.preferred
rows["price_change"] = rows.value / rows.entry - 1
assert rows.price_change.notna().sum() == 4
assert rows.loc[rows.price_change.isna(), "decision_date"].tolist() == ["2018-03-01", "2018-03-08"]
np.testing.assert_allclose(rows.value.iloc[1:5], [39.0299, 38.4481, 37.9172, 37.4649])
print(rows[["entry_date", "end_date", "entry", "common", "preferred", "value", "price_change"]])
```

</details>

A separate [trade audit](../../scripts/verify_cap_prints.py) followed
inspection of coverage. It reads all 24 [monthly archives](../../configs/studies/cap_source_check_prints.json)
from the FINRA/NYSE trade reporting facility. [FINRA's description](https://www.finra.org/sites/default/files/2019-07/information-notice-051019.pdf)
limits the monthly records to reported off-exchange short sales
of exchange-listed stocks. Restrict times to regular trading hours,
excluding the close itself. The last five minutes end at 16:00
New York time, or 13:00 on [early closes](https://ir.theice.com/press/news-details/2017/NYSE-Group-Announces-2018-2019-and-2020-Holiday-and-Early-Closings-Calendar/default.aspx).
No intraday print enters any of the four runs.

- Of 3,389 possible prior-close copies, 1,667 have prints in
  the last five minutes. Their median trade price is closer to
  the original in 1,598 cases and to the alternative in 63,
  with six ties. Among 762 such replacements the counts are
  694, 62 and six. A late median need not equal the official close.
- All 17 targets lacking a comparable close have session prints,
  nine also in the final five minutes. Only eight original closes
  fall inside this facility's session range. This sparse evidence
  does not resolve their closing prices. On March 19, 2019 the
  [temporary tickers](https://www.nasdaqtrader.com/TraderNews.aspx?id=dtn2019-05)
  TFCF and TFCFA identify the old shares. The new FOX and FOXA
  were outside the price tolerance and had already been excluded.
- No regular-session print appears for AMAG or DF on the halt dates
  in this feed. PES has 77, all before the final five minutes.
  The monthly files cannot verify the OTC marks for SPNV.

**Later close lookups.** A separate check used the original issuer,
historical ticker and exact session to find all 17 outstanding
closes. Every [recorded value](../../configs/studies/cap_source_check_prints.json)
matches the original. Thirteen are from ChartExchange, including
[SHLM](https://chartexchange.com/symbol/nasdaq-shlm/historical/),
[TFCF](https://chartexchange.com/symbol/nasdaq-tfcf/historical/) and
[TFCFA](https://chartexchange.com/symbol/nasdaq-tfcfa/historical/).
Check the others against [CCC](https://6ix.com/stock/nyse-ccc/calgon-carbon-corp),
[DEL](https://www.chartmill.com/stock/quote/DEL/technical-analysis),
[DST](https://www.investing.com/equities/dst-systems-inc-historical-data)
and [SNI](https://www.chartmill.com/stock/quote/SNI/profile). The
last three have conflicting company names on other ticker-based pages.
The supplementary verifier compares the recorded observations with
the outstanding legs. It cannot authenticate changing web pages or
guarantee independent upstream vendors. The original coverage of 86
stays unchanged.

## Reconcile the four runs

Follow the [replay instructions](#cross-check-historical-inputs).
From the repository root the following check uses only published tables.
It verifies that no case drops a day, rebuilds all twelve point estimates
and checks both family sizes. The three OTC marks cannot change a
single training or selection digest.

```python
from pathlib import Path
import json

import numpy as np
import pandas as pd

root = Path("artifacts/cap_source_check")
effects = pd.read_csv(root / "results.csv").pivot(
    index="period", columns="case", values="difference"
)
daily = pd.read_csv(root / "daily.csv").pivot(
    index=["year", "decision_date"], columns="case", values="interaction"
)
assert daily.shape == (344, 4) and not daily.isna().any().any()
assert daily.groupby(level="year").size().to_dict() == {2018: 172, 2019: 172}
means = daily.groupby(level="year").mean()
means.index = means.index.astype(str)
means.loc["joint"] = means.mean()
np.testing.assert_allclose(effects, means.loc[effects.index, effects.columns], atol=1e-15, rtol=0)
print((effects * 10_000).round(5))

for file, size in (("paired_blocks", 54), ("parent_paired_blocks", 36)):
    checks = pd.read_csv(root / f"{file}.csv")
    families = checks.groupby(["case", "period", "block"])
    assert len(families) == 4 * 3 * 3 and families.size().eq(size).all()
    assert checks.valid_draws.eq(99_999).all()
    for _, family in families:
        ranked = family.sort_values("p")
        adjusted = (ranked.p * np.arange(size, 0, -1)).cummax().clip(upper=1)
        np.testing.assert_allclose(ranked.holm, adjusted, atol=1e-12, rtol=0)

digests = pd.read_csv(root / "digests.csv").pivot(index="table", columns="case", values="sha256")
parent = json.loads(Path("configs/studies/cap_replication_reference.json").read_text())
assert digests.original.to_dict() == parent["tables_sha256"]
for table in ("coverage", "training_daily", "inventory", "candidates", "local_decisions", "settlements"):
    line = digests.loc[table]
    assert line.original == line.marks and line.closes == line.both
assert not pd.read_csv(root / "replication.csv").formal_available.any()

limits = pd.read_csv(root / "fixed_ranks.csv")
missing = pd.read_csv(root / "missing_endpoints.csv")
for row in limits.loc[limits.period.eq("joint")].itertuples():
    active = missing.loc[missing.case.eq(row.case) & missing.joint_coefficient.ne(0)]
    assert active.symbol.tolist() == ["AMAG"] and active.decision_date.item() == "2019-10-21"
    slope = active.joint_coefficient.item()
    assert slope > 0
    roots = -np.array([row.rounding_high, row.rounding_low]) / slope
    expected = {"marks": [-2.24993, -2.24079], "both": [4.34984, 4.35896]}
    np.testing.assert_allclose(roots, expected[row.case], atol=5e-6, rtol=0)
    print(row.case, "AMAG break-even return range in percent", (100 * roots).round(2))
```

For the direct vacancy overlap, also run the [original two-year study](replication.md#repeat-the-size-interaction-on-earlier-years).
The following counts keep the observed fund dates separate from their
publication dates. No holding is added to the historical panels.

```python
from pathlib import Path
import pandas as pd

root = Path("artifacts")
coverage = pd.read_csv(root / "cap_replication/coverage.csv")
diff = pd.read_csv(root / "cap_source_check/membership_differences.csv")
extras = diff.loc[diff.side.eq("fund_only")].rename(columns={"lagged_decision": "date"})
counts = extras.groupby(["pool", "date"]).size().rename("extra").reset_index()
hits = coverage.merge(counts, on=["pool", "date"], validate="one_to_one")
overlap = hits[["vacancies", "extra"]].min(axis=1)
assert (overlap.sum(), overlap[hits.common].sum()) == (7, 3)
assert (coverage.vacancies.sum(), coverage.loc[coverage.common, "vacancies"].sum()) == (224, 157)
```

Use the original decision calendar to check signal and return coverage.
Only missing outcomes and post-conversion claims can lack a direct
traded price on the required dates. Each rejected comparison is in
`price_exclusions.csv`. The tier order is 500, 400 and 600.

```python
from pathlib import Path
import numpy as np
import pandas as pd

base = Path("artifacts/cap_replication")
source = Path("artifacts/cap_source_check")
columns = ["decision_date", "entry_date", "end_date", "symbol", "year", "tier", "outcome"]
seats = pd.read_csv(base / "evaluation.csv", usecols=columns)
choices = pd.read_csv(base / "calendar.csv").pivot(
    index="decision_date", columns="pool", values="selected_parameter_value"
)
dates = pd.Index(pd.read_csv(base / "coverage.csv").date.unique()).sort_values()
d = dates.get_indexer(seats.decision_date)
assert (d >= 20).all()
keys = ["date", "symbol"]
excluded = pd.read_csv(source / "price_exclusions.csv").set_index(keys).index
copies = pd.read_csv(source / "prior_copies.csv").query("status == 'replaced'").set_index(keys).index
claims = pd.read_csv(source / "exit_exposure.csv").set_index(["decision_date", "symbol"]).index
seat_index = pd.MultiIndex.from_frame(seats[["decision_date", "symbol"]])
direct = seats.outcome.notna() & ~seat_index.isin(claims)
covered = direct.copy()
flagged = np.zeros(len(seats), dtype=bool)
needed = [seats.decision_date, seats.entry_date, seats.end_date]
for path in ("sp500", "sp600"):
    lag = seats.decision_date.map(choices[path]).to_numpy(dtype=int)
    needed.append(dates[d - lag])
for day in needed:
    prices = pd.MultiIndex.from_arrays([day, seats.symbol])
    covered &= ~prices.isin(excluded)
    flagged |= prices.isin(copies)
print(seats.assign(covered=covered, direct=direct, flagged=flagged)
      .groupby(["year", "tier"])[["direct", "covered", "flagged"]].sum())
assert (direct.sum(), covered.sum(), flagged.sum()) == (515_382, 481_786, 1_233)
assert seats[flagged].groupby("year").decision_date.nunique().to_dict() == {2018: 6, 2019: 5}
daily = pd.read_csv(source / "daily.csv").pivot(
    index="decision_date", columns="case", values="interaction"
)
hits = daily.index.isin(seats.loc[flagged, "decision_date"])
shift = (daily.closes - daily.original).where(hits, 0.)
print(shift.groupby(shift.index.str[:4]).mean() * 10_000)
```

The [training path check](../../scripts/verify_cap_paths.py) also recovers the
alternate ledgers. Reconstruct the two accounting terms independently
using only the initial studies below. Assign the switch to the decision
that determines a test close, even across a weekend.

```python
from pathlib import Path
import numpy as np
import pandas as pd

base = Path("artifacts/cap_replication")
source = Path("artifacts/cap_source_check")
choices = pd.read_csv(source / "decisions.csv").query("changed")
assert set(choices.pool) == {"sp500"} and set(choices.year) == {2019}
assert choices.selected_parameter_value.eq(10).all()
assert choices.selected_parameter_value_alternate.eq(20).all()
calendar = pd.read_csv(base / "calendar.csv").query("common and pool == 'sp500'")
keys = ["year", "pool", "fold_index"]
switched = calendar.merge(choices[keys], on=keys, validate="many_to_one")
assert len(switched) == 18 and switched.decision_date.is_unique
panels = pd.read_csv(base / "panel_daily.csv").query("metric == 'spread'")
gap = panels.assign(gap=panels.index_small - panels.index_large).pivot(
    index="decision_date", columns="rule", values="gap"
)
daily = pd.read_csv(source / "daily.csv").pivot(
    index="decision_date", columns="case", values="interaction"
)
np.testing.assert_allclose(gap.sp600 - gap["rolling"], daily.original, atol=1e-15, rtol=0)
delta = daily.closes - daily.original
path = (gap["rolling"] - gap.fixed_20).where(gap.index.isin(switched.decision_date), 0.)
by_fold = pd.DataFrame({"total": delta, "selection": path, "pricing": delta - path})
by_fold["fold"] = switched.set_index("decision_date").fold_index
print(by_fold.groupby("fold")[["total", "selection", "pricing"]].sum() * 10_000 / 172)
print(by_fold[["total", "selection", "pricing"]].mean() * 10_000)
assert np.isclose(path.mean() * 10_000, -3.165604, atol=1e-6, rtol=0)
assert np.isclose((delta - path).mean() * 10_000, .004558, atol=1e-6, rtol=0)
```

## Cross-check historical inputs

[Results and source notes](#historical-source-checks) ·
[Chart](../../artifacts/showcase_cap_source_check.png) ·
[Rules](../../configs/studies/cap_source_check.toml) ·
[Input lock](../../configs/studies/cap_source_check.lock.json) ·
[Replay reference](../../configs/studies/cap_source_check_reference.json)

The [source check](../../scripts/study_cap_source_check.py) uses the same
2018 and 2019 sample. It pairs two choices of daily close with two
choices of evaluation endpoints. Every case uses the original rules
for training, industry matching and inference. The 2025 result stays
outside the comparison.

**The two-year size-by-reselection estimate changes sign.** The
original +1.1911 bp becomes −1.9700 bp with alternate eligible
closes and −2.0812 bp with three OTC marks added as well. Only
three of 192 lookback choices change. The annual signs disagree
in every case and every joint interval includes zero.

Start with the two local price projections from the
[earlier-years replay](replication.md#repeat-the-size-interaction-on-earlier-years).
The repository supplies the [dated evidence](../../data/raw/cap_source_check/).
If the alternate `artifacts/cap_source_check_inputs/quotes.csv` is
absent, the first command below reads the pinned
[DoltHub daily archive](https://www.dolthub.com/repositories/post-no-preference/stocks).
It makes up to 792 requests and can take a long time. Rerun the command
after an interruption to reuse completed queries from
`artifacts/cap_source_check_inputs/evidence/responses/`. For an offline rebuild
replace `--download` with `--responses PATH` to read the same raw JSON
replies. Skip preparation if the locked CSV is already present.

```bash
./.venv/bin/python scripts/prepare_cap_source_check.py --download
./.venv/bin/python scripts/study_cap_source_check.py \
  --artifact-dir artifacts/cap_source_check
```

Use a new or empty destination. The study runs offline and checks the
original 31 table digests before publishing the comparison. Start with
`report.txt`, `results.csv` and `support.csv`. Prices and returns in
the CSVs use dollars and decimal returns respectively. The chart uses bp.

| Question | Where to check |
| --- | --- |
| Did another manager hold the same shares on that date? | `memberships.csv`, `membership_differences.csv`, `change_checks.csv`, `later_checks.csv`, `seat_exposure.csv` |
| Which closes changed and did any training window choose a different lookback? | `price_counts.csv`, `price_changes.csv`, `price_exclusions.csv`, `prior_copies.csv`, `decisions.csv` |
| What traded, what could be valued and what stayed missing? | `gap_evidence.csv`, `events.csv`, `event_legs.csv`, `exit_exposure.csv`, `fund_marks.csv`, `restored_endpoints.csv`, `fixed_ranks.csv` |
| Did the conclusion change? | `daily.csv`, `paired_blocks.csv`, `parent_paired_blocks.csv`, `replication.csv`, `digests.csv` |

To inspect raw sources separately, save each file listed in
[reports.csv](../../data/raw/cap_source_check/reports.csv) under `sec/` in
the evidence directory and the files in
[evidence.csv](../../data/raw/cap_source_check/evidence.csv) at their listed
relative paths. The optional [verifier](../../scripts/verify_cap_sources.py)
checks the archived bytes, holding locators and amounts, settlement
fields, reported volumes, fund valuations and trading halts.
The [filing example](#historical-members-and-disclosure-timing)
uses its verified positions to check share units and prices for
all 20,044 shared holdings.
Issuer mappings and [transaction terms](../../data/raw/cap_source_check/contracts.csv)
still require document review.

```bash
./.venv/bin/python scripts/verify_cap_sources.py \
  --evidence-dir artifacts/cap_source_check_inputs/evidence
```

Later filings never determine a seat. The close comparison retains
the original adjustment factors. Only three verified same-share OTC
endpoints enter the retrospective sensitivity. Neither year passes
the original full-seat requirement.

**Trace the three changed choices.** Run the baseline study above
as well as the four cases. This [post-run audit](../../scripts/verify_cap_paths.py)
rebuilds the alternate training books and checks them against the
original comparison digests. It uses the already measured 20-session
spreads to split each date's change into switching lookbacks at
original prices, then repricing with those choices. See the
[accounting details](#why-the-joint-estimate-crosses-zero).

```bash
./.venv/bin/python scripts/verify_cap_paths.py \
  --baseline-dir artifacts/cap_replication \
  --study-dir artifacts/cap_source_check \
  --artifact-dir artifacts/cap_source_paths
```

`results.csv` pairs each decision with its test close. Compare
`candidates.csv`, `training_daily.csv`, `inventory.csv` and `calendar.csv`
with the same files in `artifacts/cap_replication/`. A useful place
to start is the 500's 20-session candidate on February 14 and 19, 2019.

**Optional trade audit.** After the replay, [check intraday evidence](../../scripts/verify_cap_prints.py)
without feeding it into any case. Place the 24 original monthly
`FNYXshYYYYMM.zip` files under the archive directory below. The
[separate reference](../../configs/studies/cap_source_check_prints.json)
lists their FINRA URL pattern and hashes, plus 17 dated closing-price
lookups. These archives contain about 2 GB of compressed short-sale
reports. Keep them local.

```bash
./.venv/bin/python scripts/verify_cap_prints.py \
  --study-dir artifacts/cap_source_check \
  --archives artifacts/cap_source_check_inputs/evidence/prints \
  --artifact-dir artifacts/cap_source_prints
```

---

Next question · [Which quotes change the selected lookbacks and which returns remain missing?](closing-prices.md)
