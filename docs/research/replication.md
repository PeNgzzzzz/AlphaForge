[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Generalization

# Size and reselection in two earlier years

[Run this study](#repeat-the-size-interaction-on-earlier-years) · [Data requirements](README.md#generalization)

**The interaction changed sign.** In the [2025 study](settlement.md#exit-settlement-and-local-retraining),
switching both industry-matched panels from the S&P 500 lookbacks to
the SmallCap 600 lookbacks changed the small-minus-large spread by
+35.96 bp. In the earlier samples the change was +6.55 bp in 2018 and
−4.16 bp in 2019. Neither year met the original full-seat requirement.
The estimates below use the prespecified auxiliary comparison conditional
on observable endpoints. They provide no evidence of a stable positive
interaction. They also leave room for economically meaningful effects
in either direction.

- [What was frozen](#what-was-frozen)
- [Historical evidence and coverage](#historical-evidence-and-coverage)
- [Settlement and missing returns](#settlement-and-missing-returns)
- [What changes when the training pool changes](#what-changes-when-the-training-pool-changes)
- [Paired inference across years](#paired-inference-across-years)
- [Replay checks](#replay-checks)

![Point estimates and 95% intervals for the 2025 discovery, the two historical samples and their equal-weight mean](../../artifacts/showcase_cap_replication.png)

[Run the study](#repeat-the-size-interaction-on-earlier-years).
All spreads are **gross** top-minus-bottom quintile returns over five
sessions from the next close. One basis point is 0.0001 in the output.
Portfolio costs affect which lookback wins training. The spread itself
is a signal diagnostic.

| Period | Dates | Interaction (bp) | Pointwise 95% interval (bp) | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025 discovery | 172 | +35.96 | [+17.55, +55.69] | 0.00025 | 0.01350 |
| 2018 | 172 | +6.55 | [−13.74, +27.02] | 0.54368 | 1.00000 |
| 2019 | 172 | −4.16 | [−41.46, +29.65] | 0.82993 | 1.00000 |
| 2018 and 2019, equal weight | 344 | +1.19 | [−19.93, +21.00] | 0.91286 | 1.00000 |

## What was frozen

The 2025 result and the availability of earlier archives were known.
The [protocol](../../configs/studies/cap_replication.toml) chose the last
two complete calendar years before the [previous price history](../../configs/studies/djia_walk_forward.toml)
began on November 3, 2020. It fixed the years, window lengths, comparison,
direction and decision rule. After checking gaps and corporate actions,
a [supplement](../../configs/studies/cap_replication_support.toml) fixed how
to describe incomplete coverage before calculating new signals,
holdings or effects. The [lock](../../configs/studies/cap_replication.lock.json)
binds both specifications, input projections, transcriptions, parent
rules and random streams. The [replay reference](../../configs/studies/cap_replication_reference.json)
was produced after estimation. This is a local record of order without
an independent timestamp.

Each year uses the earliest SPY base close that places the 40th
subsequent session strictly after publication of the prior December
fund schedules. We checked all 233 dates per grid, including the base,
against the [NYSE calendar](https://ir.theice.com/press/news-details/2017/NYSE-Group-Announces-2018-2019-and-2020-Holiday-and-Early-Closings-Calendar/default.aspx).
An early close still counts as one session.

| Year | Opening holdings | Filed | SPY base | 232 input sessions | 172 common decisions | Last training close |
| --- | --- | --- | --- | --- | --- | --- |
| 2018 | 2017-12-29 | Feb 28 | Jan 2 | Jan 3 to Dec 3 | Mar 1 to Nov 1 | Nov 23 |
| 2019 | 2018-12-31 | Mar 1 | Jan 3 | Jan 4 to Dec 4 | Mar 4 to Nov 4 | Nov 25 |

The two annual samples share no training, decision or label dates.
They can share issuers and market conditions. Each year resets cash,
positions, orders, turnover budgets and price history. Each candidate
then retains state across that year's overlapping training windows.
Only the earlier samples enter the joint estimate. The copied
[discovery table](../../configs/studies/cap_replication_discovery.csv)
must match the [2025 digest](../../configs/studies/cap_settlement_reference.json).

## Historical evidence and coverage

The [opening table](../../data/raw/cap_replication/opening.csv) transcribes the
IVV, IJH and IJR holdings, dollar values, share counts and industry headings
from the [December 2017 schedules](https://www.sec.gov/Archives/edgar/data/1100663/000119312518063612/d539192dnq.htm)
and [December 2018 schedules](https://www.sec.gov/Archives/edgar/data/1100663/000119312519059323/d655820dnq.htm).
`schedule_row` counts security rows in each fund's common stock
schedule from one, before exclusions. It skips headings and subtotals.
Industry names use upper case, restore spaces lost at line breaks
and expand the shortened mortgage REIT heading. The original share
counts and dollar values give a second way to locate each row.
These portfolios are historical proxies. For the first opening we
excluded HSN, a one-share CONSOL Energy position, a residual Nabors
position in IJR and a Gerber escrow. For the second we excluded
SCANA, Green Bancorp, a Schulman claim and a one-share Lumentum
position in IJR. The [505 effective changes](../../data/raw/cap_replication/changes.csv)
link to dated notices. Apply all departures before admissions on the
same day, including the [January 3, 2019 substitutions](https://press.spglobal.com/2018-12-20-Arlo-Technologies-and-Care-com-Set-to-Join-S-P-SmallCap-600).
The [security map](../../data/raw/cap_replication/securities.csv) links each
year and symbol to a historical PERMNO using nominal closes in dated
[IVV](https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf),
[IJH](https://www.ishares.com/us/products/239763/ishares-core-sp-midcap-etf)
and [IJR](https://www.ishares.com/us/products/239774/ishares-core-sp-smallcap-etf)
holdings. It keeps separate identities for the old and new FOX and
FOXA shares. The map records how many prices matched. Some late
arrivals have only two or three such observations. A price match
helps check identity but cannot certify an official index history.

As in the parent study, multiply the holding's dollar value per share
by the latest eligible issuer share count. Look for observations in
July–December filed in August–December of the preceding year. Both lower
bounds are checked separately. The 1,376 rated securities for 2018 and
1,381 for 2019 meet both date requirements. The
[share facts](https://huggingface.co/datasets/DenyTranDFW/edgar_xbrl_companyfacts/blob/e4088db1b10363c29719508935991a851587d17c/EntityCommonStockSharesOutstanding.parquet),
[filing index](https://huggingface.co/datasets/kapilrao/SEC_filings_1994_2024/tree/6ca91ab8b1817752ad9775f4204886411724fea4/data)
and [basis exceptions](../../data/raw/cap_replication/basis.csv) support
the transcribed accession numbers and split factors. Rank these opening
estimates once into pooled dollar thirds. Missing or ambiguous facts,
pre-combination counts and unit anomalies exclude a name only from the
matched controls. Later additions remain eligible for training.

| Year | Opening securities (500 / 400 / 600) | Rated (500 / 400 / 600) | Matched industries per day | Names per matched panel |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 504 / 400 / 601 | 456 / 371 / 549 | 33–35 | 214–224 |
| 2019 | 505 / 400 / 601 | 456 / 369 / 556 | 35 | 210–216 |

The [quote projection](../../scripts/prepare_cap_replication.py) keeps only
the locked identifiers and dates. The [data checks](../../src/alphaforge/data/cap_replication.py)
accept a positive closing price and a separate daily total return.
The [CRSP field convention](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/#page=98)
uses negative prices for bid/ask averages. These never count as trades.
Each return series starts at 100 on the first actual observation and
is rounded to six decimals after compounding. Four [supplemental series](../../configs/studies/cap_replication_inputs.toml)
cover SNCR, SMCI, MDXG and TTS. Each needs a matching prior dollar
close. The overlay uses positive-volume trades on the same share basis.
The base archive lacks full OHLCV. The explicit close-only execution
path cannot verify every underlying trade's volume or simulate
participation constraints.

**Why the full-seat test was unavailable.** Retain the one-session membership
lag, the uninterrupted history requirement of up to 21 closes, the
original symbol-hash priorities and seat limits. A real shortage stays
vacant. For example, [Vectren's acquisition](https://www.sec.gov/Archives/edgar/data/48732/000113031019000041/cnp10q9302019combined.htm)
left no VVC trade on February 1, 2019. [BRX entered](https://press.spglobal.com/2019-01-31-Brixmor-Property-Group-Set-to-Join-S-P-MidCap-400)
on February 6, and the membership lag still applied. No admission was
moved forward and no date was discarded.

| Year | Vacant seat-days over the full grid¹ | Vacancies on common decisions (500 / 400 / 600) | Seated rows | Missing returns | Missing in original matched panels |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018 | 150 | 0 / 100 / 14 | 257,886 | 6 | 0 |
| 2019 | 74 | 0 / 27 / 16 | 257,957 | 6 | 6 |

¹ The first input close has no lagged decision. Each subsequent date
counts every unfilled seat separately. At least one seat was missing on
68 common dates in 2018 and 37 in 2019. The full-seat, fixed-slot
permutation families are unavailable. The vacancy-only matched
comparison is also incomplete in 2019. Conditioning on endpoints was
confined to evaluation, after seating, historical training and path
selection. It can change panel composition and bias measured effects.

## Settlement and missing returns

[103 contractual exits](../../data/raw/cap_replication/exits.csv) have dated
terms and sources. The frozen [settlement sequence](settlement.md#settlement-on-a-permanent-exit)
still applies. Use nominal dollars for both legs and leave every
post-exit claim out of the traded input. Cash earns no interest.
The stock leg follows the recipient's total return after delivery.
Documented cash elections, proration, guaranteed mixed consideration
and zero contingent payouts follow the [input rules](../../configs/studies/cap_replication_support.toml).
For example, VVC includes the [$0.41145 stub dividend](https://www.sec.gov/Archives/edgar/data/1129542/000119312519025987/d699426dex991.htm).
The [FOX cash election](https://www.sec.gov/Archives/edgar/data/1001039/000095015719000307/form8k.htm)
includes a stock fraction. The approximate LHO allocation lies beyond
both the last training close and the last five-session label.

| Year | Cash only / stock only / mixed | Exits before or on cutoff | Candidate event rows | Nonzero positions | Plans cancelled | Labels ending on claims |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018 | 36 / 8 / 7 | 47 | 141 | 7 | 2 | 214 |
| 2019 | 29 / 11 / 12 | 50 | 153 | 5 | 2 | 235 |

The [BMS transfer](https://press.spglobal.com/2019-06-03-Bemis-Set-to-Join-S-P-500-Mattel-to-Join-S-P-MidCap-400)
put one issuer in two training histories, so 97 distinct exits produced
98 pool events across three candidates. All 12 nonzero holdings settled
in cash. Four plans to reduce positions to zero remained open on PAY,
SVU and two EFII paths. The engine cancelled these and settled the
residuals. No late nonzero signals or physical stock deliveries occurred
in the realized books. Of the 449 labels ending on a claim, 73 also
started on one.

Seven [unresolved quote gaps](../../data/raw/cap_replication/gaps.csv) remain
distinct from contractual settlements. All 21 candidate checks showed
zero exposure, no unfinished plan and no pending target. A single
nonzero residual would stop the replay. An unresolved return can still
affect the cross-sectional evaluation even when no candidate holds it.

- In 2018 the [GNCMA conversion](https://www.nasdaqtrader.com/TraderNews.aspx?id=ECA2018-36)
  lacked a March 9 price for the preferred leg. Six returns were missing
  for a name without a qualifying share count. None entered the original
  matched panels. The June 8 SNCR zero-volume observation was outside
  the affected membership window.
- In 2019 BRS and PES left before their price stops. The [SPN move to
  OTC trading](https://www.sec.gov/Archives/edgar/data/886835/000119312519257747/d728288dex991.htm)
  lacked a verified continuation series for three labels. An [AMAG trading
  halt](https://www.globenewswire.com/news-release/2019/10/29/1936910/0/en/AMAG-Pharmaceuticals-Stock-Trading-Halted-Today-FDA-Advisory-Committee-Meeting-to-Discuss-the-Results-of-the-Makena-PROLONG-Trial.html)
  affected one entry and one end. The [DF bankruptcy](https://www.sec.gov/Archives/edgar/data/931336/000093133620000006/df-20191231x10k1.htm)
  left only a midpoint on November 12. The later OTC price cannot value
  that day's endpoint under the locked rule.

**What could those marks change?** On each affected date we also kept
the original draws and original rankings including every unmarked name.
For the four cells of the focal interaction we counted appearances in
the top and bottom groups, with their respective signs, before dividing
by group width, draws and dates. This gives a known contribution plus
one coefficient for each unknown return. The only nonzero coefficients
were SPN on September 19 and AMAG on October 21. In 2019 the interaction
in bp is approximately `−4.21177 + 0.26699 × R_SPN + 0.95574 × R_AMAG`
for simple returns in decimal units. The observable-endpoint comparison
recomputes the matches, which explains the small difference from the
known contribution.

| Sample | Conditional (bp) | Known contribution (bp) | Original ranks with each missing return in [−100%, +100%] |
| --- | ---: | ---: | ---: |
| 2018 | +6.55 | +6.55 | [+6.55, +6.55] |
| 2019 | −4.16 | −4.21 | [−5.43, −2.99] |
| Joint | +1.19 | +1.17 | [+0.56, +1.78] |

This is a sensitivity calculation with vacancies. It addresses neither
sampling uncertainty nor the counterfactual of filling seats. A gain
can exceed 100%. These limits are illustrative and apply only to the
focal spread. Rank IC depends on the ordering of the unknown returns.

## What changes when the training pool changes

Each of the six pool-years runs three continuous candidate books using
the [original settings](../../configs/studies/djia_walk_forward.toml).
Weekly rebalancing, next-close fills, three execution steps, a daily
turnover cap of 1, a monthly budget of 2 and 3 bp of one-way costs
remain in force. Choose the largest trailing 40-session compounded
net return, keeping the first candidate on ties. Each winner covers
six test sessions. Each year has 192 test sessions, of which the first
172 decision dates meet the original common-horizon cutoff. Consecutive
training windows overlap by 34 sessions.

| Year | Training pool | Wins for 5 / 10 / 20 days | Folds different from 500 | Common decisions different from 500 |
| --- | --- | ---: | ---: | ---: |
| 2018 | S&P 500 | 7 / 16 / 9 | 0 | 0 |
| 2018 | MidCap 400 | 9 / 9 / 14 | 25 | 142 |
| 2018 | SmallCap 600 | 9 / 12 / 11 | 16 | 84 |
| 2019 | S&P 500 | 13 / 8 / 11 | 0 | 0 |
| 2019 | MidCap 400 | 9 / 15 / 8 | 23 | 126 |
| 2019 | SmallCap 600 | 7 / 8 / 17 | 27 | 148 |

Each day, use one training path across all panels before changing to
another path. The same 2,048 symbol-based priority draws enforce the
largest even industry quotas shared across all three indices and three
pooled dollar bands. Rerank within each draw. Use the strongest and
weakest `floor(n/5)` stocks, breaking score ties by ticker. Compare
the [nine matched cells](../../src/alphaforge/analytics/cap_attribution.py)
on Rank IC and gross spread from close d+1 to d+6.

For smaller group S and larger group L, write `F(P,T)` for the response
on panel P with training path T. The interaction is the difference of
two common-path gaps, `[F(S,S) − F(L,S)] − [F(S,L) − F(L,L)]`.
The **local gap** instead uses each panel's own trained winner.
Subtracting the common 500 gap from the local gap gives **reselection**.
Adding the interaction again would double count part of the change.

| Five-day spread in bp | Shared 500 | Reselection | Local gap | Shared 600 | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2018, small minus large | −2.24 | +17.16 | +14.92 | +4.31 | +6.55 |
| 2019, small minus large | +39.69 | −6.08 | +33.61 | +35.52 | −4.16 |

The local gap was positive both years. In 2019 the gap was already
+39.69 bp under the shared large-cap path. Switching both panels to
the small-cap path narrowed that gap. The sign of the local gap alone
cannot establish a benefit from switching paths. Differences use the
unrounded estimates, so the displayed columns can differ by 0.01 bp.

## Paired inference across years

The [comparison](../../src/alphaforge/analytics/cap_replication.py) averages
the draws within a decision date before resampling time. Each of
99,999 joint draws takes a separate circular history in each year,
trims only the final block and averages the two annual means. All
columns use the same dates within a draw. In particular a block never
passes from December into another year's January. The annual tables
retain the original start sequences. The joint sequences add the year
to the generator seed. Training stays fixed throughout resampling.

The primary block has 40 sessions. Center each resampled mean at its
observed estimate and count absolute deviations at least as large as
the absolute estimate, including ties to 1e−12. Add one to both counts
and denominators. Holm adjusts each complete 54-test family at 5%.
The 36 fixed-20 and common-500 tests remain a separate family. The
20- and 60-session blocks and BH results are sensitivity checks.
For the focal target, both years must be strictly positive and both
annual tests and the joint test must pass. The full coverage
requirement applies independently of those tests.

| Interaction | Discovery 2025 | 2018 | 2019 | Joint | Joint Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank IC, mid minus large | −0.00296 | −0.01425 | −0.00984 | −0.01204 | 1.00000 |
| Rank IC, small minus mid | +0.01044 | −0.01076 | +0.01076 | +0.00000¹ | 1.00000 |
| Rank IC, small minus large | +0.00833 | −0.00877 | +0.00048 | −0.00415 | 1.00000 |
| Spread, mid minus large (bp) | −13.57 | −16.60 | +12.83 | −1.89 | 1.00000 |
| Spread, small minus mid (bp) | +28.39 | −8.52 | +16.74 | +4.11 | 1.00000 |
| Spread, small minus large (bp) | **+35.96** | **+6.55** | **−4.16** | **+1.19** | **1.00000** |

¹ The unrounded value is about +1.70 × 10⁻⁷. Only the mid-minus-large
Rank IC interaction retained the discovery sign in both earlier years.
None of the six had Holm support in both years and jointly. The
focal result also changed sign between the first and second halves
within each year (+17.14 to −4.05 bp and +24.74 to −33.07 bp).
The halves overlap in forward outcomes and are descriptive.

| Block length | 2018, passes out of 54 | 2019 | Joint | Joint passes out of 36 controls |
| --- | ---: | ---: | ---: | ---: |
| 20 | 0 | 0 | 0 | 0 |
| **40** | **1** | **0** | **0** | **1** |
| 60 | 3 | 1 | 2 | 2 |

At 40 sessions the one 2018 rejection was the small-minus-mid
**reselection** component of the spread (+39.53 bp, Holm p = 0.00540).
The one joint control was the fixed 20-day lower-minus-upper size
contrast within the MidCap 400 (−41.91 bp, Holm p = 0.01476).
Neither is the prespecified interaction. No path met the parent
[nine-contrast stability rule](../../configs/studies/cap_momentum.toml).

Each year supplies just four full 40-day blocks and a 12-day tail per
draw. Overlapping labels, the limited number of years, different
historical quote sources, retrospective constituent reconstruction and
outcome-dependent coverage constrain generalization. A negative result
does not establish zero interaction. These years have now been examined.
Any future confirmatory change needs a new, untouched sample.

## Replay checks

For each of the 192 training windows across the six pool-years, cut the
prices, as-of targets and settlement events at that training close.
Replaying all three books from the start of their year reproduced
76,608 daily rows across the overlapping prefixes. All 576 net scores
and 192 winners matched the continuous replay exactly.

An independent reconstruction recovered all 515,843 seats, 2,063,372
scores and 515,831 observable returns. Recomputing industry quotas,
within-draw ranks and quintiles reproduced the 245,760 path means
to within 1.4 × 10⁻¹⁶. A second implementation using date frequencies
reproduced every simulated tail count in the 810 paired tests. Counting
all combinations of circular starts for the annual 40- and 60-session
blocks gave the same 360 Holm decisions. The reported p-values still
use the frozen 99,999 draws.

The full suite passed 1,721 tests, including 60 new cases. Both examples
below and the offline study ran on pandas 2.3.3, 3.0.2 and 3.1.2.
All 31 CSVs matched byte for byte on the first two versions. On 3.1.2
only the unused training diagnostic `train_mean_ic` differed by up to
2.78 × 10⁻¹⁷. The winners, inference, reports and charts agreed.
Replaying the original 2025 study reproduced its 39 CSVs, report and
chart byte for byte.

<details>
<summary>Recheck the net winners and joint contrast from the output CSVs</summary>

Run from the repository root after the [offline replay](#repeat-the-size-interaction-on-earlier-years).

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_replication")
def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

books = read("training_daily")
choices = read("fold_comparison")
for (year, pool), rows in books.groupby(["year", "pool"]):
    net = rows.pivot(index="date", columns="parameter_value", values="net_return")
    assert net.shape == (226, 3)
    for fold in choices.loc[choices.year.eq(year)].itertuples():
        window = net.loc[fold.train_start:fold.train_end]
        assert window.shape == (40, 3) and window.notna().all().all()
        assert ((1 + window).prod() - 1).idxmax() == getattr(fold, pool)

daily = read("panel_daily").query("metric == 'spread'")
gaps = (daily.index_small - daily.index_large).groupby([daily.year, daily.rule]).mean().unstack()
interaction = gaps["sp600"] - gaps["rolling"]
results = read("results")
focus = results.loc[results.focal].set_index("period")
for year in [2018, 2019]:
    np.testing.assert_allclose(interaction[year], focus.at[str(year), "difference"], atol=1e-14, rtol=0)
np.testing.assert_allclose(interaction.mean(), focus.at["joint", "difference"], atol=1e-14, rtol=0)
assert interaction[2018] > 0 > interaction[2019]
assert len(read("paired_blocks")) == 3 * 3 * 54
assert len(read("parent_paired_blocks")) == 3 * 3 * 36
assert not read("replication").formal_available.any()
assert not read("support").full_seats.any()
assert len(read("gap_checks")) == 21
assert read("missing_endpoints").annual_coefficient.ne(0).sum() == 2
```

</details>

<details>
<summary>Exercise the 103 contracts with hypothetical positions</summary>

To check the stock leg even in cases where no candidate held the target,
assign each target a 40% weight in a separate book on real historical
quotes. AAPL has a zero target and keeps the calendar visible. Give
each successor a zero target beginning on delivery. Keep the original
execution, fee and turnover rules over up to 12 sessions on each side.
These artificial positions never enter the research comparison.

All 103 exercises had exposure at settlement. They produced 84 cash
legs and 38 share deliveries, including 19 mixed transactions. There
were 42 plan cancellations. Of 38 deliveries, 36 saw at least one sale
and 33 fully cleared. For AET, COL, EGN, LHO and ORIT the observation
window ended with successor shares still held. Nothing was liquidated
just because the sample ended.

```python
import numpy as np
import pandas as pd
from scripts import study_cap_replication as study
from alphaforge.research.pipeline import run_backtest_with_config
from alphaforge.common.config import parse_pipeline_config

plan = study.load_plan()
config = parse_pipeline_config(plan.pipeline, config_path=study.CONFIG / "djia_walk_forward.toml")
records = []
for year in plan.protocol["study"]["years"]:
    market = study.load_year(plan, year)
    grid = market.dates
    quotes = market.history
    for event in market.terms.itertuples():
        d = event.first_unquoted
        i = grid.get_loc(d)
        dates = grid[max(i - 12, 0):i + 13]
        mask = quotes.symbol.isin(["AAPL", event.symbol])
        if event.shares:
            mask |= quotes.symbol.eq(event.successor) & quotes.date.ge(d)
        frame = quotes.loc[mask & quotes.date.isin(dates)].copy()
        frame["portfolio_weight"] = np.where(frame.symbol.eq(event.symbol), .4, 0.)
        daily, panel = run_backtest_with_config(
            frame, config=config, settlements=market.terms.loc[market.terms.symbol.eq(event.symbol)],
            close_only=True, return_panel=True,
        )
        old = panel.loc[panel.is_settlement].iloc[0]
        assert old.executed_weight > 0 and old.post_return_weight == 0 and old.cancelled_signal_count == 1
        ledger = panel.set_index(["date", "symbol"])
        units = old.executed_weight / ledger.at[(grid[i - 1], event.symbol), "raw_close"]
        cash = units * event.cash
        stock = units * event.shares * ledger.at[(d, event.successor), "raw_close"] if event.shares else 0.
        growth = 1 - old.executed_weight + cash + stock
        actual = [1 + daily.set_index("date").at[d, "gross_return"], old.cash_received_weight, old.stock_delivered_weight]
        np.testing.assert_allclose(actual, [growth, cash / growth, stock / growth], atol=2e-15, rtol=0)
        np.testing.assert_allclose(daily.net_return, daily.gross_return - .0003 * daily.turnover, atol=2e-15, rtol=0)
        sold = remaining = False
        if event.shares:
            received = ledger.xs(event.successor, level="symbol")
            assert received.at[d, "executed_weight"] == 0 and received.target_weight.eq(0).all()
            np.testing.assert_allclose(received.at[d, "stock_received_weight"], stock / growth, atol=2e-15, rtol=0)
            if len(received) > 1:
                np.testing.assert_allclose(received.previous_effective_weight.iloc[1], stock / growth, atol=2e-15, rtol=0)
            sold = received.weight_change.lt(0).any()
            remaining = received.post_return_weight.iloc[-1] != 0
        records.append(dict(
            year=year, symbol=event.symbol, cash=cash > 0, stock=stock > 0, sold=sold, remaining=remaining,
            cancelled=old.cancelled_plan_periods > 0,
        ))
cases = pd.DataFrame(records)
print(cases.groupby("year").sum(numeric_only=True))
print(cases.loc[cases.remaining, ["year", "symbol"]])
assert len(cases) == 103
assert cases[["cash", "stock", "sold", "remaining", "cancelled"]].sum().tolist() == [84, 38, 36, 5, 42]
```

</details>

## Repeat the size interaction on earlier years

[Evidence and limitations](#size-and-reselection-in-two-earlier-years) ·
[Chart](../../artifacts/showcase_cap_replication.png) ·
[Study rules](../../configs/studies/cap_replication.toml) ·
[Missing data rules](../../configs/studies/cap_replication_support.toml) ·
[Input lock](../../configs/studies/cap_replication.lock.json)

The [runner](../../scripts/study_cap_replication.py) rebuilds the S&P 500,
MidCap 400 and SmallCap 600 panels in **2018 and 2019**. Each pool
starts fresh each year and selects 32 lookbacks from the same three
candidates. The joint estimate gives each year half the weight. The
[2025 comparison](../../configs/studies/cap_replication_discovery.csv) is
checked against its previous digest and kept out of the estimate.

**Data.** The [input specification](../../configs/studies/cap_replication_inputs.toml)
lists versions, SHA-256 digests and the two chart URLs. Under the
applicable provider terms, place the following files in
`artifacts/cap_replication_inputs/archives/` or another local directory.
The repository includes the [historical transcriptions](../../data/raw/cap_replication/).
The raw quote files and their projections stay local.

| Local name | Source |
| --- | --- |
| `daily.zip` | [Historical daily security file, version 1](https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24/versions/1) |
| `alternate.zip` | [Stock Market Dataset, version 2](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset/versions/2) for SNCR and SMCI |
| `MDXG.json` and `TTSH.json` | Yahoo Finance daily chart replies for the exact `MDXG` and `TTS` windows in the input specification |

The [preparation step](../../scripts/prepare_cap_replication.py) streams the
daily archive, retains supplemental overlaps and verifies both
projected files. Skip it when both locked projections already exist.
Neither command downloads data. Use a new or empty result directory.

```bash
./.venv/bin/python scripts/prepare_cap_replication.py \
  --archives artifacts/cap_replication_inputs/archives
./.venv/bin/python scripts/study_cap_replication.py \
  --artifact-dir artifacts/cap_replication
```

**Read the run.** Begin with `report.txt` and `support.csv`. Both
years had vacancies. This prevents a formal full-seat replication.
The runner inherits the DJIA study settings. The market and SPY
series come from this study's `market.csv`, and the opening roster
and changes come from `data/raw/cap_replication/`. No DJIA price
cache is needed.
The auxiliary analysis preserves every decision, ranks only names with
observable endpoints in the evaluation step and reports every omission.
No missing price is filled. Revisions that change input or
[output digests](../../configs/studies/cap_replication_reference.json) stop the replay.

- `coverage.csv`, `gap_checks.csv`, `missing_endpoints.csv` and
  `sensitivity.csv` distinguish eligibility, trading exposure and
  missing labels. `evaluation.csv` retains the original seated rows.
- `event_coverage.csv` links each exit to the training and labeling
  counts. `terms.csv`, `settlements.csv`, `inventory.csv` and
  `training_daily.csv` let you reconcile the accounting. The explicit
  `close_only=True` mode requires a positive return index in `close`
  and traded dollars in `raw_close`. It rejects volume participation.
  The default path still requires OHLCV.
- `fold_comparison.csv` and `candidates.csv` show all choices and net
  scores. `matrix.csv` and `attribution.csv` cross the three training
  pools with three industry-matched evaluation pools.
- `results.csv` shows the six interactions. `replication.csv` separates
  direction, statistical support and data availability. For the complete
  54-test family use `contrasts.csv` and `paired_blocks.csv`. The
  `parent_` tables retain the separate 36 controls. CSV spreads are
  decimal returns. The chart uses basis points.

---

Next question · [How sensitive are the estimates to the historical source?](sources.md)
