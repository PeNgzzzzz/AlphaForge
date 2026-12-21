[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Generalization

# Exit settlement and local retraining

[Run this study](#settle-exits-and-separate-size-from-reselection) · [Data requirements](README.md#generalization)

**The direction of the matched small-minus-large spread depends on which
pool chooses the lookback.** With the S&P 500 path on both pools, the
difference was −37.74 bp. With each index choosing locally, it was
+13.41 bp. The +51.15 bp change had a 40-session Holm p-value of 0.11016.
The data still do not establish a stable size gradient.

- [Settlement on a permanent exit](#settlement-on-a-permanent-exit)
- [What the three training pools chose](#what-the-three-training-pools-chose)
- [Hold one axis fixed at a time](#hold-one-axis-fixed-at-a-time)
- [Statistical evidence after reselection](#statistical-evidence-after-reselection)
- [Recheck the settled study](#recheck-the-settled-study)

![Industry-matched differences in Rank IC and five-session gross spread, with the shared path, reselection, local paths and interaction shown separately](../../artifacts/showcase_cap_settlement.png)

[Run the study](#settle-exits-and-separate-size-from-reselection)
with the earlier price archive. I wrote the
[protocol](../../configs/studies/cap_settlement.toml) and
[lock](../../configs/studies/cap_settlement.lock.json) after seeing the
[parent results](market-cap.md#momentum-across-market-caps) and the X and TGI
interruptions, before completing the new paths. The
[reference](../../configs/studies/cap_settlement_reference.json) records
post-run checks separately. The same 2025 sessions enter both studies.
This is a conditional comparison on a previously studied sample.

## Settlement on a permanent exit

The [original price guard](market-cap.md#prices-settlements-and-local-training) remains
active by default. The [opt-in path](../../src/alphaforge/backtest/settlements.py)
requires a documented exit, a last genuine quote and positive consideration.
An index departure by itself changes eligibility only. The
[29 records](../../data/raw/sp1000_exits_2025.csv) consist of 18 cash,
9 stock and 2 mixed events. The November 26 final training cutoff excludes
HBI's December 1 event. That leaves 10 MidCap and 18 SmallCap events,
each checked for three candidates, including the flat books.

Let `d` be the first unquoted session and `P` the last dollar close.
A row dated `d` earns the interval from the preceding close to `d`.

1. Execute only the trades already due at `d−1`, with the usual limits,
   budget and fees. The upcoming consideration cannot fund those trades.
2. Mark the executed weight `w` once with gross multiplier
   `(C + q × S) / P`. Here `C` is cash per share, `q` the exchange ratio
   and `S` the successor's dollar close at `d`. A cash-only exit needs
   no successor. Terminal rows carry no OHLCV. The return index,
   nominal close and diagnostic exit marks have separate roles.
3. With portfolio gross growth `G`, move `w × C / (P × G)` to implicit
   cash and add `w × q × S / (P × G)` to the successor **after** marking
   its pre-existing inventory. Clear the old position, including any
   numerical residual. Cancel unfinished execution plans and count late
   nonzero signals. No order is redirected or turnover charged for delivery.
4. Carry the received shares into the next interval. An outside successor
   has zero target and genuine prices from receipt onward if inventory
   is possible. Its sale still requires a scheduled trade and available
   budget. Incoming shares never affect the earlier signal universe.

| Observed event | Audit of the candidate books |
| --- | --- |
| [X, June 18](https://www.sec.gov/Archives/edgar/data/876882/000087688225000016/ruleprovisionnotice.htm) | USD 55.00 on a 54.84 last close. Weights of 44.6380% and 44.1749% on the 5d and 10d books contributed +13.02 and +12.89 bp of gross portfolio return that day. |
| X, 20d | The June 16 target of 44.7989% reached an off-schedule interval with no active order. There was no fill or payout. The June 17 signal of 44.2386% required a later quote and expired. |
| [TGI, July 25](https://infomemo.theocc.com/infomemos?number=56943#page=1) | USD 26.00 on a 26.01 last close. The 10d book settled a weight of 6.5646 × 10⁻¹⁴. Its gross return contribution was −2.52 × 10⁻¹⁷ in decimal units. |
| [NVEE, August 4](https://www.sec.gov/Archives/edgar/data/1532961/000162828025037472/nvee-20250804.htm) | USD 10 plus 1.1523 TIC shares at 10.50 gives 22.09915 per old share. All three positions were zero. |

Only three of 84 event rows had nonzero exposure. No real position
received stock and no live multiday plan remained to cancel. The
[hand calculations](../../tests/test_exit_settlements.py) and
[synthetic replay](../../tests/test_study_cap_momentum.py) exercise these cases.
The model uses fractional shares, including where contractual terms
provide cash in lieu. It assumes immediate delivery, zero cash interest
and no taxes, settlement fees or contingent payments. Unknown recoveries,
zero-value bankruptcies, chains and short positions are unsupported.

<details>
<summary>Exercise all 29 real events with hypothetical holdings</summary>

This separate accounting test gives the exiting name a 40% target in
isolation. AA has a zero target and keeps the trading calendar visible.
Each run takes up to 12 sessions on either side of the event and uses
the frozen execution settings. The inputs are real prices with artificial
positions. They never enter training, attribution or inference.

All 29 books had exposure at exit. They produced 20 cash legs and 11
share deliveries, with 12 unfinished execution plans cancelled. Ten of
the successor positions sold out through ordinary trades. For HBI the
December 5 data boundary arrived before the next weekly rebalance.
The GIL shares remained in inventory. This test includes that event
even though it falls beyond the final training cutoff.

Run from the repository root after the replay.

```python
import numpy as np
import pandas as pd
from scripts import study_cap_settlement as study
from alphaforge.research.pipeline import run_backtest_with_config
from alphaforge.common.config import parse_pipeline_config
from alphaforge.common.csv_io import read_csv_round_trip

plan = study._locked_spec()
config = parse_pipeline_config(plan.prior.config("sp400"), config_path=study.PROTOCOL)
coverage = read_csv_round_trip("artifacts/cap_settlement/coverage.csv", parse_dates=["date"])
calendar = pd.DatetimeIndex(coverage.date.unique())
quotes, terms = study._market(plan, calendar)
cash = stock = cancelled = sold = 0
remaining = []
for event in terms.itertuples():
    d = event.first_unquoted
    i = calendar.get_loc(d)
    dates = calendar[max(0, i - 12):i + 13]
    chosen = quotes.symbol.isin(["AA", event.symbol])
    if event.shares:
        chosen |= quotes.symbol.eq(event.successor) & quotes.date.ge(d)
    frame = quotes.loc[quotes.date.isin(dates) & chosen].copy()
    frame["portfolio_weight"] = np.where(frame.symbol.eq(event.symbol), .4, 0.)
    daily, panel = run_backtest_with_config(
        frame, config=config, settlements=terms.loc[terms.symbol.eq(event.symbol)], return_panel=True
    )
    old = panel.loc[panel.is_settlement].iloc[0]
    assert old.executed_weight > 0 and old.post_return_weight == 0 and old.cancelled_signal_count == 1
    ledger = panel.set_index(["date", "symbol"])
    units = old.executed_weight / ledger.loc[(calendar[i - 1], event.symbol), "raw_close"]
    money = units * event.cash
    shares = units * event.shares * ledger.loc[(d, event.successor), "raw_close"] if event.shares else 0.
    growth = 1 - old.executed_weight + money + shares
    actual = [1 + daily.set_index("date").at[d, "gross_return"], old.cash_received_weight, old.stock_delivered_weight]
    np.testing.assert_allclose(actual, [growth, money / growth, shares / growth], atol=2e-15, rtol=0)
    np.testing.assert_allclose(daily.net_return, daily.gross_return - .0003 * daily.turnover, atol=2e-15, rtol=0)
    cash += int(money > 0)
    cancelled += int(old.cancelled_plan_periods > 0)
    if event.shares:
        stock += 1
        received = ledger.xs(event.successor, level="symbol")
        assert received.at[d, "executed_weight"] == 0 and received.target_weight.eq(0).all()
        np.testing.assert_allclose(received.previous_effective_weight.iloc[1], shares / growth, atol=2e-15, rtol=0)
        sold += int(received.weight_change.lt(0).any())
        if received.post_return_weight.iloc[-1] != 0:
            remaining.append(event.symbol)
assert (cash, stock, cancelled, sold, remaining) == (20, 11, 12, 10, ["HBI"])
```

</details>

## What the three training pools chose

All three pools use the original 40-session training window, six-session
test window and 5/10/20-session candidates. Each candidate carries one
continuous book. Only training-window cumulative **net** return selects
the winner. The frozen next-close convention, weekly schedule, three-step
execution, daily turnover limit of 1, monthly budget of 2 and 1 + 2 bp
commission and slippage remain in force. Trailing IC is descriptive.
The original 13 + 17 complete windows retained all 90 trial scores and
winners. Each new local path covers 32 folds with 96 trial scores.
Training is independent across pools. Adjacent windows share 34 training
sessions, so the 32 winners cannot be counted as 32 independent trials.

| Training index | 5d / 10d / 20d wins | Folds different from 500 | Common dates different from 500 | Full-index local Rank IC | Full-index local spread (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S&P 500 | 2 / 22 / 8 | 0 | 0 | −0.02275 | −17.38 |
| MidCap 400 | 17 / 12 / 3 | 21 | 120 | −0.00776 | −10.47 |
| SmallCap 600 | 6 / 3 / 23 | 27 | 156 | −0.00629 | −1.29 |

The two new paths differed from each other in 24 folds and on 138
common dates. Of the 192 decisions, 172 have all original evaluation
horizons. They span March 4 through November 5. The first 28 folds
contribute six common dates each, fold 29 contributes four, and the last
three still select normally. The rolling primary tests above all have
bootstrap Holm p = 1 within their separate 544-test families. The sole
40-session rejection across the three families was the already observed
400 fixed-20 spread at a 20-session horizon in the up/high-volatility
stratum. A within-index result alone cannot establish a size difference.

## Hold one axis fixed at a time

Let `F(P,T)` denote a response in evaluation pool `P` using the lookback
chosen by training pool `T`. Each column below applies one lookback on
each date to all stocks and reranks within each sampled panel. All cells
use the same 2,048 priority paths, 190–198 stocks per matched group,
industry quotas and dates. Each cell gives **Rank IC / gross Q5−Q1 in bp**
from `t+1` to `t+6`. Trading costs enter training only.

| Matched evaluation pool | 500 path | 400 path | 600 path |
| --- | ---: | ---: | ---: |
| 500 | −0.02057 / −17.49 | −0.01314 / −9.36 | −0.00833 / −2.30 |
| 400 | −0.01942 / −28.84 | −0.01495 / −34.28 | −0.00400 / −13.44 |
| 600 | −0.02028 / −55.23 | −0.02110 / −53.31 | +0.00029 / −4.08 |

For smaller pool `S` and larger pool `L`, the common-path gap is
`F(S,500) − F(L,500)`. Reselection is the **difference between two
changes**, `[F(S,S) − F(S,500)] − [F(L,L) − F(L,500)]`. The sum equals
the local gap `F(S,S) − F(L,L)` on every date. In particular, the
600–400 contrast must account for retraining on the 400 side too.

| Pair | Metric | Common gap | Reselection | Local gap | Interaction |
| --- | --- | ---: | ---: | ---: | ---: |
| 400 − 500 | Rank IC | +0.00115 | +0.00447 | +0.00562 | −0.00296 |
| 600 − 400 | Rank IC | −0.00086 | +0.01610 | +0.01524 | +0.01044 |
| 600 − 500 | Rank IC | +0.00029 | +0.02057 | +0.02086 | +0.00833 |
| 400 − 500 | Spread (bp) | −11.35 | −5.44 | −16.79 | −13.57 |
| 600 − 400 | Spread (bp) | −26.38 | +56.59 | +30.20 | +28.39 |
| 600 − 500 | Spread (bp) | −37.74 | +51.15 | +13.41 | +35.96 |

The interaction measures how a common-path gap changes when **both**
groups switch from the larger to the smaller pool's lookback. For
600 − 500 the gap goes from −37.74 to −1.78 bp, a +35.96 bp interaction.
Switching paths improved the 600 response by 51.15 bp and the 500
response by 15.19 bp. Averaging both orders of change attributes
−19.76 bp to the matched pool and +33.17 bp to retraining, again summing
to +13.41 bp. The interaction explains why the split depends on the
chosen reference. Adding it to the two components would double count it.
Small differences in displayed sums reflect rounding.

## Statistical evidence after reselection

The original 36 paired tests remain intact. Each block length has one
**new family of 54**. For both metrics, each new path repeats the nine
[original size comparisons](market-cap.md#momentum-across-market-caps). Three index
pairs add tests of the local gap, reselection and interaction. The paired
bootstrap averages samples within each date first, then resamples dates
jointly 99,999 times. It conditions on the realized winners. Intervals
are pointwise. Holm at 5% and 40 sessions is the primary decision rule.

| Selected five-session gross differences | Estimate (bp) | 95% interval (bp) | Holm 20 | **Holm 40** | Holm 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 600 − 500 interaction | +35.96 | [+17.55, +55.69] | 0.79764 | **0.01350** | 0.01938 |
| Lower − upper half within 600, using the 400 path | −54.48 | [−83.40, −23.81] | 0.61851 | **0.03498** | 0.00054 |
| 600 − 500 reselection | +51.15 | [+20.58, +85.85] | 0.72592 | 0.11016 | 0.00054 |

These are the two primary rejections and the headline reselection
comparison. **No local gap or reselection term passed the primary
correction.** The 600 − 400 and 600 − 500 spread reselection terms
both have BH q = 0.02916. They pass that sensitivity check. Across
20/40/60 sessions the Holm counts are 0/2/4 out of 54 respectively.
The short, overlapping history makes the choice of block length material.

Neither new common path passed the original stability criterion on
either metric. For example, using the 400 path, eight of nine spread
differences were negative, but the smaller half inside the 400 beat the
larger half by 4.93 bp. The 600 − 500 Rank IC gap changed from −0.00796
under the 400 path to +0.00862 under the 600 path. The pooled dollar-size
thirds gave −0.00360 and +0.00517. These controls use historical opening
size estimates and match industry counts. Index selection, time-varying
company characteristics and risk exposures can still affect the gaps.
This sample cannot isolate a causal effect of market value or validate
a tradable return premium.

## Recheck the settled study

The local audit truncated prices, targets and exit terms at each of
the 192 candidate cutoffs. All 25,536 daily prefix rows and all scores
matched the continuous replays. Rebuilding 1,152,000 signal records
from quotes and the selected lookbacks reproduced 63,432 daily
diagnostic rows within 7 × 10⁻¹⁶. Independently sampling the two
additional paths reproduced 61,440 sampled means and every matched
daily mean within 5 × 10⁻¹⁶. Recomputing date frequencies reproduced the
tail counts and intervals for 162 paired tests. Counting all possible
block combinations at lengths 40 and 60 gave the same Holm decisions
as simulation. The archived study retains the prespecified Monte Carlo
p-values.

Offline replays on pandas 2.3.3 and 3.0.2 agreed byte for byte on all
39 CSVs. On pandas 3.1.2, only `train_mean_ic` in `candidates.csv` and
`decisions.csv` differed, by at most 2.78 × 10⁻¹⁷. Net returns alone
choose the lookback. Every selection, test, report and chart agreed.
Rerunning the earlier study with settlement disabled reproduced its
29 CSVs, report and chart byte for byte. Only the code fingerprints in
its metadata changed.

Run this smaller check from the repository root after the
[offline replay](#settle-exits-and-separate-size-from-reselection).
It reconstructs the local choices from net returns, checks the terminal
multipliers and recomputes the gaps directly from daily panel values.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/cap_settlement")
def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

folds = read("fold_comparison")
assert len(folds) == 32 and folds.common_dates.sum() == 172
daily = read("training_daily")
scores = read("candidates")
for pool in ("sp400", "sp600"):
    net = daily.loc[daily.index_name.eq(pool.upper())].pivot(
        index="date", columns="parameter_value", values="net_return"
    )
    candidates = scores.loc[scores.index_name.eq(pool.upper())].pivot(
        index="fold_index", columns="parameter_value", values="train_cumulative_return"
    )
    assert net.shape == (226, 3) and candidates.shape == (32, 3)
    for fold in folds.itertuples():
        sample = net.loc[fold.train_start:fold.train_end]
        assert len(sample) == 40 and sample.notna().all().all()
        realized = (1 + sample).prod() - 1
        np.testing.assert_allclose(realized, candidates.loc[fold.fold_index], atol=1e-14, rtol=0)
        assert realized.idxmax() == getattr(fold, pool)

events = read("settlements")
terms = read("terms").set_index("symbol")
assert len(events) == 84 and len(terms) == 29
assert events.executed_weight.ne(0).sum() == 3
assert events.post_return_weight.eq(0).all() and events.close.isna().all()
np.testing.assert_allclose(
    1 + events.asset_return, events.symbol.map(terms.gross_multiplier), atol=1e-14, rtol=0
)

panel = read("panel_daily").set_index(["metric", "decision_date", "rule"]).sort_index()
effects = read("attribution_daily")
path = {"large": "rolling", "mid": "sp400", "small": "sp600"}
for (metric, pair), rows in effects.groupby(["metric", "contrast"]):
    small, large = pair.removeprefix("index_").split("_minus_")
    def cell(pool, training):
        values = panel.loc[metric, f"index_{pool}"].xs(path[training], level="rule")
        return values.loc[rows.decision_date].to_numpy()

    local = cell(small, small) - cell(large, large)
    common = cell(small, "large") - cell(large, "large")
    np.testing.assert_allclose(rows.reselection, local - common, atol=1e-14, rtol=0)
    np.testing.assert_allclose(rows.local_gap, common + rows.reselection, atol=1e-14, rtol=0)
    np.testing.assert_allclose(local, rows.symmetric_size + rows.symmetric_reselection, atol=1e-14, rtol=0)
    interaction = cell(small, small) - cell(large, small) - cell(small, large) + cell(large, large)
    np.testing.assert_allclose(rows.interaction, interaction, atol=1e-14, rtol=0)

blocks = read("paired_blocks")
assert blocks.groupby("block").size().to_dict() == {20: 54, 40: 54, 60: 54}
assert blocks.holm.le(.05).groupby(blocks.block).sum().to_dict() == {20: 0, 40: 2, 60: 4}
assert len(read("parent_contrasts")) == 36 and not read("stability").stable.any()
```

## Settle exits and separate size from reselection

[Results and checks](#exit-settlement-and-local-retraining) ·
[Paired estimates](../../artifacts/showcase_cap_settlement.png) ·
[Protocol](../../configs/studies/cap_settlement.toml) ·
[Replay reference](../../configs/studies/cap_settlement_reference.json)

The [settlement study](../../scripts/study_cap_settlement.py) completes all
32 local training folds in each of the MidCap 400 and SmallCap 600.
It reruns the [original comparison](market-cap.md#compare-momentum-across-market-caps)
from the same inputs and verifies its 13 and 17 complete local folds,
all forward labels and all 36 paired tests. Keep the four raw CSVs in
`artifacts/cap_inputs/raw/` for dollar prices. With the prepared parent
inputs, both commands run offline. Use a fresh output directory.

```bash
./.venv/bin/python scripts/prepare_cap_inputs.py
./.venv/bin/python scripts/study_cap_settlement.py \
  --artifact-dir artifacts/cap_settlement
```

**Accounting.** The Python backtest, order and position-ledger APIs
accept an optional `settlements` DataFrame for long-only books. Supply
`raw_close` in original dollars alongside the return series, plus
[terms](../../data/raw/sp1000_exits_2025.csv) with one row per exiting
`symbol`, `first_unquoted`, `cash`, `shares` and `successor` (blank for
cash only). The portfolio calendar must cover the event. An index
removal alone triggers no settlement. Without terms the original price
requirements still apply.

On the first unquoted session, keep only trades already due at the
last real close. [Settle](../../src/alphaforge/backtest/settlements.py)
the resulting position, including any nonzero residual. Cancel the old
symbol's pending plan and count later nonzero signals that can no longer
fill. The conversion consumes no turnover. Any subsequent sale of
delivered shares uses the usual execution limits and costs. The
[training replay](../../src/alphaforge/research/settled_training.py) adds outside
successor quotes only after computing targets. Diagnostic marks stay
in the label layer.

**Read the run.** Start with `report.txt` and `cap_settlement.png`.

- `terms.csv` shows dollars and settlement ratios. `settlements.csv`
  includes zero-exposure events. `inventory.csv` keeps active rows and
  event rows. `training_daily.csv` covers the six local candidate paths.
  `parent_training_audit.csv` describes the earlier interruptions.
- `fold_comparison.csv`, `candidates.csv` and `decisions.csv` show the
  lookback choices and scores. In `results.csv`, `rolling_source`
  equals the evaluated index. Each index retains a 544-test family.
  The pools choose independently. Neighboring 40-session windows overlap
  by 34 sessions.
- In `panel_daily.csv`, `rolling`, `sp400` and `sp600` apply one index's
  chosen lookback to every panel on a given date. `fixed_20` stays fixed.
  `matrix.csv` crosses each matched evaluation pool with each training
  pool. `attribution_daily.csv` and `attribution.csv` separate the
  common-path gap from reselection and show both orders of change.
- `contrasts.csv` contains 54 new paired tests at the primary 40-session
  block length. `paired_blocks.csv` adds the 20- and 60-session checks.
  `stability.csv` evaluates the two additional shared paths. The
  `parent_` comparison tables retain the earlier 36-test family. Spreads
  in CSVs are gross decimal returns. The report and chart use basis points.

---

Next question · [Does the size and retraining interaction repeat in 2018 and 2019?](replication.md)
