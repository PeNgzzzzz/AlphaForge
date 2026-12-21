[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Signal

# Momentum signal diagnostics

[Run this study](#diagnose-the-frozen-momentum-signals) · [Data requirements](README.md#signal)

**Momentum rankings persisted for days. Their predictive IC stayed near
zero over the first week.** Five sessions after a fixed 20-day signal,
the refreshed ranking had a mean correlation of 0.707 with the original
ranking. The original
rank's correlation with the next one-day return averaged −0.00050.
Neither the fixed nor the rolling rule showed a consistent positive
relationship with subsequent returns across the 30 stocks.

- [Does a higher score predict a higher return?](#does-a-higher-score-predict-a-higher-return)
- [Do quintile returns increase with the signal?](#do-quintile-returns-increase-with-the-signal)
- [How does the original signal age?](#how-does-the-original-signal-age)
- [Does market state change the picture?](#does-market-state-change-the-picture)
- [Recheck the signal diagnostics](#recheck-the-signal-diagnostics)

![Horizon Rank IC, quintile returns, stale-signal IC, rank persistence, SPY states and test years for fixed and rolling momentum](../../artifacts/showcase_momentum_diagnostics.png)

[Run the diagnostics](#diagnose-the-frozen-momentum-signals)
on the same historical sample as the [portfolio comparisons](breadth.md#selection-and-concentration-risk).
The earlier returns were known when we fixed the
[diagnostic protocol](../../configs/studies/djia_momentum_diagnostics.toml).
All 167 training choices and both sets of 207 weekly rankings matched
the earlier study. These results add evidence about the ordering of the
full stock universe before sizing, trading constraints and costs. They
reuse the same history and cannot establish performance on fresh data.

## Does a higher score predict a higher return?

Rank the eligible stocks at close `t`. The outcome at delay `d` over
`h` trading sessions is `close[t+d+h] / close[t+d] - 1` using the locked
total-return prices. Retain each original stock even if it leaves the
index. Outcomes may cross folds. None can extend past December 26, 2024,
the final close in a complete test window.

The primary comparison starts at the **next close** (`d=1`) and measures
five sessions. The longest label needs `t+21`. Requiring it for every
horizon leaves **982 of 1,002** decision dates, from December 31, 2020
through November 25, 2024. Each day has equal weight. Rank IC is the
within-day Spearman correlation with average ranks for ties. A constant
score or outcome leaves that day's IC undefined. All 982 dates have
valid ICs here.

| Mean Rank IC | 1 day | 3 days | 5 days | 10 days | 20 days |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 5d | +0.00030 | −0.00828 | −0.00771 | −0.00909 | −0.00653 |
| Fixed 10d | −0.00090 | −0.00522 | −0.00746 | −0.01511 | −0.01804 |
| **Fixed 20d** | −0.00003 | −0.00609 | **−0.00459** | −0.01387 | −0.02006 |
| **Rolling** | −0.00096 | −0.00743 | **−0.00767** | −0.01265 | −0.03410 |

At five days the fixed and rolling means are each less than one
standard error from zero (0.01368 and 0.01378). The shares of positive
daily ICs are 48.8% and 50.9%. Restricting the same comparison to the
**203 weekly decisions** within the matched sample gives −0.01066 and
−0.02003. Keeping **all 997** eligible dates for this label gives
−0.00263 and −0.00459. Starting at the signal close (`d=0`) on the
982 matched dates gives −0.00180 and −0.00543. Weak ordering is already
visible before imposing the extra day's delay.

## Do quintile returns increase with the signal?

Sort scores from highest to lowest, breaking ties by ascending ticker.
Assign six stocks per group, with the strongest six in Q5. Compute
equal-weight gross returns within each group, then average across
dates. A completely flat signal has no group comparison. Values below
are in basis points over five sessions starting at the next close.

| Rule | Q1 weak | Q2 | Q3 | Q4 | Q5 strong | Q5 − Q1 | Spread SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 20d | 24.19 | 28.49 | 19.85 | 26.71 | 17.65 | −6.53 | 13.10 |
| Rolling | 25.38 | 25.67 | 16.83 | 28.30 | 20.70 | −4.69 | 12.52 |

For each rule two of the four adjacent **mean** returns rise. The full
ordering `Q1 < Q2 < Q3 < Q4 < Q5` holds on **14 of 982** dates (1.43%)
for fixed 20d and **11 of 982** (1.12%) for rolling. Spreads use
unrounded returns. At 20 sessions both curves slope downward at every
step, with spreads of −58.78 and −76.23 bp. This horizon was one of
several examined. The exercise provides no independent test of a reversal
strategy. These overlapping gross spreads exclude execution and fees and
cannot be added to the [net return attribution](return-gap.md#four-year-return-gap-attribution).

## How does the original signal age?

Hold the score at `t` fixed. For each age from 0 to 20, compare it with
the one-day return from `t+age` to `t+age+1`. Separately measure its
correlation with the refreshed score at `t+age` using the **original**
lookback even across a parameter change. Only this persistence calculation
re-ranks the stocks eligible at both dates.

| Age | Fixed 20d IC | Rolling IC | Fixed persistence | Rolling persistence |
| ---: | ---: | ---: | ---: | ---: |
| 0 | +0.00039 | −0.00535 | 1.000 | 1.000 |
| 1 | −0.00003 | −0.00096 | 0.928 | 0.865 |
| 5 | −0.00050 | −0.00225 | 0.707 | 0.450 |
| 10 | −0.00594 | −0.00775 | 0.453 | 0.199 |
| 20 | −0.00721 | −0.01832 | −0.018 | −0.022 |

Overlapping lookback windows help explain rank persistence. There is
little positive predictive IC at inception to decay. A predictive
half-life cannot be estimated reliably from this pattern.

## Does market state change the picture?

Each state uses the preceding 20 SPY returns through `t−1`. Up means
positive compounded return, down includes zero. High volatility starts
at 20% annualized sample standard deviation (252 sessions). The state
belongs to the decision date, before any of the measured returns. The
table compares five-session outcomes starting at the next close.

| Prior SPY state | Dates | Fixed 20d IC | SE | Rolling IC | SE | Fixed spread (bp) | Rolling spread (bp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Up, low | 594 | −0.00327 | 0.01785 | −0.01024 | 0.01895 | −1.73 | −6.09 |
| Up, high | 70 | +0.01506 | 0.05357 | +0.05013 | 0.04482 | +6.97 | +23.43 |
| Down, low | 194 | −0.01080 | 0.02249 | −0.01861 | 0.02504 | −15.99 | −10.68 |
| Down, high | 124 | −0.01229 | 0.04523 | −0.01083 | 0.04180 | −22.38 | −4.45 |

Only the smallest cell has positive means for both rules. Its 70
overlapping observations give imprecise estimates. The annual results
also vary. Fixed and rolling five-day ICs move from −0.03440 and
−0.03942 in 2021 to +0.01791 and +0.01399 in the matched part of 2024.
The year follows the first test session after each decision. These
comparisons leave the original trading schedule and parameters intact.

Overlapping outcomes can induce serial correlation. The standard errors
of the means use a heteroskedasticity and autocorrelation consistent
(HAC) estimator with 20 Bartlett-weighted lags. Excluded sessions
contribute zero centered residuals, preserving trading-day distances
in weekly, annual and market subsets. Divide the weighted sum of
residual cross-products by the squared count of valid observations
to estimate the variance of the mean.
The chart shows one standard error on either side. The estimates do
not adjust for searching across many horizons and states. IC information
ratios in the tables use the unannualized sample standard deviation.

## Recheck the signal diagnostics

After [running the study](#diagnose-the-frozen-momentum-signals),
recompute fixed 20-day IC, its standard error, the quintile spread and
strict monotonicity from the stock-level files.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_momentum_diagnostics")

def read(name):
    return read_csv_round_trip(root / f"{name}.csv")

dates = read("calendar").query("common").set_index("decision_date")
scores = read("scores").query("rule == 'fixed_20'")
panel = scores.merge(read("labels"), on=["decision_date", "symbol"], validate="one_to_one")
panel = panel.set_index("decision_date").loc[dates.index]
assert panel.groupby(level=0).size().eq(30).all()
ranks = panel.groupby(level=0)[["score", "d1_h5"]].rank(method="average")
ic = ranks.groupby(level=0).corr().xs("score", level=1)["d1_h5"]
groups = panel.groupby(["decision_date", "quantile"]).d1_h5.mean().unstack()
spread = groups[5] - groups[1]
strict = (np.diff(groups.to_numpy(), axis=1) > 0).all(axis=1)

row = read("results").query(
    "rule == 'fixed_20' and sample == 'common' and delay == 1 and horizon == 5"
).iloc[0]
assert len(ic) == ic.count() == 982 and strict.sum() == 14
# Bartlett weights from all zero-padded 21-session sums on the matched grid.
sums = np.convolve(ic - ic.mean(), np.ones(21), mode="full")
se = np.linalg.norm(sums) / (np.sqrt(21) * len(ic))
np.testing.assert_allclose(
    [ic.mean(), se, spread.mean(), strict.mean()],
    [row.mean_rank_ic, row.ic_hac_se, row.spread, row.strict_monotone_rate],
    rtol=0, atol=1e-12,
)
print(dates.assign(ic=ic).groupby(["trend", "volatility"]).ic.agg(["size", "mean"]))
```

## Diagnose the frozen momentum signals

[How well did the ranks predict returns?](#momentum-signal-diagnostics)
The [diagnostic protocol](../../configs/studies/djia_momentum_diagnostics.toml)
uses the [same four-year inputs](four-year.md#run-the-frozen-four-year-study).
From the repository root, choose a new or empty directory.

```bash
./.venv/bin/python scripts/study_momentum_diagnostics.py \
  --artifact-dir artifacts/djia_momentum_diagnostics
```

The [runner](../../scripts/study_momentum_diagnostics.py) accepts the prepared
CSVs offline or `--prices artifacts/multiyear_inputs/prices.parquet`.
The [lock](../../configs/studies/djia_momentum_diagnostics.lock.json) links to the
original study through its [reference](../../configs/studies/djia_gap_reference.json).
It also pins the fixed and rolling rankings from the 207 weekly decisions.
No prior results directory is required.

1. [Recover all 167 winners](../../src/alphaforge/research/breadth_targets.py) under
   the original net-return objective, execution limits and costs.
   [Check the ranks](../../src/alphaforge/research/momentum_panel.py) against the weekly
   records before building outcomes. Keep all three fixed lookbacks and
   the rolling winner. Each day uses the 30 eligible names at the decision close.
2. [Measure returns](../../src/alphaforge/research/momentum_diagnostics.py) over 1, 3,
   5, 10 and 20 sessions. For a score at close `t`, `delay=1` starts at
   `t+1` (`next_close`). The primary comparison uses five sessions and the
   fixed 20-day and rolling rules. `delay=0` measures the immediate response.
3. [Compute daily Spearman correlations and five equal groups](../../src/alphaforge/analytics/momentum_diagnostics.py).
   Compare stale scores with subsequent one-day returns and with refreshed
   scores of the same lookback. Split results by prior SPY trend and
   volatility. The original training diagnostics and portfolio rules stay frozen.

| Output | What to inspect |
| --- | --- |
| `report.txt`, `momentum_diagnostics.png` | Horizon, quintile, age, market and year comparisons. |
| `results.csv` | Filter by `rule`, `delay`, `horizon` and `sample`. Use `common` for 982 matched origins, `weekly` for the 203 scheduled origins within them, or `available` for the full history of each label. |
| `calendar.csv`, `decisions.csv`, `metadata.json` | Decision date, test date, eligibility of the date for each sample, SPY cutoff, training choices and hashes. |
| `scores.csv`, `labels.csv` | Join on `decision_date` and `symbol` after selecting a rule. Column `d1_h5` is the return from close `t+1` to `t+6`. Blank tail labels would extend past the final test close. |
| `daily.csv` | Per-date IC, group means, spreads, label bounds and rank persistence for one-day outcomes. |
| `decay.csv`, `regimes.csv`, `yearly.csv` | Age 0–20 on matched origins, plus four SPY states and test years at `delay=1`. |

Group returns are gross, overlapping observations. Multiply spreads by
10,000 for basis points. The [worked check](#recheck-the-signal-diagnostics)
rebuilds the five-day diagnostics from individual scores and outcomes.

---

Next question · [How much evidence survives serial dependence and multiple testing?](inference.md)
