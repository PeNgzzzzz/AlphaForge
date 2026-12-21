[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Portfolio

# Selection and concentration risk

[Run this study](#test-selection-at-fixed-portfolio-sizes) · [Data requirements](README.md#portfolio)

**The fixed 20-day rule finished near the middle of the random two-stock
portfolios.** At equal weights it beat 52.3% of the weekly random draws.
Rolling selection beat 32.3%. At 5, 10, 15 and 20 stocks both rules
trailed the median random portfolio of the same size. The spread between
random outcomes shrank substantially with more holdings.

- [Does ranking beat random selection at the same size?](#does-ranking-beat-random-selection-at-the-same-size)
- [How much risk comes with a shorter list?](#how-much-risk-comes-with-a-shorter-list)
- [Control for repeated names and sizing](#control-for-repeated-names-and-sizing)
- [Recheck the breadth results](#recheck-the-breadth-results)

![Net momentum returns relative to random selections at six portfolio sizes, and median risk for those random selections](../../artifacts/showcase_breadth.png)

[Reproduce this study](#test-selection-at-fixed-portfolio-sizes)
with the same 1,002 historical test dates, 167 training choices and
monthly turnover budget as the [original validation](four-year.md#four-year-validation).
We specified the [grid and controls](../../configs/studies/djia_breadth.toml)
before computing these new paths. The earlier top-two returns were already
known. All comparisons use this one history from January 4, 2021 to
December 26, 2024.

## Does ranking beat random selection at the same size?

For each target size K, compare the top K momentum names at equal weights
with 2,048 portfolios drawn without replacement at every weekly decision.
Each portfolio starts in cash once. It carries its own positions, unfilled
slices and remaining turnover budget. The returns below include commission
and slippage.

| K | Fixed 20d | Rolling | Random median | Fixed percentile | Rolling percentile |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | +39.52% | +22.25% | +37.71% | 52.3% | 32.3% |
| 5 | +13.42% | +4.21% | +40.64% | 6.5% | 1.9% |
| 10 | +16.36% | +20.42% | +42.40% | 1.2% | 3.5% |
| 15 | +26.88% | +27.01% | +42.39% | 4.3% | 4.7% |
| 20 | +36.23% | +39.44% | +42.67% | 18.4% | 32.9% |
| 30 | +46.50% | +46.50% | +46.50% | 50.0% | 50.0% |

Percentiles count draws with lower returns plus half the ties within
`1e-12`. At 30 stocks every equal-weight path matches the eligible pool,
so the 50th percentile represents a complete tie. One stock would violate
the 60% target cap at full investment.

**Link to the earlier gap.** The rolling score portfolio trailed the
equal-weight pool by **23.695 percentage points**. Using the weekly
two-stock control, the following three differences add to the same gap.

| Step | Net contribution (pp) |
| --- | ---: |
| Full pool to median random pair, equal weights | −8.792 |
| Median random pair to rolling top two, equal weights | −15.454 |
| Rolling top two to the original score weights | +0.551 |
| **Rolling score minus pool** | **−23.695** |

The first difference includes the change in trading and holdings along
with concentration. The second measures the ranking outcome relative to
the specified selection policy. The last isolates sizing on the same
target names. This is an alternative decomposition of the [earlier
shortfall](return-gap.md#four-year-return-gap-attribution). Keep the two decompositions
separate.

## How much risk comes with a shorter list?

These are the weekly random portfolios alone. Each risk statistic is
the median across individually compounded books. Return endpoints use
linear empirical quantiles.

| K | Net return p05 | Net return p95 | Annualized volatility | Max drawdown | Effective stocks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | −10.06% | +114.56% | 19.41% | −28.52% | 2.73 |
| 5 | +11.50% | +79.02% | 15.88% | −23.86% | 7.12 |
| 10 | +23.11% | +63.62% | 14.70% | −22.50% | 13.98 |
| 15 | +27.19% | +59.26% | 14.47% | −22.14% | 17.42 |
| 20 | +31.36% | +54.57% | 14.27% | −21.97% | 22.00 |
| 30 | +46.50% | +46.50% | 14.07% | −21.41% | 30.00 |

Within a draw, smaller portfolios take the first K slots of the same
random order. Comparing **2 versus 20** stocks, the two-stock book had
higher volatility in **2,048 of 2,048** pairs and deeper drawdown in
**1,668**. Its 5th–95th percentile return range spanned **124.62 points**
versus **23.21** for 20 stocks. The chance to hold an unusually strong or
weak combination is visible at both ends.

Target size and actual concentration differ. A three-session rebalance
can leave old names alongside new ones, especially after a monthly budget
binds. Effective stocks use `sum(w)² / sum(w²)` after trades and before
daily returns, averaged over invested dates. The median two-stock random
book had 2.73 effective holdings, compared with 2.27 for fixed and 2.45 for
rolling momentum at equal weights. Median turnover was 96.00 for each
random size through 20 stocks and 6.18 for the full pool. Volatility uses
sample standard deviation times `sqrt(252)`. Drawdown includes opening
capital.

## Control for repeated names and sizing

A fresh random draw can replace more names than a momentum rule. The
**persistent** control randomly maps the 30 eligible slots once per draw
and uses that mapping on every ranked list. While the pool is unchanged
it preserves name overlap and the target weight changes under relabeling.
When membership changes, surviving stocks retain their slots and sorted
entrants fill the vacant slots in order. Realized trades can still differ
because prices drift and budgets bind.

For example, in draw 0 the first two fixed 20-day targets were GS and
DIS, then GS and WBA. The persistent control kept PG as a target
while HON gave way to TRV. The weekly control drew JPM and CRM,
then UNH and VZ. These decisions came from January 7 and 14, 2021 and
first affected the January 11 and 19 return ledgers, respectively.

Each cell below is equal-weight momentum minus the corresponding random
median in percentage points.

| K | Fixed weekly | Fixed persistent | Rolling weekly | Rolling persistent |
| ---: | ---: | ---: | ---: | ---: |
| 2 | +1.81 | +3.91 | −15.45 | −13.68 |
| 5 | −27.21 | −26.18 | −36.43 | −35.81 |
| 10 | −26.04 | −25.62 | −21.99 | −21.25 |
| 15 | −15.51 | −15.43 | −15.39 | −15.34 |
| 20 | −6.44 | −6.90 | −3.23 | −3.09 |
| 30 | +0.00 | +0.00 | +0.00 | +0.00 |

The direction also holds when we keep the original capped **score
weights** and assign each rank's weight to its randomly selected name.
Here all 30 eligible stocks can still receive different weights.

| K | Fixed weekly | Fixed persistent | Rolling weekly | Rolling persistent |
| ---: | ---: | ---: | ---: | ---: |
| 2 | +2.64 | +4.53 | −14.82 | −12.99 |
| 5 | −26.31 | −25.34 | −35.36 | −34.70 |
| 10 | −25.94 | −25.51 | −22.05 | −21.32 |
| 15 | −16.25 | −16.15 | −15.72 | −15.48 |
| 20 | −7.21 | −7.67 | −3.45 | −3.33 |
| 30 | −0.48 | −0.69 | −0.05 | −0.15 |

The result varies by year. The fixed pair lagged the weekly random median
in the first two years and led in the last two. Only 2022 favored the
rolling pair. These figures compare separately compounded **calendar-year**
returns of continuous equal-weight books. Each year's median can come
from different draws.

| Two-stock gap (pp) | Fixed 20d | Rolling |
| --- | ---: | ---: |
| 2021 | −22.37 | −14.59 |
| 2022 | −2.96 | +13.72 |
| 2023 | +13.46 | −7.96 |
| 2024 through Dec 26 | +16.90 | −6.96 |

The two controls share the same market path and use paired draws across
sizes. These percentiles describe the chosen randomization and execution
rules. They cannot establish persistent ranking skill, identify a causal
penalty for holding fewer names or select an optimal K on fresh data.

## Recheck the breadth results

After [running the study](#test-selection-at-fixed-portfolio-sizes),
use the following check to recompute the control medians, paired risk counts
and the two-stock gap from the unrounded data.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_breadth")
results = read_csv_round_trip(root / "results.csv")
draws = read_csv_round_trip(root / "draws.csv")
paths = read_csv_round_trip(root / "momentum.csv")
keys = ["rule", "weighting", "holdings", "control"]
groups = draws.groupby(keys)
assert len(groups) == 48 and groups.draw.nunique().eq(2048).all()
assert groups.size().eq(2048).all()
medians = groups.cumulative_return.median()
summary = results.set_index(keys).loc[medians.index]
np.testing.assert_allclose(summary.random_return_median, medians, rtol=0, atol=1e-12)
np.testing.assert_allclose(
    summary.ranking_gap + summary.random_gap_to_pool,
    summary.momentum_return - summary.pool_return, rtol=0, atol=1e-12,
)

weekly = draws.query("rule == 'fixed' and weighting == 'equal' and control == 'weekly'")
vol = weekly.pivot(index="draw", columns="holdings", values="annualized_volatility")
dd = weekly.pivot(index="draw", columns="holdings", values="max_drawdown")
print("Higher volatility / deeper drawdown", (vol[2] > vol[20]).sum(), (dd[2] < dd[20]).sum())
net = paths.set_index(["rule", "weighting", "holdings"]).cumulative_return
pool = net["fixed", "equal", 30]
median = medians["rolling", "equal", 2, "weekly"]
pair = net["rolling", "equal", 2]
score = net["rolling", "score", 2]
steps = np.array([median - pool, pair - median, score - pair])
np.testing.assert_allclose(steps.sum(), score - pool, rtol=0, atol=1e-12)
print("Contributions (pp)", (steps * 100).round(3), "Total", round(100 * steps.sum(), 3))
```

The [permutation code](../../src/alphaforge/portfolio/breadth.py) starts from
symbol-sorted eligible slots. Each draw sorts raw 64-bit priorities from
`PCG64([20261217, stream, draw])`, breaking ties by slot order. Stream 0
draws 207 weekly permutations. Stream 1 draws one persistent permutation.
SHA-256 covers the resulting zero-based slot indices in draw, event,
slot order as little-endian unsigned 16-bit integers. The runner checks both
hashes and the [original references](../../configs/studies/djia_gap_reference.json).

There are 24 ranked portfolios, 48 control comparisons and 98,304
draw-level rows. Some paths coincide by construction. The saved target
and daily ledgers cover all ranked portfolios and draw 0 of each control.
For a random portfolio, `lookback` and `rank` identify the source of the
target weights. The random name need not have that momentum rank.

## Test selection at fixed portfolio sizes

[Compare momentum with random stocks](#selection-and-concentration-risk)
at **2, 5, 10, 15, 20 and 30 names**. The [protocol](../../configs/studies/djia_breadth.toml)
and [lock](../../configs/studies/djia_breadth.lock.json) fix the sizes, two random
controls, seed and permutations. They also link back to the earlier
[study and inputs](four-year.md#run-the-frozen-four-year-study). This is a diagnostic
on that same sample. The original top-two strategy stays frozen.

Run from the repository root with the prepared price and benchmark CSVs.
Use a new or empty directory. No earlier results directory is required.

```bash
./.venv/bin/python scripts/study_breadth.py --artifact-dir artifacts/djia_breadth
```

Alternatively add `--prices artifacts/multiyear_inputs/prices.parquet` to
verify the original price slice. The [runner](../../scripts/study_breadth.py)
accepts no overrides for the seed, number of draws or portfolio sizes.

1. [Train once](../../src/alphaforge/research/breadth_targets.py) under the original
   score weights, monthly budget and top-two rule. Reuse the same 167 winners
   and the fixed 20-day reference. Change only the out-of-sample targets.
2. For each size, compare equal-weight momentum with random names at the
   same weights. Repeat with the original capped score formula, keeping
   the exact vector of rank weights when randomizing the names.
3. [Draw without replacement](../../src/alphaforge/portfolio/breadth.py) from
   the lagged decision-date pool. `weekly` redraws on every scheduled
   decision. `persistent` applies one random mapping to membership slots
   throughout each draw, retaining target overlap while members stay the same.
4. [Replay each book](../../src/alphaforge/backtest/breadth.py) from cash with
   `next_close`, weekly trading, three-session plans, the original daily
   and monthly turnover limits and 3 bp per unit of realized turnover.
   The [workflow](../../src/alphaforge/research/walk_forward_breadth.py) checks five
   original paths and two random examples against the regular daily engine.
5. [Compare compounded net returns](../../src/alphaforge/analytics/breadth.py),
   volatility, drawdown and realized concentration. The random distributions
   describe alternative portfolios on one price history.

| Output | What to inspect |
| --- | --- |
| `report.txt`, `breadth.png` | Matched return gaps, empirical ranks and risk across sizes. |
| `results.csv`, `yearly.csv` | Full-period statistics and calendar-year returns. Multiply `ranking_gap` and `random_gap_to_pool` by 100 for percentage points. |
| `momentum.csv`, `draws.csv` | All 24 ranked books and 2,048 draws in each of 48 comparisons. Pair controls by `draw` within one policy. |
| `targets.csv`, `oos_daily.csv` | All ranked books (`draw = -1`) and the preselected first draw (`draw = 0`) of each control. Filter by `rule`, `weighting`, `holdings` and `control`. |
| `decisions.csv`, `metadata.json` | Training cutoffs, winners, protocol and input hashes, permutation checks and engine comparisons. |

The [worked check](#recheck-the-breadth-results) reconstructs
the two-stock gap and checks paired risks from the exported tables.

---

Next question · [Does momentum sort future returns across horizons and market conditions?](diagnostics.md)
