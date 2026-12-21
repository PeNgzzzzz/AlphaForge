[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Portfolio

# Four-year return gap attribution

[Run this study](#attribute-the-four-year-return-gap) · [Data requirements](README.md#portfolio)

**The monthly budget helped both momentum portfolios, but helped fixed
20-day momentum more.** Without it, rolling beat fixed by **7.074 percentage
points**. With the original budget, rolling trailed by **17.529 points**.
The difference between those comparisons is **−24.603 points**.

- [Separate the monthly budget from the rolling rule](#separate-the-monthly-budget-from-the-rolling-rule)
- [Trace the gap across years and stocks](#trace-the-gap-across-years-and-stocks)
- [Check the return gap](#check-the-return-gap)

![Fixed and rolling momentum before and after the monthly turnover budget, with the five contributions to the rolling versus equal-weight gap](../../artifacts/showcase_return_gap.png)

[Reproduce the analysis](#attribute-the-four-year-return-gap)
using the [frozen study](four-year.md#four-year-validation). Each cell below starts
from cash on the same test calendar and maintains its own inventory and
pending trades. Training uses the original score weights and monthly budget
once. Every rolling counterfactual then uses those same 167 winners.
The daily turnover limit stays at 1.0 in both columns.

| Target portfolio | Monthly budget off | Original monthly budget | Change (pp) | Turnover off → original |
| --- | ---: | ---: | ---: | ---: |
| All eligible stocks, equal | +46.50% | +46.50% | 0.00 | 6.18 → 6.18 |
| Fixed 20 days, top two equal | +2.78% | +39.52% | +36.74 | 215.30 → 96.00 |
| Fixed 20 days, top two by score | +2.19% | +40.33% | +38.14 | 215.39 → 96.00 |
| Rolling, top two equal | +9.01% | +22.25% | +13.24 | 283.91 → 96.00 |
| Rolling, top two by score | +9.27% | +22.81% | +13.54 | 283.76 → 96.00 |

**Selection and concentration.** Holding the original budget and 20-day
lookback fixed, moving from the full pool to the two highest-ranked stocks
at equal weights cost **6.983 points**. Score weighting those same two
stocks added **0.816 points**. This leaves the fixed portfolio **6.166
points** behind the pool. Switching to rolling lookbacks then cost another
**17.529 points**, bringing the observed shortfall to **23.695 points**.

The first step changes both the identity and number of stocks held.
It cannot isolate a universal concentration penalty. The effective number
of holdings averages 30.00 for the pool, 2.27 for fixed score and 2.45 for
rolling score with the original budget. We compute `sum(w)² / sum(w²)`
from realized long weights after trades and before each daily return,
excluding days in cash. Old positions can remain while new targets enter.

## Separate the monthly budget from the rolling rule

To give the budget its own term, start with **fixed 20 days and no monthly
budget**. Compare every momentum portfolio with the equal-weight pool
under the same budget. The pool never reached the cap on this sample.
It is replayed under both settings so any effect on the pool is subtracted
from the budget effect on the selected portfolio.

| Component of rolling minus pool (pp) | Gross | Signed cost effect | Net |
| --- | ---: | ---: | ---: |
| Select the top two at equal weights | −38.164 | −5.554 | −43.719 |
| Weight those stocks by score | −0.602 | +0.015 | −0.587 |
| Add the budget to fixed 20 days | +35.235 | +2.905 | +38.140 |
| Switch to rolling with the budget off | +9.469 | −2.394 | +7.074 |
| Budget × rolling interaction | −26.827 | +2.224 | −24.603 |
| **Observed rolling minus pool** | **−20.890** | **−2.805** | **−23.695** |

The interaction can be checked in either direction. The rolling advantage
changed from +7.074 to −17.529 points. The budget benefit changed from
+38.140 points for fixed to +13.537 for rolling. Both differences give
−24.603 points. The first five rows sum to the observed gap. The comparison
at the original budget already includes the interaction. All differences
use unrounded values.

**Does the reversal depend on score weighting?** With both portfolios
targeting 50% in each of their two chosen stocks, rolling still went from
**+6.232** to **−17.263 points** relative to fixed. That accounts for
**−23.495 points** of the interaction. Allowing score weights changed
the interaction by a further **−1.108 points**. The reversal survives
holding target breadth and sizing constant.

The budget changed which stocks earned returns. Of the **+38.140 points**
on the fixed path, **+35.235** came from gross contributions and **+2.905**
from the cost difference. Each day we multiply the gross return and the
negative cost by that portfolio's prior net wealth relative to initial
capital. This accounts for different capital bases across paths. The
gross column includes the effect of previously paid costs on capital.
It is distinct from a separate zero-cost backtest.

## Trace the gap across years and stocks

| Year | Selection | Sizing | Budget | Rolling | Interaction | Gap (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | −22.086 | −0.106 | −1.064 | +0.389 | +7.236 | −15.631 |
| 2022 | −3.469 | −0.006 | +0.982 | +3.530 | +12.181 | +13.217 |
| 2023 | −8.441 | −0.494 | +14.776 | +5.429 | −21.903 | −10.634 |
| 2024 through Dec 26 | −9.722 | +0.019 | +23.446 | −2.273 | −22.118 | −10.648 |

Each row measures contributions in points of **initial OOS capital**.
These add across years without resetting wealth each January. The interaction
favored rolling in 2021 and 2022, then reversed in 2023 and 2024.

The largest negative contribution to the interaction came from CAT.
The budget increased its contribution to fixed by **9.121 points** and
reduced its contribution to rolling by **4.229 points**, a **−13.350**
point difference. WMT made the largest offsetting contribution at
**+5.925 points**. These are differences in portfolio contributions,
so they depend on how much each portfolio held and when.

In `symbol_effects.csv`, NKE contributed **+18.222 points** to the
fixed portfolio's budget effect across the full period. A single
trade sequence illustrates how that happened. On December 12, 2022,
the fixed 20-day portfolio exhausted its monthly budget. Both versions
of the December 15 decision targeted zero NKE. The version with the
budget off sold over three ledger dates. The other retained its position.

| Ledger date | NKE weight with budget off | With original budget |
| --- | ---: | ---: |
| Dec 19, 2022 | 33.9867% | 49.6241% |
| Dec 20, 2022 | 16.8042% | 48.8070% |
| Dec 21, 2022 | 0.0000% | 48.5048% |

On December 21 the adjusted NKE return was **+12.1791%**. The remaining
position contributed **+5.9074 points** of that day's gross portfolio
return. This single-day figure uses the previous close's wealth. The full
symbol attribution includes all dates and trading costs on the initial
capital basis. Individual examples illustrate path dependence and cannot
justify choosing a turnover limit on the same sample.

## Check the return gap

After [running the analysis](#attribute-the-four-year-return-gap),
this check rebuilds returns from the daily ledger, verifies both
interaction calculations and ties each effect to its annual and stock totals.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_return_gap")
daily = read_csv_round_trip(root / "oos_daily.csv")
effects = read_csv_round_trip(root / "effects.csv")
symbols = read_csv_round_trip(root / "symbol_effects.csv")
full = effects.loc[effects.period.eq("full")].set_index("effect")
returns = daily.pivot(index="date", columns=["portfolio", "budget"], values="net_return")
assert returns.shape == (1002, 10) and returns.notna().all().all()
net = ((1 + returns).prod() - 1).unstack("budget")
dynamic = net.loc["rolling_score"] - net.loc["fixed_score"]
equal = net.loc["rolling_equal"] - net.loc["fixed_equal"]
budget = net["monthly"] - net["off"]
budget -= budget["pool_equal"]
delta = full.net_contribution
gap = net.at["rolling_score", "monthly"] - net.at["pool_equal", "monthly"]
np.testing.assert_allclose(
    [delta.observed_gap, delta[full.component].sum(), delta.fixed_gap + dynamic.monthly],
    gap, rtol=0, atol=1e-12,
)
np.testing.assert_allclose(
    [dynamic.monthly - dynamic.off, budget.rolling_score - budget.fixed_score],
    delta.interaction, rtol=0, atol=1e-12,
)
for setting in ("off", "monthly"):
    selection = delta[f"selection_rolling_{setting}"] - delta[f"selection_fixed_{setting}"]
    sizing = delta[f"weighting_rolling_{setting}"] - delta[f"weighting_fixed_{setting}"]
    np.testing.assert_allclose(
        [selection, selection + sizing], [equal[setting], dynamic[setting]], rtol=0, atol=1e-12,
    )
for rows in [effects.loc[effects.period.ne("full")], symbols]:
    total = rows.groupby("effect").net_contribution.sum()
    np.testing.assert_allclose(total, delta.loc[total.index], rtol=0, atol=1e-12)
print(f"Rolling minus pool {100 * gap:+.3f} pp")
```

The [reference file](../../configs/studies/djia_gap_reference.json) was derived
from the earlier study before these new counterfactuals ran. It checks
the study lock and SHA-256 digests of two CSV projections. The first
contains each training cutoff, test start and end, and integer winner.
The second checks each original monthly path's dates, folds, gross
returns, turnover, costs, net returns and net NAV. Both use ISO dates,
column headers, LF line endings and no row index. Changes to those inputs
or outcomes halt the run. The diagnostic paths use the same sample as
the original study and provide no fresh out-of-sample evidence.

## Attribute the four-year return gap

**How much did changing the lookback help?** Rolling momentum beat fixed
20-day momentum by **7.07 percentage points** with the monthly turnover
budget off. With the original monthly budget it trailed by **17.53 points**.
The [ten paths and NKE example](#four-year-return-gap-attribution)
show how different holdings produced that reversal.

Use the [prepared inputs](four-year.md#run-the-frozen-four-year-study) and a new or
empty output directory. The original study output directory can stay in place.

```bash
./.venv/bin/python scripts/study_return_gap.py --artifact-dir artifacts/djia_return_gap
```

Alternatively pass `--prices artifacts/multiyear_inputs/prices.parquet`
to prepare and check the same locked slice. The [runner](../../scripts/study_return_gap.py)
trains once under the frozen rules. It checks the original lock, 167
decisions and three daily paths against the [saved hashes](../../configs/studies/djia_gap_reference.json).
Any mismatch stops publication. The alternative executions never feed
back into training.

The [replay](../../src/alphaforge/research/walk_forward_gap.py) crosses five portfolios
with two out-of-sample budget settings. `pool_equal` holds the eligible pool
at equal target weights. `fixed_equal` and `fixed_score` target the two
highest-ranked stocks using the fixed 20-day lookback. `rolling_equal` and
`rolling_score` use the original sequence of winning lookbacks. For each
pair, `equal` splits weight evenly between the two and `score` uses the
original score weights. `monthly` retains the 2.0 monthly turnover limit.
`off` removes only that limit. Both retain the 1.0 daily cap, costs,
weekly schedule, three-session execution and `next_close` timing.

| Output | What to check |
| --- | --- |
| `report.txt`, `return_gap.png`, `results.csv` | Net returns, turnover, effective number of holdings and budget effects. |
| `decisions.csv`, `metadata.json` | Training cutoffs, winners, fingerprints, baseline checks and out-of-sample overrides. |
| `effects.csv` | Select `period == "full"` and `component == True` for the five additive rows. Multiply decimal contributions by 100 for percentage points. |
| `symbol_effects.csv` | Sum one effect across symbols to recover its full-period value. |
| `oos_daily.csv`, `oos_positions.csv`, `oos_trades.csv` | Filter by **both** `portfolio` and `budget` to trace one continuous path. |

The [attribution](../../src/alphaforge/analytics/return_gap.py) uses each
portfolio's own prior net wealth. Calendar-year rows contribute to the
full gap in units of initial capital. Only rows marked `component` are
additive within a period. The remaining rows show conditional comparisons
and totals. The experiment diagnoses one historical sample.

---

Next question · [Can ranking beat random selection with the same number of holdings?](breadth.md)
