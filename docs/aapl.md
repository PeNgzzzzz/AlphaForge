[AlphaForge](../README.md) / [Documentation](README.md)

# AAPL across two test windows

AAPL's February 27 decision led to three buys. The last buy cost
**0.4761 bp** on the March 4 return row, the first day of the next window.
[Run the example](../README.md#quick-start) or follow the ledger below.

[Trade](#tracing-a-trade-across-folds) · [SPY comparison](#walk-forward-performance-against-spy) · [Fold table](#reading-the-fold-table) · [Stability](#parameter-stability-across-test-windows) · [Attribution](#symbol-contributions-across-test-windows) · [Fees](#cost-sensitivity-on-the-fixed-path)

## Tracing a trade across folds

Run the two [Quick Start commands](../README.md#quick-start), then open
`artifacts/aapl_walk/index.html#cross-fold-trades`. The example rebalances
weekly, spreads trades over three periods and applies a monthly turnover
budget. Its 60 test dates produce 240 position rows and 63 weight changes.
Five trades cross a fold boundary. The table includes the ten earlier
trades from those same decisions for context.

In `oos_trades.csv`, filter for `symbol = AAPL` and `decision_date = 2026-02-27`.
Fold 3 set a target weight of 48.4851%. Each day's price movement changes
how much of the target remains to be bought.

| Return date | Decision fold | Return fold | Starting weight | Weight change (pp) | Trading cost (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026-03-02 | 3 | 3 | 0.7706% | +15.9048 | 0.4771 |
| 2026-03-03 | 3 | 3 | 16.5297% | +15.9777 | 0.4793 |
| 2026-03-04 | 3 | 4 | 32.6145% | +15.8706 | 0.4761 |

**Which fold pays?** The March 4 row covers the March 3 close through the
March 4 close, the first return interval of fold 4. The original decision
stays in fold 3. Under the [example fees](../configs/alpha_vantage_us_equities_example.toml),
the last buy costs `0.158706 × (1 bp commission + 2 bp slippage) = 0.4761 bp`.
The other trades that day are an MSFT sale and an XOM purchase. Summing
all three unrounded fees gives **0.9957 bp** in `oos_daily.csv`.
Fold 4 spans March 4–11 and records **3.9982 bp** in `results.csv`.
Net returns already include these fees.

To check the figures from the repository root, run this in the project
Python environment.

```python
from pathlib import Path
from alphaforge.common.csv_io import read_csv_round_trip

run = Path("artifacts/aapl_walk")
trades = read_csv_round_trip(run / "oos_trades.csv")
daily = read_csv_round_trip(run / "oos_daily.csv").set_index("date")
folds = read_csv_round_trip(run / "results.csv").set_index("fold_index")
day = trades.loc[trades.date == "2026-03-04"]
last_buy = day.loc[day.symbol == "AAPL"].iloc[0]
assert last_buy.decision_date == "2026-02-27"
assert (last_buy.decision_fold_index, last_buy.fold_index) == (3, 4)
assert abs(day.trading_cost.sum() - daily.loc["2026-03-04", "trading_cost"]) < 1e-12
fees = daily.loc[daily.fold_index == 4, "transaction_cost"].sum()
assert abs(fees - folds.loc[4, "test_transaction_cost"]) < 1e-12
print([round(float(cost) * 10_000, 4) for cost in (last_buy.trading_cost, day.trading_cost.sum(), fees)])
# [0.4761, 0.9957, 3.9982]
```

The second command prints the [replay checks](reproducibility.md#verify-a-saved-experiment).
Check the summary and all eight tables, including the decision fields in
`oos_trades.csv`. To keep a copy, append `--artifact-dir artifacts/aapl_replay`
to that command. Choose a new or empty directory for each saved verification.
It contains `report.txt`, `verification.json` and the replayed CSV files.

Across ten folds, net NAV ends at **0.989417** from 1.0,
turnover sums to **600%** and costs sum to **18 bp**. The three switches all
fall on days with zero turnover.

| Decision close | First test date marked on the chart | Lookback | Fold |
| --- | --- | ---: | ---: |
| 2026-02-23 | 2026-02-24 | 5 → 20 | 3 |
| 2026-03-27 | 2026-03-30 | 20 → 10 | 7 |
| 2026-04-15 | 2026-04-16 | 10 → 5 | 9 |

## Walk-forward performance against SPY

The [benchmark example](walk-forward.md#compare-walk-forward-results-with-a-benchmark)
uses the same ten test folds. The strategy and SPY both start at 1.0 before
the February 5, 2026 return and end on May 1. SPY falls 1.25% on the first
test date while the portfolio is still in cash. That first return is included.

| Metric | 60 test days |
| --- | ---: |
| Ending strategy net NAV | 0.989417 |
| Ending SPY NAV | 1.050219 |
| Strategy net return | −1.06% |
| SPY return | +5.02% |
| Cumulative excess return | −5.79% |
| Maximum relative drawdown | −11.55% |
| Paired daily returns | 60 |
| Annualized tracking error | 21.25% |
| Annualized information ratio | −1.15 |

![Net NAV versus SPY, cumulative excess return, relative drawdown, turnover and costs across 60 test days](../artifacts/showcase_walk_forward_spy.png)

The net NAV ratio ended at `0.989417 / 1.050219 ≈ 0.942105`. Its highest
value was 1.054347 on March 30 in fold 7. It fell to 0.932559 on April 30
in fold 10, a decline of 11.55%. The worst drawdown measured within a single
fold was 6.39% in fold 8. Resetting the peak at each split would hide part
of the decline.

The mean daily net return minus SPY was **−9.71 bp**, with a sample standard
deviation of **1.3384%**. Across all 60 paired returns, the annualized
information ratio was **−1.15**. Averaging the ten six-day ratios would
give **+0.34**. Each fold divides by a different estimate of volatility,
so averaging ratios can reverse the conclusion. These short windows are
useful for checking the calculation and give little evidence of persistence.

Run the [SPY commands](walk-forward.md#compare-walk-forward-results-with-a-benchmark)
from the repository root, then check the NAV ratio and the daily return spread.

```python
import json
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
daily = read_csv_round_trip(root / "oos_daily.csv")
ratio = daily["net_nav"] / daily["benchmark_nav"]
drawdown = ratio / ratio.cummax().clip(lower=1.0) - 1.0
np.testing.assert_allclose(daily["excess_cumulative_return"], ratio - 1.0, atol=1e-12)
np.testing.assert_allclose(daily["relative_drawdown"], drawdown, atol=1e-12)

summary = json.loads((root / "metadata.json").read_text())["overall_summary"]
active = daily["net_return"] - daily["benchmark_return"]
assert np.isfinite(active).all() and len(active) == summary["active_observations"] == 60
sigma = active.std(ddof=1)
np.testing.assert_allclose(summary["tracking_error"], sigma * np.sqrt(252))
np.testing.assert_allclose(summary["information_ratio"], active.mean() / sigma * np.sqrt(252))
folds = read_csv_round_trip(root / "results.csv")
print(round(summary["information_ratio"], 2), round(folds["test_information_ratio"].mean(), 2))
# -1.15 0.34
```

### Reading the fold table

The [Performance by fold table](walk-forward.md#compare-performance-by-fold) in
`artifacts/example_walk_forward_spy/index.html` shows where the strategy lost
ground. These three consecutive windows each contain six trading days in 2026.

| Fold | Test dates | Lookback | Net return | SPY | Excess | Turnover | Cost (bp) | Ann. TE | Ann. IR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | Mar 30 – Apr 7 | 10 | −0.68% | +3.96% | −4.47% | 96.84% | 2.91 | 25.99% | −7.39 |
| 8 | Apr 8 – Apr 15 | 10 | +0.62% | +6.18% | −5.24% | 103.16% | 3.09 | 26.11% | −8.67 |
| 9 | Apr 16 – Apr 23 | 5 | +1.48% | +1.22% | +0.26% | 0.00% | 0.00 | 15.16% | 0.85 |

Fold 8 had the lowest cumulative excess return of all ten windows. The
portfolio gained 0.62% after costs, while SPY gained 6.18%. Comparing their
growth factors gives `1.006182 / 1.061770 − 1 ≈ −5.24%`. Fold 8 retained the
previous lookback and traded over 100% of portfolio value. Fold 9 changed
the lookback and recorded no trades. The diamond tracks the training
decision. Check executed weights before attributing costs to a switch.

To verify the rows, group the saved daily returns and charges by window.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
daily = read_csv_round_trip(root / "oos_daily.csv")
folds = read_csv_round_trip(root / "results.csv").set_index("fold_index")
growth = (1 + daily[["net_return", "benchmark_return"]]).groupby(daily["fold_index"]).prod()
excess = growth["net_return"] / growth["benchmark_return"] - 1
charges = daily.groupby("fold_index")[["turnover", "transaction_cost"]].sum()
assert excess.index.equals(folds.index) and excess.idxmin() == 8
np.testing.assert_allclose(excess, folds["test_excess_cumulative_return"], atol=1e-12)
np.testing.assert_allclose(charges["turnover"], folds["test_total_turnover"], atol=1e-12)
np.testing.assert_allclose(charges["transaction_cost"], folds["test_transaction_cost"], atol=1e-12)
```

### Parameter stability across test windows

The [parameter stability tables](walk-forward.md#check-parameter-stability) show
how often each lookback won the 40-day training window and what it earned
when held fixed for all ten 6-day test windows. The three rows use the same
60 test dates and execution settings as the switching portfolio.

| lookback | Selected | Scored | Avg. rank | Train (bp/day) | Test (bp/day) | Gap (bp/day) | Fixed return |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 4/10 (40.0%) | 10/10 | 1.80 | +9.66 | +0.54 | −9.12 | +0.29% |
| 10 | 2/10 (20.0%) | 10/10 | 2.40 | +3.13 | −3.25 | −6.38 | −1.94% |
| 20 | 4/10 (40.0%) | 10/10 | 1.80 | +11.23 | +1.02 | −10.21 | +0.60% |

The winners averaged **+13.92 bp/day** in training. The portfolio that
followed those decisions earned **−1.75 bp/day** on average in testing.
The gap averaged **−15.66 bp/day** before display rounding. The test rate
fell below the training rate in six windows. Adjacent training samples
share 34 days, so the ten comparisons provide limited independent evidence.
Picking a new lookback from these results would require a fresh holdout.

**Fold 3 explains why the two paths can differ.** On February 23 the
training winner changed from 5 to 20. On February 24 the switching
portfolio still held 48.34% in MSFT, with a target of zero. It made no
trades until March 2. Over the six days ending March 3, it turned over
64.91% and earned **+1.99%**. The portfolio that had used 20 throughout
started the window with no MSFT, turned over 3.30% and earned **−0.07%**.
To reproduce the switching portfolio's **−1.06%** total, compound its own
returns in the bottom row of the matrix. The check marks identify training
decisions.

To check the inherited weights, run a single candidate in a separate
directory. Compare `starting_weight` and `delayed_target_weight` for MSFT
on 2026-02-24 in the two `oos_positions.csv` files.

```bash
./.venv/bin/alphaforge walk-forward-signal \
  --config configs/alpha_vantage_us_equities_example.toml \
  --parameter lookback --values 20 --train-periods 40 --test-periods 6 \
  --selection-metric cumulative_return --artifact-dir artifacts/example_walk_forward_spy_fixed20
```

The following check uses the two new CSVs and the original fold results.
It converts each window to an equivalent geometric daily rate before
averaging the gaps, and compounds only non-overlapping test windows.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
rows = read_csv_round_trip(root / "candidate_folds.csv", keep_default_na=False, na_values=[""])
summary = read_csv_round_trip(root / "parameter_stability.csv").set_index("parameter_value")
folds = read_csv_round_trip(root / "results.csv").set_index("fold_index")
by_value = rows["parameter_value"]
train = (1 + rows["train_cumulative_return"]) ** (1 / 40) - 1
fixed = (1 + rows["fixed_test_cumulative_return"]) ** (1 / 6) - 1
frequency = rows["selected"].groupby(by_value).mean()
gap = (fixed - train).groupby(by_value).mean()
growth = (1 + rows["fixed_test_cumulative_return"]).groupby(by_value).prod()
np.testing.assert_allclose(frequency, summary["selection_frequency"])
np.testing.assert_allclose(gap, summary["mean_daily_return_gap"], atol=1e-12)
np.testing.assert_allclose(growth - 1, summary["fixed_oos_cumulative_return"], atol=1e-12)

winners = rows.loc[rows["selected"]].set_index("fold_index")
assert winners.index.equals(folds.index)
np.testing.assert_array_equal(winners["parameter_value"], folds["selected_parameter_value"])
realized = (1 + folds["test_cumulative_return"]) ** (1 / 6) - 1
diff = realized - winners["train_daily_return"]
np.testing.assert_allclose(diff, winners["realized_daily_return_gap"], atol=1e-12)
print(round(diff.mean() * 10_000, 2), int((diff < 0).sum()))
# -15.66 6
```

### Symbol contributions across test windows

The [symbol tables](walk-forward.md#trace-returns-to-symbols) explain the portfolio's
**−1.06% net return** over the same 60 test days. The numbers below are
basis points of starting portfolio value. The sample held long positions
and paid no borrow fees. Each cell is rounded after aggregation.

| Symbol | Gross (bp) | Trading (bp) | Borrow (bp) | Net (bp) |
| --- | ---: | ---: | ---: | ---: |
| NVDA | +177.39 | 1.43 | 0.00 | +175.96 |
| AAPL | +125.87 | 7.30 | 0.00 | +118.58 |
| XOM | +68.17 | 3.06 | 0.00 | +65.11 |
| MSFT | −459.82 | 5.67 | 0.00 | −465.49 |
| **Portfolio** | **−88.38** | **17.45** | **0.00** | **−105.83** |

MSFT contributed the largest loss over all ten windows. In fold 8 it
contributed zero. Select **8** in the performance table to see AAPL
(+246.54 bp), NVDA (+194.12 bp) and XOM (−378.84 bp) combine for **+61.82 bp**
of that window's starting NAV. To include this window in the all-days
total, multiply by its opening NAV ratio of 0.960285.

The daily trading fee rates sum to **18.00 bp**. Their value against initial
capital is **17.45 bp** because the portfolio's value changed between trades.
Gross contribution uses the same realized capital base. The zero-fee
scenario below compounds on its own capital base.

After running the [SPY example](walk-forward.md#compare-walk-forward-results-with-a-benchmark),
use the prior close's NAV to check both the window totals and the full period.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
rows = read_csv_round_trip(
    root / "oos_attribution.csv", dtype={"symbol": "string"}, keep_default_na=False,
)
daily = read_csv_round_trip(root / "oos_daily.csv")
folds = read_csv_round_trip(root / "results.csv").set_index("fold_index")
net = rows.groupby("fold_index")["net_return_contribution"].sum()
np.testing.assert_allclose(net, folds["test_cumulative_return"], atol=1e-12)

prior_nav = daily["net_nav"].shift(fill_value=1.0)  # SPY example starts at 1.
opening = prior_nav.groupby(daily["fold_index"]).first()
np.testing.assert_allclose(rows["fold_start_growth"], rows["fold_index"].map(opening))
linked = rows["net_return_contribution"] * rows["fold_start_growth"]
by_symbol = linked.groupby(rows["symbol"]).sum()
np.testing.assert_allclose(by_symbol.sum(), daily["net_nav"].iloc[-1] - 1, atol=1e-12)
fees = rows["trading_cost_contribution"] * rows["fold_start_growth"]
np.testing.assert_allclose(fees.sum(), (daily["trading_cost"] * prior_nav).sum(), atol=1e-12)
print(round(daily["trading_cost"].sum() * 10_000, 2), round(fees.sum() * 10_000, 2))
# 18.0 17.45
```

### Cost sensitivity on the fixed path

The [cost table](walk-forward.md#stress-trading-and-borrow-costs) reprices the
same 60 test days across ten windows. The strategy lost **0.88% even with
all fees removed**. Fees explain part of the loss. The remaining loss
comes from the returns on the positions held.

| Scenario | Net return | Change (bp) | Sharpe (ann.) | Max drawdown | Cost (bp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | −1.06% | 0.00 | −0.14 | −7.60% | 18.00 |
| No costs | −0.88% | +17.84 | −0.10 | −7.48% | 0.00 |
| Half costs | −0.97% | +8.92 | −0.12 | −7.54% | 9.00 |
| Double costs | −1.24% | −17.81 | −0.18 | −7.72% | 36.00 |
| Commission +1 bp | −1.12% | −5.94 | −0.16 | −7.64% | 24.00 |
| Slippage +5 bp | −1.36% | −29.67 | −0.21 | −7.80% | 48.00 |
| Borrow +100 bp/yr | −1.06% | 0.00 | −0.14 | −7.60% | 18.00 |
| Combined increases | −1.41% | −35.59 | −0.22 | −7.84% | 54.00 |

Executed turnover summed to 600%. Adding 6 bp per unit traded increased
the fee sum by 36 bp. The annual borrow increase had no effect because
the portfolio held no shorts. The combined scenario reduced compounded
return by 35.59 bp. Changes use unrounded returns.

Three numbers describe the baseline fees. **18.00 bp** sums daily fee
rates. **17.45 bp** measures fees paid as a fraction of starting NAV.
**17.84 bp** measures the return recovered by removing fees and letting
each saving earn subsequent returns. The drawdowns here use the strategy's
own NAV. The relative drawdown above uses the strategy-to-SPY NAV ratio.

To reproduce the comparison, run the [SPY example](walk-forward.md#compare-walk-forward-results-with-a-benchmark)
and check the daily ledger against the exported scenarios.

```python
from pathlib import Path

import numpy as np

from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/example_walk_forward_spy")
daily = read_csv_round_trip(root / "oos_daily.csv")
costs = read_csv_round_trip(root / "oos_cost_sensitivity.csv").set_index("scenario")
baseline = (1 + daily["net_return"]).prod() - 1
for name, row in costs.iterrows():
    fees = row["cost_multiplier"] * daily["transaction_cost"]
    fees += daily["turnover"] * (row["commission_add_bps"] + row["slippage_add_bps"]) / 10_000
    fees += daily["short_exposure"] * row["annual_borrow_add_bps"] / 10_000 / 252
    net = daily["gross_return"] - fees
    nav = (1 + net).cumprod()
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    expected = [
        fees.sum(), nav.iloc[-1] - 1, nav.iloc[-1] - 1 - baseline,
        net.mean() / net.std(ddof=1) * np.sqrt(252), drawdown.min(),
    ]
    fields = ["total_transaction_cost", "cumulative_return", "return_delta", "sharpe_ratio", "max_drawdown"]
    np.testing.assert_allclose(row[fields].astype(float), expected, atol=1e-12, err_msg=name)
```
