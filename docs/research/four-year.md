[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Portfolio

# Four-year validation

[Run this study](#run-the-frozen-four-year-study) · [Data requirements](README.md#portfolio)

**Rolling selection trailed both preselected baselines.** Over 1,002 test
sessions from January 4, 2021 through December 26, 2024, its compounded
net return fell **23.70 percentage points** short of equal weights and
**17.53 points** short of fixed 20-day momentum. Its maximum drawdown was
10.65 points shallower than fixed 20-day momentum. Equal weights had the
smallest drawdown of all five portfolios.

- [Rules fixed before the first run](#rules-fixed-before-the-first-run)
- [Historical membership and price basis](#historical-membership-and-price-basis)
- [Reconcile the five paths](#reconcile-the-five-paths)

![Cumulative net return and drawdown of rolling selection, equal weights and fixed 20-day momentum on historical Dow members](../../artifacts/showcase_multiyear.png)

| Portfolio | Net return | Annualized | Sharpe | Max drawdown | Turnover | Cost (bp) | Days limited by monthly budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Walk-forward | +22.81% | +5.30% | 0.35 | −25.31% | 96.00 | 288.00 | 459 |
| Same-pool equal weight | +46.50% | +10.08% | 0.75 | −21.41% | 6.18 | 18.53 | 0 |
| Fixed 5 days | +1.10% | +0.28% | 0.12 | −30.41% | 96.00 | 288.00 | 488 |
| Fixed 10 days | +11.15% | +2.69% | 0.23 | −26.81% | 96.00 | 288.00 | 474 |
| Fixed 20 days | +40.33% | +8.90% | 0.50 | −35.96% | 96.00 | 288.00 | 445 |

SPY returned **+70.34%** on the same dates, including the first return
from the last training close. SPY is an external total-return reference
with no simulated trading charges. Annualization uses 252 sessions and
Sharpe uses the sample standard deviation and a zero risk-free rate.
Spreads use unrounded cumulative returns.

| Calendar year | Sessions | Walk-forward | Equal weight | Fixed 5 | Fixed 10 | Fixed 20 | SPY |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2021 | 252 | +1.85% | +17.48% | +1.30% | +10.65% | −5.78% | +28.74% |
| 2022 | 251 | +5.29% | −6.67% | +20.09% | −3.30% | −10.96% | −18.17% |
| 2023 | 250 | +7.04% | +16.59% | +7.92% | +8.36% | +28.64% | +26.19% |
| 2024 through Dec 26 | 249 | +6.99% | +14.61% | −23.00% | −4.13% | +30.03% | +28.14% |

The rolling portfolio led fixed 20 days at the end of 2022, with wealth
of 1.0723 against 0.8389 per initial unit. Fixed 20 gained more than 28%
in each of the next two calendar slices, reversing the ranking. Each year
compounds its own daily net returns while the underlying simulation keeps
positions, pending trades and execution limits across year-end.

## Rules fixed before the first run

The [study file](../../configs/studies/djia_walk_forward.toml) and [input lock](../../configs/studies/djia_walk_forward.lock.json)
were recorded locally before computing these results. The evaluation dates
precede the 2026 timing example and share no sessions with it. This is
retrospective rolling validation. The lock detects changes against the
saved reference and provides no independent timestamp or proof of authorship.

* **Training.** The first 40 sessions run from November 4 through December
  31, 2020. Rank the trailing 40 net returns of each fixed candidate's
  continuous training simulation by compound growth. Break ties in the order
  5, 10, 20. The first window includes signal warm-up. Each step advances
  six sessions, leaving 34 in common with the preceding training window.
  There are 167 non-overlapping six-session tests. December 27, 30 and 31,
  2024 cannot fill another window and are excluded from all returns.
* **Targets.** Rank eligible stocks by trailing total return and take two.
  Subtract the smaller selected score, add one to each, normalize and cap
  each target at 60%. The fixed portfolios keep this construction and
  use one lookback throughout. The primary fixed reference is 20 days.
  Equal weight gives every eligible stock a target of 1/30, independent
  of its score. It measures a broader, less concentrated alternative to
  stock selection. It does not replicate the price-weighted DJIA.
* **Execution.** Five independent books start OOS in cash. With
  `signal_delay = 1` and `next_close`, a decision at close `t` can first earn
  the return from `t+1` to `t+2`. Ledger dates mark the end of that interval.
  Start a plan on the first session of each week and trade toward its
  target over three sessions. Cap total absolute weight changes at 1.0
  per day and 2.0 per month. Charge 1 bp commission and 2 bp slippage per
  unit of actual turnover. Mark outstanding holdings at the final close.
  There is no forced exit or transfer from a training portfolio.

The 5-, 10- and 20-day lookbacks won 44, 49 and 74 folds. Of 38 changes,
28 had zero turnover on the new fold's first date. All four momentum
portfolios exhausted the budget in all 48 months. Their cost sums therefore
match at `48 × 2 × 3 = 288` bp. The dates, holdings and realized returns
still differ. The sum of daily charges measures fees and slippage before
compounding. It cannot be subtracted directly from cumulative gross return.

## Historical membership and price basis

The [membership table](../../data/raw/djia_memberships_2020_2024.csv) starts with
the 30 names in the [October 2020 DIA holdings filed with the SEC](https://www.sec.gov/Archives/edgar/data/1041130/000119312520321524/d41971dn30d.htm).
It records three subsequent entrants as initially ineligible. S&P Dow Jones
Indices announced two sets of changes effective before the market opened.

| Effective date | Added | Removed | First eligible decision after the one-session lag |
| --- | --- | --- | --- |
| [February 26, 2024](https://press.spglobal.com/2024-02-20-Amazon-com-Set-to-Join-Dow-Jones-Industrial-Average-Uber-to-Join-Dow-Jones-Transportation-Average) | AMZN | WBA | February 27 |
| [November 8, 2024](https://press.spglobal.com/2024-11-01-NVIDIA-and-Sherwin-Williams-Set-to-Join-Dow-Jones-Industrial-Average-Vistra-to-Join-Dow-Jones-Utility-Average) | NVDA, SHW | INTC, DOW | November 11 |

Every session after the first has 30 eligible stocks. The first has no
prior session to filter on. Pre-entry prices can warm up momentum and
post-removal prices mark any residual holdings. For example, the equal-weight
plan based on February 29 adds 1.1111 percentage points of AMZN on the
March 4 ledger date. The March 6 row reaches 3.3333% AMZN and zero WBA.
Eligibility changes, decisions and executions have separate dates.

The [price release](https://github.com/Johnbrick123/sp500-data) supplies
adjusted closes for the 33 stocks and SPY. This slice labels WBA as Tiingo
and the other names as Yahoo. The [preparation step](../../src/alphaforge/data/total_return_panel.py)
sets each series to 100 on November 4, 2020 and rounds indexed OHLC to
six decimals. The original open, high and low retain their ratios to close.
Volume stays in source units and never sets a liquidity limit here. SPY
also needs November 3 to compute the first input return.

These levels already reflect splits and distributions. A check against
the unrounded source found three differences above `1e-10` from the simple
cash-dividend return formula. MRK on June 3, 2021, IBM on November 4, 2021
and MMM on April 1, 2024 coincide with [spin-offs recorded by the source](https://github.com/Johnbrick123/sp500-data/blob/main/spinoffs.csv).
The engine uses the supplied adjustment once. These indexed prices cannot
serve as actual fill prices.

**Limits.** The script requires complete quotes for every name across the
entire panel. A missing quote or a source flag for a carried quote stops
preparation. No member requires a delisting payoff in this interval.
Index removal alone does not
imply delisting. Public historical membership and a later adjusted-price
snapshot cannot rule out revisions or survivorship bias. The 167 tests
share training observations and execution state, so they cannot be
treated as 167 independent experiments. A new rule chosen after seeing
these results would need a fresh evaluation period.

## Reconcile the five paths

[Run the study](#run-the-frozen-four-year-study) and check the
saved ledgers. This example uses the original output directory.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/djia_multiyear")
daily = read_csv_round_trip(root / "oos_daily.csv")
results = read_csv_round_trip(root / "results.csv").set_index("portfolio")
paths = daily.pivot(index="date", columns="portfolio", values="net_return")
assert paths.shape == (1002, 5) and paths.notna().all().all()
net = (1 + paths).prod() - 1
np.testing.assert_allclose(net, results.loc[net.index, "cumulative_return"], atol=1e-12, rtol=0)
monthly = daily.groupby(["portfolio", "turnover_budget_period"]).turnover.sum()
assert len(monthly) == 5 * 48
np.testing.assert_allclose(monthly.drop("equal_weight"), 2.0, atol=1e-12, rtol=0)
np.testing.assert_allclose(daily.transaction_cost, daily.turnover * 0.0003, atol=1e-12, rtol=0)
for baseline in ["equal_weight", "fixed_20"]:
    print(baseline, round(100 * (net.walk_forward - net[baseline]), 2), "pp")
```

On CPython 3.14.4 with NumPy 2.4.4 and PyArrow 24.0.0, the original
Parquet snapshot and the prepared inputs produced identical CSVs under
pandas 3.0.2. The SHA-256 of `results.csv` was
`abc14c5e9edfcf14f310663d164c4a1f3c5809d83bc316c48fbd6d96ea8870e3`.
The same local run under pandas 2.3.3 matched all eight tables byte for
byte. With pandas 3.1.2 only the mean IC columns in the training and fold
tables differed, by at most `1.39e-16`. All training choices, returns,
positions and trades matched exactly.

## Run the frozen four-year study

The [protocol](../../configs/studies/djia_walk_forward.toml) fixes the universe
rules, windows, score, candidate order, costs and primary comparisons.
The [lock](../../configs/studies/djia_walk_forward.lock.json) records the SHA-256
of that file, the [membership history](../../data/raw/djia_memberships_2020_2024.csv),
both prepared inputs and the original upstream snapshot. The [runner](../../scripts/study_multiyear.py)
checks the protocol and inputs before computing any portfolio results.

After [installation](../../README.md#installation), use a local copy of
[`prices.parquet` from sp500-data](https://github.com/Johnbrick123/sp500-data/releases/tag/data).
The large price files stay outside Git. From the repository root, download
only if you do not already have the snapshot.

```bash
mkdir -p artifacts/multiyear_inputs
snapshot=artifacts/multiyear_inputs/prices.parquet
test -f "$snapshot" || curl -fL --retry 2 \
  https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet \
  -o "$snapshot"
./.venv/bin/python scripts/study_multiyear.py --prices "$snapshot" --prepare-only
./.venv/bin/python scripts/study_multiyear.py --prices "$snapshot" \
  --artifact-dir artifacts/djia_multiyear
```

The first Python command validates the full date and symbol grid and
prepares `djia_daily.csv` and `spy_returns.csv` under `artifacts/multiyear_inputs/`.
The second runs all five portfolios in a new or empty output directory.
Once both CSVs exist, omit `--prices` for an offline rerun. That mode still
checks the CSVs and leaves the observed Parquet hash empty.

The [upstream release](https://github.com/Johnbrick123/sp500-data) changes
over time. A new snapshot is usable only if the prepared study inputs
still match byte for byte. The runner leaves existing CSVs untouched.
If the slice changes, recover the original snapshot or both locked CSVs.
Keep revisions in a separate study with a new identifier and lock.

Each 40-session training window selects 5-, 10- or 20-day momentum by
cumulative net return, breaking ties in that order. Test windows span six
sessions. The [baseline runner](../../src/alphaforge/research/walk_forward_baselines.py)
also holds each lookback fixed for the entire test and targets equal
weights across all eligible names. All five portfolios use `next_close`,
weekly rebalancing, the same execution limits and separate inventories.
The [results](#four-year-validation) cover the data sources,
membership changes, omitted tail, fees and limitations.

| Output | What to check |
| --- | --- |
| `report.txt`, `comparison.png` | Return gaps and drawdowns against the two preselected baselines. |
| `results.csv`, `yearly.csv` | All five portfolios over the full period and by calendar year. |
| `training_scores.csv`, `fold_results.csv` | Join on `fold_index` to check every candidate against its training cutoff and winner. |
| `universe.csv` | Effective membership, lagged filter date and eligibility, including former members. |
| `oos_daily.csv`, `oos_positions.csv`, `oos_trades.csv` | Filter by `portfolio` before reconciling NAV, turnover, decisions and charges. Equal weights have no lookback. |
| `metadata.json` | Protocol, lock, observed snapshot and script hashes, input and package fingerprints, environment and table counts. |

Use this script to reproduce the standalone study. The ordinary
`verify-run` command handles saved sweeps and single walk-forward runs.

---

Next question · [How much of the gap came from the turnover budget?](return-gap.md)
