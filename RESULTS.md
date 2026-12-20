# Results

[AlphaForge](README.md) · [Study inputs and commands](docs/research/README.md) · [Code and guides](docs/README.md) · [Run the example](README.md#quick-start)

## Overview

**The historical samples do not establish a reliable momentum advantage.**
Rolling selection lagged equal weights by 23.70 percentage points after
costs in 2021–2024. Only one of four negative five-session estimates kept
its sign on the 2025 Dow holdout. A size effect found that year failed to
repeat consistently in 2018 and 2019. Both earlier samples had incomplete
coverage.

### Research questions

| Question | Evidence | Reproduce |
| --- | --- | --- |
| Did execution timing matter? | In the [60-day example](docs/research/timing.md#fill-timing-and-reselection), delaying fills added 1.10 percentage points at fixed selections. Selecting again under delayed fills added 5.28 points. The order matters. | [2×2 comparison](docs/research/timing.md#separate-fill-delay-from-reselection) |
| What drove the four-year gap? | The [monthly turnover budget](docs/research/return-gap.md#four-year-return-gap-attribution) reversed rolling momentum’s 7.07-point lead over the fixed rule into a 17.53-point deficit. At 5, 10, 15 and 20 holdings, both rules trailed the [median random portfolio](docs/research/breadth.md#selection-and-concentration-risk) of the same size. | [Baselines](docs/research/four-year.md#run-the-frozen-four-year-study) · [Attribution](docs/research/return-gap.md#attribute-the-four-year-return-gap) · [Random portfolios](docs/research/breadth.md#test-selection-at-fixed-portfolio-sizes) |
| Did stronger momentum predict better returns? | [Five-session Rank IC](docs/research/diagnostics.md#momentum-signal-diagnostics) averaged −0.0046 for fixed and −0.0077 for rolling momentum. All four primary [block intervals](docs/research/inference.md#statistical-robustness-of-momentum) included zero, as did the four on the [2025 holdout](docs/research/holdout.md#momentum-on-the-2025-holdout). | [Diagnostics](docs/research/diagnostics.md#diagnose-the-frozen-momentum-signals) · [Inference](docs/research/inference.md#test-the-statistical-robustness-of-momentum) · [Holdout](docs/research/holdout.md#validate-momentum-on-the-2025-holdout) |
| Did the training pool matter? | The [S&P 500 spread](docs/research/universes.md#momentum-across-stock-universes) moved from +4.87 bp with Dow lookbacks to −17.38 bp after refitting. [Settling exits](docs/research/settlement.md#exit-settlement-and-local-retraining) allowed all three size panels to complete 32 local folds each. | [S&P 500](docs/research/universes.md#compare-momentum-across-stock-universes) · [Size panels](docs/research/market-cap.md#compare-momentum-across-market-caps) · [Exits](docs/research/settlement.md#settle-exits-and-separate-size-from-reselection) |
| Did the size effect repeat? | Switching both panels from S&P 500 to SmallCap 600 lookbacks changed the industry-matched small-minus-large spread by +35.96 bp in 2025. The [earlier samples](docs/research/replication.md#size-and-reselection-in-two-earlier-years) gave +6.55 bp in 2018 and −4.16 bp in 2019. Both missed the full-coverage requirement. | [Earlier years](docs/research/replication.md#repeat-the-size-interaction-on-earlier-years) · [Sources](docs/research/sources.md#cross-check-historical-inputs) |
| Could missing data reverse the finding? | After [three endpoint marks](docs/research/closing-prices.md#closing-prices-and-independent-returns), the original-close estimate was +1.080 bp. [157 vacant seat-days and nine missing returns](docs/research/joint-gaps.md#vacant-seats-and-missing-returns-together) overlapped once in 344 decisions. The wider assumptions admit either sign. Every admissible 95% interval includes zero. | [Prices](docs/research/closing-prices.md#check-closing-prices-and-returns) · [Vacancies](docs/research/vacancies.md#attribute-historical-seat-shortfalls) · [Joint check](docs/research/joint-gaps.md#cross-vacant-seats-with-missing-returns) |

### How to read the estimates

The [four-year study](docs/research/four-year.md) spans 1,045 dates for 33 historical Dow stocks and
SPY. Portfolios start from cash once, then carry holdings and pending
orders through test windows. Returns include simulated costs. Signal tests
measure gross returns from the next close. The size interaction measures
how changing both panels’ training pool moves their small-minus-large
quintile spread difference. Each signal spread compares the strongest fifth
with the weakest fifth before costs, over the five sessions following the
next close.

The 2018–2019 estimates below use different assumptions about missing prices and constituents.

| 2018–2019 comparison | Joint interaction | Interpretation |
| --- | ---: | --- |
| [Original observable endpoints](docs/research/replication.md#size-and-reselection-in-two-earlier-years) | +1.191 bp | Equal weight per year. The pointwise 95% interval spans −19.93 to +21.00 bp. |
| [Original closes with three additional endpoint marks](docs/research/closing-prices.md#closing-prices-and-independent-returns) | +1.080 bp | Nine outcomes still lack a price. Changing the close source can reverse the sign. |
| [Joint sensitivity at those closes](docs/research/joint-gaps.md#does-the-replication-decision-change) | −8.767 to +11.093 bp | Range of point estimates under the wider return assumptions. Every admissible 95% interval includes zero. |

### What can be replayed

Start with the [three-part AAPL purchase](docs/aapl.md#tracing-a-trade-across-folds)
or reproduce the [training benchmark](docs/benchmarks.md).
The [current replay workflow](docs/reproducibility.md) covers saved
experiments. See the [CI history](docs/ci-history.md) for earlier
cross-platform and dependency comparisons.

The bundled examples use ten synthetic dates or the 100-date Alpha Vantage
sample. Check [universe filtering](docs/examples.md#data-and-universe-filtering), [execution
and costs](docs/examples.md#execution-and-benchmark-aware-backtest), [report packaging](docs/examples.md#full-report-artifact)
and [fingerprint controls](docs/verification.md#experiment-fingerprint-controls). To review a
saved run, follow the [price revision](docs/verification.md#replaying-a-saved-experiment),
[portable archive](docs/verification.md#verifying-a-portable-archive) and [complete round trip](docs/verification.md#round-trip-a-complete-experiment).

The [study guide](docs/research/README.md) lists the data needed for each run.
The [study configurations](configs/studies/) and selected evidence tables
are included. The historical price archives are separate. The current
Python 3.14 job runs the offline suite, including synthetic sweep and
walk-forward replays. [Historical CSV comparisons](docs/ci-history.md#numpy-255-compatibility)
use the frozen inputs locally. The public snapshot collects existing work.
Its commit dates do not independently establish when the research rules
were fixed.

### Checks on timing and data integrity

These small counterexamples exercise the accounting and validation rules.
They use synthetic inputs or copies of the example ledgers.

| Perturbation | Expected result |
| --- | --- |
| [A halt first appears on the day a stock falls from 100 to 40](tests/test_backtest_engine.py) | A purchase at the preceding close earns −60%. The halt blocks the next sale. The same timing applies when the purchase is delayed by one close. |
| [The portfolio loses 99.9% before a 10 bp entry fee](tests/test_backtest_engine.py) | The fee consumes the remaining equity. The run stops before compounding another return. |
| [A fee column shares a name with a delayed weight](tests/test_backtest_engine.py) | The engine rejects the ambiguous input. With distinct columns, buying a 50% position at 250 bp costs 125 bp of portfolio value. |
| [A 3-for-1 split is added after the last quote](tests/test_split_basis.py) | All 12 trailing range, volatility and liquidity features are identical. A 2-for-1 split inside the sample gives two-day ATR of 3.5 in that day's units. |
| [A signal alias points to a future return](tests/test_feature_cache.py) or [a transform pools dates](tests/test_signal_transform_definitions.py) | Reject the feature plan or transform before ranking. |
| [Both trade and position files report the same incorrect starting weight](tests/test_walk_forward_trade_demo.py) | The first row of the new fold must still agree with the preceding close. The report rejects the edited ledgers. |
| [An exported row loses a trailing empty cell](tests/test_verify_run.py) or [gains an extra field](tests/test_study_cap_official.py) | Verification fails even if a permissive CSV reader could recover the expected values. |

The [size stability](tests/test_cap_controls.py) and [replication](tests/test_cap_replication_inference.py)
checks require complete, finite estimates and Holm probabilities in [0, 1].
The annual coverage flags must be Boolean and agree with the recorded
counts. A valid record of an incomplete sample still permits the conditional
diagnostic. It cannot establish formal replication.
