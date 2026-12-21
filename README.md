# AlphaForge

[![CI](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/PeNgzzzzz/AlphaForge/actions/workflows/ci.yml?query=event%3Apull_request)
[![License](https://img.shields.io/github/license/PeNgzzzzz/AlphaForge)](LICENSE)

AlphaForge is a Python workbench for daily equity research. It carries one
portfolio through successive walk-forward tests and records which decision,
trade and fee contributed to each day's return.

**[Open the interactive demo](https://pengzzzzz.github.io/AlphaForge/)** · [Run locally](#quick-start) · [Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [Research results](RESULTS.md) · [Documentation](docs/README.md)

## One rebalance across two windows

On February 27, 2026, the strategy set a target of **48.4851% in AAPL**.
The backtest spread the purchase over three return periods. A new test
window began before the last part appeared in the ledger.

| Return date | Decision window | Return window | AAPL weight bought | Cost of this buy |
| --- | ---: | ---: | ---: | ---: |
| Mar 2 | 3 | 3 | 15.9048 pp | 0.4771 bp |
| Mar 3 | 3 | 3 | 15.9777 pp | 0.4793 bp |
| **Mar 4** | **3** | **4** | **15.8706 pp** | **0.4761 bp** |

**Window 4 pays the last fee.** The March 4 row covers the March 3 close
through the March 4 close. Buying 15.8706 percentage points of portfolio
weight at 3 basis points per unit of turnover costs `0.158706 × 3 ≈ 0.4761` bp.
The MSFT sale funded both the AAPL and XOM purchases.
[See all three fills and the **0.9957 bp** daily cost](https://pengzzzzz.github.io/AlphaForge/#ledger/2026-03-04).

[Trace AAPL in the browser](https://pengzzzzz.github.io/AlphaForge/#trades) · [Reconcile the three trades](docs/aapl.md#tracing-a-trade-across-folds) · [Inspect the regression test](tests/test_walk_forward_trade_demo.py) · [View the full chart](artifacts/showcase_walk_forward_spy.png)

## Quick start

The repository includes 100 sessions for AAPL, MSFT, NVDA and XOM, plus
SPY returns. Once installed, the example and its replay run offline.

### Installation

From the repository root, create a Python 3.14 environment. These commands
use a POSIX shell and the [package versions used in CI](.github/replay-requirements.txt).

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r .github/replay-requirements.txt -e '.[dev]'
```

### Run and verify

Choose among 5-, 10- and 20-session momentum signals using the previous
40 sessions. Trade the winner for six sessions, then roll forward.
Repeating the first command replaces the example outputs.

```bash
alphaforge walk-forward-signal \
  --config configs/alpha_vantage_us_equities_example.toml \
  --parameter lookback --values 5 10 20 --train-periods 40 --test-periods 6 \
  --artifact-dir artifacts/aapl_walk
alphaforge verify-run --run-dir artifacts/aapl_walk
```

1. Open `artifacts/aapl_walk/index.html` and select **Trace cross-fold trades**.
   Five of the 63 trades come from decisions in an earlier window.
2. Check for `Verification: verified`. The replay repeats selection and
   execution, then compares the summary and all eight result tables.
3. [Check the March 4 cash flows](docs/reference-ledger.md) with an
   independent ledger that rebuilds all 63 fills from quotes and targets.

Across the 60 test sessions the strategy returned **−1.06%** after costs
versus **+5.02%** for SPY. The first fill can occur at the same close
used to form the signal. The [timing experiment](docs/research/timing.md)
separates the effect of delaying trades from that of selecting parameters again.

## How the backtest works

```mermaid
flowchart LR
    A["Dated inputs"] --> B["Signals and weights"]
    B --> C["Select by window"]
    C --> D["Carry one portfolio"]
    D --> E["Audit trades"]
```

- **Timing.** Membership filters use lagged eligibility. Training diagnostics
  only use labels whose final price is known by the window's last close.
- **Execution.** Positions drift with returns. Unfinished orders and unused
  turnover budgets carry across windows. The engine models trades in
  portfolio weights at daily closes.
- **Reproduction.** Saved runs record input, source and environment
  fingerprints. A replay reports numerical agreement separately from
  changes to those fingerprints.

[Run the Python API](docs/architecture.md#follow-a-run-in-python) · [Read the timing rules](docs/backtesting.md) · [Replay a saved run](docs/reproducibility.md)

## Backtest performance

The engine indexes each session once and updates positions and unfinished
orders across symbols with NumPy. It still processes dates in order.

| Timed workload | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Full walk-forward, four stocks + SPY | 5.952 s | 1.598 s | **3.72×** |
| Daily backtest, 500 synthetic stocks × 252 dates | 2.706 s | 0.145 s | 18.72× |
| Daily backtest, 1,500 synthetic stocks × 252 dates | 4.898 s | 0.312 s | 15.70× |

These are medians from five paired trials on an Apple M1 Max. At 1,500
stocks, median peak memory fell from 761 to 362 MiB. The daily and
per-symbol tables matched exactly, as did all eight walk-forward tables
and the summary. Both versions used the same training rules.

[Reproduce the measurements](docs/benchmarks.md#reproduce-the-engine-comparison) · [How shared training reduced 30 replays to 3](docs/benchmarks.md#shared-training-history)

## Research findings

**Did changing the momentum lookback improve returns?** Over 1,002
out-of-sample sessions in 2021–2024, rolling selection trailed both
preselected baselines on the same historical Dow constituents. All three
portfolios used next-close execution and the same cost rules.

| Portfolio | Cumulative net return | Maximum drawdown |
| --- | ---: | ---: |
| Walk-forward momentum | +22.81% | −25.31% |
| Fixed 20-day momentum | +40.33% | −35.96% |
| Same-pool equal weight | +46.50% | −21.41% |

The [turnover budget](docs/research/return-gap.md) helped the fixed rule
more. Without it, rolling selection led by 7.07 percentage points.
With it, rolling selection trailed by 17.53 points.

On the [2025 holdout](docs/research/holdout.md), all four primary 95%
intervals included zero. The [size comparison](docs/research/replication.md)
changed sign across 2018 and 2019. Both years had incomplete coverage.
[Testing both data gaps together](docs/research/joint-gaps.md) left the
evidence for a stable interaction inconclusive.

[Compare years and holdout intervals](https://pengzzzzz.github.io/AlphaForge/#research) in the browser.
Recomputing the [historical results](RESULTS.md) requires [separate price archives](docs/research/README.md).

## Testing

```bash
python -m pip check
python -m pytest -q -W error
```

Python 3.14 is the minimum version. The [PR check](.github/workflows/ci.yml)
runs the offline suite on Ubuntu with Python 3.14, including synthetic
experiment replays and the bundled trade example.
[See the replay instructions](docs/reproducibility.md#testing).

## Reference

[Command reference](docs/cli-reference.md) · [Configuration](docs/configuration.md) · [Report guide](docs/walk-forward.md) · [Assumptions and limits](docs/capabilities.md#limitations) · [MIT license](LICENSE)
