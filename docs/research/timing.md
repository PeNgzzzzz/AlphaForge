[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Execution

# Fill timing and reselection

[Run this study](#separate-fill-delay-from-reselection) · [Data requirements](README.md#execution)

**Changing both timing rules moved cumulative net return by +6.3827 percentage
points.** Delaying execution with the original lookbacks held fixed accounts
for **+1.1015 points**. Changing the training assumption and selecting again
under that delayed execution rule accounts for the remaining **+5.2812 points**.
The split depends on which change comes first.

- [What changed in training and execution](#what-changed-in-training-and-execution)
- [Check the decomposition](#check-the-decomposition)

Reproduce the [study](#separate-fill-delay-from-reselection) with
the local [US example](../../configs/alpha_vantage_us_equities_example.toml).
Use new or empty output directories.

```bash
./.venv/bin/python scripts/study_fill_timing.py --artifact-dir artifacts/fill_timing
./.venv/bin/python scripts/study_fill_timing.py --selection-metric mean_ic \
  --artifact-dir artifacts/fill_timing_ic
```

The first run ranks 5-, 10- and 20-day momentum by training cumulative
net return. Each 40-day training window is followed by six test days.
The four portfolios share the same 60 test dates from February 5 through
May 1, 2026. SPY returned **+5.0219%** over those dates, including days
the portfolios held cash.

| Training rule | OOS `close` | OOS `next_close` | Delay at fixed selection (pp) |
| --- | ---: | ---: | ---: |
| `close` | −1.0583% | +0.0432% | +1.1015 |
| `next_close` | +0.4402% | +5.3243% | +4.8842 |
| Reselect at fixed execution (pp) | +1.4985 | +5.2812 | |

Each cell compounds its own daily net returns from cash. The two diagonal
cells reproduce ordinary walk-forward runs. The other two reuse the exact
sequence of winners from their row with a different OOS fill rule. Fees
apply to the resulting trades. Each portfolio carries positions, pending
trades and its remaining monthly turnover budget across fold boundaries.

**Reading the table in the opposite order** gives +1.4985 points for
reselection at `close`, followed by +4.8842 points for delay. The difference
between the two delay effects is the **interaction of +3.7826 points**.
Equivalently, it is the difference between the two reselection effects.
Each two-step calculation already includes this interaction. All differences
use unrounded returns.

## What changed in training and execution

The training runs disagreed in **7 of 10 folds**. In fold 1 the 5-day and
20-day candidates returned +11.4461% and +6.1518% in training under `close`.
With `next_close` those scores were +5.0403% and +6.1097%, reversing the
choice. All 60 candidate scores are in `training_scores.csv`.

| Training rule | Winning lookbacks in folds 1 through 10 |
| --- | --- |
| `close` | 5, 5, 20, 20, 20, 20, 10, 10, 5, 5 |
| `next_close` | 20, 20, 20, 5, 5, 5, 5, 5, 5, 5 |

With `signal_delay = 1`, `close` assumes a signal formed at close `t` can
trade at that close. A signal available only after the close cannot meet
that assumption. `next_close` adds one portfolio session. The weekly
rebalance schedule still determines when a new three-period plan starts.
The first return in each week can therefore use a different target.

For example, filter `oos_trades.csv` to `training_fill_timing = close`,
`symbol = AAPL` and `date = 2026-03-02`. Both entries use the 20-day
lookback from fold 3. The ledger date is the end of the return interval.

| OOS rule | Target date | Target weight | Starting weight | First buy (pp) |
| --- | --- | ---: | ---: | ---: |
| `close` | Feb 27 | 48.4851% | 0.7706% | +15.9048 |
| `next_close` | Feb 26 | 49.6209% | 1.4975% | +16.0411 |

Both portfolios trade one third of their respective gaps. Their starting
weights already differ because of earlier trades and price drift. Shifting
the original returns by one row would miss both effects.

The daily turnover cap is 1.0 and the monthly budget is 2.0. Commission and
slippage cost 1 and 2 bp per unit of absolute traded weight. In the
`next_close` training / `close` execution cell, turnover totaled 5.0551
and daily fees summed to 15.1652 bp. Each other portfolio used 6.0 turnover
and paid 18.0000 bp in daily fees. Those fees are already in the net returns.

## Check the decomposition

After the first command, compound the daily ledger independently of
`results.csv` and check the two orders of changes in decimal units.

```python
from math import isclose
from pathlib import Path
from alphaforge.common.csv_io import read_csv_round_trip

root = Path("artifacts/fill_timing")
daily = read_csv_round_trip(root / "oos_daily.csv")
effects = read_csv_round_trip(root / "effects.csv").set_index("effect").return_delta
paths = daily.pivot(
    index="date", columns=["training_fill_timing", "oos_fill_timing"], values="net_return"
)
assert paths.shape == (60, 4) and paths.notna().all().all()
net = (1 + paths).prod() - 1
base = net["close", "close"]
delay = net["close", "next_close"]
reselect = net["next_close", "close"]
both = net["next_close", "next_close"]
assert isclose(delay - base, effects["delay_with_close_training"])
assert isclose(reselect - base, effects["reselection_with_close_oos"])
assert isclose(both - delay, effects["reselection_with_next_close_oos"])
assert isclose(both - reselect, effects["delay_with_next_close_training"])
assert isclose(both - base, effects["joint_change"])
assert isclose((both - reselect) - (delay - base), effects["interaction"])
```

**Control.** The second command selects by mean training IC. Fills do not
enter that score. Both training rules selected the same lookback in all ten
folds, giving identical returns within each column. The reselection effects
and interaction were zero.

**Limits.** This compares assumptions on one sample of AAPL, MSFT, NVDA and
XOM. Adjacent training windows overlap by 34 days. The paths reuse the same
test period and depend on the rebalance schedule, costs and limits. The
observed difference cannot establish that waiting earns a premium. Choosing
a trading rule from these results would require a fresh holdout.

## Separate fill delay from reselection

**How much of the 6.38 percentage point gap comes from waiting one more
close?** With the Quick Start lookbacks fixed, the return rose by
**1.10 percentage points**. With lookbacks chosen under `next_close`, it
rose by **4.88 points**. The [four portfolios and trade example](#fill-timing-and-reselection)
show why the answer depends on the training rule.

Run the [study](../../scripts/study_fill_timing.py) from the repository root after
[installation](../../README.md#installation). Omit `--artifact-dir` for terminal output only,
or choose a new or empty directory to save the evidence.

```bash
./.venv/bin/python scripts/study_fill_timing.py --artifact-dir artifacts/fill_timing
```

The script uses the same US equities, SPY, 5/10/20-day lookbacks and
40-day training / 6-day test windows as the Quick Start. It selects by
training cumulative net return. Each **row** fixes the lookbacks chosen in
training and replays the entire portfolio twice. Each **column** fixes the
out-of-sample (OOS) execution rule and compares the two selection histories.
Each path starts from cash and carries its own positions, pending trades
and monthly turnover budget across the ten windows.

With `signal_delay = 1`, a target computed at close `t` can first earn the
return from `t` to `t+1` under `close`. This assumes execution at the same
close used to compute the signal. If the signal arrives after that close,
`next_close` first allows the return from `t+1` to `t+2`. Weekly scheduling
and trading limits still apply. Ledger dates mark the end of each interval.

| Output | What to check |
| --- | --- |
| `report.txt`, `results.csv` | The 2×2 table and four full-period summaries. |
| `effects.csv` | Four conditional differences, their interaction and the joint change. Multiply decimal `return_delta` by 100 for percentage points. |
| `training_scores.csv` | One row per training rule, fold and candidate. Check `selected` against `train_selection_score`. |
| `fold_results.csv`, `oos_daily.csv`, `oos_positions.csv`, `oos_trades.csv` | Filter by **both** `training_fill_timing` and `oos_fill_timing` before reconciling a path. |
| `metadata.json` | Base configuration and fingerprints, script hash, timing overrides, training settings and additional table counts. |

Add `--selection-metric mean_ic` as a control. IC depends on signals and
completed labels, so changing training fills should leave both rows identical.
The script also accepts `sharpe_ratio`. To use another configuration, call
[`run_fill_timing_study`](../../src/alphaforge/research/walk_forward_timing.py) with the
usual walk-forward settings. The study is a standalone sensitivity analysis.
Reproduce it with the script. `verify-run` handles ordinary saved experiments.

---

Next question · [How did rolling momentum compare with fixed rules and equal weights?](four-year.md)
