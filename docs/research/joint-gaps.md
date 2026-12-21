[AlphaForge](../../README.md) / [Results](../../RESULTS.md) / Data quality

# Vacant seats and missing returns together

[Run this study](#cross-vacant-seats-with-missing-returns) · [Data requirements](README.md#data-quality)

**The interaction between the two gaps is small enough to leave the
replication decision unchanged.** With observed values for hypothetical
additions, all ten price histories still give a positive interaction
between size and parameter selection in 2018 and a negative one in
2019. Under the wider return assumptions
either sign is possible jointly. Even then, the original two-sided test
cannot reject at 5% for any of the ten histories.

- [What stays fixed](#what-stays-fixed)
- [Where the gaps interact](#where-the-gaps-interact)
- [Measure the interaction with paired scenarios](#measure-the-interaction-with-paired-scenarios)
- [Does the replication decision change?](#does-the-replication-decision-change)

[Run the study](#cross-vacant-seats-with-missing-returns) ·
[Rules](../../configs/studies/cap_joint_gaps.toml) ·
[Estimates](../../artifacts/showcase_cap_joint_gaps.csv) ·
[Dates](../../artifacts/showcase_cap_joint_days.csv) ·
[Incumbents](../../artifacts/showcase_cap_joint_endpoints.csv) ·
[Shared day](../../artifacts/showcase_cap_joint_overlap.csv)

![Joint estimates under four missing-data treatments and the interaction contributed by the one overlapping date](../../artifacts/showcase_cap_joint_gaps.png)

## What stays fixed

This is a retrospective check. The [single-gap results](vacancies.md#historical-seat-shortfalls)
and identities on the shared date were known when the
[comparison was locked](../../configs/studies/cap_joint_gaps.lock.json).
The [output hashes](../../configs/studies/cap_joint_gaps_reference.json)
were recorded separately after the run.

For each price history, keep the actual 32 training choices per
pool-year. Compare the five-session Q5 minus Q1 spread using the
600 lookback against that using the 500 lookback, then subtract
the large-panel change from the small-panel change. The signal uses
information through close `d` and the gross return spans `d+1` to
`d+6`. Both years have 172 common decisions and equal weight. The
2025 discovery period stays outside this estimate.

The 157 vacant seat-days affect 105 dates. The nine remaining
[unpriced outcomes](closing-prices.md#closing-prices-and-independent-returns) affect nine
dates. In all 344 decisions there are **104 vacancy-only, eight
outcome-only, one shared and 231 unaffected dates**. The shared
decision has weight 1/344. The two types of gaps never describe the
same security on the same decision.

| Cell | Admission before matching | Incumbents with missing returns | Original closes, joint bp |
| --- | --- | --- | ---: |
| Observed | Actual seats | Excluded from evaluation match | +1.079815 |
| Vacancies | Vary blocked candidates | Excluded from evaluation match | +0.665385 to +1.669675 |
| Endpoints | Actual seats | Retain known scores | +0.595123 to +1.550868 |
| Combined | Vary blocked candidates | Retain known scores if still seated | **+0.180991 to +2.142004** |

The table uses the 404 daily admission subsets, including the empty
set. Reapply the original cap and ticker priority **before** deciding
which endpoints to include. An incumbent excluded from matching still
uses a seat. An incumbent displaced by the cap cannot return through
the endpoint check. Use opening classifications, the same six-way even
industry quotas and the same 2,048 priority draws. Compute both tails
at the new width in every draw.

For the nine incumbents, each unknown simple return varies from −100%
to +100% with a known score. For blocked additions with an unknown
score, **claim** uses the observed value of the traded security or
delivered contract at both endpoints. **Free** lets these returns
vary from −100% to +100% too. No hypothetical observation, zero-volume
reference or new trade enters the historical books. The three SPN
marks still apply only to the original evaluation labels.

## Where the gaps interact

On **October 28, 2019**, AMAG has a momentum score but lacks the next
session's entry price. The SmallCap 600 has one vacancy and two blocked
candidates. PNTG lacks an opening classification. RTEC has one and
its delivered position changes by +0.8339% over the evaluation span
under the original prices. Admitting both displaces EBS by the original
priority order. EBS and AMAG share the biotechnology industry.

| Assumed admissions | Displaced | Small draws with AMAG | With RTEC | With both | Paired effect on joint estimate, claim bp |
| --- | --- | ---: | ---: | ---: | ---: |
| None | — | 712 | 0 | 0 | 0 |
| PNTG (original priority) | — | 712 | 0 | 0 | 0 |
| RTEC | — | 712 | 1,158 | 377 | −0.008110 to +0.009003 |
| PNTG and RTEC | EBS | 771 | 1,158 | 405 | −0.008118 to +0.010485 |

The industry quotas and 214-stock matched width stay fixed in these
four comparisons. AMAG's own signed return weight cancels on the
shared day, even after reranking. Its presence still changes which
incumbents reach the tails. With no vacancy admissions, restoring
AMAG changes the two-year estimate by −0.002251 bp on that date.

Only **October 21, 2019, AMAG** has a nonzero direct return weight among
the nine original missing observations. Its unknown return and the
change in other stocks' contributions enter separately. With actual
seats and original closes, the change from restoring one observation
is `(known_daily − conditional_daily + daily_coefficient × return) × 10,000 / 344`
in joint bp. The six GNCMA observations have no matched slots.

| Missing observation | Change from other stocks, bp | Unknown return contribution, bp |
| --- | ---: | ---: |
| GNCMA, six dates in March 2018 | 0 | 0 |
| AMAG, October 21, 2019 | −0.012506 | ±0.477872 |
| AMAG, October 28, 2019 | −0.002251 | 0 |
| DF, November 4, 2019 | +0.007938 | 0 |

## Measure the interaction with paired scenarios

For a fixed price history, admission subset, scores and returns, compute

```text
gap interaction = (combined − endpoints) − (vacancies − observed)
```

The two vacancy cells use the same proposed admissions and the same
entrant score for a given lookback and draw. A security's return on a
decision date is shared across cells, rules and draws. On dates with
only one kind of gap the two differences cancel. Reuse the verified
single-gap results on those dates and rematch all four cells directly
on the shared day.

For each lookback, sweep RTEC past the marginal stocks in both vacancy
cells, including exact score ties resolved by ticker. Each time it enters
a tail, that tail loses its nearest incumbent at the cutoff. Conditional
on the ranks, each contrast is affine in the two unknown returns, so
checking the corners suffices. The [paired calculation](../../src/alphaforge/analytics/joint_gaps.py)
takes the difference within each placement before optimizing it.

| Original closes, joint bp | Claim | Free |
| --- | ---: | ---: |
| Both gaps, all subsets | +0.180991 to +2.142004 | −8.767327 to +11.093309 |
| Gap interaction, score can vary by draw | −0.008118 to +0.010485 | −0.126991 to +0.129410 |
| Gap interaction, one score per lookback across draws | −0.000353 to +0.002175 | −0.013765 to +0.015921 |
| Combined lower endpoint minus additive approximation | +0.000297 | +0.000887 |
| Combined upper endpoint minus additive approximation | +0.001276 | +0.001072 |

The last two rows answer a different question. Adding the two
separately optimized changes to the original estimate gives a claim
range of +0.180694 to +2.140728 bp. The actual paired contrast can
have either sign, even though that shortcut understates both endpoints.

The main limits let an unknown score vary by draw, as in the vacancy
study. The common-score check tightens only the shared day's paired
contrast. The wider sign ambiguity also has concrete examples. Use
the original priority admissions and move each unknown name from
the 500 path's bottom tail to the 600 path's top tail when the
lookbacks differ. Setting all unknown returns to −100% gives
−4.019018 bp, and +100% gives +6.183374 bp. Each ordering is shared
across draws. The return boxes allow different decision dates to vary
independently, even if two labels touch the same missing market price.
They need not describe a single attainable price history. A real gain
can exceed the assumed cap.

## Does the replication decision change?

| Prices and period | Observed, bp | Both gaps under claim, bp | Both gaps under free, bp |
| --- | ---: | ---: | ---: |
| Original, 2018 | +6.546 | +6.417 to +6.717 | +3.520 to +9.614 |
| Original, 2019 | −4.386 | −6.055 to −2.433 | −21.055 to +12.572 |
| Original, joint | +1.080 | +0.181 to +2.142 | −8.767 to +11.093 |
| Dolt closes, joint | −2.081 | −2.981 to −1.013 | −11.930 to +7.939 |
| Yahoo adjusted, joint | +1.186 | +0.285 to +2.250 | −8.664 to +11.201 |

Each of the ten histories keeps its own joint sign under claim. The
histories disagree on that sign. The price source still matters.

The [original paired bootstrap](vacancies.md#can-uncertainty-make-the-joint-test-significant)
uses 99,999 circular draws per block, with separate yearly streams
combined at equal weight. The table gives the least favorable limits
across all ten joint estimates under free returns and all subsets.
The first column of bounds is an upper bound on the lower 95% interval
endpoint. The second is a lower bound on the upper endpoint.

| Block length | Largest lower-end bound, bp | Smallest upper-end bound, bp | Minimum raw p floor |
| --- | ---: | ---: | ---: |
| 20 | −9.668 | +8.882 | 0.14345 |
| **40** | **−8.616** | **+9.727** | **0.13647** |
| 60 | −9.665 | +10.519 | 0.14888 |

Every admissible 95% interval covers zero. In the 40-session test,
allowing for the nine missing returns as well as vacancies lowers
the minimum raw p-value bound across the ten histories from
[0.14913](../../artifacts/showcase_cap_vacancies.csv) to
[0.13647](../../artifacts/showcase_cap_joint_gaps.csv) under free returns.
The change measures how much the guarantee weakens. The true p-value
for a completed history remains unknown.

For the original prices the 40-session raw p-value is at least
0.13993 under free returns and 0.77769 under claim. A raw p-value
above 5% cannot pass the original
54-test Holm correction. The calculation gives a bound for the focal
test, without assigning a new adjusted p-value to an unknown history.
The original full-seat and outcome requirements still fail. The
conditional comparisons provide no evidence of stable replication.

Directly averaging the matched tails at five test returns per missing
observation reproduced all 90 price and date combinations to within
2 × 10⁻¹⁶ in decimal returns. Direct rank insertion on the shared
date agreed with all 960 cutoff bounds
to within 3 × 10⁻¹⁶ in decimal returns. Counting each date's
appearances in the resampled blocks reproduced all 720 tail counts
and p-value floors. The largest interval endpoint difference was
below 5 × 10⁻¹⁴ bp.

<details>
<summary>Reproduce the daily accounting, paired interaction and bootstrap bounds</summary>

Run the first two examples from the repository root using the installed
package and published tables. The daily CSV stores returns as decimals.
Convert to basis points once after aggregation.

```python
from pathlib import Path
import numpy as np
from alphaforge.common.csv_io import read_csv_round_trip as read

root = Path("artifacts")
days = read(root / "showcase_cap_joint_days.csv", parse_dates=["decision_date"])
shared = read(root / "showcase_cap_joint_overlap.csv", na_filter=False)
shared = shared.loc[shared.case.eq("marks")]
short = days.vacancies.gt(0)
assert days.decision_date.is_unique and len(days) == 344
assert (days.vacancies.sum(), short.sum(), days.missing.sum()) == (157, 105, 9)
assert (short | days.missing).sum() == 113
assert days.loc[short & days.missing, "decision_date"].dt.strftime("%Y-%m-%d").tolist() == ["2019-10-28"]

labels = read(root / "showcase_cap_joint_endpoints.csv")
labels = labels.loc[labels.case.eq("marks")]
known = (labels.known_daily - labels.conditional_daily) * 1e4 / len(days)
radius = labels.daily_coefficient.abs() * 1e4 / len(days)
assert len(labels) == 9 and radius.gt(0).sum() == 1
for side, sign in (("low", -1), ("high", 1)):
    estimate = days.interaction.mean() * 1e4 + (known + sign * radius).sum()
    np.testing.assert_allclose(estimate, days["endpoint_" + side].mean() * 1e4, rtol=0, atol=1e-12)

for scale, rows in shared.groupby("values"):
    assert set(rows.option) == {0, 1, 2, 3}
    for side, op in (("low", "min"), ("high", "max")):
        seats = days[f"vacancy_any_{scale}_{side}"]
        labels = days["endpoint_" + side]
        both = days[f"combined_any_{scale}_{side}"]
        np.testing.assert_array_equal(both[~days.missing], seats[~days.missing])
        np.testing.assert_array_equal(both[~short], labels[~short])
        assert both[short & days.missing].item() == rows["combined_" + side].agg(op)
        additive = seats + labels - days.interaction
        print(scale, side, "joint bp", both.mean() * 1e4, "endpoint error bp", (both - additive).mean() * 1e4)
    for column in ("cross", "cross_shared"):
        pair = np.array([rows[column + "_low"].min(), rows[column + "_high"].max()])
        print(scale, column, pair * 1e4 / len(days))
```

This second example reproduces all 18 bounds for the original prices
and all subsets, including the 40-session count of 13,992 guaranteed
tails under free returns.

```python
from alphaforge.common.csv_io import read_csv_round_trip as read
from scripts import study_cap_joint_gaps as study

study.protocol()
plan = study.parent.load_plan()
daily = read("artifacts/showcase_cap_joint_days.csv", parse_dates=["decision_date"])
limits = {"scenarios": ["any"], "values": ["claim", "free"]}
bounds = study.summary.inference_bounds(plan, daily, limits)
assert len(bounds) == 18
assert bounds.max_lower_bp.lt(0).all() and bounds.min_upper_bp.gt(0).all()
print(bounds.loc[bounds.period.eq("joint"), ["block", "values", "certain_tails", "p_floor"]])
```

After a [full replay](#cross-vacant-seats-with-missing-returns),
check every price case, annual and joint period, admission policy,
payoff assumption and block length. The 720 rows share observations.

```python
from alphaforge.common.csv_io import read_csv_round_trip as read

bounds = read("artifacts/cap_joint_gaps/bounds.csv")
assert len(bounds) == 720
assert bounds.p_floor.gt(.05).all()
assert bounds.max_lower_bp.lt(0).all() and bounds.min_upper_bp.gt(0).all()
joint = bounds.loc[bounds.period.eq("joint") & bounds.scenario.eq("any") & bounds["values"].eq("free")]
print(joint.groupby("block").agg({"max_lower_bp": "max", "min_upper_bp": "min", "p_floor": "min"}))
```

</details>

## Cross vacant seats with missing returns

[Findings](#vacant-seats-and-missing-returns-together) ·
[Frozen rules](../../configs/studies/cap_joint_gaps.toml) ·
[Chart](../../artifacts/showcase_cap_joint_gaps.png) ·
[Estimates](../../artifacts/showcase_cap_joint_gaps.csv) ·
[344 decisions](../../artifacts/showcase_cap_joint_days.csv) ·
[Missing returns](../../artifacts/showcase_cap_joint_endpoints.csv) ·
[Shared decision](../../artifacts/showcase_cap_joint_overlap.csv)

The four comparisons retain the same dates, ten price histories and
original training choices. They change which securities enter the
evaluation. On October 28, 2019, the missing AMAG return coincides
with a SmallCap 600 vacancy. The study rematches and reranks the stocks
for each admission subset on that date. The missing return is shared
across both lookbacks and all 2,048 draws.

With the original closes and observable values for hypothetical
additions, the joint estimate ranges from **+0.181 to +2.142 bp**.
Allowing the additions to return anywhere from −100% to +100% widens
it to **−8.767 to +11.093 bp**. The nine missing incumbent returns can
vary from −100% to +100% in either case. These are conditional
sensitivity bounds. No new price enters a signal, trade or settlement.

Under the wider assumptions, the 40-session bootstrap still gives a
raw p-value of at least **0.13647** for the joint test across all ten
price histories. The evidence for a stable interaction between size
and parameter selection remains insufficient.

Run the offline regressions from the repository root with the installed
development dependencies. They use the small published tables and
include a direct sorting check against the paired rank calculation.

```bash
./.venv/bin/python -m pytest -q -W error \
  tests/test_joint_gaps.py tests/test_study_cap_joint_gaps.py
```

For a full replay, keep the inputs and completed bundles from the
[seat study](vacancies.md#attribute-historical-seat-shortfalls), including
`cap_vacancies`, `cap_official` and `cap_source_check` under `artifacts/`.
The command verifies both parent result sets, reconstructs every
original evaluation, and recomputes matches on the nine affected
return dates. Use a new or empty output directory. The second command
checks all seven saved CSV tables without opening market caches.

```bash
./.venv/bin/python scripts/study_cap_joint_gaps.py --artifact-dir artifacts/cap_joint_gaps
./.venv/bin/python scripts/study_cap_joint_gaps.py --artifact-dir artifacts/cap_joint_gaps --verify-only
```

---

[Return to the results overview](../../RESULTS.md)
