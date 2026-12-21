[AlphaForge](../../README.md) / [Documentation](../README.md) / [Results](../../RESULTS.md)

# Research data and replay guide

Each link below opens the run instructions in the same file as the findings.
[Install the project](../../README.md#installation) and run commands from the
repository root. Use a fresh output directory for each study. Keep the data
directories that the later checks read.

The repository includes [study definitions and locks](../../configs/studies/),
[dated membership and event records](../../data/raw/) and selected evidence
tables. Full historical price archives are separate. If a source has changed,
the relevant **prepared slice** must still match the lock. Keep revised
inputs separate from the frozen studies.

## Execution

The [four-stock example](../../README.md#quick-start) and the
[2×2 fill timing experiment](timing.md#separate-fill-delay-from-reselection)
use the bundled prices and SPY returns. Both run offline. The latter holds
the training choices fixed along each row and the execution rule fixed
down each column.

## Portfolio

For 2021–2024, start with the [Dow study](four-year.md#run-the-frozen-four-year-study).
Its `--prepare-only` mode checks the local `prices.parquet` snapshot and
produces `djia_daily.csv` and `spy_returns.csv`. Keep these in
`artifacts/multiyear_inputs/`. The same two CSVs support the following runs.

| Question | Run |
| --- | --- |
| How do equal weights and fixed lookbacks compare? | [Five portfolios](four-year.md#run-the-frozen-four-year-study) |
| How do concentration and the turnover budget affect the gap? | [Attribution](return-gap.md#attribute-the-four-year-return-gap) |
| How does selection compare with random portfolios of the same size? | [Breadth controls](breadth.md#test-selection-at-fixed-portfolio-sizes) |

## Signal

The first two studies use the prepared four-year inputs. The holdout reads a
different slice of the **Parquet snapshot**, so keep that file for 2025.

| Sample | Run |
| --- | --- |
| 2021–2024 | [Rank IC, quintiles, signal age and market state](diagnostics.md#diagnose-the-frozen-momentum-signals) |
| 2021–2024 | [Block bootstrap, permutations and multiple testing](inference.md#test-the-statistical-robustness-of-momentum) |
| 2025 | [Time holdout on historical Dow members](holdout.md#validate-momentum-on-the-2025-holdout) |

## Generalization

| Run | Required inputs for a first run |
| --- | --- |
| [Dow and S&P 500](universes.md#compare-momentum-across-stock-universes) | The same Parquet snapshot for both 2025 panels. Budget several GB of memory for the permutation tables. |
| [Three market-cap groups](market-cap.md#compare-momentum-across-market-caps) | The parent price snapshot, a pinned supplemental file and the mid- and small-cap quote archives described in the study. |
| [Exit settlement and local selection](settlement.md#settle-exits-and-separate-size-from-reselection) | The prepared size panels and the four raw price CSVs in `artifacts/cap_inputs/raw/`. |
| [2018 and 2019 replication](replication.md#repeat-the-size-interaction-on-earlier-years) | Separate historical archives and two supplemental quote windows. This step can start independently of the Dow price cache. |

## Data quality

For a full replay, start with the 2018–2019 projections and keep each
stage's inputs and outputs. The [source comparison](sources.md#cross-check-historical-inputs)
can reuse saved responses. Rebuilding it from the network can take up to
792 requests.

| Step | Reads | Published evidence |
| --- | --- | --- |
| 1. [Cross-check sources](sources.md#cross-check-historical-inputs) | Historical projections and alternate daily closes | [Holdings, events and evidence](../../data/raw/cap_source_check/) |
| 2. [Check closes, returns and payments](closing-prices.md#check-closing-prices-and-returns) | Source comparison outputs, projections and alternate archive | [Price scenarios](../../artifacts/showcase_cap_official.csv) |
| 3. [Measure vacant seats](vacancies.md#attribute-historical-seat-shortfalls) | Both preceding bundles and their market caches | [Vacancy ledger](../../artifacts/showcase_cap_vacancy_ledger.csv) |
| 4. [Combine both gaps](joint-gaps.md#cross-vacant-seats-with-missing-returns) | Earlier inputs plus the vacancy, price and source bundles | [Paired estimates](../../artifacts/showcase_cap_joint_gaps.csv) |

### Checks without price archives

Use the [vacancy checks](vacancies.md#verify-the-published-tables)
and [joint checks](joint-gaps.md#cross-vacant-seats-with-missing-returns)
to inspect the published tables. The latter includes an offline pytest
command. With a complete saved result directory, `--verify-only` checks
the output CSVs for steps 2–4 without recomputing the portfolios.

[Return to the findings](../../RESULTS.md)
