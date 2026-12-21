"""Verify complete lookbacks and five-session labels without replaying candidate books."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.analytics.cap_source_check import ranked_exposure
from alphaforge.experiments.artifacts import parse_artifact_json
from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip
from alphaforge.common.errors import AlphaForgeError

if __package__:
    from . import study_cap_official as study
    from . import verify_cap_claims, verify_cap_closes, verify_cap_gaps, verify_cap_holders
else:
    import study_cap_official as study
    import verify_cap_claims
    import verify_cap_closes
    import verify_cap_gaps
    import verify_cap_holders

parent = study.parent
prepare = study.prepare


def vendor_pairs(
    history: pd.DataFrame, vendor: pd.DataFrame, total: pd.DataFrame, dates: pd.DatetimeIndex,
    excluded: set[str], band: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the mask from prices alone. Two consecutive admissions require three good closes."""
    original = history.pivot(index="date", columns="symbol", values="raw_close").reindex(dates)
    external = vendor.loc[~vendor.symbol.isin(excluded) & vendor.date.isin(dates)]

    def grid(source: pd.DataFrame, field: str) -> pd.DataFrame:
        return source.pivot(index="date", columns="symbol", values=field).reindex_like(original)

    close = grid(external, "dollars")
    volume = grid(external, "volume")
    limit = np.maximum(band["absolute_usd"], original * band["relative_tolerance"])
    valid = close.gt(0) & volume.gt(0) & (close - original).abs().le(limit + 1e-12)
    pairs = valid & valid.shift(1, fill_value=False) & valid.shift(2, fill_value=False)
    adjusted, level = grid(external, "adjusted"), grid(total, "level")
    raw = (adjusted / adjusted.shift()).to_numpy()[pairs.to_numpy()]
    replayed = (level / level.shift()).to_numpy()[pairs.to_numpy()]
    if not np.isfinite(raw).all() or not np.allclose(replayed, raw, rtol=1e-12, atol=0):
        raise WorkflowError("The independent daily factor check disagrees with the replay.")
    return pairs, adjusted


def endpoints(
    rows: pd.DataFrame, prices: pd.DataFrame, history: pd.DataFrame, terms: pd.DataFrame, otc: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Price each entry and end explicitly. Share deliveries keep their own dollar basis."""
    dates = prices.index
    stocks = prices.columns.get_indexer(rows.symbol)
    days = [dates.get_indexer(rows[field]) for field in ("decision_date", "entry_date", "end_date")]
    decision, entry, end = days
    if (
        (stocks < 0).any() or (decision < 0).any() or not dates.is_monotonic_increasing
        or not np.array_equal(entry, decision + 1) or not np.array_equal(end, decision + 6)
    ):
        raise WorkflowError("Expected d, d+1 and d+6 on the same security calendar.")
    quotes = history.set_index(["symbol", "date"])
    contracts = terms.set_index("symbol")
    if not quotes.index.is_unique or not contracts.index.is_unique or not otc.index.is_unique:
        raise WorkflowError("Ambiguous observation, exit or OTC mark.")
    values = prices.to_numpy()[np.column_stack((entry, end)), stocks[:, None]].astype(float)
    for i, j in zip(*np.where(np.isnan(values)), strict=True):
        ticker = rows.symbol.iat[i]
        date = dates[days[j + 1][i]]
        if ticker in contracts.index:
            deal = contracts.loc[ticker]
            start = dates.get_loc(deal.first_unquoted)
            if start == 0 or date < deal.first_unquoted:
                raise WorkflowError("A claim cannot price an earlier missing trade.")
            prior = quotes.loc[(ticker, dates[start - 1])]
            amount = deal.cash
            if deal.shares:
                first = quotes.loc[(deal.successor, deal.first_unquoted)]
                last = quotes.loc[(deal.successor, date)]
                amount += deal.shares * first.raw_close * (last.level / first.level)
        elif ticker == "SPN" and j == 1 and date in otc.index:
            prior = quotes.loc[(ticker, otc.index.min())]
            amount = otc.at[date]
        else:
            continue
        values[i, j] = np.round((prior.level / prior.raw_close) * amount, 6)
        if not np.isfinite(values[i, j]) or values[i, j] <= 0:
            raise WorkflowError("Invalid delivery or mark.")
    return values[:, 0], values[:, 1]


def lookbacks(dates: pd.DatetimeIndex, choices: pd.DataFrame, entries: np.ndarray) -> dict:
    """Map the first executable date to a winner independently of the published daily attribution."""
    paths = {"fixed_20": np.full(len(entries), 20)}
    for pool, rule in (("sp500", "rolling"), ("sp400", "sp400"), ("sp600", "sp600")):
        selected = np.zeros(len(dates), dtype=int)
        for row in choices.loc[choices.pool.eq(pool)].itertuples():
            cutoff, start, last = dates.get_indexer(pd.to_datetime([row.train_end, row.test_start, row.test_end]))
            if (
                cutoff < 0 or start != cutoff + 1 or last != start + 5 or selected[start:last + 1].any()
                or row.selected_parameter_value not in (5, 10, 20)
            ):
                raise WorkflowError("Invalid or overlapping test windows.")
            selected[start:last + 1] = int(row.selected_parameter_value)
        if (selected[entries] == 0).any():
            raise WorkflowError("A common entry has no selected lookback.")
        paths[rule] = selected[entries]
    return paths


def reconstruct(
    cohort: pd.DataFrame, dates: pd.DatetimeIndex, history: pd.DataFrame, choices: pd.DataFrame,
    terms: pd.DataFrame, otc: pd.Series, evidence: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Use calendar offsets and price ratios, separate from security-row shifts and forward labels."""
    prices = history.pivot(index="date", columns="symbol", values="close").reindex(dates)
    rows = cohort.reset_index()
    start, finish = endpoints(rows, prices, history, terms, otc)
    rows["missing_entry"], rows["missing_end"] = np.isnan(start), np.isnan(finish)
    rows["outcome"] = finish / start - 1
    now = dates.get_indexer(rows.decision_date)
    stocks = prices.columns.get_indexer(rows.symbol)
    paths = lookbacks(dates, choices, now + 1)
    grid = prices.to_numpy()
    for rule, lag in paths.items():
        if (now < lag).any():
            raise WorkflowError("Lookback crosses the start of the year.")
        rows[rule] = grid[now, stocks] / grid[now - lag, stocks] - 1
    if not np.isfinite(rows[list(paths)]).all().all():
        raise WorkflowError("Unpriced momentum signal.")
    if evidence is None:
        return rows, None
    pairs, adjusted = evidence
    # Count unavailable one-session factors in (start, end]. Endpoint
    # agreement alone cannot certify a path that crossed a rejected factor.
    rejected = (~pairs.reindex_like(prices).eq(True)).cumsum().to_numpy()
    vendor = adjusted.reindex_like(prices).to_numpy()
    levels = history.pivot(index="date", columns="symbol", values="level").reindex_like(prices).to_numpy()

    def covered(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        valid = rejected[right, stocks] == rejected[left, stocks]
        i, j, names = left[valid], right[valid], stocks[valid]
        raw = vendor[j, names] / vendor[i, names]
        gross = levels[j, names] / levels[i, names]
        if not np.isfinite(raw).all() or not np.allclose(gross, raw, rtol=1e-12, atol=0):
            raise WorkflowError("An admitted return path differs from the vendor ratio.")
        return valid

    signals = covered(now - paths["rolling"], now) & covered(now - paths["sp600"], now)
    labels = covered(now + 1, now + 6)
    exit_days = terms.set_index("symbol").first_unquoted.reindex(rows.symbol)
    claim = rows.end_date.ge(exit_days.to_numpy())
    original = cohort.outcome.to_numpy()
    direct = ~claim & np.isfinite(original)
    difference = (rows.outcome - original).abs() * 1e4
    support = rows[["decision_date", "symbol", "tier"]].assign(
        signals=signals, labels=labels, complete=signals & labels, gap_bp=difference.where(labels),
        source=np.select(
            [rows.outcome.isna(), claim, direct & signals & labels, direct, rows.symbol.eq("SPN")],
            ["missing", "contract", "complete", "partial", "otc"], default="unknown",
        ),
    )
    if support.source.eq("unknown").any():
        raise WorkflowError("Unexpected newly priced outcome.")
    return rows, support


def direct_counts(support: pd.DataFrame) -> pd.DataFrame:
    direct = support.loc[support.source.isin(["complete", "partial"])]
    return direct.groupby("tier").agg(
        direct=("labels", "size"), signals=("signals", "sum"), labels=("labels", "sum"),
        complete=("complete", "sum"), mean_abs_bp=("gap_bp", "mean"), max_abs_bp=("gap_bp", "max"),
    ).reset_index()


def contributions(
    rows: pd.DataFrame, support: pd.DataFrame, classification: pd.DataFrame,
    priorities: np.ndarray, expected: pd.Series,
) -> pd.DataFrame:
    """Reconcile the observed interaction before grouping by independent price coverage."""
    keys = ["decision_date", "symbol"]
    scored = rows.set_index(keys)
    selected = support.loc[support.source.ne("missing"), [*keys, "source"]]
    if not pd.MultiIndex.from_frame(selected[keys]).equals(scored.loc[scored.outcome.notna()].index):
        raise WorkflowError("Coverage must identify every observed seat exactly once.")
    # Availability determines the same conditional panels as in the study.
    # The support flags only partition contributions after the ranks are set.
    ranked = ranked_exposure(selected, scored, classification, priorities)
    daily = ranked.groupby("decision_date").annual_contribution.sum() * len(expected)
    if not np.array_equal(daily.index, expected.index) or not np.allclose(daily, expected, atol=1e-14, rtol=0):
        raise WorkflowError("Signed contributions do not reproduce the daily interaction.")
    return ranked.merge(rows[[*keys, "entry_date", "end_date"]], on=keys, validate="one_to_one")


def joint_support(annual: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each year equal weight and retain every contract leg, even if its coefficient cancels."""
    ranked = pd.concat(annual, ignore_index=True)
    ranked["joint_coefficient"] = ranked.annual_coefficient / len(annual)
    ranked["joint_bp"] = ranked.annual_contribution * 1e4 / len(annual)
    grouped = ranked.assign(
        nonzero=ranked.joint_coefficient.ne(0), magnitude=ranked.joint_coefficient.abs(),
    ).groupby("source").agg(
        rows=("symbol", "size"), nonzero=("nonzero", "sum"), magnitude=("magnitude", "sum"),
        joint_bp=("joint_bp", "sum"),
    )
    columns = ["decision_date", "symbol", "entry_date", "end_date", "outcome", "joint_coefficient", "joint_bp"]
    return grouped, ranked.loc[ranked.source.eq("contract"), columns]


def verify(
    directory: Path, source_dir: Path, claim_prices: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    lock, protocol, rules, plan = prepare.inputs()
    _, checks = prepare.evidence_manifest(lock)
    reference = prepare.verified_reference(lock)
    study.verify_output(directory, reference["tables_sha256"])
    digests = read_csv_round_trip(directory / "digests.csv")
    expected = digests.loc[digests.table.eq("evaluation")].set_index("case").sha256
    choices = read_csv_round_trip(directory / "decisions.csv")
    daily = read_csv_round_trip(directory / "daily.csv", parse_dates=["decision_date"])
    gaps = read_csv_round_trip(directory / "missing_endpoints.csv", parse_dates=["decision_date"])
    bounds = verify_cap_gaps.joint_limits(plan, daily, gaps, read_csv_round_trip(directory / "sensitivity.csv"))
    print("Joint interval endpoint bounds and raw p lower bound at fixed ranks, by block length.")
    print(bounds.to_string(index=False))
    path = daily.loc[daily.case.eq("total")].set_index("decision_date").interaction
    sources = prepare.market_inputs(lock, source_dir)
    records = parse_artifact_json((parent.CONFIG / "cap_official_claims.json").read_bytes())
    history = prepare.RAW.with_name("cap_official_nasdaq.csv")
    parent.prepare.require_file(history, records["nasdaq_sha256"])
    prices = verify_cap_closes.mat_history(
        prepare.quotes(history), sources["vendor"], prepare.quotes(directory / "trace.csv"),
        prepare.quotes(directory / "prior_copies.csv"),
    )
    print("Nasdaq Close/Last and archival vendor comparison. NOCP remains unverified.")
    print(prices[["date", "close_last", "vendor_dollars", "volume", "vendor_volume"]].to_string(index=False))
    marks = study.replay.cap_source_evidence.source("gap_observations", "date", "settlement")
    otc = marks.loc[marks.gap_symbol.eq("SPN")].set_index("date").previous_close
    summaries, exposure = [], []
    runs = {case: [] for case in expected.index}
    for year in plan.protocol["study"]["years"]:
        market = parent.load_year(plan, year)
        _, _, _, cohort = parent.audit_year(plan, market, year)
        variants, diagnostics = study.replay.scenarios(plan, protocol, rules, checks, market, year, sources)
        evidence = vendor_pairs(
            market.history, sources["vendor"], variants["total"], market.dates,
            set(prepare.exclusions(plan, year)), rules["closes"],
        )
        if evidence[0].to_numpy().sum() != diagnostics["vendor_coverage"].pairs.sum():
            raise WorkflowError("Daily overlap count disagrees with the replay.")
        for case in runs:
            variant = case if case in variants else study.replay.BASES[case]
            selected = choices.loc[choices.case.eq(case) & choices.year.eq(year)]
            rows, support = reconstruct(
                cohort, market.dates, variants[variant], selected, market.terms, otc,
                evidence if case == "total" else None,
            )
            runs[case].append(rows.assign(year=year))
            if support is not None:
                summaries.append(direct_counts(support).assign(year=year))
                exposure.append(contributions(
                    rows, support, market.classification, parent.priority_paths(plan, market, year),
                    path.loc[path.index.year == year],
                ))

    for case, years in runs.items():
        combined = pd.concat(years, ignore_index=True)
        if parent.result_hashes({"evaluation": combined})["evaluation"] != expected.at[case]:
            raise WorkflowError(f"Signal or return mismatch in {case}.")
        print(f"{case:12}  {len(combined):,} verified seat rows", flush=True)
    joint, claims = joint_support(exposure)
    exits = prepare.quotes(directory / "exits.csv")
    claims = verify_cap_claims.disclosures(claims, exits, records)
    verify_cap_holders.check(claims, exits, records)
    if claim_prices:
        claims = verify_cap_claims.compare(claims, exits, claim_prices, records, sources["vendor"])
    return pd.concat(summaries, ignore_index=True), joint, claims


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--artifact-dir", type=Path, required=True, help="Existing official-return replay.")
    parser.add_argument("--source-dir", type=Path, default=prepare.ROOT / "artifacts" / "cap_source_check")
    parser.add_argument("--claims", type=Path, help="New CSV of contract exposures outside the verified bundle.")
    parser.add_argument("--claim-prices", type=Path, help="Check CTA files here and secondary closes separately.")
    args = parser.parse_args()
    if args.claims and (args.claims.exists() or args.claims.resolve().is_relative_to(args.artifact_dir.resolve())):
        parser.error("--claims needs an unused path outside the verified bundle.")
    summary, joint, claims = verify(args.artifact_dir, args.source_dir, args.claim_prices)
    if args.claims:
        claims.to_csv(args.claims, mode="x", index=False)
    print("Direct seat coverage in total, tiers 0/1/2 are large/mid/small.")
    print(summary.to_string(index=False))
    print("Contributions in total at observed ranks, magnitude is the sum of absolute coefficients.")
    print(joint.to_string())


if __name__ == "__main__":
    try:
        main()
    except (AlphaForgeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
