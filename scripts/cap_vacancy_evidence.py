"""Link missing identities to historical evidence after, and outside, the frozen replay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.common.errors import WorkflowError
from alphaforge.common.csv_io import read_csv_round_trip

if __package__:
    from . import verify_cap_vacancies as verify
else:
    import verify_cap_vacancies as verify

RAW = verify.RAW


def announcements(blocked: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Find the prior admission or the next deletion. Never move the change to an earlier day."""
    actions = changes.assign(
        pool=changes.index_name.str.lower(), effective_date=pd.to_datetime(changes.effective_date),
        published=pd.to_datetime(changes.published),
    )
    keys = ["year", "pool", "symbol"]
    joined = blocked[keys + ["date", "reason"]].merge(
        actions.assign(year=actions.effective_date.dt.year), on=keys, how="left",
    )
    before = joined.effective_date.lt(joined.date)
    admitted = joined.reason.eq("new_history") & joined.is_member.eq(True) & before
    deleted = joined.reason.eq("unquoted") & joined.is_member.eq(False) & ~before
    columns = keys + ["date", "issuer", "table_row", "published", "effective_date", "announcement"]
    links = joined.loc[admitted | deleted, columns].copy()
    result = blocked.merge(links, on=keys + ["date"], how="left", validate="one_to_one")
    if (
        not result.reason.isin(["new_history", "unquoted", "interrupted"]).all()
        or not result.issuer.isna().equals(result.reason.eq("interrupted"))
        or result.published.ge(result.effective_date).any()
    ):
        raise WorkflowError("Ambiguous historical admission, deletion or announcement timing.")
    result["table_row"] = result.table_row.astype("Int64")
    result["action"] = result.reason.map({"new_history": "add", "unquoted": "delete", "interrupted": "none"})
    return result


def trading_dates(ledger: pd.DataFrame, events: pd.DataFrame, starts: pd.DataFrame, gaps: pd.DataFrame) -> pd.DataFrame:
    """Check opening histories, the final trade and the first missing session, including halts."""
    starts = starts.rename(columns={"regular_way": "event_date"}).assign(event="regular_way")
    exits = events[["symbol", "last_trade", "first_unquoted", "source"]].rename(
        columns={"first_unquoted": "event_date"},
    ).assign(event="contract")
    exceptions = gaps.loc[gaps.symbol.isin(ledger.symbol), ["symbol", "first_missing", "source"]]
    exceptions = exceptions.rename(columns={"first_missing": "event_date"}).assign(event="gap")
    evidence = pd.concat([starts, exits, exceptions], ignore_index=True).rename(columns={"source": "event_source"})
    result = ledger.merge(
        evidence.assign(year=evidence.event_date.dt.year), on=["symbol", "year"], how="left", validate="many_to_one",
    )
    early = result.reason.eq("new_history")
    absent = result.reason.eq("unquoted")
    gap = result.reason.eq("interrupted")
    if (
        result.event_source.isna().any() or not early.equals(result.event.eq("regular_way"))
        or not result.loc[early, "event_date"].eq(result.loc[early, "first_quote"]).all()
        or not result.loc[absent, "event_date"].le(result.loc[absent, "date"]).all()
        or not result.loc[absent, "last_quote"].lt(result.loc[absent, "event_date"]).all()
        or (result.event.eq("contract") & result.last_trade.ne(result.last_quote)).any()
        or not (result.loc[gap, "event"].eq("gap") & result.loc[gap, "event_date"].lt(result.loc[gap, "date"])).all()
    ):
        raise WorkflowError("A trading event does not support the historical absence.")
    return result.drop(columns=["last_trade", "exchange"])


def quote_comparison(
    ledger: pd.DataFrame, vendor: pd.DataFrame, alternate: pd.DataFrame, tape: pd.DataFrame,
) -> pd.DataFrame:
    """Audit external tickers. Zero volume, reused symbols and absent coverage are distinct."""
    keys = ["symbol", "date"]
    rows = ledger.loc[ledger.reason.eq("unquoted"), keys + ["common", "last_quote", "event_date"]].copy()
    for label, data in (("vendor", vendor), ("alternate", alternate)):
        quoted = data[keys + ["volume"]].rename(columns={"volume": label + "_volume"})
        rows = rows.merge(quoted, on=keys, how="left", validate="one_to_one")
    rows = rows.merge(tape.loc[tape.kind.eq("absent")].drop(columns="kind"), on=keys,
                      how="left", validate="one_to_one")
    printed = rows.vendor_volume.gt(0) | rows.alternate_volume.gt(0)
    # Nasdaq DTN 2019-15: on Aug 1 the symbol identified the former CHFC.
    reused = rows.symbol.eq("TCF") & rows.date.eq("2019-08-01")
    if (
        not printed[rows.common].equals(reused[rows.common])
        or rows[["listing_reports", "consolidated_reports"]].gt(0).any().any()
    ):
        raise WorkflowError("Unexpected positive-volume observation on a blocked decision.")
    return rows.assign(positive_volume=printed, tcf_reuse=reused)


def trading_evidence(quotes: pd.DataFrame, nasdaq: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    """Keep a dated exchange notice, an issuer request and a reported trade distinguishable."""
    rows = quotes.merge(nasdaq, on="symbol", how="left", validate="many_to_one")
    prints = activity.loc[activity.kind.eq("absent")].drop(columns="kind")
    rows = rows.merge(prints, on=["date", "symbol"], how="left", validate="one_to_one")
    # Some requests/halts were effective AFTER the final traded session.
    # LNCE instead refers to the close of the first *missing* session.
    after = rows.timing.isin(["request_after_last_close", "issuer_stop_at_close", "issuer_stop_after_hours"])
    expected = rows.event_date.where(~after, rows.last_quote)
    covered = rows.timing.notna()
    if (
        not covered.equals(rows.common & rows.listing_reports.isna())
        or not rows.feed.notna().equals(rows.common)
        or not rows.loc[covered, "anchor_date"].eq(expected[covered]).all()
        or set(rows.loc[covered, "symbol"]) != set(nasdaq.symbol)
        or not rows.reported_volume.fillna(0).gt(0).equals(rows.tcf_reuse.astype("boolean"))
    ):
        raise WorkflowError("Dated exchange, issuer or facility evidence differs from the unquoted ledger.")
    return rows


def check_suspensions(quotes: pd.DataFrame, timeline: pd.DataFrame) -> None:
    """A halt or pre-open merger can precede the exchange's formal suspension."""
    actual = quotes.loc[quotes.common & quotes.timing.notna(), ["symbol", "last_quote", "event_date"]]
    rows = actual.drop_duplicates().merge(timeline, how="outer", on="symbol", validate="one_to_one")
    last = rows.reported_last.notna()
    on_gap = rows.suspension.eq(rows.event_date)
    basis = np.select(
        [last, rows.symbol.eq("MBFI"), rows.symbol.eq("ULTI"), on_gap],
        ["last_trading_date", "anticipated_suspension", "issuer_request", "suspension"],
        default="preopen_merger",
    )
    if (
        rows.event_date.isna().any() or not rows.first_unquoted.eq(rows.event_date).all()
        or not rows.loc[last, "reported_last"].eq(rows.loc[last, "last_quote"]).all()
        or not rows.suspension.notna().equals(rows.alert.notna())
        or not rows.alert.isna().equals(rows.symbol.eq("MSCC"))
        or not rows.status.eq("anticipated").equals(rows.symbol.eq("MBFI"))
        or not rows.status.eq("no_alert").equals(rows.alert.isna())
        or (rows.suspension < rows.event_date).any()
        or not np.array_equal(rows.gap_basis, basis) or rows.gap_source.isna().any()
        or rows.status.eq("published").sum() != 17
    ):
        raise WorkflowError("A suspension, last trade or first unquoted session no longer reconciles.")


def tape_requests(
    grid: pd.DataFrame, ledger: pd.DataFrame, sources: dict, starts: pd.DataFrame,
) -> pd.DataFrame:
    """Derive the exact scope from the prior listing venues and dated regular-way evidence."""
    common = ledger.loc[ledger.common]
    dates = pd.DatetimeIndex(sorted(grid.date.unique()))
    exits = sources["events"][["year", "symbol", "last_trade"]]
    venues = sources["tape"][["date", "symbol", "exchange", "ticker"]].rename(columns={"date": "last_trade"})
    unquoted = common.loc[common.reason.eq("unquoted") & common.event.eq("contract")]
    listed = unquoted.merge(exits, on=["year", "symbol"], validate="many_to_one", how="left")
    listed = listed.merge(venues, on=["last_trade", "symbol"], validate="many_to_one", how="left")
    if not listed.exchange.isin(["NYSE", "NASDAQ"]).all() or not listed.ticker.eq(listed.symbol).all():
        raise WorkflowError("Unverified prior venue or ticker for a missing trade.")
    absent = listed.loc[listed.exchange.eq("NYSE"), ["date", "symbol"]]
    early = common.loc[common.reason.eq("new_history"), "symbol"]
    first = starts.loc[starts.exchange.eq("NYSE") & starts.symbol.isin(early), ["regular_way", "symbol"]]
    first = first.rename(columns={"regular_way": "date"})
    indices = dates.get_indexer(first.date)
    if (indices < 1).any() or not (dates[indices - 1].year == first.date.dt.year).all():
        raise WorkflowError("Missing prior trading session for a regular-way start.")
    return pd.concat([
        absent.assign(kind="absent"), first.assign(kind="first"),
        first.assign(date=dates[indices - 1], kind="previous"),
    ]).sort_values(["date", "symbol"], ignore_index=True)


def surplus(grid: pd.DataFrame, openings: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Explain surplus securities only on deficient common pool-days."""
    rows = grid.loc[grid.common & grid.vacancies.gt(0) & grid.surplus.gt(0)].copy()
    securities = ["CENT", "CENTA"]
    holdings = read_csv_round_trip(RAW / "cap_source_check/holdings.csv").set_index("symbol").filter(regex="^sp600_")
    dual = openings.loc[openings.symbol.isin(securities) & openings.index_name.eq("SP600")]
    bridge = changes.loc[changes.symbol.isin(["WH", "GME"]) & changes.index_name.eq("SP400")]
    mid = rows.pool.eq("sp400")
    if (
        not rows.surplus.eq(1).all() or not rows.loc[~mid, "pool"].eq("sp600").all()
        or not dual.groupby("year").symbol.nunique().reindex([2018, 2019]).eq(2).all()
        or holdings.shape[1] != 16 or not holdings.loc[securities].gt(0).all().all()
        or rows.loc[mid, "date"].tolist() != [pd.Timestamp("2018-06-04")]
        or set(bridge[["symbol", "effective_date", "is_member"]].itertuples(index=False, name=None))
        != {("WH", "2018-06-01", True), ("GME", "2018-06-04", False)}
    ):
        raise WorkflowError("Unexplained excess securities at a deficient decision.")
    return rows.assign(context=np.where(mid, "WH_before_GME", "CENT_and_CENTA"))


def audit(base, years: dict, tables: dict) -> dict[str, pd.DataFrame]:
    """Summarize evidence on the complete ledger, without adding eligibility or an outcome."""
    changes = verify.crosswalk()
    rows = tables["blocked"].copy()
    rows = announcements(rows.assign(year=rows.date.dt.year), changes)
    openings = pd.concat([run.market.classification.reset_index().assign(year=year)
                          for year, run in years.items()], ignore_index=True)
    rated = openings[["year", "symbol", "industry", "status", "band"]]
    rows = rows.merge(rated, on=["year", "symbol"], how="left", validate="many_to_one")
    rows["rated"] = rows.band.ge(0)
    rows["band"] = rows.band.astype("Int64")
    rows["status"] = rows.status.fillna("not_at_opening")
    starts = read_csv_round_trip(RAW / "cap_vacancy_starts.csv", parse_dates=["regular_way"])
    gaps = read_csv_round_trip(RAW / "cap_replication/gaps.csv", parse_dates=["first_missing"])
    rows = trading_dates(rows, base.sources["events"], starts, gaps)
    tape = read_csv_round_trip(RAW / "cap_vacancy_cta.csv", parse_dates=["date"])
    tape["date"] = tape.date.astype("datetime64[ns]")
    expected = tape_requests(tables["coverage"], rows, base.sources, starts)
    if not tape[list(expected)].equals(expected):
        raise WorkflowError("Unexpected trading symbols or dates in the CTA audit.")
    quotes = quote_comparison(rows, base.sources["vendor"], base.sources["alternate"], tape)
    nasdaq = read_csv_round_trip(RAW / "cap_vacancy_nasdaq.csv", parse_dates=["anchor_date"])
    activity = read_csv_round_trip(RAW / "cap_vacancy_activity.csv", dtype={"reported_volume": "Int64"})
    activity["date"] = pd.to_datetime(activity.date).astype("datetime64[ns]")
    requests = verify.activity.requests(tables["coverage"], rows)
    if not activity[list(requests)].equals(requests):
        raise WorkflowError("Mismatched regular-way or comparison dates in FINRA selection.")
    quotes = trading_evidence(quotes, nasdaq, activity)
    timeline = read_csv_round_trip(
        RAW / "cap_vacancy_suspensions.csv", parse_dates=["first_unquoted", "reported_last", "suspension"],
    )
    check_suspensions(quotes, timeline)
    return {"blocked": rows, "quotes": quotes, "surplus": surplus(tables["coverage"], openings, changes)}
