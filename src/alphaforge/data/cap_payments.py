"""Reconcile dated disposition evidence and simulated share-level settlement amounts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError


def payment_evidence(
    events: pd.DataFrame, filings: pd.DataFrame, payments: pd.DataFrame,
) -> pd.DataFrame:
    """One reviewed disposition per issuer and class, separately from payment disclosures."""
    if (
        events.empty or any(t.symbol.isna().any() or not t.symbol.is_unique for t in (events, filings, payments))
        or not set(filings.symbol) <= set(events.symbol) or not set(payments.symbol) <= set(events.symbol)
        or filings.duplicated(["accession", "transaction"]).any() or not filings.units.gt(0).all()
        or not np.isfinite(filings.units).all() or not filings.code.isin(["D", "U", "S", "J"]).all()
        or not filings.filed.ge(filings.date).all()
        or not filings.title.str.contains(r"common|ordinary", case=False, na=False).all()
        or not payments.source.str.startswith("https://", na=False).all()
        or not np.isfinite(payments[["base_cash", "extra_cash", "delivered_shares"]]).all().all()
        or payments[["base_cash", "extra_cash", "delivered_shares"]].lt(0).any().any()
        or not payments.delivered_symbol.notna().equals(payments.delivered_shares.gt(0))
        or (payments.base_cash + payments.delivered_shares).le(0).any()
    ):
        raise DataValidationError("Ambiguous exit, payment or share disposition.")
    direct = filings.scope.eq("direct")
    only = filings.scope.eq("record_only")
    notes = ~direct & ~only
    if (
        not filings.scope.isin(["direct", "attached", "defined", "mixed", "election", "aggregate",
                                "base_only", "pre_consolidation", "rounded_lot", "record_only"]).all()
        or not filings.notes.notna().equals(notes)
        or not filings.notes_sha256.astype("string").str.fullmatch("[0-9a-f]{64}", na=False).astype(bool).equals(notes)
        or not np.isfinite(filings.price.dropna()).all() or filings.price.lt(0).any()
        or not filings.loc[direct, "price"].gt(0).all()
        or not filings.loc[direct, "price"].eq(filings.loc[direct, "cash"]).all()
        or filings.loc[direct, "shares"].notna().any()
        or filings.loc[only | filings.scope.eq("rounded_lot"), ["cash", "shares"]].notna().any().any()
    ):
        raise DataValidationError("Unsupported per-share evidence or missing linked disposition note.")
    evidence = filings.rename(columns={"scope": "filing_scope", "cash": "filing_cash", "shares": "filing_shares"})
    result = events.merge(evidence, on="symbol", how="left", validate="one_to_one")
    result = result.merge(payments.rename(columns={"source": "payment_source"}), on="symbol",
                          how="left", validate="one_to_one")
    documented = result.filing_scope.notna()
    result["disclosed_cash"] = result.base_cash + result.extra_cash
    # The record-date stub is separate from VVC's merger price. RDC's
    # disposition reports shares before the successor's 1-for-4 consolidation.
    base = result.filing_scope.eq("base_only")
    pre = result.filing_scope.eq("pre_consolidation")
    cash = result.filing_cash.where(~base, result.filing_cash + result.extra_cash)
    shares = result.filing_shares.where(~pre, result.filing_shares / 4)
    comparable = ~result.filing_scope.isin(["rounded_lot", "record_only"]) & documented
    disclosed = result.disclosed_cash.notna()
    delivery = result.delivered_shares.gt(0)
    if (
        not np.isfinite(result[["cash", "shares"]]).all().all()
        or result[["cash", "shares"]].lt(0).any().any()
        or (result.cash + result.shares).le(0).any()
        or not result.date.between(result.last_trade, result.first_unquoted).eq(documented).all()
        or (base & (result.symbol.ne("VVC") | result.extra_cash.isna())).any()
        or (pre & result.symbol.ne("RDC")).any()
        or (comparable & (cash.isna().ne(result.cash.eq(0)) | shares.isna().ne(result.shares.eq(0)))).any()
        or (cash.notna() & ~np.isclose(cash, result.cash, atol=1e-10, rtol=0)).any()
        or (shares.notna() & ~np.isclose(shares, result.shares, atol=1e-10, rtol=0)).any()
        or (disclosed & ~np.isclose(result.disclosed_cash, result.cash, atol=1e-10, rtol=0)).any()
        or (disclosed & ~np.isclose(result.delivered_shares, result.shares, atol=1e-10, rtol=0)).any()
        or not result.loc[delivery, "delivered_symbol"].eq(result.loc[delivery, "successor"]).all()
    ):
        raise DataValidationError("Exit date, share basis or per-share amount differs from the contract.")
    result["filing_scope"] = result.filing_scope.fillna("no_disposition")
    return result


def ledger_check(
    events: pd.DataFrame, settlements: pd.DataFrame, training: pd.DataFrame,
) -> pd.DataFrame:
    """Rebuild candidate cash and stock weights using the day's gross portfolio denominator."""
    keys = ["date", "pool", "parameter_value"]
    if (
        events.duplicated(["symbol", "first_unquoted"]).any() or settlements.duplicated([*keys, "symbol"]).any()
        or training.duplicated(keys).any() or not settlements.is_settlement.eq(True).all()
    ):
        raise DataValidationError("Duplicate or invalid candidate settlement.")
    rows = settlements.merge(training[[*keys, "gross_return"]], on=keys, how="left", validate="many_to_one")
    terms = ["symbol", "first_unquoted", "cash", "shares", "successor"]
    rows = rows.merge(events[terms + ["last_price", "successor_price"]],
                      on=terms, how="left", validate="many_to_one")
    stock = rows.shares > 0
    required = ["last_price", "cash", "shares", "gross_return", "asset_return", "executed_weight",
                "cash_received_weight", "stock_delivered_weight", "gross_return_contribution"]
    if (
        not rows.date.eq(rows.first_unquoted).all() or not np.isfinite(rows[required]).all().all()
        or rows.last_price.le(0).any() or rows.gross_return.le(-1).any()
        or not rows.successor_price.notna().equals(stock) or not rows.successor.notna().equals(stock)
        or not rows.settlement_successor.notna().equals(stock)
        or not rows.loc[stock, "settlement_successor"].eq(rows.loc[stock, "successor"]).all()
        or not np.isfinite(rows.loc[stock, "successor_price"]).all()
        or rows.loc[stock, "successor_price"].le(0).any()
    ):
        raise DataValidationError("Missing or invalid daily settlement input.")
    delivery = rows.shares * rows.successor_price.where(stock, 0.)
    scale = rows.executed_weight / rows.last_price / (1 + rows.gross_return)
    rows["reconstructed_cash"] = scale * rows.cash
    rows["reconstructed_stock"] = scale * delivery
    rows["reconstructed_return"] = (rows.cash + delivery) / rows.last_price - 1
    rows["contribution_error"] = rows.executed_weight * rows.reconstructed_return - rows.gross_return_contribution
    if not all(np.allclose(value, 0., atol=1e-14, rtol=0) for value in (
        rows.reconstructed_cash - rows.cash_received_weight, rows.reconstructed_stock - rows.stock_delivered_weight,
        rows.reconstructed_return - rows.asset_return, rows.contribution_error,
    )):
        raise DataValidationError("A settlement differs from the delivered cash, shares or return.")
    return rows
