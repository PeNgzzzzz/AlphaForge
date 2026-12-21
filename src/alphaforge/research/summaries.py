"""Numerical input summaries shared by experiment metadata and reports."""

from __future__ import annotations

from typing import Any

import pandas as pd


def summarize_market_data(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize core market-data coverage."""
    unique_dates = frame["date"].drop_duplicates().sort_values(kind="mergesort")
    return {
        "rows": int(len(frame)),
        "symbols": int(frame["symbol"].nunique()),
        "trading_dates": int(unique_dates.nunique()),
        "start_date": frame["date"].min().date().isoformat(),
        "end_date": frame["date"].max().date().isoformat(),
    }


def summarize_data_quality(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize simple coverage and range diagnostics for daily OHLCV data."""
    rows_per_symbol = frame.groupby("symbol", sort=True).size()
    symbols_per_date = frame.groupby("date", sort=True)["symbol"].nunique()
    return {
        "rows_per_symbol_min": int(rows_per_symbol.min()),
        "rows_per_symbol_avg": float(rows_per_symbol.mean()),
        "rows_per_symbol_max": int(rows_per_symbol.max()),
        "symbols_per_date_min": int(symbols_per_date.min()),
        "symbols_per_date_avg": float(symbols_per_date.mean()),
        "symbols_per_date_max": int(symbols_per_date.max()),
        "close_min": float(frame["close"].min()),
        "close_max": float(frame["close"].max()),
        "volume_min": float(frame["volume"].min()),
        "volume_max": float(frame["volume"].max()),
    }


def summarize_benchmark_data(frame: pd.DataFrame | None) -> dict[str, Any] | None:
    """Summarize a benchmark return series for reporting and metadata."""
    if frame is None:
        return None

    realized_volatility = frame["benchmark_return"].std(ddof=1)
    return {
        "rows": int(len(frame)),
        "start_date": frame["date"].min().date().isoformat(),
        "end_date": frame["date"].max().date().isoformat(),
        "average_daily_return": float(frame["benchmark_return"].mean()),
        "realized_volatility": (
            float(realized_volatility * (252.0**0.5))
            if pd.notna(realized_volatility)
            else None
        ),
    }


def summarize_universe_eligibility(frame: pd.DataFrame | None) -> dict[str, Any] | None:
    """Summarize lagged universe eligibility in a metadata-friendly form."""
    if frame is None or "is_universe_eligible" not in frame.columns:
        return None

    eligible = frame["is_universe_eligible"].fillna(False).astype(bool)
    excluded = ~eligible
    total_rows = int(len(frame))
    eligible_rows = int(eligible.sum())
    per_date_eligible_symbols = (
        frame.loc[eligible]
        .groupby("date", sort=True)["symbol"]
        .nunique()
        .reindex(frame["date"].drop_duplicates().sort_values(), fill_value=0)
    )
    exclusion_reasons: dict[str, int] = {}
    if excluded.any() and "universe_exclusion_reason" in frame.columns:
        reason_counts = (
            frame.loc[excluded, "universe_exclusion_reason"]
            .dropna()
            .astype(str)
            .str.split(";")
            .explode()
        )
        reason_counts = reason_counts.loc[reason_counts != ""].value_counts()
        exclusion_reasons = {str(reason): int(count) for reason, count in reason_counts.items()}

    return {
        "total_rows": total_rows,
        "eligible_rows": eligible_rows,
        "excluded_rows": total_rows - eligible_rows,
        "eligible_symbols": int(frame.loc[eligible, "symbol"].nunique()),
        "total_symbols": int(frame["symbol"].nunique()),
        "eligible_symbols_per_date_min": int(per_date_eligible_symbols.min()),
        "eligible_symbols_per_date_avg": float(per_date_eligible_symbols.mean()),
        "eligible_symbols_per_date_max": int(per_date_eligible_symbols.max()),
        "first_eligible_date": (
            frame.loc[eligible, "date"].min().date().isoformat()
            if eligible_rows > 0
            else "None"
        ),
        "exclusion_reasons": exclusion_reasons,
    }
