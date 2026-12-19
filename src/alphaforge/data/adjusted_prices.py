"""Adjusted-price utilities for daily OHLCV data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaforge.data._validation import DataValidationError
from alphaforge.data.corporate_actions import validate_corporate_actions
from alphaforge.data.market_data import validate_ohlcv

_PRICE_COLUMNS = ("open", "high", "low", "close")
_FACTOR_COLUMNS = ("price_adjustment_factor", "volume_adjustment_factor")
_RAW_COLUMNS = ("raw_close", "raw_volume")
_OUTPUT_COLUMNS = (*_RAW_COLUMNS, "return_close", *_FACTOR_COLUMNS)


def _has_split_adjustments(frame: pd.DataFrame) -> bool:
    """Require the complete set of units when adjustment factors are present."""
    if not any(column in frame for column in _FACTOR_COLUMNS):
        return False
    missing = [name for name in _OUTPUT_COLUMNS if name not in frame]
    if missing:
        raise DataValidationError(
            f"Split-adjusted panel is missing {', '.join(missing)}. "
            "Rebuild it from unadjusted OHLCV."
        )
    return True


def as_traded_columns(frame: pd.DataFrame) -> tuple[str, str]:
    """Resolve the close and volume observed in each session's original units."""
    return _RAW_COLUMNS if _has_split_adjustments(frame) else ("close", "volume")


def return_close_column(frame: pd.DataFrame) -> str:
    """Use a continuous close whose past values are independent of later splits."""
    return "return_close" if _has_split_adjustments(frame) else "close"


def apply_split_adjustments(
    ohlcv: pd.DataFrame,
    corporate_actions: pd.DataFrame,
    *,
    ohlcv_source: str = "ohlcv",
    corporate_actions_source: str = "corporate actions",
) -> pd.DataFrame:
    """Return a backward split-adjusted OHLCV panel.

    The adjustment is purely representational: rows dated strictly before a split
    ex-date are rescaled so split events do not create artificial price jumps.
    Ex-date rows themselves are left unchanged because daily prices on the ex-date
    are already assumed to trade on the post-split basis.
    Keep as-traded close and volume for absolute thresholds and per-share ratios.
    For returns and signals, ``return_close`` tracks the value of one share held
    since the first quote, using only splits effective by each observation.
    """

    validated_ohlcv = validate_ohlcv(ohlcv, source=ohlcv_source)
    conflicts = [name for name in _OUTPUT_COLUMNS if name in validated_ohlcv]
    if conflicts:
        raise DataValidationError(
            f"{ohlcv_source} already contains split adjustment columns: {', '.join(conflicts)}."
        )
    validated_actions = validate_corporate_actions(
        corporate_actions,
        source=corporate_actions_source,
    )

    adjusted = validated_ohlcv.copy()
    adjusted["raw_close"] = adjusted["close"]
    adjusted["raw_volume"] = adjusted["volume"]
    adjusted["return_close"] = adjusted["close"].astype(float)
    adjusted["price_adjustment_factor"] = 1.0
    adjusted["volume_adjustment_factor"] = 1.0

    split_actions = validated_actions.loc[
        validated_actions["action_type"].eq("split"),
        ["symbol", "ex_date", "split_ratio"],
    ].copy()
    if split_actions.empty:
        return adjusted

    adjusted_groups: list[pd.DataFrame] = []
    split_groups = {
        symbol: frame for symbol, frame in split_actions.groupby("symbol", sort=False)
    }

    for symbol, symbol_frame in adjusted.groupby("symbol", sort=False):
        split_frame = split_groups.get(symbol)
        if split_frame is None or split_frame.empty:
            adjusted_groups.append(symbol_frame)
            continue

        realized, volume_factors = _split_factors(symbol_frame["date"], split_frame)
        price_factors = 1.0 / volume_factors

        adjusted_symbol = symbol_frame.copy()
        adjusted_symbol["return_close"] = adjusted_symbol["raw_close"] * realized
        adjusted_symbol["price_adjustment_factor"] = price_factors
        adjusted_symbol["volume_adjustment_factor"] = volume_factors
        for column in _PRICE_COLUMNS:
            adjusted_symbol[column] = adjusted_symbol[column] * price_factors
        adjusted_symbol["volume"] = adjusted_symbol["volume"] * volume_factors
        adjusted_groups.append(adjusted_symbol)

    return pd.concat(adjusted_groups, ignore_index=True)


def _split_factors(
    market_dates: pd.Series, splits: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return products of effective and strictly future splits for each sorted quote."""
    # Both inputs were sorted by validation. The first quote already reflects
    # any split on or before its date. An ex-date belongs to the effective side.
    events = splits.loc[splits["ex_date"] > market_dates.iloc[0]]
    counts = events["ex_date"].searchsorted(market_dates, side="right")
    ratios = events["split_ratio"].to_numpy(dtype=float)
    # Build each direction independently. Dividing a final factor by future
    # factors can introduce rounding changes in historical signal rankings.
    effective = np.concatenate(([1.0], ratios.cumprod()))
    future = np.concatenate((ratios[::-1].cumprod()[::-1], [1.0]))
    return effective[counts], future[counts]
