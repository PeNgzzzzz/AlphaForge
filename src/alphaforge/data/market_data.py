"""Daily OHLCV market data loading and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alphaforge.common.validation import ExceptionFactory, normalize_decision_column
from alphaforge.data._validation import (
    DataValidationError,
    PathLike,
    parse_daily_dates,
    parse_numeric_column,
    parse_symbols,
    read_symbol_csv,
)

CANONICAL_OHLCV_COLUMNS = (
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
_NUMERIC_COLUMNS = ("open", "high", "low", "close", "volume")
_PRICE_COLUMNS = ("open", "high", "low", "close")
CLOSE_COLUMNS = ("date", "symbol", "close", "raw_close")
SPLIT_COLUMNS = (
    "raw_close", "raw_volume", "raw_open", "raw_high", "raw_low",
    "return_close", "effective_split_factor", "price_adjustment_factor", "volume_adjustment_factor",
)
MARKET_FIELDS = frozenset((*CANONICAL_OHLCV_COLUMNS, *SPLIT_COLUMNS))


def has_split_adjustments(frame: pd.DataFrame) -> bool:
    """A factor or return index marks a split panel even if other fields were lost."""
    if not any(name in frame for name in (
        "price_adjustment_factor", "volume_adjustment_factor", "effective_split_factor", "return_close",
    )):
        return False
    missing = [name for name in SPLIT_COLUMNS if name not in frame]
    if missing:
        raise DataValidationError(
            f"Split-adjusted panel is missing {', '.join(missing)}. "
            "Rebuild it from unadjusted OHLCV."
        )
    return True


def check_split_inputs(
    frame: pd.DataFrame, *columns: str | None, error_factory: ExceptionFactory = ValueError,
) -> None:
    """Protect direct Python callers even when there is no pipeline config."""
    if has_split_adjustments(frame):
        for name in columns:
            if name is not None:
                normalize_decision_column(
                    name, parameter_name="decision input", split_adjusted=True, error_factory=error_factory,
                )


def validate_price_panel(frame: pd.DataFrame, *, source: str, close_only: bool) -> pd.DataFrame:
    """Require an explicit opt-in to the traded-close contract at each pipeline stage."""
    if not isinstance(close_only, bool):
        raise DataValidationError("close_only must be a boolean.")
    if close_only:
        return validate_traded_closes(frame, source=source)
    return validate_ohlcv(frame, source=source)


def validate_traded_closes(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    """Validate an explicit return index and a separate as-traded dollar close."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("validate_traded_closes expects a pandas DataFrame.")
    incompatible = {"open", "high", "low", "volume", *SPLIT_COLUMNS} - {"raw_close"}
    if (
        not frame.columns.is_unique or frame.empty or not set(CLOSE_COLUMNS) <= set(frame)
        or incompatible.intersection(frame)
    ):
        raise DataValidationError(f"{source} needs close-only quotes including raw_close, without OHLCV.")
    result = frame.copy()
    result["date"] = parse_daily_dates(result.date, source=source, dataset_label="close-only quotes")
    result["symbol"] = parse_symbols(result.symbol, source=source)
    if result.duplicated(["symbol", "date"]).any():
        raise DataValidationError(f"{source} contains duplicate symbol/date rows.")
    for name in ("close", "raw_close"):
        values = result[name]
        if not pd.api.types.is_numeric_dtype(values) or values.dtype.kind not in "iuf":
            raise DataValidationError(f"{source} needs numeric {name} values.")
        if values.isna().any() or not np.isfinite(values).all() or values.le(0).any():
            raise DataValidationError(f"{source} needs finite positive {name} values.")
    return result.sort_values(["symbol", "date"], ignore_index=True)


def load_ohlcv(path: PathLike) -> pd.DataFrame:
    """Load and validate daily OHLCV data from CSV or Parquet."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        frame = read_symbol_csv(file_path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(file_path)
    else:
        raise ValueError(
            f"Unsupported file format for {file_path}. Expected .csv or .parquet."
        )

    return validate_ohlcv(frame, source=str(file_path))


def validate_ohlcv(frame: pd.DataFrame, *, source: str = "dataframe") -> pd.DataFrame:
    """Validate a daily OHLCV frame and return a normalized copy."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("validate_ohlcv expects a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise DataValidationError(f"{source} contains duplicate column names.")

    missing_columns = [
        column for column in CANONICAL_OHLCV_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise DataValidationError(
            f"{source} is missing required OHLCV columns: {missing_text}."
        )

    validated = frame.copy()
    validated["date"] = parse_daily_dates(
        validated["date"],
        source=source,
        dataset_label="OHLCV data",
    )
    validated["symbol"] = parse_symbols(validated["symbol"], source=source)

    adjusted = has_split_adjustments(validated)
    for column in _NUMERIC_COLUMNS + (SPLIT_COLUMNS if adjusted else ()):
        validated[column] = parse_numeric_column(
            validated[column], column_name=column, source=source
        )
        if validated[column].dtype.kind not in "iuf" or not np.isfinite(validated[column]).all():
            raise DataValidationError(f"{source} requires finite numeric values in '{column}'.")
    _validate_price_and_volume_integrity(validated, source=source)
    if adjusted:
        _validate_split_units(validated, source=source)

    duplicate_rows = validated.duplicated(subset=["symbol", "date"], keep=False)
    if duplicate_rows.any():
        duplicate_keys = (
            validated.loc[duplicate_rows, ["symbol", "date"]]
            .drop_duplicates()
            .sort_values(["symbol", "date"])
        )
        sample = ", ".join(
            f"({row.symbol}, {row.date.date().isoformat()})"
            for row in duplicate_keys.itertuples(index=False)
        )
        raise DataValidationError(
            f"{source} contains duplicate symbol/date rows: {sample}."
        )

    ordered_columns = list(CANONICAL_OHLCV_COLUMNS) + [
        column for column in validated.columns if column not in CANONICAL_OHLCV_COLUMNS
    ]
    validated = validated.loc[:, ordered_columns]
    validated = validated.sort_values(["symbol", "date"], kind="mergesort")
    return validated.reset_index(drop=True)


def _validate_split_units(frame: pd.DataFrame, *, source: str) -> None:
    """Reject inconsistent units before returns, participation and features diverge."""
    for column in SPLIT_COLUMNS:
        values = frame[column]
        if (values.lt(0) if column == "raw_volume" else values.le(0)).any():
            raise DataValidationError(f"{source} contains invalid split values in '{column}'.")

    def check(column: str, expected: pd.Series) -> None:
        if not np.allclose(frame[column], expected, rtol=1e-12, atol=0):
            raise DataValidationError(f"{source} contains inconsistent split units for '{column}'.")

    check("price_adjustment_factor", 1 / frame["volume_adjustment_factor"])
    check("return_close", frame["raw_close"] * frame["effective_split_factor"])
    for column in _PRICE_COLUMNS:
        check(column, frame[f"raw_{column}"] * frame["price_adjustment_factor"])
    check("volume", frame["raw_volume"] * frame["volume_adjustment_factor"])


def _validate_price_and_volume_integrity(
    frame: pd.DataFrame, *, source: str
) -> None:
    """Validate basic daily OHLCV integrity constraints."""
    non_positive_price_columns = [
        column for column in _PRICE_COLUMNS if (frame[column] <= 0.0).any()
    ]
    if non_positive_price_columns:
        columns_text = ", ".join(non_positive_price_columns)
        raise DataValidationError(
            f"{source} contains non-positive price values in: {columns_text}."
        )

    if (frame["volume"] < 0.0).any():
        raise DataValidationError(f"{source} contains negative volume values.")

    if (frame["high"] < frame["low"]).any():
        raise DataValidationError(f"{source} contains rows where high is below low.")

    open_close_outside_range = (
        frame["open"].gt(frame["high"])
        | frame["open"].lt(frame["low"])
        | frame["close"].gt(frame["high"])
        | frame["close"].lt(frame["low"])
    )
    if open_close_outside_range.any():
        raise DataValidationError(
            f"{source} contains rows where open/close fall outside the daily low/high range."
        )
