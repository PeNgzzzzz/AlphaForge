"""CSV parsing for numerical research inputs and saved experiment tables."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from packaging.version import Version
import pandas as pd


def read_csv_round_trip(path: str | Path, **options: Any) -> pd.DataFrame:
    """Preserve adjacent float64 scores while keeping each table's text and NA rules."""
    # pandas 3.1 unified the converters and deprecated the float_precision argument.
    if Version(pd.__version__).release[:2] < (3, 1):
        options["float_precision"] = "round_trip"
    return pd.read_csv(path, **options)


def read_csv_cells(path: Path) -> pd.DataFrame:
    """Preserve every exported cell, including text tickers and explicit blanks."""
    # Index inference, padded rows and skipped blank lines can mask corruption
    # before either a keyed comparison or a normalized table digest.
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = csv.reader(handle, strict=True)
            header = next(rows, [])
            if not header or len(set(header)) != len(header) or "" in header:
                raise ValueError(f"Invalid header in {path.name}.")
            records = []
            for row in rows:
                if len(row) != len(header):
                    raise ValueError(f"Invalid field count in {path.name} at line {rows.line_num}.")
                records.append(row)
    except csv.Error as error:
        raise ValueError(f"Malformed CSV in {path.name}.") from error
    return pd.DataFrame(records, columns=header, dtype=str)
