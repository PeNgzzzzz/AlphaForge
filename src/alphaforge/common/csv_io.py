"""CSV parsing for numerical research inputs and saved experiment tables."""

from __future__ import annotations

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
