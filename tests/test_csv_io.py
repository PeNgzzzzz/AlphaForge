"""Check the CSV precision contract against the installed pandas parser."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from alphaforge.common.csv_io import read_csv_round_trip


@pytest.mark.filterwarnings("error")
def test_float64_round_trip_keeps_adjacent_values_and_signed_zero(tmp_path: Path) -> None:
    values = [
        math.nextafter(0.1, -math.inf), 0.1, math.nextafter(0.1, math.inf),
        -0.12345678901234568, 1.234567890123456e-45, 1.0000000000000002,
        -0.0, 0.0, math.nextafter(0.0, math.inf), math.nextafter(math.inf, 0.0),
    ]
    path = tmp_path / "scores.csv"
    pd.DataFrame({"score": values}).to_csv(path, index=False)
    restored = read_csv_round_trip(path)
    assert [value.hex() for value in restored["score"]] == [value.hex() for value in values]


@pytest.mark.filterwarnings("error")
def test_explicit_missing_fields_and_text_identifiers_survive_parsing(tmp_path: Path) -> None:
    path = tmp_path / "ledger.csv"
    path.write_text("symbol,score\n000001,0.10000000000000002\nNA,\nNULL,0.1\n")
    rows = read_csv_round_trip(
        path, dtype={"symbol": "string"}, keep_default_na=False, na_values=[""],
    )
    assert rows["symbol"].tolist() == ["000001", "NA", "NULL"]
    assert rows["score"].dropna().tolist() == [0.10000000000000002, 0.1]
    assert pd.isna(rows.loc[1, "score"])
