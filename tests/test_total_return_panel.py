"""Index levels, benchmark alignment and complete daily quotes for the multi-year study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaforge.data import DataValidationError
from alphaforge.data.total_return_panel import prepare_total_return_panel


def _bars() -> pd.DataFrame:
    dates = pd.to_datetime(["2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06"])
    # A has a split and then a distribution. Both are in the provider's adjusted series.
    frame = pd.DataFrame({
        "symbol": ["A"] * 3 + ["B"] * 3 + ["SPY"] * 4,
        "date": [*dates[1:], *dates[1:], *dates],
        "close": [100.0, 51, 51, 70, 70, 70, 80, 100, 100, 105],
        "adj_close": [50.0, 51, 52, 30, 30, 30, 80, 100, 100, 105],
    })
    return frame.assign(
        open=frame.close * 0.99, high=frame.close * 1.02, low=frame.close * 0.98,
        volume=1000.0, dividends=[0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    )


def _prepare(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return prepare_total_return_panel(
        bars, symbols={"A", "B"}, benchmark="SPY", start="2021-01-04",
        end="2021-01-06", sessions=3, previous_benchmark_date="2020-12-31",
    )


def test_adjusted_levels_are_rebased_once_and_keep_the_first_benchmark_return() -> None:
    bars = _bars()
    original = bars.copy(deep=True)
    stocks, benchmark = _prepare(bars)
    pd.testing.assert_frame_equal(bars, original)
    assert stocks.columns.tolist() == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert stocks.symbol.tolist() == ["A"] * 3 + ["B"] * 3
    assert stocks.close.tolist() == [100, 102, 104, 100, 100, 100]
    assert stocks.open.tolist() == pytest.approx(stocks.close * 0.99)
    assert stocks.low.tolist() == pytest.approx(stocks.close * 0.98)
    assert stocks.high.tolist() == pytest.approx(stocks.close * 1.02)
    assert stocks.volume.eq(1000).all()
    assert benchmark.date.tolist() == stocks.date.iloc[:3].tolist()
    assert benchmark.benchmark_return.tolist() == pytest.approx([0.25, 0, 0.05])

    # A later vendor rescaling of the entire history has no economic effect.
    bars["adj_close"] *= bars.symbol.map({"A": 3, "B": 0.25, "SPY": 2})
    changed = _prepare(bars.iloc[::-1])
    pd.testing.assert_frame_equal(stocks, changed[0], check_exact=True)
    pd.testing.assert_frame_equal(benchmark, changed[1], check_exact=True)


def test_missing_or_misaligned_quotes_cannot_hide_in_the_balanced_panel() -> None:
    bars = _bars()
    with pytest.raises(DataValidationError, match="duplicate"):
        _prepare(pd.concat([bars, bars.iloc[:1]], ignore_index=True))
    with pytest.raises(DataValidationError, match="preceding close"):
        _prepare(bars.drop(index=6))
    with pytest.raises(DataValidationError, match="benchmark calendar"):
        _prepare(bars.drop(index=8))
    with pytest.raises(DataValidationError, match="Incomplete stock"):
        _prepare(bars.drop(index=4))
    bars.loc[4, "date"] = pd.Timestamp("2021-01-03")
    with pytest.raises(DataValidationError, match="Incomplete stock"):
        _prepare(bars)


@pytest.mark.parametrize("column, value", [
    ("adj_close", np.nan), ("adj_close", np.inf), ("adj_close", 0),
    ("adj_close", -5), ("high", np.inf), ("volume", 0),
])
def test_invalid_adjustment_and_unusable_bars_fail(column: str, value: float) -> None:
    bars = _bars()
    bars.loc[2, column] = value
    with pytest.raises(DataValidationError):
        _prepare(bars)


def test_missing_adjustment_and_rounded_zero_index_are_rejected() -> None:
    with pytest.raises(DataValidationError, match="adj_close"):
        _prepare(_bars().drop(columns="adj_close"))
    bars = _bars()
    bars.loc[6, "adj_close"] = 1e-12
    with pytest.raises(DataValidationError, match="rebasing"):
        _prepare(bars)
