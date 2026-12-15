"""Training ranks, fixed-parameter portfolios and realized selection gaps."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from alphaforge.analytics import WalkForwardError, compute_parameter_stability


@pytest.fixture
def evidence() -> tuple[pd.DataFrame, pd.DataFrame]:
    # The first scores tie. The second winner inherits a different portfolio
    # from the one it would have held after trading throughout the test period.
    folds = pd.DataFrame({
        "fold_index": [1, 2],
        "parameter_name": "lookback",
        "selection_metric": "sharpe_ratio",
        "train_start": ["2026-01-05", "2026-01-07"],
        "train_end": ["2026-01-08", "2026-01-12"],
        "test_start": ["2026-01-09", "2026-01-13"],
        "test_end": ["2026-01-12", "2026-01-14"],
        "selected_parameter_value": [20, 5],
        "train_selection_score": [2.0, 3.0],
        "train_cumulative_return": [1.01**4 - 1, 1.03**4 - 1],
        "train_mean_ic": [-0.1, 0.3],
        "test_cumulative_return": [1.02**2 - 1, 0.98**2 - 1],
        "test_total_turnover": [1.0, 2.0],
        "test_transaction_cost": [0.001, 0.002],
    })
    candidates = pd.DataFrame({
        "fold_index": [1, 1, 1, 2, 2, 2],
        "parameter_value": [20, 5, 10, 20, 5, 10],
        "train_sharpe_ratio": [2, 2, math.nan, -1, 3, math.nan],
        "train_mean_ic": [-0.1, 0.5, math.nan, 0.0, 0.3, math.nan],
        "train_cumulative_return": [1.01**4 - 1, 0, 0, 0.99**4 - 1, 1.03**4 - 1, 0],
        "fixed_test_cumulative_return": [1.02**2 - 1, 0.1, 0, 0.97**2 - 1, 1.01**2 - 1, 0],
        "fixed_test_total_turnover": [1, 1, 0, 0.3, 0, 0],
        "fixed_test_transaction_cost": [0.001, 0.001, 0, 0.0003, 0, 0],
    })
    return folds, candidates


def _compute(folds, candidates):
    return compute_parameter_stability(
        folds, candidates, values=[20, 5, 10], train_periods=4, test_periods=2,
    )


def test_order_breaks_ties_and_missing_scores_do_not_count_as_zero(evidence) -> None:
    folds, candidates = evidence
    original = candidates.copy()
    output = _compute(folds, candidates.iloc[::-1])
    pd.testing.assert_frame_equal(candidates, original)
    rows = output.candidate_folds
    assert rows["parameter_value"].tolist() == [20, 5, 10] * 2
    assert rows["train_rank"].dropna().tolist() == [1, 1, 2, 1]
    assert rows.loc[rows["selected"], "parameter_value"].tolist() == [20, 5]
    summary = output.by_parameter.set_index("parameter_value")
    assert summary.index.tolist() == [20, 5, 10]
    assert summary["valid_score_count"].tolist() == [2, 2, 0]
    assert summary["selection_count"].tolist() == [1, 1, 0]
    assert summary["selection_frequency"].tolist() == [0.5, 0.5, 0.0]
    assert summary.loc[20, "mean_train_rank"] == 1.5
    assert pd.isna(summary.loc[10, "mean_train_rank"])
    assert pd.isna(summary.loc[10, "mean_realized_daily_return_gap"])
    assert summary.loc[10, "fixed_oos_cumulative_return"] == 0


def test_geometric_daily_gap_keeps_fixed_and_realized_paths_separate(evidence) -> None:
    result = _compute(*evidence)
    summary = result.by_parameter.set_index("parameter_value")
    assert summary.loc[20, "mean_train_daily_return"] == pytest.approx(0)
    assert summary.loc[20, "mean_fixed_test_daily_return"] == pytest.approx(-0.005)
    assert summary.loc[20, "mean_daily_return_gap"] == pytest.approx(-0.005)
    assert summary.loc[20, "fixed_oos_cumulative_return"] == pytest.approx(1.02**2 * 0.97**2 - 1)
    assert summary.loc[20, "fixed_oos_total_turnover"] == pytest.approx(1.3)
    assert summary.loc[20, "fixed_oos_transaction_cost"] == pytest.approx(0.0013)
    rows = result.candidate_folds
    assert rows["realized_daily_return_gap"].notna().equals(rows["selected"])
    winners = rows.loc[rows["selected"]]
    assert winners["daily_return_gap"].tolist() == pytest.approx([0.01, -0.02])
    assert winners["realized_daily_return_gap"].tolist() == pytest.approx([0.01, -0.05])
    assert summary.loc[5, "mean_realized_daily_return_gap"] == pytest.approx(-0.05)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("parameter_value", 5, "one candidate_folds row"),
        ("fold_index", 7, "one candidate_folds row"),
        ("train_sharpe_ratio", 1, "selected parameter"),
        ("train_mean_ic", 1, "train_mean_ic"),
        ("train_cumulative_return", 0, "train_cumulative_return"),
        ("fixed_test_cumulative_return", 0, "test_cumulative_return"),
        ("fixed_test_total_turnover", 0, "test_total_turnover"),
        ("fixed_test_transaction_cost", -0.1, "non-negative"),
        ("train_cumulative_return", math.nan, "train_cumulative_return"),
        ("train_sharpe_ratio", math.inf, "train_sharpe_ratio"),
        ("fixed_test_cumulative_return", math.inf, "fixed_test_cumulative_return"),
    ],
)
def test_rejects_invalid_grid_scores_and_initial_accounting(evidence, column, value, message) -> None:
    folds, candidates = evidence
    candidates.loc[0, column] = value
    with pytest.raises(WalkForwardError, match=message):
        _compute(folds, candidates)


def test_does_not_drop_a_missing_candidate_or_a_failed_fixed_path(evidence) -> None:
    folds, candidates = evidence
    with pytest.raises(WalkForwardError, match="one candidate_folds row"):
        _compute(folds, candidates.iloc[:-1])
    candidates.loc[5, "fixed_test_cumulative_return"] = -1
    with pytest.raises(WalkForwardError, match="growth"):
        _compute(folds, candidates)


def test_missing_ic_in_every_window_stays_blank_when_selecting_by_sharpe(evidence) -> None:
    folds, candidates = evidence
    result = _compute(folds.assign(train_mean_ic=None), candidates.assign(train_mean_ic=None))
    assert result.candidate_folds["train_mean_ic"].isna().all()
    assert result.by_parameter["selection_count"].tolist() == [1, 1, 0]


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [("train_selection_score", "invalid"), ("test_cumulative_return", pd.NA), ("parameter_name", None)],
)
def test_malformed_fold_inputs_identify_the_column(evidence, column, bad_value) -> None:
    folds, candidates = evidence
    with pytest.raises(WalkForwardError, match=column):
        _compute(folds.assign(**{column: bad_value}), candidates)


def test_nonfinite_compounded_growth_of_never_selected_candidate_is_rejected(evidence) -> None:
    folds, candidates = evidence
    candidates.loc[candidates["parameter_value"] == 10, "fixed_test_cumulative_return"] = 1e200
    with pytest.raises(WalkForwardError, match="compounded growth"):
        _compute(folds, candidates)


def test_input_order_breaks_a_training_tie_even_when_later_returns_are_better(evidence) -> None:
    folds, candidates = evidence
    with pytest.raises(WalkForwardError, match="selected parameter"):
        compute_parameter_stability(
            folds, candidates, values=[5, 20, 10], train_periods=4, test_periods=2,
        )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("train_end", "2026-01-09"), ("test_end", "2026-01-14"),
        ("train_start", "invalid"), ("train_start", "2026-01-07"),
    ],
)
def test_training_cutoff_and_completed_test_windows_must_align(evidence, column, value) -> None:
    folds, candidates = evidence
    folds.loc[0, column] = value
    with pytest.raises(WalkForwardError, match="dates"):
        _compute(folds, candidates)


@pytest.mark.parametrize(
    ("values", "periods", "message"),
    [([], 4, "ordered"), ([5, 5], 4, "unique"), ([True], 4, "positive"), ([20, 5, 10], 0, "periods")],
)
def test_valid_candidate_order_and_periods_are_required(evidence, values, periods, message) -> None:
    with pytest.raises(WalkForwardError, match=message):
        compute_parameter_stability(*evidence, values=values, train_periods=periods, test_periods=2)
