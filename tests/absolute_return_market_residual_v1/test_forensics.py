from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qlib.contrib.data.absolute_return_market_residual_v1.forensics import (
    CourageStrictV2ForensicError,
    assert_before_reserved_boundary,
    assign_score_groups,
    exact_compound_return_at,
    exact_rolling_at,
)


def test_decile_d10_is_highest_score() -> None:
    rows = []
    for timestamp in (1, 2):
        for position in range(100):
            rows.append(
                {
                    "calendar_index": timestamp,
                    "alpha_prediction_120": float(position),
                    "valid_120": True,
                }
            )
    assigned = assign_score_groups(pd.DataFrame(rows), 120)
    grouped = assigned.groupby(["calendar_index", "score_decile"])[
        "alpha_prediction_120"
    ]
    assert (grouped.min().unstack()[10] > grouped.max().unstack()[1]).all()


def test_decile_matches_frozen_evaluator_for_nondivisible_count() -> None:
    frame = pd.DataFrame(
        {
            "calendar_index": np.ones(101, dtype=np.int32),
            "alpha_prediction_120": np.arange(101, dtype=np.float64),
            "valid_120": np.ones(101, dtype=bool),
        }
    )
    assigned = assign_score_groups(frame, 120)
    assert assigned.iloc[10].score_decile == 1
    assert assigned.iloc[11].score_decile == 2


def test_rolling_window_never_uses_after_signal() -> None:
    values = np.arange(10, dtype=np.float64)
    usable = np.ones(10, dtype=bool)
    observed = exact_rolling_at(values, usable, np.array([4]), 3, statistic="mean")
    assert observed[0] == pytest.approx(np.mean([2.0, 3.0, 4.0]))
    values[5:] = 1_000_000
    repeated = exact_rolling_at(values, usable, np.array([4]), 3, statistic="mean")
    assert repeated[0] == observed[0]


def test_rolling_feature_fails_closed_on_missing_operand() -> None:
    values = np.arange(8, dtype=np.float64)
    usable = np.ones(8, dtype=bool)
    usable[3] = False
    assert np.isnan(
        exact_rolling_at(values, usable, np.array([5]), 4, statistic="mean")[0]
    )
    relaxed = exact_rolling_at(
        values,
        usable,
        np.array([5]),
        4,
        statistic="mean",
        minimum_fraction=0.75,
    )
    assert relaxed[0] == pytest.approx(np.mean([2.0, 4.0, 5.0]))


def test_compound_return_uses_only_trailing_window() -> None:
    returns = np.full(10, 0.01)
    observed = exact_compound_return_at(
        returns, np.ones(10, dtype=bool), np.array([6]), 5
    )
    assert observed[0] == pytest.approx(1.01**5 - 1.0)


def test_may_june_boundary_fails_closed() -> None:
    assert_before_reserved_boundary(pd.DatetimeIndex(["2026-04-30 14:59"]))
    with pytest.raises(CourageStrictV2ForensicError, match="May/June"):
        assert_before_reserved_boundary(pd.DatetimeIndex(["2026-05-01"]))


def test_forensic_entrypoint_has_no_state_fitting_or_training_calls() -> None:
    path = Path("examples/absolute_return_market_residual_v1/run_score_exposure_forensics.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = {"fit", "fit_transform", "train", "backward", "step"}
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Name):
                calls.append(function.id)
            elif isinstance(function, ast.Attribute):
                calls.append(function.attr)
    assert forbidden.isdisjoint(calls)


def test_april_frozen_population_and_closure() -> None:
    root = Path.cwd()
    path = (
        root / "artifacts/absolute_return_market_residual_v1/april/stock_predictions.parquet"
    )
    if not path.is_file():
        pytest.skip("formal frozen April predictions not present")
    frame = pd.read_parquet(path, columns=["calendar_index", "datetime", "instrument"])
    assert len(frame) == 1_187_328
    assert frame.calendar_index.nunique() == 1_008
    assert not frame.duplicated(["calendar_index", "instrument"]).any()
    assert frame.datetime.max() < pd.Timestamp("2026-05-01")
