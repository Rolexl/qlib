from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = (
    ROOT
    / "examples/absolute_return_continuous_v1/evaluate_state_baseline_hypothesis_v1.py"
)
SPEC = importlib.util.spec_from_file_location("state_baseline_hypothesis_v1", PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_contract_is_read_only_and_stops_before_april() -> None:
    contract = MODULE.validate_contract()
    assert contract["scope"]["read_before_exclusive"] == "2026-04-01"
    assert contract["authority"]["train_model"] is False
    assert contract["authority"]["select_or_promote_checkpoint"] is False
    assert contract["causal_baseline"]["minimum_session_lag"] == 3


def test_timestamp_alpha_has_zero_cross_sectional_mean() -> None:
    prediction = np.array([1.0, 3.0, 2.0, 8.0, 5.0])
    calendar_index = np.array([10, 10, 20, 20, 20])
    alpha = MODULE._timestamp_alpha(prediction, calendar_index)
    assert alpha[:2].mean() == pytest.approx(0.0)
    assert alpha[2:].mean() == pytest.approx(0.0)


def test_causal_baseline_excludes_two_most_recent_sessions() -> None:
    days = pd.date_range("2026-01-01", periods=8, freq="D")
    rows = []
    for index, day in enumerate(days):
        row = {
            "split": "train" if index < 5 else "january",
            "date": day.strftime("%Y-%m-%d"),
            "calendar_index": index,
            "state": "up__lowvol",
        }
        for horizon in MODULE.HORIZONS_V1:
            row[f"market_target_{horizon}"] = float(index)
        rows.append(row)
    result = MODULE._causal_baselines(
        pd.DataFrame(rows),
        lookback_sessions=20,
        minimum_session_lag=3,
        shrinkage_timestamps=0.0,
    )
    selected = result.loc[
        result["calendar_index"].eq(7) & result["horizon"].eq(5)
    ].iloc[0]
    assert selected["eligible_end_date"] == "2026-01-05"
    assert selected["global_market_mean"] == pytest.approx(2.0)


def test_state_gate_requires_all_periods_and_global_comparator() -> None:
    rows = []
    for split in MODULE.EVALUATION_SPLITS:
        for horizon in MODULE.HORIZONS_V1:
            rows.extend(
                [
                    {
                        "split": split,
                        "horizon": horizon,
                        "estimator": "model_raw",
                        "rmse": 1.0,
                    },
                    {
                        "split": split,
                        "horizon": horizon,
                        "estimator": "alpha_causal_global20",
                        "rmse": 0.95,
                    },
                    {
                        "split": split,
                        "horizon": horizon,
                        "estimator": "alpha_causal_state20",
                        "rmse": 0.9,
                    },
                ]
            )
    decision = MODULE._decision(pd.DataFrame(rows))
    assert decision["decision"] == "SUPPORT_STATE_BASELINE_HYPOTHESIS"
    assert decision["authorize_state_conditioned_retraining"] is False
