from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    ROOT
    / "examples"
    / "cross_sectional_alpha_v5_infra_clean_120m"
    / "outcome_population_audit.py"
)
SPEC = importlib.util.spec_from_file_location(
    "v5_outcome_population_audit", MODULE_PATH
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_price_return_keeps_observed_limit_prices() -> None:
    amount = np.array([100.0, 220.0, 0.0], dtype=np.float64)
    volume = np.array([10.0, 20.0, 0.0], dtype=np.float64)
    result = MODULE._price_return(
        amount,
        volume,
        np.array([0, 0], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
    )
    assert np.isclose(result[0], 0.1)
    assert np.isnan(result[1])


def test_segment_cutoff_overrides_future_label_status() -> None:
    status = MODULE.classify_execution_state(
        np.array([True, False]),
        np.array([False, False]),
        np.array([False, False]),
        np.array([False, False]),
        np.array([True, True]),
        np.array([True, True]),
        np.array([True, True]),
        np.array([True, True]),
        np.array([False, False]),
        np.array([False, True]),
    )
    assert status.tolist() == [
        MODULE.EXECUTION_TO_CODE["NORMAL"],
        MODULE.EXECUTION_TO_CODE["SEGMENT_CUTOFF"],
    ]


def test_missing_status_separates_suspension_without_imputation() -> None:
    status = MODULE.classify_execution_state(
        np.array([True, True]),
        np.array([False, False]),
        np.array([True, False]),
        np.array([False, False]),
        np.array([False, True]),
        np.array([True, False]),
        np.array([True, True]),
        np.array([True, True]),
        np.array([False, False]),
        np.array([False, False]),
    )
    assert status.tolist() == [
        MODULE.EXECUTION_TO_CODE["ENTRY_SUSPENDED"],
        MODULE.EXECUTION_TO_CODE["TARGET_MISSING_OR_INVALID"],
    ]


def test_action_crossing_precedes_missing_and_lock() -> None:
    state = MODULE.classify_execution_state(
        np.array([True]),
        np.array([True]),
        np.array([True]),
        np.array([False]),
        np.array([False]),
        np.array([True]),
        np.array([False]),
        np.array([True]),
        np.array([True]),
        np.array([True]),
    )
    assert state.tolist() == [MODULE.EXECUTION_TO_CODE["CORPORATE_ACTION_CROSSING"]]


def test_action_crossing_interval_is_open_left_closed_right() -> None:
    result = MODULE._action_crossing(
        np.array([10, 12, 15], dtype=np.int64),
        np.array([10, 10, 12], dtype=np.int64),
        np.array([12, 14, 14], dtype=np.int64),
        np.array([True, True, True]),
    )
    assert result.tolist() == [True, True, False]


def test_provider_parity_is_float32_exact_on_provider_finite_cells() -> None:
    raw = {
        field: np.array([1.0, 2.0, 3.0], dtype=np.float64)
        for field in ("open", "high", "low", "close", "volume", "amount")
    }
    provider = {field: np.array([1.0, np.nan, 3.0], dtype=np.float32) for field in raw}
    result = MODULE._provider_raw_parity(raw, provider)
    assert result["finite_provider_cells"] == 12
    assert result["float32_bit_mismatches"] == 0


def test_raw_observation_does_not_imply_executable_observation() -> None:
    raw = MODULE.recompute_source_semantics_v2_price_outcome(
        np.array([100.0, 220.0]),
        np.array([10.0, 20.0]),
        np.array([0]),
        np.array([1]),
    )
    assert raw["raw_price_outcome_observed"].tolist() == [True]
    state = MODULE.classify_execution_state(
        np.array([True]),
        np.array([True]),
        np.array([False]),
        np.array([False]),
        np.array([True]),
        np.array([True]),
        np.array([True]),
        np.array([True]),
        np.array([True]),
        np.array([True]),
    )
    formal = (
        np.isin(
            state,
            [
                MODULE.EXECUTION_TO_CODE["NORMAL"],
                MODULE.EXECUTION_TO_CODE["ENTRY_LIMIT_LOCKED"],
                MODULE.EXECUTION_TO_CODE["TARGET_LIMIT_LOCKED"],
            ],
        )
        & raw["raw_price_outcome_observed"]
    )
    assert formal.tolist() == [False]


def test_contract_is_pre_april_and_non_training() -> None:
    contract = (
        ROOT
        / "examples"
        / "cross_sectional_alpha_v5_infra_clean_120m"
        / "outcome_population_audit_contract.json"
    )
    configured_root = Path(
        json.loads(contract.read_text(encoding="utf-8"))["roots"]["project_root"]
    ).resolve()
    if configured_root != ROOT:
        pytest.skip("formal governed root is not this clean review worktree")
    config, _, _ = MODULE._load_config(
        contract
    )
    assert config["scope"]["end_exclusive"] == "2026-04-01"
    assert config["scope"]["april_or_later_read"] is False
    assert config["authority"]["model_training"] is False
    assert config["authority"]["checkpoint_selection"] is False
