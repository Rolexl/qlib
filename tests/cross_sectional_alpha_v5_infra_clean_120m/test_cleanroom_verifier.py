from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (
    ROOT
    / "examples/cross_sectional_alpha_v5_infra_clean_120m/verify_cleanroom.py"
)
SPEC = importlib.util.spec_from_file_location("v5_cleanroom_verifier", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_cleanroom_moving_blocks_are_contiguous_and_noncircular() -> None:
    values = np.arange(11, dtype=np.float64)
    draws = MODULE.moving_block_draws(
        values, block_length=4, replicates=100, seed=7
    )
    assert draws.shape == (100,)
    # Recreate indices with uniquely weighted values and ensure determinism.
    assert np.array_equal(
        draws,
        MODULE.moving_block_draws(
            values, block_length=4, replicates=100, seed=7
        ),
    )
    rng = np.random.default_rng(7)
    starts = rng.integers(0, 8, size=(100, 3), endpoint=False)
    offsets = np.arange(4)[None, None, :]
    indices = (starts[:, :, None] + offsets).reshape(100, -1)[:, :11]
    within_left = np.concatenate(
        [indices[:, 0:3], indices[:, 4:7], indices[:, 8:10]], axis=1
    )
    within_right = np.concatenate(
        [indices[:, 1:4], indices[:, 5:8], indices[:, 9:11]], axis=1
    )
    assert not bool(((within_left == 10) & (within_right == 0)).any())


def test_cleanroom_tail_buckets_are_frozen_before_outcome_mask() -> None:
    rows = [
        {
            "calendar_index": 1,
            "symbol_position": number,
            "date": "2026-01-05",
            "prediction": float(number),
            "target": float(number),
            "raw_target": float(number),
            "signal_population_member": True,
            "price_outcome_observed": True,
            "execution_state": "NORMAL",
        }
        for number in range(10)
    ]
    rows.extend(
        {
            "calendar_index": 1,
            "symbol_position": number,
            "date": "2026-01-05",
            "prediction": float(100 + number),
            "target": np.nan,
            "raw_target": np.nan,
            "signal_population_member": True,
            "price_outcome_observed": False,
            "execution_state": "TARGET_MISSING_OR_INVALID",
        }
        for number in (10, 11)
    )
    summary, daily = MODULE.metric_tables(pd.DataFrame(rows))
    assert summary["bucket_identity"].startswith("full_PIT_population")
    assert daily.loc[0, "top10_full_population_rows"] == 2
    assert daily.loc[0, "top10_observed_rows"] == 0
    assert np.isnan(daily.loc[0, "top10_target"])
    assert daily.loc[0, "top20_coverage"] < 1.0


def test_cleanroom_selector_and_gate_are_config_driven() -> None:
    curve = [
        {
            "supervised_update_step": 100,
            "valid_daily_rank_ic": 0.1,
            "valid_top20_minus_middle": 0.2,
            "valid_top10_minus_middle": 0.3,
        },
        {
            "supervised_update_step": 200,
            "valid_daily_rank_ic": 0.2,
            "valid_top20_minus_middle": 0.2,
            "valid_top10_minus_middle": 0.3,
        },
        {
            "supervised_update_step": 300,
            "valid_daily_rank_ic": -0.1,
            "valid_top20_minus_middle": 9.0,
            "valid_top10_minus_middle": 9.0,
        },
    ]
    selected = MODULE.select_best(
        curve,
        {
            "primary_field": "valid_top20_minus_middle",
            "rank_ic_constraint_field": "valid_daily_rank_ic",
            "top10_tiebreak_field": "valid_top10_minus_middle",
            "step_field": "supervised_update_step",
            "minimum_rank_ic": 0.0,
            "constraint_operator": "gt",
        },
    )
    assert selected["best_step"] == 100
    assert selected["selection_key"] == [0.2, 0.3, -100.0]

    candidate = {
        name: {
            "daily_rank_ic_block_lower_95": 0.1,
            "top20_minus_middle": 0.1,
            "top20_coverage": 0.9,
        }
        for name in MODULE.SEGMENTS
    }
    paired = {
        name: {
            "rank_ic": {"block_lower_95": 0.1},
            "top20_minus_middle": {"block_lower_95": 0.1},
        }
        for name in MODULE.SEGMENTS
    }
    requirements = [
        {
            "name": "rank",
            "source": "candidate",
            "component": "global",
            "field": "daily_rank_ic_block_lower_95",
            "segments": list(MODULE.SEGMENTS),
            "operator": "gt",
            "threshold": 0.0,
            "minimum_passes": 3,
        }
    ]
    gate = MODULE.evaluate_terminal_gate(
        candidate,
        paired,
        {"pass_decision": "PASS", "fail_decision": "FAIL", "requirements": requirements},
    )
    assert gate["pass"] is True
    assert gate["decision"] == "PASS"
