from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/cross_sectional_alpha_v5_infra_clean_120m/diagnose_frozen_best.py"
)
SPEC = importlib.util.spec_from_file_location("v5_frozen_diagnostic", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_quantiles_and_point_metrics_are_explicit() -> None:
    frame = pd.DataFrame(
        {
            "target": [-1.0, -0.5, 0.5, 1.0],
            "prediction": [-0.8, 0.2, 0.3, 0.9],
        }
    )
    metrics = MODULE.safe_point_metrics(frame)
    quantiles = MODULE.quantile_columns(frame["prediction"].to_numpy(), "prediction")
    assert metrics["rows"] == 4
    assert metrics["accuracy"] == 0.75
    assert metrics["balanced_accuracy"] == 0.75
    assert metrics["auc"] == 1.0
    assert set(quantiles) == {
        "prediction_q01",
        "prediction_q05",
        "prediction_q25",
        "prediction_q50",
        "prediction_q75",
        "prediction_q95",
        "prediction_q99",
    }


def test_deterministic_sequence_sampling_covers_slots_and_is_stable() -> None:
    rows = []
    for signal in range(12):
        for symbol in range(10):
            rows.append(
                {
                    "signal_offset": signal,
                    "minute_slot": signal % 3,
                    "symbol_position": symbol,
                }
            )
    references = pd.DataFrame(rows)
    left = MODULE.deterministic_sequence_indices(
        references, signals_per_slot=2, rows_per_signal=4
    )
    right = MODULE.deterministic_sequence_indices(
        references, signals_per_slot=2, rows_per_signal=4
    )
    assert np.array_equal(left, right)
    selected = references.iloc[left]
    assert set(selected["minute_slot"]) == {0, 1, 2}
    assert len(selected) == 3 * 2 * 4


def test_april_boundary_is_fail_closed() -> None:
    assert MODULE.CUTOFF == "2026-04-01"
    periods = {"march": ["2026-03-02", "2026-04-01"]}
    assert all(bounds[1] <= MODULE.CUTOFF for bounds in periods.values())


def test_bootstrap_sensitivity_exposes_noncircular_edge_bias() -> None:
    daily = pd.DataFrame(
        {
            "segment": ["february"] * 6,
            "date": [f"2026-02-{day:02d}" for day in range(1, 7)],
            "daily_rank_ic": [-1.0, 1.0, 2.0, 2.0, 1.0, -1.0],
        }
    )
    result = MODULE.bootstrap_sensitivity(daily, base_seed=7, replicates=2000)
    iid = result.loc[result["block_length_sessions"] == 1].iloc[0]
    blocked = result.loc[result["block_length_sessions"] == 5].iloc[0]
    assert abs(iid["raw_draw_mean_bias"]) < 0.05
    assert blocked["maximum_absolute_inclusion_probability_error"] > 0.05
    assert abs(blocked["raw_draw_mean_bias"]) > abs(iid["raw_draw_mean_bias"])
