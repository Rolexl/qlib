from __future__ import annotations

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.metrics import (
    cross_sectional_metrics,
    point_metrics,
)


def test_perfect_cross_sectional_order_has_unit_rank_ic() -> None:
    rows = []
    for day, calendar_index in (("2026-01-05", 1), ("2026-01-06", 2)):
        for value in range(20):
            rows.append(
                {
                    "calendar_index": calendar_index,
                    "date": day,
                    "prediction": float(value),
                    "target": float(value - 10),
                    "raw_target": float(value - 9),
                }
            )
    headline, signal, daily = cross_sectional_metrics(
        pd.DataFrame(rows), block_length=1, bootstrap_replicates=100, bootstrap_seed=1
    )
    assert np.isclose(headline["daily_rank_ic"], 1.0)
    assert headline["top10_minus_middle"] > 0
    assert len(signal) == 2 and len(daily) == 2


def test_constant_prediction_keeps_point_metrics_finite() -> None:
    target = np.array([-1.0, 0.5, 2.0])
    observed = point_metrics(target, np.zeros(3))
    assert np.isfinite(observed["rmse"])
    assert observed["prediction_std"] == 0.0
