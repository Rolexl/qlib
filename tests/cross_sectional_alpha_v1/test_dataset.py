from __future__ import annotations

import numpy as np

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    DYNAMIC_FEATURES,
    LOOKBACK,
    SLOW_FEATURES,
    label_maturity_mask,
)


def test_feature_geometry_is_frozen_small_and_logical() -> None:
    assert LOOKBACK == 480
    assert len(DYNAMIC_FEATURES) == 12
    assert len(SLOW_FEATURES) == 5
    assert "pool_ret_1_mean" in DYNAMIC_FEATURES
    assert "turnover_t1" in SLOW_FEATURES


def test_label_maturity_is_strict_on_end_and_availability() -> None:
    observed = label_maturity_mask(
        np.array([True, True, True, False]),
        np.array([9.0, 10.0, 9.0, 1.0]),
        np.array([9.0, 9.0, 10.0, 1.0]),
        cutoff_index=10,
    )
    np.testing.assert_array_equal(observed, [True, False, False, False])
