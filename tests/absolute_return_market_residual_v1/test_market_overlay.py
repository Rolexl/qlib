from __future__ import annotations

import numpy as np

from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
    MARKET_FEATURES_V2,
    _benchmark_usable,
    _coverage_threshold,
    _pit_feature_usable,
)


def test_frozen_geometry() -> None:
    assert HORIZONS_V2 == (5, 15, 30, 60, 120, 240, 480)
    assert MARKET_FEATURES_V2 == (
        "market_ret_1_ew",
        "market_ret_5_ew",
        "market_ret_20_ew",
        "market_realized_vol_20_median",
        "market_positive_breadth_1",
        "market_amount_ratio_20_median",
    )


def test_coverage_is_fail_closed() -> None:
    observed = _coverage_threshold(np.array([0, 10, 100, 101], dtype=np.int32))
    np.testing.assert_array_equal(observed, [30, 30, 50, 51])


def test_market_feature_aggregation_uses_only_current_pit_rows() -> None:
    observed = _pit_feature_usable(
        np.array([True, False, True, True]),
        np.array([True, True, False, True]),
        np.array([False, False, False, True]),
        np.array([1.0, 2.0, 3.0, 4.0]),
    )
    np.testing.assert_array_equal(observed, [True, False, False, False])


def test_benchmark_uses_only_signal_members_with_valid_v1_label() -> None:
    observed = _benchmark_usable(
        np.array([True, False, True, True]),
        np.array([True, True, False, True]),
        np.array([0.1, 0.2, 0.3, np.nan]),
    )
    np.testing.assert_array_equal(observed, [True, False, False, False])
