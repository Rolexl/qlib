from __future__ import annotations

import numpy as np

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import (
    CrossSectionalOverlayError,
    masked_cross_sectional_mean_breadth,
    masked_cross_sectional_summary,
)


def test_masked_cross_sectional_summary_uses_only_eligible_rows() -> None:
    values = np.array(
        [[1.0, -2.0, 9.0], [3.0, 4.0, 8.0], [-1.0, 6.0, 7.0]],
        dtype=np.float32,
    )
    eligible = np.array(
        [[True, True, False], [True, False, False], [False, True, False]],
        dtype=bool,
    )
    median, breadth, count = masked_cross_sectional_summary(values, eligible, minimum_count=2)
    np.testing.assert_allclose(median[:2], [2.0, 2.0])
    np.testing.assert_allclose(breadth[:2], [1.0, 0.5])
    np.testing.assert_array_equal(count, [2, 2, 0])
    assert np.isnan(median[2]) and np.isnan(breadth[2])


def test_masked_cross_sectional_summary_fails_bad_geometry() -> None:
    try:
        masked_cross_sectional_summary(
            np.ones((2, 2), dtype=np.float32),
            np.ones((2, 3), dtype=bool),
            minimum_count=1,
        )
    except CrossSectionalOverlayError:
        pass
    else:
        raise AssertionError("bad geometry was accepted")


def test_masked_cross_sectional_mean_preserves_small_common_move() -> None:
    values = np.array([[0.0, -0.1], [0.0, 0.2], [0.3, 0.5]], dtype=np.float32)
    eligible = np.ones_like(values, dtype=bool)
    mean, breadth, count = masked_cross_sectional_mean_breadth(
        values, eligible, minimum_count=3
    )
    np.testing.assert_allclose(mean, [0.1, 0.2], rtol=0, atol=1e-7)
    np.testing.assert_allclose(breadth, [1 / 3, 2 / 3], rtol=0, atol=1e-7)
    np.testing.assert_array_equal(count, [3, 3])
