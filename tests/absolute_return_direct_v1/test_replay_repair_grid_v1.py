from __future__ import annotations

import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.dataset import label_maturity_mask_v1
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c2_official_axis_v1 import (
    build_official_minute_axis_for_dates_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c3_membership_v1 import (
    build_signal_grid_v1,
    signal_state_masks_v1,
)
from qlib.contrib.data.absolute_return_direct_v1.qlib_materializer import (
    _empty_values,
    _fill_axis_identity,
)


def test_stride1_grid_and_loader_identity_are_exact() -> None:
    date = pd.Timestamp("2026-04-01")
    axis = build_official_minute_axis_for_dates_v1(
        pd.DatetimeIndex([date]), exchanges=("SSE",)
    )
    axis["global_minute_offset"] = np.arange(len(axis), dtype=np.int64)
    grid = build_signal_grid_v1(axis, pd.DatetimeIndex([date]), stride=1)
    legal, selected, legal_index = signal_state_masks_v1(axis, stride=1)
    values = _empty_values(len(axis))
    _fill_axis_identity(values, axis)
    evaluable = (
        np.searchsorted(
            pd.to_datetime(axis["minute_window_start"], utc=True).astype("int64"),
            pd.to_datetime(axis["feature_ready_time"], utc=True).astype("int64"),
            side="left",
        )
        < len(axis)
    )
    selected &= evaluable
    assert len(grid) == 237
    assert np.array_equal(
        grid["minute_slot"].to_numpy(), axis.loc[selected, "minute_slot"]
    )
    assert np.array_equal(grid["legal_state_index"].to_numpy(), legal_index[selected])
    assert np.array_equal(values["signal_legal"] > 0.5, legal)
    assert legal[:120].sum() == 119
    assert legal[120:].sum() == 119


def test_each_head_is_purged_by_target_end_and_availability() -> None:
    valid = np.ones(5, dtype=bool)
    target_end = np.array([8, 9, 10, 8, np.nan])
    available = np.array([9, 10, 9, 11, 8])
    result = label_maturity_mask_v1(valid, target_end, available, cutoff_index=10)
    assert result.tolist() == [True, False, False, False, False]
