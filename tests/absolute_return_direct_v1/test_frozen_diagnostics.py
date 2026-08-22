from __future__ import annotations

import numpy as np
import pandas as pd

from qlib.contrib.data.absolute_return_direct_v1.frozen_diagnostics import _timestamp_deciles


def test_timestamp_deciles_are_complete_and_ordered() -> None:
    frame = pd.DataFrame(
        {"prediction": np.repeat(1.0, 10), "target": np.arange(10, dtype=float)}
    )
    observed = _timestamp_deciles(frame)
    assert observed["decile"].tolist() == list(range(1, 11))


def test_timestamp_deciles_assign_low_and_high_predictions() -> None:
    frame = pd.DataFrame(
        {"prediction": np.arange(10, 0, -1), "target": np.arange(10, dtype=float)}
    )
    observed = _timestamp_deciles(frame)
    assert observed.loc[0, "decile"] == 10
    assert observed.loc[9, "decile"] == 1
