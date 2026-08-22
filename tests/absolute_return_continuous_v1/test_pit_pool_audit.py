from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples/absolute_return_continuous_v1/audit_pit_pool.py"
)
SPEC = importlib.util.spec_from_file_location("audit_pit_pool", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_jaccard_and_auc() -> None:
    assert MODULE._jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert MODULE._auc(
        np.asarray([False, True, False, True]),
        np.asarray([0.1, 0.8, 0.2, 0.9]),
    ) == pytest.approx(1.0)


def test_membership_stability_tracks_churn_and_episodes() -> None:
    frame = pd.DataFrame(
        {
            "signal_date": pd.to_datetime(
                [
                    "2026-01-05",
                    "2026-01-05",
                    "2026-01-06",
                    "2026-01-06",
                    "2026-01-07",
                    "2026-01-07",
                ]
            ),
            "instrument": ["a", "b", "b", "c", "a", "c"],
            "turnover_mean_60_percent": [5.2, 8.0, 8.1, 14.8, 5.1, 14.7],
        }
    )

    daily, summary = MODULE.membership_stability(frame)

    assert daily.loc[1, "jaccard_1"] == pytest.approx(1 / 3)
    assert daily.loc[1, "daily_churn_union"] == pytest.approx(2 / 3)
    assert summary["dates"] == 3
    assert summary["union_instruments"] == 3
    assert summary["episode_length_sessions"]["median"] == pytest.approx(1.5)
    assert summary["episode_one_session_share"] == pytest.approx(0.5)
