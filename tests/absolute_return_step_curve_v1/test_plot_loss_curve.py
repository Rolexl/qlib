from __future__ import annotations

import json
from pathlib import Path

import pytest

from examples.absolute_return_step_curve_v1.plot_loss_curve import load_curve


def test_load_curve_accepts_strictly_increasing_records(tmp_path: Path) -> None:
    path = tmp_path / "curve.json"
    path.write_text(
        json.dumps(
            [
                {
                    "global_step": 250,
                    "train_cumulative_equal_head_standardized_huber": 0.5,
                    "valid_equal_head_standardized_huber": 0.6,
                },
                {
                    "global_step": 500,
                    "train_cumulative_equal_head_standardized_huber": 0.4,
                    "valid_equal_head_standardized_huber": 0.55,
                },
            ]
        ),
        encoding="utf-8",
    )
    assert [record["global_step"] for record in load_curve(path)] == [250, 500]


def test_load_curve_rejects_duplicate_steps(tmp_path: Path) -> None:
    path = tmp_path / "curve.json"
    record = {
        "global_step": 250,
        "train_cumulative_equal_head_standardized_huber": 0.5,
        "valid_equal_head_standardized_huber": 0.6,
    }
    path.write_text(json.dumps([record, record]), encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_curve(path)
