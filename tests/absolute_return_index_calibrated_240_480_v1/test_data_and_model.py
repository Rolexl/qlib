from pathlib import Path

import torch

from qlib.contrib.data.absolute_return_index_calibrated_240_480_v1 import (
    FOCUS_HORIZONS,
    ORIGINS,
    make_origin_dataset,
)
from qlib.contrib.model.patchtst_absolute_return_index_calibrated_240_480_v1 import (
    AbsoluteReturnIndexCalibratedModelV1,
)


ROOT = Path(__file__).resolve().parents[2]


def test_segments_are_disjoint_and_pre_april() -> None:
    for parts in ORIGINS.values():
        assert parts["train"][1] == parts["valid_select"][0]
        assert parts["valid_select"][1] == parts["calibration"][0]
        assert parts["calibration"][1] == parts["evaluation"][0]
        assert parts["evaluation"][1] <= "2026-04-01"


def test_split_local_maturity_masks_focus_heads() -> None:
    data = make_origin_dataset(ROOT, "origin_2026_01")
    for segment in ("train", "valid_select", "calibration", "evaluation"):
        raw = data.prepare_market(segment)
        assert len(raw) > 0
        assert raw.corrected_masks[:, [-2, -1]].any(axis=1).all()
        item = raw[len(raw) - 1]
        assert torch.equal(item["market_target_mask"], torch.from_numpy(raw.corrected_masks[-1]))


def test_dual_head_geometry() -> None:
    model = AbsoluteReturnIndexCalibratedModelV1()
    assert model.horizons_minutes == FOCUS_HORIZONS
    assert len(model.return_heads) == len(model.probability_heads) == 2
