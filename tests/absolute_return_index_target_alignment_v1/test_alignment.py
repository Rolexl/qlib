import json
from pathlib import Path

import numpy as np

from qlib.contrib.data.absolute_return_index_target_alignment_v1 import (
    FOCUS_HORIZONS,
    run_alignment,
    segment_maturity_mask,
)
from qlib.contrib.data.absolute_return_market_state_v1 import make_origin_dataset


ROOT = Path(__file__).resolve().parents[2]


def test_contract_is_diagnostic_and_fail_closed():
    contract = json.loads(
        (ROOT / "examples/absolute_return_index_target_alignment_v1/contract_v1.json").read_text()
    )
    assert contract["deployable_prediction"] is False
    assert contract["model_training"] is False
    assert contract["focus_horizons"] == list(FOCUS_HORIZONS)
    assert not any(contract[key] for key in ("april_read", "may_read", "june_read"))


def test_future_return_overlay_is_exact_and_finite():
    root = ROOT / "data/absolute_return_index_target_alignment_v1/future_index_returns"
    manifest = json.loads((root / "manifest.json").read_text())
    returns = np.load(root / "future_index_return.npy", mmap_mode="r")
    valid = np.load(root / "future_index_return_valid.npy", mmap_mode="r")
    assert manifest["diagnostic_only_future_information"] is True
    assert manifest["deployable_input"] is False
    assert returns.shape == (58080, 5, 7)
    assert valid.shape == returns.shape
    assert np.isfinite(returns).all()


def test_alignment_result_is_finite_and_has_all_horizons():
    result = run_alignment(ROOT)
    assert set(result["by_horizon"]) == {"5", "15", "30", "60", "120", "240", "480"}
    for item in result["by_horizon"].values():
        assert np.isfinite(item["five_index_ols"]["rmse"])
        assert np.isfinite(item["five_index_ols"]["pearson"])


def test_segment_maturity_removes_boundary_crossing_long_heads():
    dataset = make_origin_dataset(ROOT, "origin_2026_01")
    train = dataset.prepare_market("train")
    valid = dataset.prepare_market("valid")
    train_mask = segment_maturity_mask(ROOT, train)
    valid_mask = segment_maturity_mask(ROOT, valid)
    assert train_mask.shape == (len(train), 7)
    assert valid_mask.shape == (len(valid), 7)
    assert (~train_mask[:, -1]).any()
    assert (~valid_mask[:, -1]).any()
