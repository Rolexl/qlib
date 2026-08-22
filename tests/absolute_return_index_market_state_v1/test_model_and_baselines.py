from pathlib import Path

import numpy as np
import torch

from qlib.contrib.data.absolute_return_index_market_state_v1 import (
    baseline_predictions_v1,
    fit_index_market_scalers_v1,
    make_origin_dataset,
)
from qlib.contrib.model.patchtst_absolute_return_index_market_state_v1 import (
    AbsoluteReturnIndexMarketStateModelV1,
)


ROOT = Path(__file__).resolve().parents[2]


def test_model_forward_and_baselines_are_finite():
    dataset = make_origin_dataset(ROOT, "origin_2026_01")
    raw_train = dataset.prepare_market("train")
    raw_valid = dataset.prepare_market("valid")
    scalers = fit_index_market_scalers_v1(raw_train)
    scaled = dataset.prepare_market("train", scalers=scalers)
    item = scaled[0]
    batch = {key: value.unsqueeze(0) for key, value in item.items()}
    model = AbsoluteReturnIndexMarketStateModelV1().eval()
    with torch.no_grad():
        prediction = model(batch)
    assert prediction.shape == (1, 7)
    assert torch.isfinite(prediction).all()
    baselines, ridge = baseline_predictions_v1(raw_train, raw_valid, scalers)
    assert ridge.coefficients.shape == (65, 7)
    assert all(value.shape == (len(raw_valid), 7) for value in baselines.values())
    assert all(np.isfinite(value).all() for value in baselines.values())
