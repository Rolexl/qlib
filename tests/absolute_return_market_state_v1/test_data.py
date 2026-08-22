from pathlib import Path

import numpy as np

from qlib.contrib.data.absolute_return_market_state_v1 import (
    ORIGINS_V1,
    baseline_predictions_v1,
    fit_market_scalers_v1,
    make_origin_dataset,
)


ROOT = Path(__file__).resolve().parents[2]


def test_origins_are_time_ordered_and_stop_before_april():
    for segments in ORIGINS_V1.values():
        assert segments["train"][0] < segments["train"][1]
        assert segments["train"][1] == segments["valid"][0]
        assert segments["valid"][1] <= "2026-04-01"


def test_market_scaler_and_baselines_are_train_only_and_finite():
    dataset = make_origin_dataset(ROOT, "origin_2026_01")
    train = dataset.prepare_market("train")
    valid = dataset.prepare_market("valid")
    scalers = fit_market_scalers_v1(train)
    assert scalers["fit_role"] == "train_only"
    assert not scalers["may_read"] and not scalers["june_read"]
    predictions, ridge = baseline_predictions_v1(train, valid, scalers)
    assert set(predictions) == {"zero", "train_mean", "train_median", "ridge_terminal"}
    assert ridge.coefficients.shape[1] == 7
    assert all(value.shape == (len(valid), 7) for value in predictions.values())
    assert all(np.isfinite(value).all() for value in predictions.values())
