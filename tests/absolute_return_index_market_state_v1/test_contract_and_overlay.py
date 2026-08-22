import json
from pathlib import Path

import numpy as np

from qlib.contrib.data.absolute_return_index_market_state_v1 import (
    ALL_MARKET_FEATURES_V1,
    INDEX_FEATURES_V1,
    IndexMarketOverlayV1,
    fit_index_market_scalers_v1,
    make_origin_dataset,
)


ROOT = Path(__file__).resolve().parents[2]


def test_contract_is_fail_closed_and_single_change():
    contract = json.loads(
        (ROOT / "examples/absolute_return_index_market_state_v1/contract_v1.json").read_text()
    )
    assert contract["experiment_id"] == "absolute_return_index_market_state_v1"
    assert contract["single_change"] == "add_five_pit_audited_external_index_minute_sequences"
    assert contract["source"]["read_interval"][1] == "2026-04-01"
    assert contract["stop_on_fail"] is True
    assert contract["stock_training_before_market_gate"] is False
    assert not any(contract[key] for key in ("april_read", "may_read", "june_read"))
    assert len(contract["external_index_codes"]) == 5
    assert len(INDEX_FEATURES_V1) == 25
    assert len(ALL_MARKET_FEATURES_V1) == 31


def test_materialized_overlay_matches_provider_calendar_and_is_finite():
    base = make_origin_dataset(ROOT, "origin_2026_01")
    raw = base.prepare_market("train")
    overlay = IndexMarketOverlayV1(
        ROOT / "data/absolute_return_index_market_state_v1/index_overlay",
        raw.provider,
    )
    assert overlay.context.shape == (58080, 25)
    assert np.isfinite(overlay.context).all()
    assert overlay.available.shape == overlay.context.shape
    assert np.mean(overlay.available) > 0.99


def test_combined_dataset_and_train_only_scalers():
    dataset = make_origin_dataset(ROOT, "origin_2026_01")
    raw = dataset.prepare_market("train")
    assert len(raw) > 0
    sample = raw[0]
    assert sample["market_values"].shape == (1200, 31)
    scalers = fit_index_market_scalers_v1(raw)
    assert scalers["fit_role"] == "train_only"
    assert scalers["market_feature_order"] == list(ALL_MARKET_FEATURES_V1)
    assert not any(scalers[key] for key in ("april_read", "may_read", "june_read"))
    scaled = dataset.prepare_market("train", scalers=scalers)[0]
    assert np.isfinite(scaled["market_values"].numpy()).all()
