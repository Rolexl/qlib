import json
from pathlib import Path

import pytest
import torch

from qlib.contrib.data.cross_sectional_alpha_v3.dataset import DYNAMIC_FEATURES, V3RawDataset
from qlib.contrib.model.cross_sectional_alpha_v3 import FeatureReconstructedTinyPatchTST


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v3/config.json"


def _v3_local_fixture_available() -> bool:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    project_root = Path(config["roots"]["project_root"])
    return (project_root / config["roots"]["feature_overlay_root"] / "manifest.json").is_file()


@pytest.mark.skipif(not _v3_local_fixture_available(), reason="governed V3 sequence overlay is not in Git")
def test_v3_preserves_v2_population_and_expands_only_dynamic_channels():
    raw = V3RawDataset(config_path=CONFIG, start="2026-01-05", end="2026-01-06")
    assert raw.reference_sha256 == raw.base.reference_sha256
    item = raw[0]
    assert item["values"].shape == (480, 20)
    assert item["available"].shape == item["values"].shape
    assert len(DYNAMIC_FEATURES) == 20


def test_v3_model_accepts_twenty_channels():
    model = FeatureReconstructedTinyPatchTST(industry_vocab_size=150, dropout=0)
    batch = 2
    output = model(
        values=torch.zeros(batch, 480, 20),
        available=torch.ones(batch, 480, 20, dtype=torch.bool),
        missing=torch.zeros(batch, 480, 20, dtype=torch.bool),
        padding=torch.zeros(batch, 480, dtype=torch.bool),
        minute_index=torch.zeros(batch, 480, dtype=torch.long),
        session_index=torch.zeros(batch, 480, dtype=torch.long),
        slow_values=torch.zeros(batch, 5),
        slow_available=torch.ones(batch, 5, dtype=torch.bool),
        industry_id=torch.ones(batch, dtype=torch.long),
    )
    assert output.shape == (batch, 2)
    assert torch.isfinite(output).all()


def test_v3_contract_forbids_unavailable_information_and_post_march():
    config = json.loads(CONFIG.read_text())
    assert config["features"]["new_information_scope"] == (
        "available_OHLCVA_only_no_funds_flow_buy_amount_tick_or_orderbook"
    )
    assert config["time_protocol"]["april_or_later_read"] is False
