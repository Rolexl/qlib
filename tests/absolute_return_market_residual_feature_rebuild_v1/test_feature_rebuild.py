from __future__ import annotations

import json
from pathlib import Path

import torch

from qlib.contrib.data.absolute_return_market_feature_rebuild_dataset_v1 import MarketFeatureRebuildDataset, VARIANT_FEATURES
from qlib.contrib.data.absolute_return_residual_feature_rebuild_v1 import ResidualFeatureDataset
from qlib.contrib.model.absolute_return_market_state_v1 import _sha256
from qlib.contrib.model.patchtst_absolute_return_market_feature_rebuild_v1 import MarketFeatureModel
from qlib.contrib.model.patchtst_absolute_return_residual_feature_rebuild_v1 import ResidualFeatureModel


ROOT = Path(__file__).resolve().parents[2]


def test_market_overlay_and_variant_geometry():
    manifest_path = ROOT / "data/absolute_return_market_feature_rebuild_v1/market_overlay/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["decision"] == "PASS_RESEARCH_ETF_AND_PIT_INDUSTRY_OVERLAY"
    assert manifest["april_2026_or_later_read"] is False
    assert len(manifest["features"]) == 23
    for variant, features in VARIANT_FEATURES.items():
        raw = MarketFeatureRebuildDataset(project_root=ROOT, variant=variant).prepare("train")
        item = raw[0]
        assert item["market_values"].shape == (1200, len(features))
        assert item["market_available"].shape == item["market_values"].shape
        assert torch.isfinite(item["market_values"]).all()


def test_residual_identity_and_model_geometry():
    raw = ResidualFeatureDataset(project_root=ROOT).prepare("train")
    item = raw[0]
    mask = item["alpha_target_mask"]
    assert torch.allclose(item["raw_targets"][mask], item["raw_market_targets"][mask] + item["raw_alpha_targets"][mask], atol=3e-8, rtol=0)
    assert item["values"].shape == (1200, 12)
    assert item["market_values"].shape == (1200, 54)
    vocab = len(json.loads((ROOT / "data/absolute_return_direct_v1/qlib_provider/industry_vocabulary.json").read_text()))
    model = ResidualFeatureModel(industry_vocab_size=vocab).eval()
    batch = {key: value.unsqueeze(0) for key, value in item.items()}
    with torch.no_grad():
        assert model(batch).shape == (1, 2)
    assert MarketFeatureModel(54).parameter_count == 35428


def test_terminal_artifacts_are_hash_bound_and_fail_closed():
    market = ROOT / "artifacts/absolute_return_market_feature_rebuild_v1"
    residual = ROOT / "artifacts/absolute_return_residual_feature_rebuild_v1/run_v1"
    market_terminal = json.loads((market / "terminal_manifest.json").read_text())
    residual_terminal = json.loads((residual / "terminal_manifest.json").read_text())
    assert market_terminal["decision"] == "FAIL_MARKET_FEATURE_REBUILD_GATE"
    assert residual_terminal["decision"] == "FAIL_RESIDUAL_GATE"
    assert not market_terminal["absolute_recombination_allowed"]
    assert not residual_terminal["absolute_recombination_allowed"]
    assert market_terminal["summary_sha256"] == _sha256(market / "summary.json")
    assert residual_terminal["evaluation_sha256"] == _sha256(residual / "evaluation.json")
    for root in (market / "control31", market / "etf46", market / "enhanced54", residual):
        for name in ("best.pt", "last.pt", "loss_curve.json", "TRAIN_VALID_LOSS_CURVE.png", "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png"):
            assert (root / name).is_file()
