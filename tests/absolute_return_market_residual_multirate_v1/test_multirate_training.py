from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch

from examples.absolute_return_market_residual_multirate_v1.render_evaluation_metrics import (
    HORIZONS,
    _load_and_validate,
    render_report,
)
from qlib.contrib.model.absolute_return_market_residual_multirate_v1 import (
    MARKET_STEPS,
    STOCK_STEPS,
    ExactPermutationShardSampler,
)

ROOT = Path(__file__).resolve().parents[2]


def test_exact_market_permutation_has_no_padding_or_duplicates() -> None:
    shards = [
        list(ExactPermutationShardSampler(19, rank=rank, world_size=8, seed=7, cycle=1))
        for rank in range(8)
    ]
    merged = [item for shard in shards for item in shard]
    assert Counter(merged) == Counter(range(19))
    assert max(map(len, shards)) - min(map(len, shards)) <= 1


def test_bounded_step_grids_are_frozen() -> None:
    assert MARKET_STEPS == (5, 10, 15, 30, 60, 120)
    assert STOCK_STEPS == (250, 500, 750, 1000, 1500, 2000, 2500, 3000)


def test_formal_market_parameters_are_bit_identical_after_stock_training() -> None:
    root = ROOT / "artifacts/absolute_return_market_residual_multirate_v1/training"
    market = torch.load(root / "market/best.pt", map_location="cpu", weights_only=False)
    stock = torch.load(root / "stock/best.pt", map_location="cpu", weights_only=False)
    keys = [
        key
        for key in market["model_state"]
        if key.startswith(("market_encoder.", "market_heads."))
    ]
    assert len(keys) == 65
    assert all(
        torch.equal(market["model_state"][key], stock["model_state"][key])
        for key in keys
    )
    assert stock["market_frozen_during_stock"] is True
    assert stock["joint_finetune_executed"] is False


def test_terminal_failure_preserves_reserved_boundaries() -> None:
    manifest = json.loads(
        (
            ROOT / "artifacts/absolute_return_market_residual_multirate_v1/_terminal_manifest.json"
        ).read_text()
    )
    assert manifest["decision"] == "FAIL_MULTIRATE_STABILITY_GATE"
    assert manifest["model_promoted"] is False
    assert manifest["refit_executed"] is False
    assert manifest["strategy_executed"] is False
    assert manifest["trading_executed"] is False
    assert manifest["may_read"] is False
    assert manifest["june_read"] is False


def test_complete_post_training_metric_report_is_renderable() -> None:
    evidence, hashes, baselines = _load_and_validate(ROOT)
    report = render_report(evidence, hashes, baselines)
    assert set(evidence) == {"march", "april"}
    assert all(
        set(map(int, evidence[period]["stock"])) == set(HORIZONS) for period in evidence
    )
    for required in (
        "RMSE",
        "零预测Skill",
        "MAE",
        "Bias(bps)",
        "ACC增量",
        "BAcc",
        "MCC",
        "涨召回",
        "跌召回",
        "Rank IC",
        "ICIR",
        "D10-D1(bps)",
        "Market 分量",
        "may_read=false",
        "june_read=false",
    ):
        assert required in report


def test_direction_accuracy_identity_holds_for_all_reported_heads() -> None:
    evidence, _, baselines = _load_and_validate(ROOT)
    for period in ("march", "april"):
        for horizon in HORIZONS:
            direction = evidence[period]["stock"][str(horizon)]["raw_direction"]
            confusion_rows = (
                direction["tp"]
                + direction["tn"]
                + direction["fp"]
                + direction["fn"]
                + direction["prediction_zero_rows"]
            )
            assert confusion_rows == direction["active_rows"]
            assert (
                abs(
                    direction["accuracy"]
                    - (direction["tp"] + direction["tn"]) / direction["active_rows"]
                )
                < 1e-12
            )
            assert baselines[period][str(horizon)]["zero_rmse"] > 0
