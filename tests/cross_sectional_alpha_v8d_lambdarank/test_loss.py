from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from qlib.contrib.model.cross_sectional_alpha_v8d_lambdarank import (
    LambdaRankLossConfig,
    V8DLambdaRankLossError,
    distributed_full_signal_lambdarank_loss,
    reduce_lambdarank_loss_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(
    (
        ROOT
        / "examples/cross_sectional_alpha_v8d_lambdarank_120m/training_config.json"
    ).read_text(encoding="utf-8")
)


def inputs() -> dict[str, torch.Tensor]:
    return {
        "target_percentile": torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]),
        "return_target": torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0]),
        "outcome_observed": torch.ones(5, dtype=torch.bool),
        "signal_id": torch.full((5,), 17, dtype=torch.int64),
        "row_id": torch.arange(5, dtype=torch.int64),
    }


def test_lambdarank_prefers_correct_order_and_gradient_points_to_winners() -> None:
    config = LambdaRankLossConfig.from_mapping(CONFIG["loss"])

    def compute(score: torch.Tensor) -> tuple[float, torch.Tensor]:
        rank = score.clone().requires_grad_(True)
        returns = torch.zeros_like(rank, requires_grad=True)
        value = distributed_full_signal_lambdarank_loss(
            rank, returns, config=config, **inputs()
        )
        value.total.backward()
        return float(reduce_lambdarank_loss_metrics(value)["total"]), rank.grad.clone()

    correct, _ = compute(torch.linspace(-1, 1, 5))
    reversed_loss, _ = compute(torch.linspace(1, -1, 5))
    _, gradient = compute(torch.zeros(5))
    assert correct < reversed_loss
    assert torch.isfinite(gradient).all()
    assert float(gradient[0]) > 0
    assert float(gradient[-1]) < 0
    assert float(gradient.sum().abs()) < 1e-6


def test_unobserved_population_is_forwarded_but_not_supervised() -> None:
    config = LambdaRankLossConfig.from_mapping(CONFIG["loss"])
    values = inputs()
    values["outcome_observed"] = torch.tensor([True, False, True, True, False])
    rank = torch.tensor([0.0, 1000.0, 0.2, 0.4, -1000.0], requires_grad=True)
    returns = torch.zeros(5, requires_grad=True)
    value = distributed_full_signal_lambdarank_loss(
        rank, returns, config=config, **values
    )
    value.total.backward()
    assert value.population_count_global == 5
    assert value.observed_count_global == 3
    assert rank.grad is not None
    assert rank.grad[1].item() == 0.0
    assert rank.grad[4].item() == 0.0


def test_zero_supervision_and_contract_drift_fail_closed() -> None:
    config = LambdaRankLossConfig.from_mapping(CONFIG["loss"])
    values = inputs()
    values["outcome_observed"] = torch.zeros(5, dtype=torch.bool)
    with pytest.raises(V8DLambdaRankLossError, match="zero-supervision"):
        distributed_full_signal_lambdarank_loss(
            torch.zeros(5), torch.zeros(5), config=config, **values
        )
    changed = json.loads(json.dumps(CONFIG["loss"]))
    changed["lambda_rank"]["gain"] = "absolute_relevance"
    with pytest.raises(V8DLambdaRankLossError, match="relevance/gain/discount"):
        LambdaRankLossConfig.from_mapping(changed)
