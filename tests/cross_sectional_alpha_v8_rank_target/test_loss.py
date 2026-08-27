from __future__ import annotations

import pytest
import torch

from qlib.contrib.model.cross_sectional_alpha_v8_rank_target import (
    RankTargetLossConfig,
    V8RankTargetLossError,
    distributed_rank_target_loss,
    reduce_rank_target_loss_metrics,
)


def config() -> RankTargetLossConfig:
    return RankTargetLossConfig.from_mapping(
        {
            "type": "rank_target_regression_with_weak_return",
            "heads": {
                "head_0": "target_percentile",
                "head_1": "standardized_pool_relative_return",
            },
            "weights": {"rank": 1.0, "return": 0.1},
            "huber_delta": {"rank": 1.0, "return": 1.0},
        }
    )


def test_exact_single_process_loss_and_gradients() -> None:
    rank = torch.tensor([0.1, 0.4, 0.8, 0.2], requires_grad=True)
    returns = torch.tensor([0.2, -0.1, 0.5, 0.9], requires_grad=True)
    percentile = torch.tensor([0.0, 0.5, 1.0, 0.0])
    target = torch.tensor([0.0, 0.3, 0.2, 0.0])
    observed = torch.tensor([True, True, True, False])
    value = distributed_rank_target_loss(
        rank,
        returns,
        target_percentile=percentile,
        return_target=target,
        outcome_observed=observed,
        signal_id=torch.full((4,), 17),
        config=config(),
    )
    expected_rank = torch.nn.functional.huber_loss(
        rank[observed], percentile[observed], delta=1.0, reduction="mean"
    )
    expected_return = torch.nn.functional.huber_loss(
        returns[observed], target[observed], delta=1.0, reduction="mean"
    )
    assert value.total.item() == pytest.approx(
        (expected_rank + 0.1 * expected_return).item()
    )
    metrics = reduce_rank_target_loss_metrics(value)
    assert metrics["rank_huber"] == pytest.approx(expected_rank.item())
    assert metrics["return_huber"] == pytest.approx(expected_return.item())
    assert metrics["global_population_rows"] == 4
    assert metrics["global_observed_rows"] == 3
    value.total.backward()
    assert rank.grad is not None and rank.grad[3].item() == 0
    assert returns.grad is not None and returns.grad[3].item() == 0


def test_rejects_invalid_percentile_and_mixed_signal() -> None:
    kwargs = {
        "rank_prediction": torch.zeros(2),
        "return_prediction": torch.zeros(2),
        "target_percentile": torch.tensor([0.0, 1.1]),
        "return_target": torch.zeros(2),
        "outcome_observed": torch.ones(2, dtype=torch.bool),
        "signal_id": torch.ones(2, dtype=torch.long),
        "config": config(),
    }
    with pytest.raises(V8RankTargetLossError):
        distributed_rank_target_loss(**kwargs)
    kwargs["target_percentile"] = torch.tensor([0.0, 1.0])
    kwargs["signal_id"] = torch.tensor([1, 2])
    with pytest.raises(V8RankTargetLossError):
        distributed_rank_target_loss(**kwargs)


def test_config_is_frozen() -> None:
    with pytest.raises(V8RankTargetLossError):
        RankTargetLossConfig.from_mapping(
            {
                "type": "rank_target_regression_with_weak_return",
                "heads": {
                    "head_0": "target_percentile",
                    "head_1": "standardized_pool_relative_return",
                },
                "weights": {"rank": 0.9, "return": 0.1},
                "huber_delta": {"rank": 1.0, "return": 1.0},
            }
        )
