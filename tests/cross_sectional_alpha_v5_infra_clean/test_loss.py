from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel

from qlib.contrib.model.cross_sectional_alpha_v5 import (
    CrossSectionalV5InfrastructureError,
    SignalLossConfig,
    distributed_full_signal_loss,
    fixed_global_pair_universe,
    reduce_signal_loss_metrics,
)


def _config(*, pairs: int = 128) -> SignalLossConfig:
    return SignalLossConfig.from_mapping(
        {
            "point_loss": {"type": "huber", "delta": 1.0},
            "weights": {
                "final": 1.0,
                "industry": 0.5,
                "residual": 0.25,
                "pairwise": 0.2,
            },
            "pairwise": {
                "minimum_rank_distance": 0.4,
                "temperature": 0.7,
                "pairs_per_signal": pairs,
                "seed": 20260822,
            },
        }
    )


def test_loss_config_is_fail_closed_and_config_driven() -> None:
    config = _config()
    assert config.pairwise_temperature == 0.7
    assert config.residual_point_weight == 0.25
    with pytest.raises(CrossSectionalV5InfrastructureError, match="top-level"):
        SignalLossConfig.from_mapping(
            {
                "point_loss": {"type": "huber", "delta": 1.0},
                "weights": {},
                "pairwise": {},
                "unused_hardcoded_fallback": True,
            }
        )


def _pair_identities(
    rows: np.ndarray, universe_left: np.ndarray, universe_right: np.ndarray
) -> set[tuple[int, int]]:
    return {
        tuple(sorted((int(rows[left]), int(rows[right]))))
        for left, right in zip(universe_left, universe_right, strict=True)
    }


def test_fixed_global_pairs_ignore_input_and_ddp_row_order() -> None:
    rows = np.asarray([50, 10, 80, 20, 70, 40, 30, 60])
    percentile = np.asarray([0.8, 0.0, 1.0, 0.2, 0.7, 0.5, 0.3, 0.6])
    first = fixed_global_pair_universe(
        rows,
        percentile,
        signal_id=17,
        pairs_per_signal=5,
        seed=13,
        minimum_rank_distance=0.4,
    )
    permutation = np.asarray([4, 0, 7, 2, 5, 1, 6, 3])
    second = fixed_global_pair_universe(
        rows[permutation],
        percentile[permutation],
        signal_id=17,
        pairs_per_signal=5,
        seed=13,
        minimum_rank_distance=0.4,
    )
    assert first.eligible_pair_count == second.eligible_pair_count
    assert _pair_identities(rows, first.left, first.right) == _pair_identities(
        rows[permutation], second.left, second.right
    )


def test_single_rank_loss_matches_explicit_global_means() -> None:
    industry = torch.tensor([0.2, -0.1, 0.3, 0.0, -0.2], requires_grad=True)
    residual = torch.tensor([0.1, 0.2, -0.2, -0.1, 0.4], requires_grad=True)
    target = torch.tensor([0.4, -0.3, 0.2, -0.2, 0.5])
    industry_target = torch.tensor([0.1, -0.2, 0.1, 0.0, 0.2])
    residual_target = target - industry_target
    percentile = torch.tensor([0.75, 0.0, 0.5, 0.25, 1.0])
    rows = torch.tensor([13, 10, 12, 11, 14])
    signal = torch.full((5,), 31)
    config = _config(pairs=1000)

    value = distributed_full_signal_loss(
        industry,
        residual,
        target=target,
        industry_target=industry_target,
        residual_target=residual_target,
        target_percentile=percentile,
        outcome_observed=torch.ones(5, dtype=torch.bool),
        signal_id=signal,
        row_id=rows,
        config=config,
    )
    metrics = reduce_signal_loss_metrics(value)
    assert metrics["final_huber"] == pytest.approx(
        float(functional.huber_loss(industry + residual, target).detach())
    )
    assert metrics["industry_huber"] == pytest.approx(
        float(functional.huber_loss(industry, industry_target).detach())
    )
    assert metrics["residual_huber"] == pytest.approx(
        float(functional.huber_loss(residual, residual_target).detach())
    )
    assert metrics["global_population_rows"] == 5
    assert metrics["global_observed_rows"] == 5
    assert metrics["global_selected_pairs"] == metrics["global_eligible_pairs"]
    assert float(value.total.detach()) == pytest.approx(float(metrics["total"]))


def test_unobserved_outcome_never_changes_loss_or_gradient() -> None:
    def run(unobserved_score: float, unobserved_target: float):
        industry = torch.tensor(
            [0.2, -0.1, unobserved_score, 0.0, -0.2], requires_grad=True
        )
        residual = torch.tensor([0.1, 0.2, 0.0, -0.1, 0.4], requires_grad=True)
        target = torch.tensor([0.4, -0.3, unobserved_target, -0.2, 0.5])
        industry_target = torch.tensor([0.1, -0.2, unobserved_target, 0.0, 0.2])
        residual_target = torch.tensor([0.3, -0.1, unobserved_target, -0.2, 0.3])
        observed = torch.tensor([True, True, False, True, True])
        value = distributed_full_signal_loss(
            industry,
            residual,
            target=target,
            industry_target=industry_target,
            residual_target=residual_target,
            target_percentile=torch.tensor([0.75, 0.0, float("nan"), 0.25, 1.0]),
            outcome_observed=observed,
            signal_id=torch.full((5,), 31),
            row_id=torch.tensor([13, 10, 12, 11, 14]),
            config=_config(pairs=1000),
        )
        metrics = reduce_signal_loss_metrics(value)
        value.total.backward()
        return metrics, industry.grad.clone(), residual.grad.clone()

    first_metrics, first_industry, first_residual = run(0.3, float("nan"))
    second_metrics, second_industry, second_residual = run(1000.0, -9999.0)
    assert first_metrics == second_metrics
    assert first_metrics["global_population_rows"] == 5
    assert first_metrics["global_observed_rows"] == 4
    assert torch.equal(first_industry, second_industry)
    assert torch.equal(first_residual, second_residual)
    assert float(first_industry[2]) == 0.0
    assert float(first_residual[2]) == 0.0


def _distributed_loss_worker(
    rank: int, world: int, init_method: str, output_root: str
) -> None:
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, init_method=init_method
    )
    try:
        model = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.2], [-0.1]]))
        ddp = DistributedDataParallel(model)
        all_x = torch.tensor([[-1.0], [-0.3], [0.2], [0.8], [1.4]])
        all_target = torch.tensor([-0.5, -0.2, float("nan"), 0.4, 0.9])
        all_industry = torch.tensor([-0.1, -0.05, float("nan"), 0.1, 0.2])
        all_percentile = torch.tensor([0.0, 0.25, float("nan"), 0.75, 1.0])
        all_observed = torch.tensor([True, True, False, True, True])
        selected = torch.arange(rank, len(all_x), world)
        prediction = ddp(all_x[selected])
        loss = distributed_full_signal_loss(
            prediction[:, 0],
            prediction[:, 1],
            target=all_target[selected],
            industry_target=all_industry[selected],
            residual_target=(all_target - all_industry)[selected],
            target_percentile=all_percentile[selected],
            outcome_observed=all_observed[selected],
            signal_id=torch.full((len(selected),), 77),
            row_id=torch.arange(100, 105)[selected],
            config=_config(pairs=1000),
        )
        loss.total.backward()
        metrics = reduce_signal_loss_metrics(loss)
        torch.save(
            {"gradient": model.weight.grad, "metrics": metrics},
            Path(output_root) / f"rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_ddp_gradient_equals_single_full_signal_objective(tmp_path: Path) -> None:
    rendezvous = tmp_path / "rendezvous"
    mp.spawn(
        _distributed_loss_worker,
        args=(2, f"file://{rendezvous}", str(tmp_path)),
        nprocs=2,
        join=True,
    )
    distributed = torch.load(tmp_path / "rank_0.pt", weights_only=False)
    other = torch.load(tmp_path / "rank_1.pt", weights_only=False)
    assert torch.equal(distributed["gradient"], other["gradient"])
    assert json.dumps(distributed["metrics"], sort_keys=True) == json.dumps(
        other["metrics"], sort_keys=True
    )

    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.2], [-0.1]]))
    full_x = torch.tensor([[-1.0], [-0.3], [0.2], [0.8], [1.4]])
    target = torch.tensor([-0.5, -0.2, float("nan"), 0.4, 0.9])
    industry = torch.tensor([-0.1, -0.05, float("nan"), 0.1, 0.2])
    prediction = model(full_x)
    full = distributed_full_signal_loss(
        prediction[:, 0],
        prediction[:, 1],
        target=target,
        industry_target=industry,
        residual_target=target - industry,
        target_percentile=torch.tensor([0.0, 0.25, float("nan"), 0.75, 1.0]),
        outcome_observed=torch.tensor([True, True, False, True, True]),
        signal_id=torch.full((5,), 77),
        row_id=torch.arange(100, 105),
        config=_config(pairs=1000),
    )
    full.total.backward()
    assert torch.allclose(distributed["gradient"], model.weight.grad, atol=1e-7)


def _nccl_loss_worker(
    rank: int, world: int, init_method: str, output_root: str
) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world, init_method=init_method
    )
    try:
        device = torch.device("cuda", rank)
        model = torch.nn.Linear(1, 2, bias=False).to(device)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.2], [-0.1]], device=device))
        ddp = DistributedDataParallel(model, device_ids=[rank])
        all_x = torch.tensor(
            [[-1.0], [-0.3], [0.2], [0.8], [1.4]], device=device
        )
        all_target = torch.tensor(
            [-0.5, -0.2, float("nan"), 0.4, 0.9], device=device
        )
        all_industry = torch.tensor(
            [-0.1, -0.05, float("nan"), 0.1, 0.2], device=device
        )
        all_percentile = torch.tensor(
            [0.0, 0.25, float("nan"), 0.75, 1.0], device=device
        )
        all_observed = torch.tensor(
            [True, True, False, True, True], device=device
        )
        selected = torch.arange(rank, len(all_x), world, device=device)
        prediction = ddp(all_x[selected])
        loss = distributed_full_signal_loss(
            prediction[:, 0],
            prediction[:, 1],
            target=all_target[selected],
            industry_target=all_industry[selected],
            residual_target=(all_target - all_industry)[selected],
            target_percentile=all_percentile[selected],
            outcome_observed=all_observed[selected],
            signal_id=torch.full((len(selected),), 77, device=device),
            row_id=torch.arange(100, 105, device=device)[selected],
            config=_config(pairs=1000),
        )
        loss.total.backward()
        metrics = reduce_signal_loss_metrics(loss)
        torch.save(
            {"gradient": model.weight.grad.cpu(), "metrics": metrics},
            Path(output_root) / f"nccl_rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("RUN_CROSS_SECTIONAL_V5_NCCL_SMOKE") != "1",
    reason="explicit two-GPU synthetic NCCL smoke only",
)
def test_nccl_gradient_matches_gloo_reference(tmp_path: Path) -> None:
    assert torch.cuda.device_count() >= 2
    rendezvous = tmp_path / "nccl_rendezvous"
    mp.spawn(
        _nccl_loss_worker,
        args=(2, f"file://{rendezvous}", str(tmp_path)),
        nprocs=2,
        join=True,
    )
    first = torch.load(tmp_path / "nccl_rank_0.pt", weights_only=False)
    second = torch.load(tmp_path / "nccl_rank_1.pt", weights_only=False)
    assert torch.equal(first["gradient"], second["gradient"])

    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.2], [-0.1]]))
    inputs = torch.tensor([[-1.0], [-0.3], [0.2], [0.8], [1.4]])
    target = torch.tensor([-0.5, -0.2, float("nan"), 0.4, 0.9])
    industry = torch.tensor([-0.1, -0.05, float("nan"), 0.1, 0.2])
    output = model(inputs)
    reference = distributed_full_signal_loss(
        output[:, 0],
        output[:, 1],
        target=target,
        industry_target=industry,
        residual_target=target - industry,
        target_percentile=torch.tensor([0.0, 0.25, float("nan"), 0.75, 1.0]),
        outcome_observed=torch.tensor([True, True, False, True, True]),
        signal_id=torch.full((5,), 77),
        row_id=torch.arange(100, 105),
        config=_config(pairs=1000),
    )
    reference.total.backward()
    assert torch.allclose(first["gradient"], model.weight.grad, atol=1e-6)
    assert first["metrics"] == second["metrics"]
