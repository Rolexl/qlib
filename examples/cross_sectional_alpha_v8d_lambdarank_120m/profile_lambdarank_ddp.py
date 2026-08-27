#!/usr/bin/env python3
"""Bounded 8-GPU gradient-equivalence profile for the frozen V8D objective."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel

from qlib.contrib.model.cross_sectional_alpha_v8d_lambdarank import (
    LambdaRankLossConfig,
    distributed_full_signal_lambdarank_loss,
    lambdarank_ndcg_at_cutoff,
    reduce_lambdarank_loss_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("training_config.json")


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    loss_config = LambdaRankLossConfig.from_mapping(config["loss"])
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError("V8D profile requires exactly 8 ranks")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(20260822)
    full_rows = 637
    generator = torch.Generator().manual_seed(20260822)
    full_x = torch.randn(full_rows, 3, generator=generator)
    percentile = torch.linspace(0.0, 1.0, full_rows)
    return_target = 0.4 * full_x[:, 0] - 0.2 * full_x[:, 1]
    observed = torch.ones(full_rows, dtype=torch.bool)
    observed[::17] = False
    boundaries = torch.linspace(0, full_rows, world + 1, dtype=torch.int64)
    left, right = int(boundaries[rank]), int(boundaries[rank + 1])

    base = torch.nn.Linear(3, 2, bias=True).to(device)
    initial = {name: value.detach().cpu().clone() for name, value in base.state_dict().items()}
    model = DistributedDataParallel(base, device_ids=[local_rank], output_device=local_rank)
    local_x = full_x[left:right].to(device)
    torch.cuda.reset_peak_memory_stats(device)
    dist.barrier()
    started = time.perf_counter()
    output = model(local_x).float()
    value = distributed_full_signal_lambdarank_loss(
        output[:, 0],
        output[:, 1],
        target_percentile=percentile[left:right].to(device),
        return_target=return_target[left:right].to(device),
        outcome_observed=observed[left:right].to(device),
        signal_id=torch.full((right - left,), 77, dtype=torch.int64, device=device),
        row_id=torch.arange(left, right, dtype=torch.int64, device=device),
        config=loss_config,
    )
    value.total.backward()
    reduced_metrics = reduce_lambdarank_loss_metrics(value)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    distributed_gradient = torch.cat(
        [parameter.grad.detach().flatten().cpu() for parameter in model.module.parameters()]
    )

    if rank == 0:
        reference = torch.nn.Linear(3, 2, bias=True)
        reference.load_state_dict(initial, strict=True)
        reference_output = reference(full_x).float()
        keep = observed
        lambdarank, _, cutoff, active_pairs, ndcg = lambdarank_ndcg_at_cutoff(
            reference_output[keep, 0],
            percentile[keep],
            torch.arange(full_rows, dtype=torch.int64)[keep],
            config=loss_config,
        )
        returns = functional.huber_loss(
            reference_output[keep, 1],
            return_target[keep],
            delta=loss_config.return_huber_delta,
            reduction="mean",
        )
        reference_loss = (
            loss_config.lambdarank_weight * lambdarank
            + loss_config.return_weight * returns
        )
        reference_loss.backward()
        reference_gradient = torch.cat(
            [parameter.grad.detach().flatten() for parameter in reference.parameters()]
        )
        maximum_error = float(
            (distributed_gradient - reference_gradient).abs().max().item()
        )
        relative_error = maximum_error / max(
            float(reference_gradient.abs().max().item()), 1e-12
        )
        report = {
            "decision": "PASS_V8D_8GPU_FULL_SIGNAL_GRADIENT_EQUIVALENCE"
            if maximum_error <= 2e-6
            else "FAIL_V8D_8GPU_FULL_SIGNAL_GRADIENT_EQUIVALENCE",
            "world_size": world,
            "population_rows": full_rows,
            "observed_rows": int(observed.sum().item()),
            "distributed_reduced_loss": float(reduced_metrics["total"]),
            "reference_loss": float(reference_loss.detach().item()),
            "gradient_max_abs_error": maximum_error,
            "gradient_max_relative_error": relative_error,
            "rank0_elapsed_seconds": elapsed,
            "rank0_peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "score_temperature": loss_config.score_temperature,
            "cutoff_fraction": loss_config.cutoff_fraction,
            "cutoff_count": cutoff,
            "active_pair_count": active_pairs,
            "initial_ndcg_at_20": ndcg,
            "optimizer_steps": 0,
            "april_or_later_read": False,
        }
        print(json.dumps(report, ensure_ascii=False, sort_keys=True), flush=True)
        if report["decision"].startswith("FAIL"):
            raise RuntimeError(report["decision"])
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
