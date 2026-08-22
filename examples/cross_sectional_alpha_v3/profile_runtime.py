#!/usr/bin/env python3
"""Eight-GPU BF16/DataLoader/checkpoint-resume profile for V3."""

from __future__ import annotations

import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v1.sampler import TimeCellDistributedBatchSampler
from qlib.contrib.data.cross_sectional_alpha_v3.dataset import V3RawDataset, V3ScaledDataset
from qlib.contrib.model.cross_sectional_alpha_v2 import within_signal_pairwise_logistic_loss
from qlib.contrib.model.cross_sectional_alpha_v3 import FeatureReconstructedTinyPatchTST


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v3/config.json"
CONFIG_VALUE = json.loads(CONFIG.read_text(encoding="utf-8"))
RUN = ROOT / CONFIG_VALUE["roots"]["artifact_root"]
PREP = RUN / "preparation"
SANITY = RUN / "sanity/manifest.json"
OUTPUT = RUN / "runtime_profile"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def inputs(batch, device):
    return {
        name: batch[name].to(device, non_blocking=True)
        for name in (
            "values", "available", "missing", "padding", "minute_index",
            "session_index", "slow_values", "slow_available", "industry_id",
        )
    }


def total_loss(model, batch, device):
    output = model(**inputs(batch, device)).float()
    industry, residual = output[:, 0], output[:, 1]
    final = industry + residual
    target = batch["target"].to(device).float()
    loss = functional.huber_loss(final, target)
    loss = loss + 0.5 * functional.huber_loss(
        industry, batch["industry_component_target"].to(device).float()
    )
    loss = loss + 0.5 * functional.huber_loss(
        residual, batch["stock_residual_target"].to(device).float()
    )
    loss = loss + 0.2 * within_signal_pairwise_logistic_loss(
        final, target, batch["calendar_index"].to(device).long()
    )
    return loss


def main() -> None:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError("V3 runtime profile requires exactly 8 GPUs")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    seed = int(CONFIG_VALUE["training"]["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    sanity = json.loads(SANITY.read_text(encoding="utf-8"))
    if sanity.get("decision") != "PASS_V3_SANITY":
        raise RuntimeError("V3 sanity not PASS")
    scalers = json.loads((PREP / "train_scalers.json").read_text(encoding="utf-8"))
    raw = V3RawDataset(config_path=CONFIG, start="2025-07-01", end="2026-01-05")
    data = V3ScaledDataset(raw, scalers)
    spec = CONFIG_VALUE["training"]
    sampler = TimeCellDistributedBatchSampler(
        raw.ends,
        batch_size_per_rank=int(spec["batch_size_per_rank"]),
        world_size=world,
        rank=rank,
        seed=seed,
    )
    loader = DataLoader(
        data,
        batch_sampler=sampler,
        num_workers=int(spec["workers_per_rank"]),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    network = FeatureReconstructedTinyPatchTST(
        industry_vocab_size=int(raw.provider.catalog["coverage"]["industry_vocabulary"])
    ).to(device)
    model = DistributedDataParallel(network, device_ids=[local])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec["peak_learning_rate"]),
        weight_decay=float(spec["weight_decay"]),
    )

    iterator = iter(loader)
    warmup, measured = 5, 20
    rows = 0
    started = None
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, warmup + measured + 1):
        batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = total_loss(model, batch, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(spec["gradient_clip_norm"]))
        optimizer.step()
        if step == warmup:
            torch.cuda.synchronize()
            dist.barrier()
            started = time.perf_counter()
        elif step > warmup:
            rows += len(batch["target"])
    torch.cuda.synchronize()
    dist.barrier()
    elapsed = time.perf_counter() - started

    row_tensor = torch.tensor(float(rows), device=device)
    time_tensor = torch.tensor(elapsed, device=device)
    peak = torch.tensor(float(torch.cuda.max_memory_allocated()), device=device)
    dist.all_reduce(row_tensor)
    dist.all_reduce(time_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)

    checkpoint = OUTPUT / "resume_probe.pt"
    if rank == 0:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "step": warmup + measured,
                "model": model.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config_sha256": sha256_file(CONFIG),
            },
            checkpoint,
        )
    dist.barrier()
    before = torch.cat(
        [value.detach().float().flatten() for value in model.module.state_dict().values()]
    ).sum()
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.module.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    after = torch.cat(
        [value.detach().float().flatten() for value in model.module.state_dict().values()]
    ).sum()
    exact = torch.tensor(int(torch.isclose(before, after, rtol=0, atol=0)), device=device)
    dist.all_reduce(exact, op=dist.ReduceOp.MIN)

    if rank == 0:
        throughput = float(row_tensor / time_tensor)
        report = {
            "schema_version": "cross_sectional_alpha_v3_runtime_profile_v1",
            "decision": "PASS_V3_RUNTIME_PROFILE" if int(exact) else "FAIL_V3_RUNTIME_PROFILE",
            "world_size": world,
            "precision": "BF16",
            "batch_size_per_rank": int(spec["batch_size_per_rank"]),
            "global_batch_size": world * int(spec["batch_size_per_rank"]),
            "workers_per_rank": int(spec["workers_per_rank"]),
            "total_worker_processes": world * int(spec["workers_per_rank"]),
            "measured_steps": measured,
            "global_rows_per_second": throughput,
            "steps_per_epoch": len(sampler),
            "estimated_epoch_seconds": len(sampler) * world * int(spec["batch_size_per_rank"]) / throughput,
            "peak_memory_bytes_per_gpu_max": int(peak),
            "checkpoint_resume_exact": bool(int(exact)),
            "checkpoint_sha256": sha256_file(checkpoint),
            "config_sha256": sha256_file(CONFIG),
            "sanity_sha256": sha256_file(SANITY),
            "april_or_later_read": False,
        }
        atomic_json(OUTPUT / "manifest.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
