#!/usr/bin/env python3
"""Eight-GPU BF16/DataLoader/checkpoint-resume profile for stage 1."""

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

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    CrossSectionalRawDataset,
    CrossSectionalScaledDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v1.sampler import TimeCellDistributedBatchSampler
from qlib.contrib.model.cross_sectional_alpha_v1 import TinyPatchTSTCrossSectional


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "examples/cross_sectional_alpha_v1/config.json"
SCALERS_PATH = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/preparation/train_scalers.json"
SANITY_PATH = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/sanity/manifest.json"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/runtime_profile"


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _inputs(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: batch[name].to(device, non_blocking=True)
        for name in (
            "values",
            "available",
            "missing",
            "padding",
            "minute_index",
            "session_index",
            "slow_values",
            "slow_available",
            "industry_id",
        )
    }


def main() -> None:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError("runtime contract requires exactly eight ranks")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    seed = 20260822
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    sanity = json.loads(SANITY_PATH.read_text(encoding="utf-8"))
    if sanity.get("decision") != "PASS_ALL_SANITY_CHECKS":
        raise RuntimeError("sanity gate is not PASS")
    scalers = json.loads(SCALERS_PATH.read_text(encoding="utf-8"))
    start, end = config["time_protocol"]["train"]
    raw = CrossSectionalRawDataset(config_path=CONFIG_PATH, start=start, end=end)
    dataset = CrossSectionalScaledDataset(raw, scalers)
    training = config["training"]
    sampler = TimeCellDistributedBatchSampler(
        raw.ends,
        batch_size_per_rank=int(training["batch_size_per_rank"]),
        world_size=world,
        rank=rank,
        seed=seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=int(training["workers_per_rank"]),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    vocab = int(raw.provider.catalog["coverage"]["industry_vocabulary"])
    network = TinyPatchTSTCrossSectional(industry_vocab_size=vocab, horizons=(120,)).to(device)
    model = DistributedDataParallel(network, device_ids=[local], output_device=local)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["peak_learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    warmup_steps, measured_steps = 5, 20
    iterator = iter(loader)
    torch.cuda.reset_peak_memory_stats(device)
    measured_rows = 0
    started = None
    last_loss = None
    for step in range(1, warmup_steps + measured_steps + 1):
        batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(**_inputs(batch, device)).squeeze(1).float()
            target = batch["target"].to(device, non_blocking=True).float()
            loss = functional.huber_loss(prediction, target, delta=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]))
        optimizer.step()
        last_loss = float(loss.detach())
        if step == warmup_steps:
            torch.cuda.synchronize(device)
            dist.barrier()
            started = time.perf_counter()
        elif step > warmup_steps:
            measured_rows += len(target)
    torch.cuda.synchronize(device)
    dist.barrier()
    elapsed = time.perf_counter() - float(started)
    rows_tensor = torch.tensor(float(measured_rows), device=device)
    elapsed_tensor = torch.tensor(elapsed, device=device)
    dist.all_reduce(rows_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
    peak = torch.tensor(float(torch.cuda.max_memory_allocated(device)), device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)

    checkpoint = OUTPUT / "resume_probe.pt"
    if rank == 0:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": "cross_sectional_alpha_v1_resume_probe_v1",
                "step": warmup_steps + measured_steps,
                "model": model.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config_sha256": sha256_file(CONFIG_PATH),
            },
            checkpoint,
        )
    dist.barrier()
    before = torch.cat([value.detach().float().flatten() for value in model.module.state_dict().values()]).sum()
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.module.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    after = torch.cat([value.detach().float().flatten() for value in model.module.state_dict().values()]).sum()
    resume_ok = torch.isclose(before, after, rtol=0, atol=0)
    resume_tensor = torch.tensor(int(resume_ok), device=device)
    dist.all_reduce(resume_tensor, op=dist.ReduceOp.MIN)
    if rank == 0:
        throughput = float(rows_tensor / elapsed_tensor)
        report = {
            "schema_version": "cross_sectional_alpha_v1_runtime_profile_v1",
            "decision": "PASS_RUNTIME_PROFILE" if int(resume_tensor) == 1 else "FAIL_RUNTIME_PROFILE",
            "world_size": world,
            "precision": "BF16",
            "batch_size_per_rank": int(training["batch_size_per_rank"]),
            "maximum_global_batch_size": int(training["global_batch_size"]),
            "workers_per_rank": int(training["workers_per_rank"]),
            "measured_steps": measured_steps,
            "measured_global_rows": int(rows_tensor),
            "elapsed_seconds": float(elapsed_tensor),
            "global_rows_per_second": throughput,
            "steps_per_epoch": len(sampler),
            "estimated_epoch_seconds": len(sampler) * world * int(training["batch_size_per_rank"]) / throughput,
            "peak_memory_bytes_per_gpu_max": int(peak),
            "last_standardized_huber": last_loss,
            "checkpoint_resume_exact": bool(int(resume_tensor)),
            "checkpoint_sha256": sha256_file(checkpoint),
            "config_sha256": sha256_file(CONFIG_PATH),
            "scalers_sha256": sha256_file(SCALERS_PATH),
            "sanity_manifest_sha256": sha256_file(SANITY_PATH),
            "april_or_later_read": False,
        }
        _atomic_json(OUTPUT / "manifest.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
