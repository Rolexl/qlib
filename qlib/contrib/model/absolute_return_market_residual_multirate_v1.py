"""Independent-clock Market then Stock-residual training for Courage Strict V2."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler, Subset

from qlib.contrib.data.absolute_return_market_residual_v1.dataset import CourageStrictV2Dataset
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2
from qlib.contrib.model.absolute_return_market_residual_v1 import (
    _equal_head_huber,
    _move,
    _scheduler,
)
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import (
    PatchTSTCourageStrictV2TwoLayer,
)

MARKET_STEPS = (5, 10, 15, 30, 60, 120)
STOCK_STEPS = (250, 500, 750, 1000, 1500, 2000, 2500, 3000)
SCALER_SHA256 = "312c6c401ac3769c2cca24b38180c028ad8688c363cada4689191c6d2255ee02"


class CourageStrictV2MultirateError(RuntimeError):
    """Raised when the bounded multi-rate experiment drifts."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ExactPermutationShardSampler(Sampler[int]):
    """One exact global permutation, strided across ranks without padding."""

    def __init__(
        self, population: int, *, rank: int, world_size: int, seed: int, cycle: int
    ) -> None:
        permutation = np.random.default_rng(seed + 104729 * cycle).permutation(
            int(population)
        )
        self.indices = permutation[int(rank) :: int(world_size)].astype(np.int64)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices.tolist())

    def __len__(self) -> int:
        return len(self.indices)


def _distributed() -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world != 8:
        raise CourageStrictV2MultirateError("formal multi-rate run requires 8 ranks")
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    return rank, world, local, torch.device("cuda", local)


def _loader(data, *, batch_size: int, workers: int, sampler=None) -> DataLoader:
    return DataLoader(
        data,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        drop_last=False,
    )


def _validation_subset(data, rank: int, world: int):
    return Subset(data, range(rank, len(data), world))


def _reduce_huber(model, data, device, *, branch: str, rank: int, world: int) -> dict:
    loader = _loader(_validation_subset(data, rank, world), batch_size=256, workers=8)
    numerator = torch.zeros(7, dtype=torch.float64, device=device)
    denominator = torch.zeros_like(numerator)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if branch == "market":
                    prediction = model(batch, "market")
                    target, mask = batch["market_targets"], batch["market_target_mask"]
                else:
                    _, prediction = model(batch, "stock")
                    target, mask = batch["alpha_targets"], batch["alpha_target_mask"]
            error = torch.nn.functional.huber_loss(
                prediction.float(), target.float(), delta=1.0, reduction="none"
            )
            numerator += (error * mask).sum(dim=0).double()
            denominator += mask.sum(dim=0).double()
    dist.all_reduce(numerator)
    dist.all_reduce(denominator)
    if (denominator <= 0).any():
        raise CourageStrictV2MultirateError("validation contains empty head")
    values = numerator / denominator
    return {
        "equal_head_standardized_huber": float(values.mean()),
        "by_horizon": {str(h): float(values[p]) for p, h in enumerate(HORIZONS_V2)},
    }


def _inverse_tensor(values: torch.Tensor, scalers: dict, key: str) -> torch.Tensor:
    median = torch.tensor(
        [scalers[key][str(h)]["median"] for h in HORIZONS_V2],
        dtype=torch.float32,
        device=values.device,
    )
    iqr = torch.tensor(
        [scalers[key][str(h)]["iqr"] for h in HORIZONS_V2],
        dtype=torch.float32,
        device=values.device,
    )
    return values.float() * iqr + median


def _reduce_raw_metrics(model, data, scalers, device, *, rank: int, world: int) -> dict:
    loader = _loader(_validation_subset(data, rank, world), batch_size=256, workers=8)
    squared = torch.zeros(7, dtype=torch.float64, device=device)
    absolute = torch.zeros_like(squared)
    bias = torch.zeros_like(squared)
    denominator = torch.zeros_like(squared)
    model.eval()
    model.module.market_encoder.eval()
    model.module.market_heads.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                market_scaled, alpha_scaled = model(batch, "stock")
            prediction = _inverse_tensor(
                market_scaled, scalers, "market_targets"
            ) + _inverse_tensor(alpha_scaled, scalers, "alpha_targets")
            mask = batch["alpha_target_mask"]
            error = prediction - batch["raw_targets"].float()
            squared += (error.square() * mask).sum(dim=0).double()
            absolute += (error.abs() * mask).sum(dim=0).double()
            bias += (error * mask).sum(dim=0).double()
            denominator += mask.sum(dim=0).double()
    for value in (squared, absolute, bias, denominator):
        dist.all_reduce(value)
    if (denominator <= 0).any():
        raise CourageStrictV2MultirateError("raw validation contains empty head")
    rmse = torch.sqrt(squared / denominator)
    mae = absolute / denominator
    mean_bias = bias / denominator
    return {
        "equal_head_raw_rmse": float(rmse.mean()),
        "short_raw_rmse": float(rmse[:4].mean()),
        "mid_120_raw_rmse": float(rmse[4]),
        "long_240_480_raw_rmse": float(rmse[5:].mean()),
        "by_horizon": {
            str(h): {
                "rmse": float(rmse[p]),
                "mae": float(mae[p]),
                "bias": float(mean_bias[p]),
                "rows": int(denominator[p]),
            }
            for p, h in enumerate(HORIZONS_V2)
        },
    }


def _atomic_checkpoint(path: Path, payload: dict) -> str:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(digest + "\n")
    return digest


def _dataset(root: Path) -> CourageStrictV2Dataset:
    return CourageStrictV2Dataset(
        provider_root=root / "data/absolute_return_direct_v1/qlib_provider",
        overlay_root=root
        / "data/absolute_return_market_residual_v1/train_march_market_overlay",
        segments={
            "train": ("2025-07-01", "2026-03-02"),
            "valid": ("2026-03-02", "2026-04-01"),
        },
    )


def _scalers(root: Path) -> dict:
    path = root / "artifacts/absolute_return_market_residual_v1/training/train_scalers.json"
    if _sha256(path) != SCALER_SHA256:
        raise CourageStrictV2MultirateError("frozen train scaler drift")
    value = json.loads(path.read_text())
    if value.get("may_read") or value.get("june_read"):
        raise CourageStrictV2MultirateError("reserved data entered scaler")
    return value


def train_market(root: Path, output: Path, *, seed: int = 20260820) -> None:
    rank, world, local, device = _distributed()
    _seed(seed + rank)
    scalers = _scalers(root)
    dataset = _dataset(root)
    train = dataset.prepare_market("train", scalers=scalers)
    valid = dataset.prepare_market("valid", scalers=scalers)
    model = PatchTSTCourageStrictV2TwoLayer(
        industry_vocab_size=len(
            json.loads(
                (
                    root
                    / "data/absolute_return_direct_v1/qlib_provider/industry_vocabulary.json"
                ).read_text()
            )
        )
    ).to(device)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(("market_encoder.", "market_heads.")))
    ddp = DistributedDataParallel(model, device_ids=[local], output_device=local)
    optimizer = torch.optim.AdamW(
        [p for p in ddp.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-2
    )
    schedule = _scheduler(optimizer, total_steps=max(MARKET_STEPS))
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    history, best, cycle, step = [], math.inf, 0, 0
    while step < max(MARKET_STEPS):
        cycle += 1
        sampler = ExactPermutationShardSampler(
            len(train), rank=rank, world_size=world, seed=seed, cycle=cycle
        )
        loader = _loader(train, batch_size=64, workers=8, sampler=sampler)
        ddp.train()
        for batch in loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = ddp(batch, "market")
                loss = _equal_head_huber(
                    prediction,
                    batch["market_targets"],
                    batch["market_target_mask"],
                    world_size=world,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step in MARKET_STEPS:
                metric = _reduce_huber(
                    ddp, valid, device, branch="market", rank=rank, world=world
                )
                record = {"step": step, "completed_permutations": step / 15.0, **metric}
                history.append(record)
                improved = metric["equal_head_standardized_huber"] < best
                if improved:
                    best = metric["equal_head_standardized_huber"]
                if rank == 0:
                    (output / "history.json").write_text(
                        json.dumps(history, indent=2, sort_keys=True) + "\n"
                    )
                    if improved:
                        _atomic_checkpoint(
                            output / "best.pt",
                            {
                                "schema_version": "courage_strict_v2_multirate_market_v1",
                                "stage": "market",
                                "step": step,
                                "metric": metric,
                                "model_state": model.state_dict(),
                                "scalers": scalers,
                                "industry_vocab_size": model.stock_encoder.industry_vocab_size,
                                "market_population": len(train),
                                "maximum_permutations": 8.0,
                                "may_read": False,
                                "june_read": False,
                            },
                        )
                ddp.train()
            if step >= max(MARKET_STEPS):
                break
    dist.barrier()
    if rank == 0:
        print(json.dumps({"stage": "market", "best": best, "history": history}))


def train_stock(root: Path, output: Path, *, seed: int = 20260820) -> None:
    rank, world, local, device = _distributed()
    _seed(seed + rank)
    market_path = output.parent / "market" / "best.pt"
    market = torch.load(market_path, map_location="cpu", weights_only=False)
    scalers = _scalers(root)
    if market["scalers"]["scaler_sha256"] != scalers["scaler_sha256"]:
        raise CourageStrictV2MultirateError("market/scaler identity mismatch")
    dataset = _dataset(root)
    train = dataset.prepare_stock("train", scalers=scalers)
    valid = dataset.prepare_stock("valid", scalers=scalers)
    model = PatchTSTCourageStrictV2TwoLayer(
        industry_vocab_size=market["industry_vocab_size"]
    ).to(device)
    model.load_state_dict(market["model_state"], strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            not name.startswith(("market_encoder.", "market_heads."))
        )
    ddp = DistributedDataParallel(model, device_ids=[local], output_device=local)
    optimizer = torch.optim.AdamW(
        [p for p in ddp.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-2
    )
    schedule = _scheduler(optimizer, total_steps=max(STOCK_STEPS))
    sampler = DistributedSampler(
        train, num_replicas=world, rank=rank, shuffle=True, seed=seed, drop_last=False
    )
    sampler.set_epoch(1)
    loader = _loader(train, batch_size=256, workers=8, sampler=sampler)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    history, best = [], math.inf
    ddp.train()
    model.market_encoder.eval()
    model.market_heads.eval()
    for step, batch in enumerate(loader, start=1):
        batch = _move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, alpha = ddp(batch, "stock")
            loss = _equal_head_huber(
                alpha,
                batch["alpha_targets"],
                batch["alpha_target_mask"],
                world_size=world,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step in STOCK_STEPS:
            metric = _reduce_raw_metrics(
                ddp, valid, scalers, device, rank=rank, world=world
            )
            record = {"step": step, **metric}
            history.append(record)
            improved = metric["equal_head_raw_rmse"] < best
            if improved:
                best = metric["equal_head_raw_rmse"]
            if rank == 0:
                (output / "history.json").write_text(
                    json.dumps(history, indent=2, sort_keys=True) + "\n"
                )
                if improved:
                    _atomic_checkpoint(
                        output / "best.pt",
                        {
                            "schema_version": "courage_strict_v2_multirate_stock_v1",
                            "stage": "stock",
                            "step": step,
                            "metric": metric,
                            "market_checkpoint_sha256": _sha256(market_path),
                            "model_state": model.state_dict(),
                            "scalers": scalers,
                            "industry_vocab_size": market["industry_vocab_size"],
                            "checkpoint_metric_uses_rank_ic": False,
                            "market_frozen_during_stock": True,
                            "joint_finetune_executed": False,
                            "may_read": False,
                            "june_read": False,
                        },
                    )
            ddp.train()
            model.market_encoder.eval()
            model.market_heads.eval()
        if step >= max(STOCK_STEPS):
            break
    dist.barrier()
    if rank == 0:
        print(json.dumps({"stage": "stock", "best": best, "history": history}))


__all__ = [
    "MARKET_STEPS",
    "STOCK_STEPS",
    "ExactPermutationShardSampler",
    "train_market",
    "train_stock",
]
