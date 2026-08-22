"""DDP trainer for Courage Strict V2 Market + Stock Excess PatchTST."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Sampler, Subset

from qlib.contrib.data.absolute_return_market_residual_v1.dataset import (
    CourageStrictV2Dataset,
    fit_train_scalers_v2,
)
from qlib.contrib.model.patchtst_absolute_return_market_residual_v1 import (
    PatchTSTCourageStrictV2TwoLayer,
)


class CourageStrictV2TrainingError(RuntimeError):
    """Raised when a V2 training invariant fails closed."""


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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device=device, non_blocking=True) for key, value in batch.items()
    }


def _equal_head_huber(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    world_size: int,
) -> torch.Tensor:
    error = functional.huber_loss(
        prediction.float(), target.float(), delta=1.0, reduction="none"
    )
    numerator = (error * mask).sum(dim=0)
    denominator = mask.sum(dim=0, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
    active = denominator > 0
    if not active.any():
        raise CourageStrictV2TrainingError("optimizer step has no active target")
    return (
        world_size * numerator[active] / denominator[active].to(numerator.dtype)
    ).mean()


class _UniqueCyclingMarketSampler(Sampler[int]):
    """Exact global permutation cycles, split deterministically across DDP ranks."""

    def __init__(
        self,
        *,
        population: int,
        steps: int,
        batch_size: int,
        world_size: int,
        rank: int,
        seed: int,
        epoch: int,
    ) -> None:
        self.population = int(population)
        self.local_count = int(steps) * int(batch_size)
        required = self.local_count * int(world_size)
        rng = np.random.default_rng(int(seed) + 104729 * int(epoch))
        parts: list[np.ndarray] = []
        remaining = required
        while remaining > 0:
            permutation = rng.permutation(self.population)
            take = min(remaining, self.population)
            parts.append(permutation[:take])
            remaining -= take
        global_sequence = np.concatenate(parts).reshape(steps, world_size, batch_size)
        self.indices = global_sequence[:, rank, :].reshape(-1).astype(np.int64)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices.tolist())

    def __len__(self) -> int:
        return self.local_count


def _scheduler(
    optimizer: torch.optim.Optimizer, *, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(1, int(total_steps * 0.05))

    def factor(step: int) -> float:
        if step < warmup:
            return max((step + 1) / warmup, 1e-8)
        progress = min(max((step - warmup) / max(total_steps - warmup, 1), 0), 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _metric_accumulate(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    numerator: torch.Tensor,
    denominator: torch.Tensor,
) -> None:
    error = functional.huber_loss(
        prediction.float(), target.float(), delta=1.0, reduction="none"
    )
    numerator += (error * mask).sum(dim=0).double()
    denominator += mask.sum(dim=0).double()


class CourageStrictV2Trainer:
    def __init__(
        self,
        *,
        output_dir: Path,
        batch_size: int = 256,
        workers: int = 8,
        max_epochs: int = 6,
        min_epochs: int = 2,
        patience: int = 2,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-2,
        seed: int = 20260820,
    ) -> None:
        self.output_dir = output_dir.resolve()
        self.batch_size = int(batch_size)
        self.workers = int(workers)
        self.max_epochs = int(max_epochs)
        self.min_epochs = int(min_epochs)
        self.patience = int(patience)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)

    @staticmethod
    def _distributed() -> tuple[int, int, int]:
        rank = int(os.environ.get("RANK", "0"))
        world = int(os.environ.get("WORLD_SIZE", "1"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        if world > 1 and not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        return rank, world, local

    def _loader(
        self,
        data,
        *,
        train: bool,
        rank: int,
        world: int,
        sampler=None,
    ) -> DataLoader:
        selected = data
        if sampler is None and world > 1:
            if train:
                sampler = DistributedSampler(
                    data,
                    num_replicas=world,
                    rank=rank,
                    shuffle=True,
                    seed=self.seed,
                    drop_last=False,
                )
            else:
                selected = Subset(data, range(rank, len(data), world))
        return DataLoader(
            selected,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=train and sampler is None and world == 1,
            num_workers=self.workers,
            pin_memory=True,
            persistent_workers=self.workers > 0,
            prefetch_factor=4 if self.workers > 0 else None,
            drop_last=False,
        )

    @staticmethod
    def _vocab(provider_root: Path) -> int:
        value = json.loads(
            (provider_root / "industry_vocabulary.json").read_text(encoding="utf-8")
        )
        if value.get("UNKNOWN") != 0:
            raise CourageStrictV2TrainingError("industry vocabulary drift")
        return len(value)

    def fit(self, dataset: CourageStrictV2Dataset) -> dict[str, Any]:
        rank, world, local = self._distributed()
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        _seed(self.seed + rank)
        if rank == 0:
            self.output_dir.mkdir(parents=True, exist_ok=False)
            raw_train = dataset.prepare_stock("train")
            scalers = fit_train_scalers_v2(raw_train)
            (self.output_dir / "train_scalers.json").write_text(
                json.dumps(scalers, ensure_ascii=False, sort_keys=True, indent=2)
                + "\n",
                encoding="utf-8",
            )
        if world > 1:
            dist.barrier()
        scalers = json.loads(
            (self.output_dir / "train_scalers.json").read_text(encoding="utf-8")
        )
        train_stock = dataset.prepare_stock("train", scalers=scalers)
        valid_stock = dataset.prepare_stock("valid", scalers=scalers)
        train_market = dataset.prepare_market("train", scalers=scalers)
        valid_market = dataset.prepare_market("valid", scalers=scalers)
        stock_loader = self._loader(train_stock, train=True, rank=rank, world=world)
        valid_stock_loader = self._loader(
            valid_stock, train=False, rank=rank, world=world
        )
        valid_market_loader = self._loader(
            valid_market, train=False, rank=rank, world=world
        )
        vocab = self._vocab(dataset.provider_root)
        network = PatchTSTCourageStrictV2TwoLayer(industry_vocab_size=vocab).to(device)
        model: torch.nn.Module = network
        if world > 1:
            model = DistributedDataParallel(
                network, device_ids=[local], output_device=local
            )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        schedule = _scheduler(
            optimizer, total_steps=self.max_epochs * len(stock_loader)
        )
        best = math.inf
        best_state = None
        stale = 0
        history = []
        for epoch in range(1, self.max_epochs + 1):
            if isinstance(stock_loader.sampler, DistributedSampler):
                stock_loader.sampler.set_epoch(epoch)
            market_sampler = _UniqueCyclingMarketSampler(
                population=len(train_market),
                steps=len(stock_loader),
                batch_size=self.batch_size,
                world_size=world,
                rank=rank,
                seed=self.seed,
                epoch=epoch,
            )
            market_loader = self._loader(
                train_market,
                train=False,
                rank=rank,
                world=world,
                sampler=market_sampler,
            )
            model.train()
            train_alpha_num = torch.zeros(7, dtype=torch.float64, device=device)
            train_alpha_den = torch.zeros_like(train_alpha_num)
            train_market_num = torch.zeros_like(train_alpha_num)
            train_market_den = torch.zeros_like(train_alpha_num)
            for stock_batch, market_batch in zip(
                stock_loader, market_loader, strict=True
            ):
                stock_batch = _move(stock_batch, device)
                market_batch = _move(market_batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, alpha_prediction = model(stock_batch, "stock")
                    market_prediction = model(market_batch, "market")
                    alpha_loss = _equal_head_huber(
                        alpha_prediction,
                        stock_batch["alpha_targets"],
                        stock_batch["alpha_target_mask"],
                        world_size=world,
                    )
                    market_loss = _equal_head_huber(
                        market_prediction,
                        market_batch["market_targets"],
                        market_batch["market_target_mask"],
                        world_size=world,
                    )
                    loss = 0.5 * alpha_loss + 0.5 * market_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                with torch.no_grad():
                    _metric_accumulate(
                        alpha_prediction,
                        stock_batch["alpha_targets"],
                        stock_batch["alpha_target_mask"],
                        train_alpha_num,
                        train_alpha_den,
                    )
                    _metric_accumulate(
                        market_prediction,
                        market_batch["market_targets"],
                        market_batch["market_target_mask"],
                        train_market_num,
                        train_market_den,
                    )
            model.eval()
            valid_alpha_num = torch.zeros_like(train_alpha_num)
            valid_alpha_den = torch.zeros_like(train_alpha_num)
            valid_market_num = torch.zeros_like(train_alpha_num)
            valid_market_den = torch.zeros_like(train_alpha_num)
            with torch.no_grad():
                for batch in valid_stock_loader:
                    batch = _move(batch, device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, prediction = model(batch, "stock")
                    _metric_accumulate(
                        prediction,
                        batch["alpha_targets"],
                        batch["alpha_target_mask"],
                        valid_alpha_num,
                        valid_alpha_den,
                    )
                for batch in valid_market_loader:
                    batch = _move(batch, device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        prediction = model(batch, "market")
                    _metric_accumulate(
                        prediction,
                        batch["market_targets"],
                        batch["market_target_mask"],
                        valid_market_num,
                        valid_market_den,
                    )
            values = (
                train_alpha_num,
                train_alpha_den,
                train_market_num,
                train_market_den,
                valid_alpha_num,
                valid_alpha_den,
                valid_market_num,
                valid_market_den,
            )
            if world > 1:
                for value in values:
                    dist.all_reduce(value, op=dist.ReduceOp.SUM)
            if any((value <= 0).any() for value in values[1::2]):
                raise CourageStrictV2TrainingError("epoch contains empty head")
            train_alpha = float((train_alpha_num / train_alpha_den).mean())
            train_market_metric = float((train_market_num / train_market_den).mean())
            valid_alpha = float((valid_alpha_num / valid_alpha_den).mean())
            valid_market_metric = float((valid_market_num / valid_market_den).mean())
            compound = 0.5 * valid_market_metric + 0.5 * valid_alpha
            record = {
                "epoch": epoch,
                "train_alpha_equal_head_standardized_huber": train_alpha,
                "train_market_equal_head_standardized_huber": train_market_metric,
                "valid_alpha_equal_head_standardized_huber": valid_alpha,
                "valid_market_equal_head_standardized_huber": valid_market_metric,
                "valid_compound_huber": compound,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(record)
            improved = compound < best - 1e-4
            if improved:
                best = compound
                stale = 0
                unwrapped = (
                    model.module
                    if isinstance(model, DistributedDataParallel)
                    else model
                )
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in unwrapped.state_dict().items()
                }
            else:
                stale += 1
            if rank == 0:
                (self.output_dir / "training_history.json").write_text(
                    json.dumps(history, ensure_ascii=False, sort_keys=True, indent=2)
                    + "\n",
                    encoding="utf-8",
                )
                if improved:
                    torch.save(
                        {
                            "schema_version": "courage_strict_v2_two_layer_checkpoint_v1",
                            "epoch": epoch,
                            "valid_compound_huber": compound,
                            "valid_market_huber": valid_market_metric,
                            "valid_alpha_huber": valid_alpha,
                            "model_state": best_state,
                            "scalers": scalers,
                            "industry_vocab_size": vocab,
                            "parameter_count": network.parameter_count,
                            "checkpoint_metric_uses_rank_ic": False,
                            "may_read": False,
                            "june_read": False,
                        },
                        self.output_dir / "best.pt",
                    )
                print(json.dumps(record, sort_keys=True), flush=True)
            if epoch >= self.min_epochs and stale >= self.patience:
                break
        if world > 1:
            dist.barrier()
        return {
            "best_valid_compound_huber": best,
            "history": history,
            "checkpoint_sha256": _sha256(self.output_dir / "best.pt")
            if rank == 0
            else None,
        }


__all__ = [
    "CourageStrictV2Trainer",
    "CourageStrictV2TrainingError",
    "_UniqueCyclingMarketSampler",
]
