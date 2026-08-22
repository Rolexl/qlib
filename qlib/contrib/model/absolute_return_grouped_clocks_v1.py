"""Governed rolling Development training for the V1 grouped-clock experiment."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from qlib.contrib.data.absolute_return_direct_v1.dataset import (
    CourageStrictV1Dataset,
    CourageStrictV1TorchDataset,
    fit_train_scalers,
)
from qlib.contrib.model.absolute_return_direct_v1 import _forward, _move, _scheduler
from qlib.contrib.model.patchtst_absolute_return_grouped_clocks_v1 import (
    HORIZON_GROUPS_V1,
    PatchTSTCourageStrictGroupedClocksV1,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

ROLLING_ORIGINS_V1 = {
    "origin_2026_01": {
        "train": ("2025-07-01", "2026-01-05"),
        "valid": ("2026-01-05", "2026-02-02"),
    },
    "origin_2026_02": {
        "train": ("2025-07-01", "2026-02-02"),
        "valid": ("2026-02-02", "2026-03-02"),
    },
    "origin_2026_03": {
        "train": ("2025-07-01", "2026-03-02"),
        "valid": ("2026-03-02", "2026-04-01"),
    },
}
JOINT_WARMUP_STEPS_V1 = 1000
GROUP_CANDIDATE_STEPS_V1 = {
    "short": (250, 500, 1000, 1500, 2000, 3000),
    "mid": (250, 500, 750, 1000, 1500, 2000),
    "long": (250, 500, 750, 1000, 1500),
}
GROUP_SELECTION_TIE_RELATIVE_V1 = 0.001
SEED_V1 = 20260820


class CourageStrictGroupedClocksTrainingError(RuntimeError):
    """Raised when the bounded grouped-clock experiment drifts."""


@dataclass(frozen=True)
class RuntimeConfig:
    batch_size_per_rank: int = 256
    workers_per_rank: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    gradient_clip_norm: float = 1.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_torch(path: Path, value: Any) -> str:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    os.replace(temporary, path)
    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(digest + "\n")
    return digest


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _distributed() -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world != 8 or not torch.cuda.is_available() or torch.cuda.device_count() != 8:
        raise CourageStrictGroupedClocksTrainingError(
            "formal grouped-clock execution requires exactly 8 visible GPUs"
        )
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    return rank, world, local, torch.device("cuda", local)


def _loader(
    data,
    *,
    train: bool,
    rank: int,
    world: int,
    config: RuntimeConfig,
    seed: int,
) -> DataLoader:
    sampler = None
    selected = data
    if train:
        sampler = DistributedSampler(
            data,
            num_replicas=world,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=False,
        )
    else:
        selected = Subset(data, range(rank, len(data), world))
    return DataLoader(
        selected,
        batch_size=config.batch_size_per_rank,
        sampler=sampler,
        shuffle=False,
        num_workers=config.workers_per_rank,
        pin_memory=True,
        persistent_workers=config.workers_per_rank > 0,
        prefetch_factor=4 if config.workers_per_rank > 0 else None,
        drop_last=False,
    )


def _cycle_batches(loader: DataLoader) -> Iterator[dict[str, torch.Tensor]]:
    cycle = 0
    while True:
        cycle += 1
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(cycle)
        yield from loader


def _group_indices(group: str, *, device: torch.device) -> torch.Tensor:
    positions = [HORIZONS_V1.index(horizon) for horizon in HORIZON_GROUPS_V1[group]]
    return torch.tensor(positions, dtype=torch.long, device=device)


def _masked_huber(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    world: int,
) -> torch.Tensor:
    error = functional.huber_loss(
        prediction.float(), target.float(), delta=1.0, reduction="none"
    )
    numerator = (error * mask).sum(dim=0)
    denominator = mask.sum(dim=0, dtype=torch.float64)
    dist.all_reduce(denominator)
    if (denominator <= 0).any():
        raise CourageStrictGroupedClocksTrainingError("optimizer group has empty head")
    return (world * numerator / denominator.to(numerator.dtype)).mean()


def _inverse_predictions(
    prediction: torch.Tensor, scalers: dict[str, Any]
) -> torch.Tensor:
    median = torch.tensor(
        [scalers["targets"][str(h)]["median"] for h in HORIZONS_V1],
        dtype=torch.float32,
        device=prediction.device,
    )
    iqr = torch.tensor(
        [scalers["targets"][str(h)]["iqr"] for h in HORIZONS_V1],
        dtype=torch.float32,
        device=prediction.device,
    )
    return prediction.float() * iqr + median


def evaluate_raw_rmse(
    model: torch.nn.Module,
    loader: DataLoader,
    scalers: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    squared = torch.zeros(len(HORIZONS_V1), dtype=torch.float64, device=device)
    absolute = torch.zeros_like(squared)
    bias = torch.zeros_like(squared)
    denominator = torch.zeros_like(squared)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = _forward(model, batch)
            raw = _inverse_predictions(prediction, scalers)
            error = raw - batch["raw_targets"].float()
            mask = batch["target_mask"]
            squared += (error.square() * mask).sum(dim=0).double()
            absolute += (error.abs() * mask).sum(dim=0).double()
            bias += (error * mask).sum(dim=0).double()
            denominator += mask.sum(dim=0).double()
    for value in (squared, absolute, bias, denominator):
        dist.all_reduce(value)
    if (denominator <= 0).any():
        raise CourageStrictGroupedClocksTrainingError("validation has empty head")
    rmse = torch.sqrt(squared / denominator)
    result = {
        "by_horizon": {
            str(horizon): {
                "rmse": float(rmse[position]),
                "mae": float((absolute / denominator)[position]),
                "bias": float((bias / denominator)[position]),
                "rows": int(denominator[position]),
            }
            for position, horizon in enumerate(HORIZONS_V1)
        }
    }
    result["equal_head_raw_rmse"] = float(rmse.mean())
    result["by_group_raw_rmse"] = {
        group: float(rmse[[HORIZONS_V1.index(horizon) for horizon in horizons]].mean())
        for group, horizons in HORIZON_GROUPS_V1.items()
    }
    return result


def select_group_steps(
    histories: dict[str, list[dict[str, Any]]],
) -> dict[str, int]:
    """Select each clock by mean rolling-origin raw RMSE, tie to earlier step."""

    selected: dict[str, int] = {}
    for group, candidates in GROUP_CANDIDATE_STEPS_V1.items():
        scores: list[tuple[int, float]] = []
        for step in candidates:
            values = []
            for origin in ROLLING_ORIGINS_V1:
                matches = [
                    record
                    for record in histories[origin]
                    if int(record["group_step"]) == step
                ]
                if len(matches) != 1:
                    raise CourageStrictGroupedClocksTrainingError(
                        f"missing candidate metric: {origin}/{group}/{step}"
                    )
                values.append(float(matches[0]["metrics"]["by_group_raw_rmse"][group]))
            scores.append((step, float(np.mean(values))))
        best = min(score for _, score in scores)
        eligible = [
            step
            for step, score in scores
            if score <= best * (1.0 + GROUP_SELECTION_TIE_RELATIVE_V1)
        ]
        selected[group] = min(eligible)
    return selected


def _industry_vocab_size(provider_root: Path) -> int:
    value = json.loads(
        (provider_root / "industry_vocabulary.json").read_text(encoding="utf-8")
    )
    if not isinstance(value, dict) or value.get("UNKNOWN") != 0:
        raise CourageStrictGroupedClocksTrainingError("industry vocabulary drift")
    return len(value)


def _prepare_scalers(
    *, output: Path, dataset: CourageStrictV1Dataset, rank: int, world: int
) -> dict[str, Any]:
    path = output / "train_scalers.json"
    if rank == 0:
        raw = dataset.prepare("train", cache_capacity=8)
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("train_segment") != [raw.start, raw.end]:
                raise CourageStrictGroupedClocksTrainingError("scaler segment drift")
        else:
            value = fit_train_scalers(raw)
            _atomic_json(path, value)
    if world > 1:
        dist.barrier()
    return json.loads(path.read_text(encoding="utf-8"))


def _base_model(model: torch.nn.Module) -> PatchTSTCourageStrictGroupedClocksV1:
    unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
    if not isinstance(unwrapped, PatchTSTCourageStrictGroupedClocksV1):
        raise CourageStrictGroupedClocksTrainingError("model type drift")
    return unwrapped


def _save_group_candidate(
    model: torch.nn.Module,
    *,
    output: Path,
    group: str,
    step: int,
    metrics: dict[str, Any],
) -> str:
    return _atomic_torch(
        output / f"{group}-step-{step:06d}.pt",
        {
            "schema_version": "courage_strict_grouped_clock_candidate_v1",
            "group": group,
            "step": step,
            "metrics": metrics,
            "group_state": _base_model(model).group_state(group),
            "may_read": False,
            "june_read": False,
        },
    )


def train_origin(
    *,
    project_root: Path,
    origin: str,
    run_root: Path,
    runtime: RuntimeConfig,
) -> dict[str, Any] | None:
    rank, world, local, device = _distributed()
    _seed(SEED_V1 + rank)
    provider = project_root / "data/absolute_return_direct_v1/qlib_provider"
    split = ROLLING_ORIGINS_V1[origin]
    output = run_root / origin
    if rank == 0:
        if output.exists():
            raise CourageStrictGroupedClocksTrainingError(
                f"origin output exists: {output}"
            )
        output.mkdir(parents=True)
        (output / "candidates").mkdir()
    dist.barrier()
    dataset = CourageStrictV1Dataset(
        provider_root=provider,
        segments={"train": split["train"], "valid": split["valid"]},
    )
    scalers = _prepare_scalers(output=output, dataset=dataset, rank=rank, world=world)
    train_data = dataset.prepare("train", scalers=scalers, cache_capacity=8)
    valid_data = dataset.prepare("valid", scalers=scalers, cache_capacity=8)
    train_loader = _loader(
        train_data,
        train=True,
        rank=rank,
        world=world,
        config=runtime,
        seed=SEED_V1,
    )
    valid_loader = _loader(
        valid_data,
        train=False,
        rank=rank,
        world=world,
        config=runtime,
        seed=SEED_V1,
    )
    network = PatchTSTCourageStrictGroupedClocksV1(
        industry_vocab_size=_industry_vocab_size(provider)
    ).to(device)
    network.set_trainable_stage("joint")
    model: torch.nn.Module = DistributedDataParallel(
        network, device_ids=[local], output_device=local
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=runtime.learning_rate,
        weight_decay=runtime.weight_decay,
    )
    schedule = _scheduler(optimizer, total_steps=JOINT_WARMUP_STEPS_V1)
    batches = _cycle_batches(train_loader)
    started = time.time()
    for _ in range(JOINT_WARMUP_STEPS_V1):
        batch = _move(next(batches), device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = _forward(model, batch)
            loss = _masked_huber(
                prediction, batch["targets"], batch["target_mask"], world=world
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), runtime.gradient_clip_norm)
        optimizer.step()
        schedule.step()
    dist.barrier()
    if rank == 0:
        _atomic_torch(
            output / "joint_warmup.pt",
            {
                "schema_version": "courage_strict_grouped_joint_warmup_v1",
                "step": JOINT_WARMUP_STEPS_V1,
                "model_state": _base_model(model).state_dict(),
                "scalers": scalers,
                "industry_vocab_size": _base_model(model).encoder.industry_vocab_size,
                "may_read": False,
                "june_read": False,
            },
        )
    dist.barrier()

    # Re-wrap after freezing the shared encoder so DDP builds its reducer from
    # exactly the parameters used by the grouped-clock stage.
    del optimizer, schedule, model
    for parameter in network.encoder.parameters():
        parameter.requires_grad_(False)
    model = DistributedDataParallel(network, device_ids=[local], output_device=local)
    group_optimizers: dict[str, torch.optim.Optimizer] = {}
    group_schedulers: dict[str, torch.optim.lr_scheduler.LambdaLR] = {}
    maximum = max(max(value) for value in GROUP_CANDIDATE_STEPS_V1.values())
    for group, horizons in HORIZON_GROUPS_V1.items():
        parameters = list(_base_model(model).adapters[group].parameters())
        for horizon in horizons:
            parameters.extend(_base_model(model).heads[str(horizon)].parameters())
        group_optimizers[group] = torch.optim.AdamW(
            parameters,
            lr=runtime.learning_rate,
            weight_decay=runtime.weight_decay,
        )
        group_schedulers[group] = _scheduler(
            group_optimizers[group], total_steps=maximum
        )
    histories: list[dict[str, Any]] = []
    union_steps = sorted(
        {step for values in GROUP_CANDIDATE_STEPS_V1.values() for step in values}
    )
    for step in range(1, maximum + 1):
        batch = _move(next(batches), device)
        for optimizer_item in group_optimizers.values():
            optimizer_item.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = _forward(model, batch)
            losses = []
            for group in HORIZON_GROUPS_V1:
                indices = _group_indices(group, device=device)
                losses.append(
                    _masked_huber(
                        prediction.index_select(1, indices),
                        batch["targets"].index_select(1, indices),
                        batch["target_mask"].index_select(1, indices),
                        world=world,
                    )
                )
            loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            runtime.gradient_clip_norm,
        )
        for group in HORIZON_GROUPS_V1:
            group_optimizers[group].step()
            group_schedulers[group].step()
        if step in union_steps:
            dist.barrier()
            metrics = evaluate_raw_rmse(model, valid_loader, scalers, device=device)
            record = {"group_step": step, "metrics": metrics}
            histories.append(record)
            if rank == 0:
                candidate_shas = {}
                for group, candidates in GROUP_CANDIDATE_STEPS_V1.items():
                    if step in candidates:
                        candidate_shas[group] = _save_group_candidate(
                            model,
                            output=output / "candidates",
                            group=group,
                            step=step,
                            metrics=metrics,
                        )
                record["candidate_sha256"] = candidate_shas
                _atomic_json(output / "rolling_metrics.json", histories)
            model.train()
            dist.barrier()
    result = None
    if rank == 0:
        result = {
            "schema_version": "courage_strict_grouped_origin_manifest_v1",
            "origin": origin,
            "split": {key: list(value) for key, value in split.items()},
            "train_samples": len(train_data),
            "valid_samples": len(valid_data),
            "scaler_sha256": _sha256(output / "train_scalers.json"),
            "joint_warmup_steps": JOINT_WARMUP_STEPS_V1,
            "group_candidate_steps": {
                key: list(value) for key, value in GROUP_CANDIDATE_STEPS_V1.items()
            },
            "rolling_metrics": histories,
            "wall_seconds": time.time() - started,
            "may_read": False,
            "june_read": False,
            "refit_executed": False,
            "strategy_executed": False,
            "backtest_executed": False,
            "trading_executed": False,
        }
        _atomic_json(output / "_origin_manifest.json", result)
    dist.barrier()
    return result


def assemble_final_checkpoint(*, project_root: Path, run_root: Path) -> dict[str, Any]:
    histories = {
        origin: json.loads(
            (run_root / origin / "rolling_metrics.json").read_text(encoding="utf-8")
        )
        for origin in ROLLING_ORIGINS_V1
    }
    selected = select_group_steps(histories)
    final_origin = "origin_2026_03"
    warmup_path = run_root / final_origin / "joint_warmup.pt"
    warmup = torch.load(warmup_path, map_location="cpu", weights_only=False)
    model = PatchTSTCourageStrictGroupedClocksV1(
        industry_vocab_size=int(warmup["industry_vocab_size"])
    )
    model.load_state_dict(warmup["model_state"], strict=True)
    candidate_records = {}
    for group, step in selected.items():
        path = run_root / final_origin / "candidates" / f"{group}-step-{step:06d}.pt"
        candidate = torch.load(path, map_location="cpu", weights_only=False)
        if candidate.get("group") != group or int(candidate.get("step", -1)) != step:
            raise CourageStrictGroupedClocksTrainingError("candidate identity drift")
        model.load_group_state(group, candidate["group_state"])
        candidate_records[group] = {
            "step": step,
            "path": str(path.relative_to(project_root)),
            "sha256": _sha256(path),
        }
    scaler_path = run_root / final_origin / "train_scalers.json"
    payload = {
        "schema_version": "courage_strict_grouped_clocks_assembled_v1",
        "experiment_id": "absolute_return_grouped_clocks_v1_v1",
        "estimand": "direct_absolute_future_gross_return_vwap1",
        "market_residual_decomposition": False,
        "selected_group_steps": selected,
        "selection_rule": {
            "metric": "mean_across_three_rolling_origins_group_equal_head_raw_rmse",
            "tie_relative": GROUP_SELECTION_TIE_RELATIVE_V1,
            "tie_break": "earlier_step",
        },
        "model_state": model.state_dict(),
        "scalers": json.loads(scaler_path.read_text(encoding="utf-8")),
        "industry_vocab_size": warmup["industry_vocab_size"],
        "joint_warmup_path": str(warmup_path.relative_to(project_root)),
        "joint_warmup_sha256": _sha256(warmup_path),
        "candidate_records": candidate_records,
        "rolling_histories": histories,
        "may_read": False,
        "june_read": False,
        "refit_executed": False,
        "strategy_executed": False,
        "backtest_executed": False,
        "trading_executed": False,
        "remote_push_executed": False,
    }
    checkpoint_path = run_root / "assembled_model.pt"
    payload["checkpoint_sha256"] = _atomic_torch(checkpoint_path, payload)
    manifest = {
        "schema_version": "courage_strict_grouped_clocks_training_manifest_v1",
        "decision": "PASS_GROUPED_CLOCKS_TRAINING_COMPLETE_AWAIT_DEVELOPMENT_EVALUATION",
        "checkpoint_path": str(checkpoint_path.relative_to(project_root)),
        "checkpoint_sha256": payload["checkpoint_sha256"],
        "selected_group_steps": selected,
        "rolling_origins": ROLLING_ORIGINS_V1,
        "may_read": False,
        "june_read": False,
        "refit_executed": False,
        "strategy_executed": False,
        "backtest_executed": False,
        "trading_executed": False,
        "remote_push_executed": False,
    }
    _atomic_json(run_root / "_training_manifest.json", manifest)
    return manifest


def _auc(target_up: np.ndarray, score: np.ndarray) -> float:
    positive = int(target_up.sum())
    negative = int(len(target_up) - positive)
    if positive == 0 or negative == 0:
        return math.nan
    ranks = pd.Series(score).rank(method="average").to_numpy(dtype=np.float64)
    return float(
        (ranks[target_up].sum() - positive * (positive + 1) / 2) / (positive * negative)
    )


def enrich_metrics(
    *, metrics: dict[str, Any], raw: CourageStrictV1TorchDataset, predicted: np.ndarray
) -> dict[str, Any]:
    targets = np.empty_like(predicted, dtype=np.float64)
    masks = np.empty_like(predicted, dtype=bool)
    cursor = 0
    for position in np.unique(raw.symbol_positions):
        selected = raw.symbol_positions == position
        ends = raw.ends[selected]
        arrays = raw._arrays(int(position))
        count = len(ends)
        for head, horizon in enumerate(HORIZONS_V1):
            targets[cursor : cursor + count, head] = arrays[f"label_return_{horizon}"][
                ends
            ]
            masks[cursor : cursor + count, head] = (
                arrays[f"label_valid_{horizon}"][ends] > 0.5
            )
        cursor += count
    for head, horizon in enumerate(HORIZONS_V1):
        valid = masks[:, head]
        target = targets[valid, head]
        prediction = predicted[valid, head]
        active = target != 0
        item = metrics["by_horizon"][str(horizon)]
        zero_rmse = float(np.sqrt(np.square(target).mean()))
        centered = prediction - prediction.mean()
        variance = float(np.square(centered).sum())
        slope = (
            float((centered * (target - target.mean())).sum() / variance)
            if variance
            else 0.0
        )
        item.update(
            {
                "zero_rmse": zero_rmse,
                "zero_rmse_skill": 1.0 - item["rmse"] / zero_rmse,
                "direction_auc": _auc(target[active] > 0, prediction[active]),
                "prediction_mean": float(prediction.mean()),
                "prediction_std": float(prediction.std(ddof=0)),
                "target_mean": float(target.mean()),
                "target_std": float(target.std(ddof=0)),
                "calibration_slope_target_on_prediction": slope,
                "calibration_intercept_target_on_prediction": float(
                    target.mean() - slope * prediction.mean()
                ),
            }
        )
    items = [metrics["by_horizon"][str(h)] for h in HORIZONS_V1]
    metrics["summary"] = {
        "equal_head_raw_rmse": float(np.mean([item["rmse"] for item in items])),
        "equal_head_zero_rmse_skill": float(
            np.mean([item["zero_rmse_skill"] for item in items])
        ),
        "equal_head_direction_accuracy": float(
            np.mean([item["direction"]["accuracy"] for item in items])
        ),
        "equal_head_balanced_accuracy": float(
            np.mean([item["direction"]["balanced_accuracy"] for item in items])
        ),
        "equal_head_mcc": float(np.mean([item["direction"]["mcc"] for item in items])),
        "equal_head_auc": float(np.mean([item["direction_auc"] for item in items])),
        "equal_head_pearson": float(np.mean([item["pearson"] for item in items])),
        "equal_head_rank_ic": float(np.mean([item["rank_ic_mean"] for item in items])),
        "equal_head_top_bottom_spread": float(
            np.mean([item["top_bottom_spread_mean"] for item in items])
        ),
    }
    return metrics


__all__ = [
    "GROUP_CANDIDATE_STEPS_V1",
    "GROUP_SELECTION_TIE_RELATIVE_V1",
    "JOINT_WARMUP_STEPS_V1",
    "ROLLING_ORIGINS_V1",
    "CourageStrictGroupedClocksTrainingError",
    "RuntimeConfig",
    "assemble_final_checkpoint",
    "enrich_metrics",
    "evaluate_raw_rmse",
    "select_group_steps",
    "train_origin",
]
