"""Bounded step-granular diagnostic for the frozen Courage Strict V1 model.

This module deliberately imports the accepted V1 data/model implementation
instead of changing it.  It may read only the frozen Train and March Valid
segments and it stops after two diagnostic epochs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from qlib.contrib.data.absolute_return_direct_v1.dataset import CourageStrictV1Dataset
from qlib.contrib.model.absolute_return_direct_v1 import (
    CourageStrictV1TrainingError,
    _equal_head_loss,
    _forward,
    _move,
    _scheduler,
    _seed_everything,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import (
    HORIZONS_V1,
    PatchTSTCourageStrictV1,
)


class CourageStrictV1StepCurveError(RuntimeError):
    """Raised when the bounded V1 step-curve contract is violated."""


_TRAIN = ("2025-07-01", "2026-03-02")
_VALID = ("2026-03-02", "2026-04-01")
_FORBIDDEN_DATE = "2026-04-01"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_torch(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


@dataclass(frozen=True)
class StepCurveConfig:
    """Validated immutable inputs for the bounded diagnostic."""

    project_root: Path
    provider_root: Path
    output_root: Path
    scaler_path: Path
    batch_size_per_rank: int
    workers_per_rank: int
    world_size: int
    diagnostic_epochs: int
    scheduler_reference_epochs: int
    log_interval_steps: int
    fixed_validation_steps: tuple[int, ...]
    expected_sha256: dict[str, str]
    source: dict[str, Any]


def load_step_curve_config(path: str | Path) -> StepCurveConfig:
    """Load and fail closed on any scope or identity drift."""

    config_path = Path(path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != "courage_strict_v1_step_curve_config_v1":
        raise CourageStrictV1StepCurveError("step-curve config schema drift")
    if raw.get("purpose") != "DIAGNOSTIC_ONLY_LOCATE_WITHIN_EPOCH_OVERFIT":
        raise CourageStrictV1StepCurveError("step-curve purpose drift")
    scope = raw.get("scope", {})
    if tuple(scope.get("train", ())) != _TRAIN:
        raise CourageStrictV1StepCurveError("Train segment drift")
    if tuple(scope.get("valid", ())) != _VALID:
        raise CourageStrictV1StepCurveError("Valid segment drift")
    if scope.get("read_before_exclusive") != _FORBIDDEN_DATE:
        raise CourageStrictV1StepCurveError("bounded read cutoff drift")
    for forbidden in (
        "april_read_authorized",
        "may_read_authorized",
        "june_read_authorized",
        "model_promotion_authorized",
        "refit_authorized",
        "strategy_authorized",
        "backtest_authorized",
        "trading_authorized",
        "remote_push_authorized",
    ):
        if raw.get("authority", {}).get(forbidden) is not False:
            raise CourageStrictV1StepCurveError(
                f"forbidden authority drift: {forbidden}"
            )
    permitted = {
        "train_read_authorized",
        "march_valid_read_authorized",
        "diagnostic_training_authorized",
        "diagnostic_checkpoint_write_authorized",
    }
    authority = raw.get("authority", {})
    if any(
        value is not True for key, value in authority.items() if key in permitted
    ) or set(permitted) - set(authority):
        raise CourageStrictV1StepCurveError("required diagnostic authority drift")
    training = raw.get("training", {})
    expected_training = {
        "batch_size_per_rank": 256,
        "world_size": 8,
        "diagnostic_epochs": 2,
        "scheduler_reference_epochs": 6,
        "learning_rate": 0.0003,
        "weight_decay": 0.01,
        "seed": 20260818,
        "huber_delta": 1.0,
        "gradient_clip_norm": 1.0,
        "precision": "BF16",
    }
    if any(training.get(key) != value for key, value in expected_training.items()):
        raise CourageStrictV1StepCurveError("frozen V1 training parameter drift")
    steps = tuple(
        int(value) for value in raw.get("validation", {}).get("fixed_steps", ())
    )
    if steps != (100, 250, 500, 1000, 1500, 2000, 3000, 4416, 6000, 8832):
        raise CourageStrictV1StepCurveError("fixed validation steps drift")
    roots = raw.get("roots", {})
    project_root = Path(roots.get("project_root", "")).resolve()
    if project_root != config_path.parents[2]:
        raise CourageStrictV1StepCurveError("project root drift")
    expected_sha = raw.get("frozen_v1_identity", {})
    required_sha = {
        "provider_catalog_sha256",
        "dataset_module_sha256",
        "model_wrapper_sha256",
        "patchtst_module_sha256",
        "train_scaler_sha256",
    }
    if set(expected_sha) != required_sha:
        raise CourageStrictV1StepCurveError("frozen identity key set drift")
    return StepCurveConfig(
        project_root=project_root,
        provider_root=(project_root / roots["provider_root"]).resolve(),
        output_root=(project_root / roots["output_root"]).resolve(),
        scaler_path=(project_root / roots["scaler_path"]).resolve(),
        batch_size_per_rank=int(training["batch_size_per_rank"]),
        workers_per_rank=int(training["workers_per_rank"]),
        world_size=int(training["world_size"]),
        diagnostic_epochs=int(training["diagnostic_epochs"]),
        scheduler_reference_epochs=int(training["scheduler_reference_epochs"]),
        log_interval_steps=int(raw["logging"]["train_window_steps"]),
        fixed_validation_steps=steps,
        expected_sha256=dict(expected_sha),
        source=raw,
    )


def validate_frozen_v1_identity(config: StepCurveConfig) -> dict[str, str]:
    """Verify all accepted V1 bytes consumed by this diagnostic."""

    paths = {
        "provider_catalog_sha256": config.provider_root
        / "_courage_strict_v1_qlib_catalog.json",
        "dataset_module_sha256": config.project_root
        / "qlib/contrib/data/absolute_return_direct_v1/dataset.py",
        "model_wrapper_sha256": config.project_root
        / "qlib/contrib/model/absolute_return_direct_v1.py",
        "patchtst_module_sha256": config.project_root
        / "qlib/contrib/model/patchtst_absolute_return_direct_v1.py",
        "train_scaler_sha256": config.scaler_path,
    }
    observed = {}
    for name, path in paths.items():
        if not path.is_file() or path.is_symlink():
            raise CourageStrictV1StepCurveError(f"frozen V1 input absent: {path}")
        observed[name] = _sha256_file(path)
        if observed[name] != config.expected_sha256[name]:
            raise CourageStrictV1StepCurveError(f"frozen V1 identity drift: {name}")
    return observed


def resolve_validation_steps(
    configured: tuple[int, ...], *, steps_per_epoch: int, diagnostic_epochs: int
) -> tuple[int, ...]:
    """Bind symbolic epoch boundaries to the pre-registered numeric gates."""

    total = steps_per_epoch * diagnostic_epochs
    if steps_per_epoch != 4416 or total != 8832:
        raise CourageStrictV1StepCurveError(
            f"sample/loader geometry drift: {steps_per_epoch=} {total=}"
        )
    if configured[-1] != total or steps_per_epoch not in configured:
        raise CourageStrictV1StepCurveError("epoch boundary gate drift")
    if any(left >= right for left, right in zip(configured, configured[1:])):
        raise CourageStrictV1StepCurveError("validation steps are not increasing")
    return configured


def _distributed() -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return rank, world_size, local_rank


def _loader(
    data: Any,
    *,
    train: bool,
    rank: int,
    world_size: int,
    batch_size: int,
    workers: int,
    seed: int,
) -> DataLoader:
    sampler = None
    selected = data
    if world_size > 1:
        if train:
            sampler = DistributedSampler(
                data,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=seed,
                drop_last=False,
            )
        else:
            selected = Subset(data, range(rank, len(data), world_size))
    return DataLoader(
        selected,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=train and sampler is None,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        drop_last=False,
    )


def _reduce_metric(
    numerator: torch.Tensor, denominator: torch.Tensor, *, world_size: int
) -> tuple[list[float], float]:
    numerator = numerator.clone()
    denominator = denominator.clone()
    if world_size > 1:
        dist.all_reduce(numerator, op=dist.ReduceOp.SUM)
        dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
    if (denominator <= 0).any():
        raise CourageStrictV1StepCurveError("metric contains an empty horizon")
    per_head = (numerator / denominator).cpu().tolist()
    return [float(value) for value in per_head], float(sum(per_head) / len(per_head))


@torch.no_grad()
def evaluate_full_valid(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    world_size: int,
) -> tuple[list[float], float, list[int]]:
    """Evaluate the complete frozen March Valid population in FP64 accumulation."""

    was_training = model.training
    model.eval()
    numerator = torch.zeros(len(HORIZONS_V1), dtype=torch.float64, device=device)
    denominator = torch.zeros_like(numerator)
    for batch in loader:
        batch = _move(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            prediction = _forward(model, batch)
        errors = functional.huber_loss(
            prediction.float(), batch["targets"].float(), delta=1.0, reduction="none"
        )
        numerator += (errors * batch["target_mask"]).sum(dim=0).double()
        denominator += batch["target_mask"].sum(dim=0).double()
    per_head, equal_head = _reduce_metric(numerator, denominator, world_size=world_size)
    counts = denominator.clone()
    if world_size > 1:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()
    return per_head, equal_head, [int(value) for value in counts.cpu().tolist()]


def _checkpoint_payload(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LRScheduler,
    scalers: dict[str, Any],
    global_step: int,
    epoch: int,
    valid_metric: float,
    config_sha256: str,
    identity: dict[str, str],
) -> dict[str, Any]:
    unwrapped = model.module if isinstance(model, DistributedDataParallel) else model
    state = {
        key: value.detach().cpu().clone()
        for key, value in unwrapped.state_dict().items()
    }
    return {
        "schema_version": "courage_strict_v1_step_curve_checkpoint_v1",
        "diagnostic_only": True,
        "global_step": global_step,
        "epoch": epoch,
        "valid_equal_head_standardized_huber": valid_metric,
        "model_state": state,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": schedule.state_dict(),
        "scalers": scalers,
        "config_sha256": config_sha256,
        "frozen_v1_identity": identity,
    }


def _render_report(manifest: dict[str, Any]) -> str:
    records = manifest["validation_records"]
    best = min(records, key=lambda item: item["valid_equal_head_standardized_huber"])
    rows = [
        "# Courage Strict V1 epoch 内过拟合定位报告",
        "",
        "> 这是冻结 V1 的独立诊断，不是新正式模型；未读取 April/May/June。",
        "",
        "## 结论",
        "",
        (
            f"- 最低完整 March Valid Huber 出现在 step **{best['global_step']}**："
            f"`{best['valid_equal_head_standardized_huber']:.9f}`。"
        ),
        (
            f"- epoch 1 结束 step：`{manifest['runtime']['steps_per_epoch']}`；"
            f"epoch 2 结束 step：`{manifest['runtime']['total_steps_executed']}`。"
        ),
        (
            "- 是否在 epoch 1 内已经转差，应看下表最低点之后的连续 Valid 变化；"
            "Train loss 只用于解释，不用于选模型。"
        ),
        "",
        "## Step 曲线",
        "",
        "| step | epoch | Train累计Huber | Valid Huber | LR | checkpoint |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for item in records:
        rows.append(
            f"| {item['global_step']} | {item['epoch']} | "
            f"{item['train_cumulative_equal_head_standardized_huber']:.9f} | "
            f"{item['valid_equal_head_standardized_huber']:.9f} | "
            f"{item['learning_rate']:.10f} | `{item['checkpoint_sha256'][:12]}…` |"
        )
    rows += [
        "",
        "## 边界",
        "",
        "- 数据：Train `[2025-07-01, 2026-03-02)`；Valid `[2026-03-02, 2026-04-01)`。",
        "- 结构、特征、Label、Huber、AdamW、seed、batch 与冻结 V1 一致。",
        "- scheduler 仍按原 6 epoch 总步数计算，仅实际执行前 2 epoch。",
        "- 该结果只能定位训练动力学，不授权 April replay、模型晋升或任何交易用途。",
        "",
    ]
    return "\n".join(rows)


def run_step_curve(config_path: str | Path) -> dict[str, Any] | None:
    """Execute the bounded eight-GPU diagnostic under ``torchrun``."""

    config_path = Path(config_path).resolve()
    config = load_step_curve_config(config_path)
    identity = validate_frozen_v1_identity(config)
    rank, world_size, local_rank = _distributed()
    if world_size != config.world_size:
        raise CourageStrictV1StepCurveError(
            f"formal diagnostic requires {config.world_size} ranks, got {world_size}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != world_size:
        raise CourageStrictV1StepCurveError(
            "formal diagnostic requires exact 8-GPU visibility"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    _seed_everything(int(config.source["training"]["seed"]) + rank)
    if rank == 0:
        if config.output_root.exists():
            raise CourageStrictV1StepCurveError(
                f"diagnostic output already exists: {config.output_root}"
            )
        config.output_root.mkdir(parents=True)
        (config.output_root / "checkpoints").mkdir()
    dist.barrier()

    scalers = json.loads(config.scaler_path.read_text(encoding="utf-8"))
    dataset = CourageStrictV1Dataset(
        provider_root=config.provider_root,
        segments={"train": _TRAIN, "valid": _VALID},
    )
    train_data = dataset.prepare("train", scalers=scalers, cache_capacity=8)
    valid_data = dataset.prepare("valid", scalers=scalers, cache_capacity=8)
    train_loader = _loader(
        train_data,
        train=True,
        rank=rank,
        world_size=world_size,
        batch_size=config.batch_size_per_rank,
        workers=config.workers_per_rank,
        seed=int(config.source["training"]["seed"]),
    )
    valid_loader = _loader(
        valid_data,
        train=False,
        rank=rank,
        world_size=world_size,
        batch_size=config.batch_size_per_rank,
        workers=config.workers_per_rank,
        seed=int(config.source["training"]["seed"]),
    )
    validation_steps = resolve_validation_steps(
        config.fixed_validation_steps,
        steps_per_epoch=len(train_loader),
        diagnostic_epochs=config.diagnostic_epochs,
    )
    vocabulary = json.loads(
        (config.provider_root / "industry_vocabulary.json").read_text(encoding="utf-8")
    )
    if not isinstance(vocabulary, dict) or vocabulary.get("UNKNOWN") != 0:
        raise CourageStrictV1StepCurveError("industry vocabulary drift")
    network = PatchTSTCourageStrictV1(industry_vocab_size=len(vocabulary)).to(device)
    model: torch.nn.Module = DistributedDataParallel(
        network, device_ids=[local_rank], output_device=local_rank
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.source["training"]["learning_rate"]),
        weight_decay=float(config.source["training"]["weight_decay"]),
    )
    schedule = _scheduler(
        optimizer,
        total_steps=config.scheduler_reference_epochs * len(train_loader),
    )
    config_sha = _sha256_file(config_path)
    validation_records: list[dict[str, Any]] = []
    train_windows: list[dict[str, Any]] = []
    cumulative_num = torch.zeros(len(HORIZONS_V1), dtype=torch.float64, device=device)
    cumulative_den = torch.zeros_like(cumulative_num)
    window_num = torch.zeros_like(cumulative_num)
    window_den = torch.zeros_like(cumulative_num)
    window_grad_sum = torch.zeros(1, dtype=torch.float64, device=device)
    window_grad_max = torch.zeros(1, dtype=torch.float64, device=device)
    window_grad_count = torch.zeros(1, dtype=torch.float64, device=device)
    window_samples = torch.zeros(1, dtype=torch.float64, device=device)
    global_step = 0
    window_start_step = 1
    window_start_time = time.perf_counter()
    started = time.time()
    best_metric = math.inf
    for epoch in range(1, config.diagnostic_epochs + 1):
        if not isinstance(train_loader.sampler, DistributedSampler):
            raise CourageStrictV1StepCurveError(
                "formal train sampler is not distributed"
            )
        train_loader.sampler.set_epoch(epoch)
        model.train()
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = _forward(model, batch)
                loss = _equal_head_loss(
                    prediction,
                    batch["targets"],
                    batch["target_mask"],
                    world_size=world_size,
                )
            if not torch.isfinite(loss):
                raise CourageStrictV1TrainingError("non-finite diagnostic loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            global_step += 1
            with torch.no_grad():
                errors = functional.huber_loss(
                    prediction.float(),
                    batch["targets"].float(),
                    delta=1.0,
                    reduction="none",
                )
                numerator = (errors * batch["target_mask"]).sum(dim=0).double()
                denominator = batch["target_mask"].sum(dim=0).double()
                cumulative_num += numerator
                cumulative_den += denominator
                window_num += numerator
                window_den += denominator
                window_grad_sum += grad_norm.double()
                window_grad_max.copy_(
                    torch.maximum(window_grad_max, grad_norm.double().reshape(1))
                )
                window_grad_count += 1
                window_samples += batch["targets"].shape[0]

            if global_step % config.log_interval_steps == 0:
                per_head, equal_head = _reduce_metric(
                    window_num, window_den, world_size=world_size
                )
                grad_sum = window_grad_sum.clone()
                grad_max = window_grad_max.clone()
                grad_count = window_grad_count.clone()
                samples = window_samples.clone()
                elapsed = torch.tensor(
                    [time.perf_counter() - window_start_time],
                    dtype=torch.float64,
                    device=device,
                )
                for value, operation in (
                    (grad_sum, dist.ReduceOp.SUM),
                    (grad_max, dist.ReduceOp.MAX),
                    (grad_count, dist.ReduceOp.SUM),
                    (samples, dist.ReduceOp.SUM),
                    (elapsed, dist.ReduceOp.MAX),
                ):
                    dist.all_reduce(value, op=operation)
                if rank == 0:
                    train_windows.append(
                        {
                            "start_step": window_start_step,
                            "end_step": global_step,
                            "epoch": epoch,
                            "per_head_standardized_huber": dict(
                                zip(map(str, HORIZONS_V1), per_head, strict=True)
                            ),
                            "equal_head_standardized_huber": equal_head,
                            "learning_rate": float(optimizer.param_groups[0]["lr"]),
                            "gradient_norm_mean_pre_clip": float(
                                (grad_sum / grad_count).item()
                            ),
                            "gradient_norm_max_pre_clip": float(grad_max.item()),
                            "samples_per_second": float((samples / elapsed).item()),
                        }
                    )
                    _atomic_json(
                        config.output_root / "train_step_windows.json", train_windows
                    )
                window_num.zero_()
                window_den.zero_()
                window_grad_sum.zero_()
                window_grad_max.zero_()
                window_grad_count.zero_()
                window_samples.zero_()
                window_start_step = global_step + 1
                window_start_time = time.perf_counter()

            if global_step in validation_steps:
                dist.barrier()
                valid_per_head, valid_metric, valid_counts = evaluate_full_valid(
                    model,
                    valid_loader,
                    device=device,
                    world_size=world_size,
                )
                train_per_head, train_metric = _reduce_metric(
                    cumulative_num, cumulative_den, world_size=world_size
                )
                dist.barrier()
                if rank == 0:
                    checkpoint_path = (
                        config.output_root
                        / "checkpoints"
                        / f"step-{global_step:09d}.pt"
                    )
                    payload = _checkpoint_payload(
                        model=model,
                        optimizer=optimizer,
                        schedule=schedule,
                        scalers=scalers,
                        global_step=global_step,
                        epoch=epoch,
                        valid_metric=valid_metric,
                        config_sha256=config_sha,
                        identity=identity,
                    )
                    _atomic_torch(checkpoint_path, payload)
                    checkpoint_sha = _sha256_file(checkpoint_path)
                    record = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "train_cumulative_per_head_standardized_huber": dict(
                            zip(map(str, HORIZONS_V1), train_per_head, strict=True)
                        ),
                        "train_cumulative_equal_head_standardized_huber": train_metric,
                        "valid_per_head_standardized_huber": dict(
                            zip(map(str, HORIZONS_V1), valid_per_head, strict=True)
                        ),
                        "valid_equal_head_standardized_huber": valid_metric,
                        "valid_counts": dict(
                            zip(map(str, HORIZONS_V1), valid_counts, strict=True)
                        ),
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                        "checkpoint_path": str(
                            checkpoint_path.relative_to(config.project_root)
                        ),
                        "checkpoint_sha256": checkpoint_sha,
                    }
                    validation_records.append(record)
                    _atomic_json(
                        config.output_root / "validation_step_curve.json",
                        validation_records,
                    )
                    if valid_metric < best_metric:
                        best_metric = valid_metric
                        _atomic_torch(
                            config.output_root / "best_diagnostic.pt", payload
                        )
                best_tensor = torch.tensor(
                    [best_metric if rank == 0 else math.inf],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(best_tensor, op=dist.ReduceOp.MIN)
                best_metric = float(best_tensor.item())
                model.train()
                dist.barrier()

    if global_step != validation_steps[-1]:
        raise CourageStrictV1StepCurveError(
            "diagnostic did not reach exact terminal step"
        )
    dist.barrier()
    result: dict[str, Any] | None = None
    if rank == 0:
        manifest = {
            "schema_version": "courage_strict_v1_step_curve_manifest_v1",
            "decision": "PASS_BOUNDED_V1_STEP_CURVE_DIAGNOSTIC",
            "diagnostic_only": True,
            "frozen_v1_unchanged": True,
            "config_path": str(config_path.relative_to(config.project_root)),
            "config_sha256": config_sha,
            "frozen_v1_identity": identity,
            "segments": {
                "train": list(_TRAIN),
                "valid": list(_VALID),
                "read_before_exclusive": _FORBIDDEN_DATE,
            },
            "runtime": {
                "world_size": world_size,
                "batch_size_per_rank": config.batch_size_per_rank,
                "global_batch_size": world_size * config.batch_size_per_rank,
                "workers_per_rank": config.workers_per_rank,
                "steps_per_epoch": len(train_loader),
                "diagnostic_epochs": config.diagnostic_epochs,
                "scheduler_reference_epochs": config.scheduler_reference_epochs,
                "total_steps_executed": global_step,
                "wall_seconds": time.time() - started,
                "gpu_names": [
                    torch.cuda.get_device_name(index) for index in range(world_size)
                ],
            },
            "validation_steps": list(validation_steps),
            "validation_records": validation_records,
            "train_window_records": len(train_windows),
            "best_global_step": min(
                validation_records,
                key=lambda item: item["valid_equal_head_standardized_huber"],
            )["global_step"],
            "best_valid_equal_head_standardized_huber": best_metric,
            "authority": {
                "april_read_executed": False,
                "may_read_executed": False,
                "june_read_executed": False,
                "model_promotion_executed": False,
                "refit_executed": False,
                "strategy_executed": False,
                "backtest_executed": False,
                "trading_executed": False,
                "remote_push_executed": False,
            },
        }
        _atomic_json(config.output_root / "_step_curve_manifest.json", manifest)
        report = _render_report(manifest)
        (config.output_root / "STEP_CURVE_REPORT.md").write_text(
            report, encoding="utf-8"
        )
        result = manifest
    dist.barrier()
    return result


__all__ = [
    "CourageStrictV1StepCurveError",
    "StepCurveConfig",
    "evaluate_full_valid",
    "load_step_curve_config",
    "resolve_validation_steps",
    "run_step_curve",
    "validate_frozen_v1_identity",
]
