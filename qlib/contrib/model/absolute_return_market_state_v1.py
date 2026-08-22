"""Eight-GPU rolling-origin trainer for the causal market-return gate."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler, Subset

from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
)
from qlib.contrib.data.absolute_return_market_state_v1 import (
    ORIGINS_V1,
    baseline_predictions_v1,
    fit_market_scalers_v1,
    make_origin_dataset,
)
from qlib.contrib.model.patchtst_absolute_return_market_state_v1 import (
    AbsoluteReturnMarketStateModelV1,
)


VALIDATION_STEPS_V1 = (5, 10, 15, 30, 60, 120)
SEED_V1 = 20260822


class AbsoluteReturnMarketStateTrainingError(RuntimeError):
    """Raised when a formal market-state run violates its frozen contract."""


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


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_checkpoint(path: Path, value: dict[str, Any]) -> str:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    os.replace(temporary, path)
    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(digest + "\n")
    return digest


class ExactPermutationSampler(Sampler[int]):
    """One global permutation split exactly across ranks without padding."""

    def __init__(self, population: int, *, rank: int, world: int, seed: int, cycle: int):
        permutation = np.random.default_rng(seed + 104729 * cycle).permutation(population)
        self.indices = permutation[rank::world].astype(np.int64)

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices.tolist())

    def __len__(self) -> int:
        return len(self.indices)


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


def _distributed() -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world != 8:
        raise AbsoluteReturnMarketStateTrainingError("formal run requires exactly 8 ranks")
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local)
    return rank, world, local, torch.device("cuda", local)


def _scheduler(optimizer: torch.optim.Optimizer, total_steps: int):
    warmup = max(1, int(total_steps * 0.05))

    def factor(step: int) -> float:
        if step < warmup:
            return max((step + 1) / warmup, 1e-8)
        progress = min(max((step - warmup) / max(total_steps - warmup, 1), 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    world: int,
) -> torch.Tensor:
    error = functional.huber_loss(prediction.float(), target.float(), delta=1.0, reduction="none")
    numerator = (error * mask).sum(dim=0)
    denominator = mask.sum(dim=0, dtype=torch.float64)
    dist.all_reduce(denominator)
    active = denominator > 0
    if not active.any():
        raise AbsoluteReturnMarketStateTrainingError("optimizer step has no active target")
    return (world * numerator[active] / denominator[active].to(numerator.dtype)).mean()


def _valid_loss(
    model: torch.nn.Module,
    data,
    device: torch.device,
    *,
    rank: int,
    world: int,
) -> dict[str, Any]:
    subset = Subset(data, range(rank, len(data), world))
    loader = _loader(subset, batch_size=256, workers=4)
    numerator = torch.zeros(len(HORIZONS_V2), dtype=torch.float64, device=device)
    denominator = torch.zeros_like(numerator)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(batch)
            error = functional.huber_loss(
                prediction.float(), batch["market_targets"].float(), delta=1.0, reduction="none"
            )
            numerator += (error * batch["market_target_mask"]).sum(dim=0).double()
            denominator += batch["market_target_mask"].sum(dim=0).double()
    dist.all_reduce(numerator)
    dist.all_reduce(denominator)
    if (denominator <= 0).any():
        raise AbsoluteReturnMarketStateTrainingError("Valid has an empty head")
    values = numerator / denominator
    return {
        "equal_head_standardized_huber": float(values.mean()),
        "by_horizon": {str(h): float(values[p]) for p, h in enumerate(HORIZONS_V2)},
    }


def _predict(model: AbsoluteReturnMarketStateModelV1, data, scalers: dict[str, Any], device):
    loader = _loader(data, batch_size=256, workers=4)
    predictions, targets, masks, ends = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            on_device = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scaled = model(on_device).float().cpu().numpy()
            raw = scaled.copy()
            for position, horizon in enumerate(HORIZONS_V2):
                stats = scalers["market_targets"][str(horizon)]
                raw[:, position] = raw[:, position] * float(stats["iqr"]) + float(stats["median"])
            predictions.append(raw)
            targets.append(batch["raw_market_targets"].numpy())
            masks.append(batch["market_target_mask"].numpy())
            ends.append(batch["calendar_index"].numpy())
    return tuple(np.concatenate(part) for part in (predictions, targets, masks, ends))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
        start = stop
    return ranks


def _metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - target
    rmse = float(np.sqrt(np.mean(error * error)))
    mae = float(np.mean(np.abs(error)))
    bias = float(np.mean(error))
    pred_up, true_up = prediction > 0, target > 0
    tp = int(np.sum(pred_up & true_up))
    tn = int(np.sum(~pred_up & ~true_up))
    fp = int(np.sum(pred_up & ~true_up))
    fn = int(np.sum(~pred_up & true_up))
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    bacc = 0.5 * (tpr + tnr)
    mcc_den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    mcc = (tp * tn - fp * fn) / mcc_den
    positives = int(true_up.sum())
    negatives = len(true_up) - positives
    ranks = _average_ranks(prediction)
    auc = (
        float((ranks[true_up].sum() - positives * (positives + 1) / 2) / (positives * negatives))
        if positives and negatives
        else float("nan")
    )
    pearson = (
        float(np.corrcoef(target, prediction)[0, 1])
        if np.std(target) > 0 and np.std(prediction) > 0
        else float("nan")
    )
    return {
        "rows": int(len(target)),
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "acc": float(np.mean(pred_up == true_up)),
        "balanced_acc": float(bacc),
        "mcc": float(mcc),
        "auc": auc,
        "pearson": pearson,
        "prediction_mean": float(np.mean(prediction)),
        "prediction_std": float(np.std(prediction)),
        "target_mean": float(np.mean(target)),
        "target_std": float(np.std(target)),
        "prediction_up_rate": float(np.mean(pred_up)),
        "target_up_rate": float(np.mean(true_up)),
    }


def _bootstrap_daily_skill(
    frame: pd.DataFrame, *, baseline: str, seed: int, draws: int = 5000
) -> dict[str, float]:
    by_day = []
    for _, day in frame.groupby("date", sort=True):
        model_error = np.square(day["prediction"] - day["target"]).mean()
        base_error = np.square(day[baseline] - day["target"]).mean()
        by_day.append(float(base_error - model_error))
    values = np.asarray(by_day, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "days": int(len(values)),
        "mean_mse_improvement": float(values.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "draws": int(draws),
    }


def evaluate_origin(
    *,
    root: Path,
    origin: str,
    output: Path,
    checkpoint: Path,
    device: torch.device,
) -> dict[str, Any]:
    dataset = make_origin_dataset(root, origin)
    scalers = json.loads((output / "train_scalers.json").read_text())
    raw_train = dataset.prepare_market("train")
    raw_valid = dataset.prepare_market("valid")
    valid = dataset.prepare_market("valid", scalers=scalers)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = AbsoluteReturnMarketStateModelV1().to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    prediction, target, mask, ends = _predict(model, valid, scalers, device)
    baselines, ridge = baseline_predictions_v1(raw_train, raw_valid, scalers)
    calendar = raw_valid.calendar[ends]
    long_rows: list[pd.DataFrame] = []
    summary: dict[str, Any] = {"by_horizon": {}}
    no_info_names = ("zero", "train_mean", "train_median")
    positive_no_info = positive_ridge = 0
    skills_no_info, skills_ridge = [], []
    core_positive = True
    for position, horizon in enumerate(HORIZONS_V2):
        usable = mask[:, position].astype(bool)
        y = target[usable, position].astype(np.float64)
        pred = prediction[usable, position].astype(np.float64)
        model_metrics = _metrics(y, pred)
        baseline_metrics = {
            name: _metrics(y, values[usable, position].astype(np.float64))
            for name, values in baselines.items()
        }
        best_no_info = min(no_info_names, key=lambda name: baseline_metrics[name]["rmse"])
        no_info_rmse = baseline_metrics[best_no_info]["rmse"]
        ridge_rmse = baseline_metrics["ridge_terminal"]["rmse"]
        skill_no_info = 1.0 - model_metrics["rmse"] / no_info_rmse
        skill_ridge = 1.0 - model_metrics["rmse"] / ridge_rmse
        positive_no_info += skill_no_info > 0
        positive_ridge += skill_ridge > 0
        skills_no_info.append(skill_no_info)
        skills_ridge.append(skill_ridge)
        if horizon in (120, 240, 480):
            core_positive &= bool(model_metrics["pearson"] > 0)
        horizon_frame = pd.DataFrame(
            {
                "timestamp": calendar[usable],
                "date": calendar[usable].date,
                "horizon": horizon,
                "target": y,
                "prediction": pred,
                **{name: values[usable, position] for name, values in baselines.items()},
            }
        )
        long_rows.append(horizon_frame)
        summary["by_horizon"][str(horizon)] = {
            "model": model_metrics,
            "baselines": baseline_metrics,
            "best_no_information_baseline": best_no_info,
            "rmse_skill_vs_best_no_information": float(skill_no_info),
            "rmse_skill_vs_ridge": float(skill_ridge),
            "daily_bootstrap_vs_best_no_information": _bootstrap_daily_skill(
                horizon_frame, baseline=best_no_info, seed=SEED_V1 + horizon
            ),
            "daily_bootstrap_vs_ridge": _bootstrap_daily_skill(
                horizon_frame, baseline="ridge_terminal", seed=SEED_V1 + 1000 + horizon
            ),
        }
    predictions = pd.concat(long_rows, ignore_index=True)
    predictions.to_parquet(output / "valid_predictions.parquet", index=False)
    _grouped_metrics(predictions, output)
    (output / "ridge_coefficients.json").write_text(
        json.dumps(ridge.to_json(), indent=2, sort_keys=True) + "\n"
    )
    macro_no_info = float(np.mean(skills_no_info))
    macro_ridge = float(np.mean(skills_ridge))
    gate = bool(
        macro_no_info > 0
        and macro_ridge > 0
        and positive_no_info >= 4
        and positive_ridge >= 4
        and core_positive
    )
    summary.update(
        {
            "schema_version": "absolute_return_market_state_origin_evaluation_v1",
            "origin": origin,
            "checkpoint_sha256": _sha256(checkpoint),
            "macro_rmse_skill_vs_best_no_information": macro_no_info,
            "macro_rmse_skill_vs_ridge": macro_ridge,
            "positive_horizons_vs_best_no_information": int(positive_no_info),
            "positive_horizons_vs_ridge": int(positive_ridge),
            "core_120_240_480_pearson_positive": bool(core_positive),
            "origin_gate": "PASS" if gate else "FAIL",
            "may_read": False,
            "june_read": False,
        }
    )
    _atomic_json(output / "evaluation.json", summary)
    daily = []
    for (date, horizon), day in predictions.groupby(["date", "horizon"], sort=True):
        item = _metrics(day["target"].to_numpy(), day["prediction"].to_numpy())
        daily.append({"date": str(date), "horizon": int(horizon), **item})
    pd.DataFrame(daily).to_csv(output / "daily_metrics.csv", index=False)
    return summary


def _plot_history(history: list[dict[str, Any]], output: Path) -> None:
    steps = [item["step"] for item in history]
    train = [item["train_window_huber"] for item in history]
    valid = [item["valid"]["equal_head_standardized_huber"] for item in history]
    best = min(history, key=lambda item: item["valid"]["equal_head_standardized_huber"])["step"]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(steps, train, marker="o", label="Train current-window Huber")
    axis.plot(steps, valid, marker="o", label="Full Valid Huber")
    axis.axvline(best, color="black", linestyle="--", alpha=0.6, label=f"best step {best}")
    axis.set(xlabel="optimizer step", ylabel="standardized Huber", title="Market State Train/Valid Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "TRAIN_VALID_LOSS_CURVE.png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(4, 2, figsize=(12, 15), sharex=True)
    for axis, horizon in zip(axes.flat, HORIZONS_V2, strict=False):
        axis.plot(
            steps,
            [item["train_by_horizon"][str(horizon)] for item in history],
            marker="o",
            label="Train window",
        )
        axis.plot(
            steps,
            [item["valid"]["by_horizon"][str(horizon)] for item in history],
            marker="o",
            label="Full Valid",
        )
        axis.set_title(f"{horizon}m standardized Huber")
        axis.grid(alpha=0.25)
        axis.legend()
    axes.flat[-1].axis("off")
    figure.tight_layout()
    figure.savefig(output / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png", dpi=160)
    plt.close(figure)


def _grouped_metrics(predictions: pd.DataFrame, output: Path) -> None:
    """Best-checkpoint groups; stock-only dimensions are explicit N/A rows."""
    rows: list[dict[str, Any]] = []
    frame = predictions.copy()
    minute_of_day = frame["timestamp"].dt.hour * 60 + frame["timestamp"].dt.minute
    frame["minute_slot"] = np.where(
        minute_of_day < 720, minute_of_day - 572, minute_of_day - 662
    ).astype(int)
    for dimension in ("date", "minute_slot"):
        for (group, horizon), part in frame.groupby([dimension, "horizon"], sort=True):
            rows.append(
                {
                    "group_dimension": dimension,
                    "group_value": str(group),
                    "horizon": int(horizon),
                    **_metrics(part["target"].to_numpy(), part["prediction"].to_numpy()),
                }
            )
    for dimension in ("industry_id", "turnover_band"):
        for horizon, part in frame.groupby("horizon", sort=True):
            rows.append(
                {
                    "group_dimension": dimension,
                    "group_value": "NOT_APPLICABLE_MARKET_TIMESTAMP_MODEL",
                    "horizon": int(horizon),
                    **_metrics(part["target"].to_numpy(), part["prediction"].to_numpy()),
                }
            )
    pd.DataFrame(rows).to_csv(output / "BEST_CHECKPOINT_GROUPED_METRICS.csv", index=False)


def train_origin(root: Path, origin: str, output: Path) -> None:
    rank, world, local, device = _distributed()
    _seed(SEED_V1 + rank)
    if origin not in ORIGINS_V1:
        raise AbsoluteReturnMarketStateTrainingError(f"unknown origin: {origin}")
    dataset = make_origin_dataset(root, origin)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        scalers = fit_market_scalers_v1(dataset.prepare_market("train"))
        _atomic_json(output / "train_scalers.json", scalers)
    dist.barrier()
    scalers = json.loads((output / "train_scalers.json").read_text())
    train = dataset.prepare_market("train", scalers=scalers)
    valid = dataset.prepare_market("valid", scalers=scalers)
    network = AbsoluteReturnMarketStateModelV1().to(device)
    model = DistributedDataParallel(network, device_ids=[local], output_device=local)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    schedule = _scheduler(optimizer, max(VALIDATION_STEPS_V1))
    history: list[dict[str, Any]] = []
    best, step, cycle = math.inf, 0, 0
    window_numerator = torch.zeros(len(HORIZONS_V2), dtype=torch.float64, device=device)
    window_denominator = torch.zeros_like(window_numerator)
    while step < max(VALIDATION_STEPS_V1):
        cycle += 1
        sampler = ExactPermutationSampler(
            len(train), rank=rank, world=world, seed=SEED_V1, cycle=cycle
        )
        loader = _loader(train, batch_size=64, workers=8, sampler=sampler)
        model.train()
        for batch in loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(batch)
                loss = _loss(
                    prediction, batch["market_targets"], batch["market_target_mask"], world=world
                )
            detached_error = functional.huber_loss(
                prediction.detach().float(),
                batch["market_targets"].float(),
                delta=1.0,
                reduction="none",
            )
            window_numerator += (
                detached_error * batch["market_target_mask"]
            ).sum(dim=0).double()
            window_denominator += batch["market_target_mask"].sum(dim=0).double()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step in VALIDATION_STEPS_V1:
                train_numerator = window_numerator.clone()
                train_denominator = window_denominator.clone()
                dist.all_reduce(train_numerator)
                dist.all_reduce(train_denominator)
                if (train_denominator <= 0).any():
                    raise AbsoluteReturnMarketStateTrainingError(
                        "Train window contains an empty head"
                    )
                train_by_head = train_numerator / train_denominator
                valid_metric = _valid_loss(model, valid, device, rank=rank, world=world)
                record = {
                    "step": step,
                    "completed_permutations": float(cycle - 1 + min(1.0, step / max(len(loader), 1))),
                    "train_window_huber": float(train_by_head.mean()),
                    "train_by_horizon": {
                        str(h): float(train_by_head[p])
                        for p, h in enumerate(HORIZONS_V2)
                    },
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "valid": valid_metric,
                }
                history.append(record)
                window_numerator.zero_()
                window_denominator.zero_()
                improved = valid_metric["equal_head_standardized_huber"] < best
                if improved:
                    best = valid_metric["equal_head_standardized_huber"]
                if rank == 0:
                    _atomic_json(output / "loss_curve.json", history)
                    if improved:
                        _atomic_checkpoint(
                            output / "best.pt",
                            {
                                "schema_version": "absolute_return_market_state_checkpoint_v1",
                                "origin": origin,
                                "step": step,
                                "selection_metric": valid_metric,
                                "model_state": network.state_dict(),
                                "scalers_sha256": scalers["scaler_sha256"],
                                "parameter_count": network.parameter_count,
                                "world_size": world,
                                "global_batch_size": 64 * world,
                                "precision": "BF16",
                                "may_read": False,
                                "june_read": False,
                            },
                        )
                model.train()
            if step >= max(VALIDATION_STEPS_V1):
                break
    if rank == 0:
        _atomic_checkpoint(
            output / "last.pt",
            {
                "schema_version": "absolute_return_market_state_resume_v1",
                "origin": origin,
                "step": step,
                "model_state": network.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": schedule.state_dict(),
                "scalers_sha256": scalers["scaler_sha256"],
                "may_read": False,
                "june_read": False,
            },
        )
        _plot_history(history, output)
    dist.barrier()
    if rank == 0:
        evaluation = evaluate_origin(
            root=root,
            origin=origin,
            output=output,
            checkpoint=output / "best.pt",
            device=device,
        )
        _atomic_json(
            output / "manifest.json",
            {
                "schema_version": "absolute_return_market_state_origin_manifest_v1",
                "origin": origin,
                "decision": evaluation["origin_gate"],
                "best_checkpoint_sha256": _sha256(output / "best.pt"),
                "last_checkpoint_sha256": _sha256(output / "last.pt"),
                "scaler_sha256": scalers["scaler_sha256"],
                "train_samples": len(train),
                "valid_samples": len(valid),
                "validation_steps": list(VALIDATION_STEPS_V1),
                "best_step": min(
                    history,
                    key=lambda item: item["valid"]["equal_head_standardized_huber"],
                )["step"],
                "best_valid_equal_head_standardized_huber": best,
                "may_read": False,
                "june_read": False,
            },
        )
        print(json.dumps({"origin": origin, "gate": evaluation["origin_gate"]}))
    dist.barrier()


__all__ = [
    "AbsoluteReturnMarketStateTrainingError",
    "SEED_V1",
    "VALIDATION_STEPS_V1",
    "evaluate_origin",
    "train_origin",
]
