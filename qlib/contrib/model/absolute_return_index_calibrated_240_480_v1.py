"""Formal trainer and evaluator for the bounded 240/480-minute experiment."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Subset

from qlib.contrib.data.absolute_return_index_calibrated_240_480_v1 import (
    EXPERIMENT_ID,
    FOCUS_HORIZONS,
    FOCUS_POSITIONS,
    ORIGINS,
    fit_time_safe_scalers,
    make_origin_dataset,
)
from qlib.contrib.data.absolute_return_index_market_state_v1 import terminal_design_v1
from qlib.contrib.model.absolute_return_market_state_v1 import (
    ExactPermutationSampler,
    _atomic_checkpoint,
    _atomic_json,
    _bootstrap_daily_skill,
    _distributed,
    _loader,
    _metrics,
    _move,
    _scheduler,
    _seed,
    _sha256,
)
from qlib.contrib.model.patchtst_absolute_return_index_calibrated_240_480_v1 import (
    AbsoluteReturnIndexCalibratedModelV1,
)


SEED = 20260822
VALIDATION_STEPS = (5, 10, 15, 30, 60, 120)
BCE_WEIGHT = 0.1


class AbsoluteReturnIndexCalibratedTrainingError(RuntimeError):
    """Raised when the formal bounded training contract drifts."""


def _focus(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positions = list(FOCUS_POSITIONS)
    return (
        batch["market_targets"][:, positions],
        batch["raw_market_targets"][:, positions],
        batch["market_target_mask"][:, positions],
    )


def _dual_loss(
    returns: torch.Tensor,
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    *,
    world: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target, raw_target, mask = _focus(batch)
    huber = functional.huber_loss(returns.float(), target.float(), delta=1.0, reduction="none")
    bce = functional.binary_cross_entropy_with_logits(
        logits.float(), (raw_target > 0).float(), reduction="none"
    )
    denominator = mask.sum(dim=0, dtype=torch.float64)
    dist.all_reduce(denominator)
    if (denominator <= 0).any():
        raise AbsoluteReturnIndexCalibratedTrainingError("optimizer batch has an empty head")
    huber_loss = (
        world * (huber * mask).sum(dim=0) / denominator.to(huber.dtype)
    ).mean()
    bce_loss = (world * (bce * mask).sum(dim=0) / denominator.to(bce.dtype)).mean()
    return huber_loss + BCE_WEIGHT * bce_loss, huber.detach(), bce.detach()


def _valid_loss(model, data, device, *, rank: int, world: int) -> dict[str, Any]:
    loader = _loader(Subset(data, range(rank, len(data), world)), batch_size=256, workers=4)
    huber_num = torch.zeros(2, dtype=torch.float64, device=device)
    bce_num = torch.zeros_like(huber_num)
    denominator = torch.zeros_like(huber_num)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                returns, logits = model(batch)
            target, raw_target, mask = _focus(batch)
            huber = functional.huber_loss(
                returns.float(), target.float(), delta=1.0, reduction="none"
            )
            bce = functional.binary_cross_entropy_with_logits(
                logits.float(), (raw_target > 0).float(), reduction="none"
            )
            huber_num += (huber * mask).sum(dim=0).double()
            bce_num += (bce * mask).sum(dim=0).double()
            denominator += mask.sum(dim=0).double()
    for tensor in (huber_num, bce_num, denominator):
        dist.all_reduce(tensor)
    if (denominator <= 0).any():
        raise AbsoluteReturnIndexCalibratedTrainingError("Valid-select has an empty head")
    huber = huber_num / denominator
    bce = bce_num / denominator
    return {
        "equal_head_standardized_huber": float(huber.mean()),
        "equal_head_bce": float(bce.mean()),
        "combined_objective": float(huber.mean() + BCE_WEIGHT * bce.mean()),
        "by_horizon": {
            str(h): {"huber": float(huber[p]), "bce": float(bce[p])}
            for p, h in enumerate(FOCUS_HORIZONS)
        },
    }


def _predict(model, data, scalers: dict[str, Any], device):
    loader = _loader(data, batch_size=256, workers=4)
    returns, logits, targets, masks, ends = [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            on_device = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scaled, batch_logits = model(on_device)
            raw = scaled.float().cpu().numpy()
            for position, horizon in enumerate(FOCUS_HORIZONS):
                stats = scalers["market_targets"][str(horizon)]
                raw[:, position] = raw[:, position] * float(stats["iqr"]) + float(
                    stats["median"]
                )
            returns.append(raw)
            logits.append(batch_logits.float().cpu().numpy())
            targets.append(batch["raw_market_targets"][:, list(FOCUS_POSITIONS)].numpy())
            masks.append(batch["market_target_mask"][:, list(FOCUS_POSITIONS)].numpy())
            ends.append(batch["calendar_index"].numpy())
    return tuple(np.concatenate(parts) for parts in (returns, logits, targets, masks, ends))


def _balanced_accuracy(truth: np.ndarray, decision: np.ndarray) -> float:
    positive = truth.astype(bool)
    negative = ~positive
    return 0.5 * (
        float(decision[positive].mean()) if positive.any() else 0.0
    ) + 0.5 * (
        float((~decision[negative]).mean()) if negative.any() else 0.0
    )


def _direction_metrics(
    target: np.ndarray, probability: np.ndarray, threshold: float
) -> dict[str, float | int]:
    truth = target > 0
    decision = probability >= threshold
    tp = int(np.sum(decision & truth))
    tn = int(np.sum(~decision & ~truth))
    fp = int(np.sum(decision & ~truth))
    fn = int(np.sum(~decision & truth))
    denominator = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    order = np.argsort(probability, kind="mergesort")
    ranks = np.empty(len(probability), dtype=np.float64)
    ranks[order] = np.arange(1, len(probability) + 1, dtype=np.float64)
    positives = int(truth.sum())
    negatives = len(truth) - positives
    auc = (
        float((ranks[truth].sum() - positives * (positives + 1) / 2) / (positives * negatives))
        if positives and negatives
        else float("nan")
    )
    return {
        "rows": int(len(target)),
        "threshold": float(threshold),
        "acc": float(np.mean(decision == truth)),
        "balanced_acc": _balanced_accuracy(truth, decision),
        "mcc": float((tp * tn - fp * fn) / denominator),
        "auc": auc,
        "prediction_up_rate": float(decision.mean()),
        "target_up_rate": float(truth.mean()),
    }


def _fit_calibration(
    returns: np.ndarray,
    logits: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {"by_horizon": {}}
    thresholds = np.arange(0.05, 0.9500001, 0.001)
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    for position, horizon in enumerate(FOCUS_HORIZONS):
        usable = mask[:, position].astype(bool)
        x = returns[usable, position].astype(np.float64)
        y = target[usable, position].astype(np.float64)
        variance = float(np.var(x))
        slope = float(np.cov(x, y, ddof=0)[0, 1] / variance) if variance > 1e-18 else 0.0
        slope = float(np.clip(slope, 0.0, 5.0))
        intercept = float(y.mean() - slope * x.mean())
        truth = y > 0
        score = probability[usable, position]
        candidates = [
            (_balanced_accuracy(truth, score >= threshold), -abs(threshold - 0.5), threshold)
            for threshold in thresholds
        ]
        best_bacc, _, threshold = max(candidates)
        result["by_horizon"][str(horizon)] = {
            "return_affine_slope": slope,
            "return_affine_intercept": intercept,
            "probability_threshold": float(threshold),
            "calibration_balanced_accuracy": float(best_bacc),
            "calibration_rows": int(usable.sum()),
        }
    return result


@dataclass(frozen=True)
class _Ridge:
    coefficients: np.ndarray

    @classmethod
    def fit(cls, raw, scalers: dict[str, Any]) -> "_Ridge":
        x = terminal_design_v1(raw, scalers)
        coefficients = np.zeros((x.shape[1], 2), dtype=np.float64)
        penalty = np.eye(x.shape[1], dtype=np.float64)
        penalty[0, 0] = 0.0
        for local, source in enumerate(FOCUS_POSITIONS):
            usable = raw.corrected_masks[:, source]
            y = np.asarray(raw.overlay.target[raw.ends, source], dtype=np.float64)
            coefficients[:, local] = np.linalg.solve(
                x[usable].T @ x[usable] + penalty, x[usable].T @ y[usable]
            )
        return cls(coefficients)

    def predict(self, raw, scalers: dict[str, Any]) -> np.ndarray:
        return terminal_design_v1(raw, scalers) @ self.coefficients


def _plot_history(history: list[dict[str, Any]], output: Path) -> None:
    steps = [item["step"] for item in history]
    best = min(history, key=lambda item: item["valid"]["equal_head_standardized_huber"])["step"]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(steps, [x["train_window_huber"] for x in history], marker="o", label="Train Huber")
    axis.plot(
        steps,
        [x["valid"]["equal_head_standardized_huber"] for x in history],
        marker="o",
        label="Full Valid-select Huber",
    )
    axis.axvline(best, color="black", linestyle="--", alpha=0.6, label=f"best step {best}")
    axis.set(xlabel="optimizer step", ylabel="standardized Huber", title="240/480 Return Loss")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "TRAIN_VALID_LOSS_CURVE.png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for row, horizon in enumerate(FOCUS_HORIZONS):
        axes[row, 0].plot(steps, [x["train_by_horizon"][str(horizon)]["huber"] for x in history], marker="o", label="Train")
        axes[row, 0].plot(steps, [x["valid"]["by_horizon"][str(horizon)]["huber"] for x in history], marker="o", label="Valid-select")
        axes[row, 0].set_title(f"{horizon}m standardized Huber")
        axes[row, 1].plot(steps, [x["train_by_horizon"][str(horizon)]["bce"] for x in history], marker="o", label="Train")
        axes[row, 1].plot(steps, [x["valid"]["by_horizon"][str(horizon)]["bce"] for x in history], marker="o", label="Valid-select")
        axes[row, 1].set_title(f"{horizon}m BCE")
        for axis in axes[row]:
            axis.grid(alpha=0.25)
            axis.legend()
    figure.tight_layout()
    figure.savefig(output / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png", dpi=160)
    plt.close(figure)


def evaluate_origin(
    *, root: Path, origin: str, output: Path, checkpoint: Path, device: torch.device
) -> dict[str, Any]:
    dataset = make_origin_dataset(root, origin)
    scalers = json.loads((output / "train_scalers.json").read_text())
    raw_train = dataset.prepare_market("train")
    raw_calibration = dataset.prepare_market("calibration")
    raw_evaluation = dataset.prepare_market("evaluation")
    calibration_data = dataset.prepare_market("calibration", scalers=scalers)
    evaluation_data = dataset.prepare_market("evaluation", scalers=scalers)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = AbsoluteReturnIndexCalibratedModelV1().to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    cal_return, cal_logits, cal_target, cal_mask, _ = _predict(
        model, calibration_data, scalers, device
    )
    calibration = _fit_calibration(cal_return, cal_logits, cal_target, cal_mask)
    _atomic_json(output / "calibration.json", calibration)
    raw_return, logits, target, mask, ends = _predict(model, evaluation_data, scalers, device)
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    ridge = _Ridge.fit(raw_train, scalers)
    ridge_prediction = ridge.predict(raw_evaluation, scalers)
    no_info = {
        "zero": np.zeros_like(raw_return),
        "train_mean": np.broadcast_to(
            [scalers["market_target_mean"][str(h)] for h in FOCUS_HORIZONS], raw_return.shape
        ).copy(),
        "train_median": np.broadcast_to(
            [scalers["market_target_median"][str(h)] for h in FOCUS_HORIZONS], raw_return.shape
        ).copy(),
    }
    calendar = raw_evaluation.calendar[ends]
    long_rows: list[pd.DataFrame] = []
    summary: dict[str, Any] = {"by_horizon": {}}
    all_skill = all_pearson = all_bacc = True
    positive_ci = 0
    for position, horizon in enumerate(FOCUS_HORIZONS):
        usable = mask[:, position].astype(bool)
        y = target[usable, position].astype(np.float64)
        item = calibration["by_horizon"][str(horizon)]
        calibrated = (
            float(item["return_affine_slope"]) * raw_return[usable, position]
            + float(item["return_affine_intercept"])
        )
        model_metrics = _metrics(y, calibrated)
        raw_metrics = _metrics(y, raw_return[usable, position])
        baseline_metrics = {
            name: _metrics(y, value[usable, position]) for name, value in no_info.items()
        }
        baseline_metrics["ridge_terminal"] = _metrics(y, ridge_prediction[usable, position])
        best_name = min(no_info, key=lambda name: baseline_metrics[name]["rmse"])
        skill = 1.0 - model_metrics["rmse"] / baseline_metrics[best_name]["rmse"]
        ridge_skill = 1.0 - model_metrics["rmse"] / baseline_metrics["ridge_terminal"]["rmse"]
        direction = _direction_metrics(
            y, probability[usable, position], float(item["probability_threshold"])
        )
        frame = pd.DataFrame(
            {
                "timestamp": calendar[usable],
                "date": calendar[usable].date,
                "horizon": horizon,
                "target": y,
                "prediction": calibrated,
                "raw_return_prediction": raw_return[usable, position],
                "up_probability": probability[usable, position],
                "zero": no_info["zero"][usable, position],
                "train_mean": no_info["train_mean"][usable, position],
                "train_median": no_info["train_median"][usable, position],
                "ridge_terminal": ridge_prediction[usable, position],
            }
        )
        bootstrap = _bootstrap_daily_skill(frame, baseline=best_name, seed=SEED + horizon)
        positive_ci += int(bootstrap["ci95_low"] > 0)
        all_skill &= bool(skill > 0)
        all_pearson &= bool(model_metrics["pearson"] > 0)
        all_bacc &= bool(direction["balanced_acc"] >= 0.55)
        long_rows.append(frame)
        summary["by_horizon"][str(horizon)] = {
            "raw_return_model": raw_metrics,
            "calibrated_return_model": model_metrics,
            "probability_head": direction,
            "calibration": item,
            "baselines": baseline_metrics,
            "best_no_information_baseline": best_name,
            "rmse_skill_vs_best_no_information": float(skill),
            "rmse_skill_vs_ridge": float(ridge_skill),
            "daily_bootstrap_vs_best_no_information": bootstrap,
        }
    gate = bool(all_skill and all_pearson and all_bacc and positive_ci >= 1)
    predictions = pd.concat(long_rows, ignore_index=True)
    predictions.to_parquet(output / "evaluation_predictions.parquet", index=False)
    daily = []
    for (date, horizon), frame in predictions.groupby(["date", "horizon"], sort=True):
        daily.append({"date": str(date), "horizon": int(horizon), **_metrics(frame["target"].to_numpy(), frame["prediction"].to_numpy())})
    pd.DataFrame(daily).to_csv(output / "daily_metrics.csv", index=False)
    _atomic_json(
        output / "ridge_coefficients.json",
        {"alpha": 1.0, "coefficients": ridge.coefficients.tolist(), "fit_role": "train_only"},
    )
    summary.update(
        {
            "schema_version": "absolute_return_index_calibrated_240_480_evaluation_v1",
            "experiment_id": EXPERIMENT_ID,
            "origin": origin,
            "checkpoint_sha256": _sha256(checkpoint),
            "both_horizons_positive_rmse_skill_vs_no_information": bool(all_skill),
            "both_horizons_positive_pearson": bool(all_pearson),
            "both_horizons_probability_bacc_gte_55pct": bool(all_bacc),
            "positive_day_block_ci_horizons": int(positive_ci),
            "origin_gate": "PASS" if gate else "FAIL",
            "april_read": False,
            "may_read": False,
            "june_read": False,
        }
    )
    _atomic_json(output / "evaluation.json", summary)
    return summary


def train_origin(root: Path, origin: str, output: Path) -> None:
    rank, world, local, device = _distributed()
    _seed(SEED + rank)
    if origin not in ORIGINS:
        raise AbsoluteReturnIndexCalibratedTrainingError(f"unknown origin: {origin}")
    alignment = json.loads(
        (root / "artifacts/absolute_return_index_target_alignment_v1/evaluation.json").read_text()
    )
    if alignment.get("alignment_gate") != "PASS":
        raise AbsoluteReturnIndexCalibratedTrainingError("target-alignment precondition failed")
    dataset = make_origin_dataset(root, origin)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        _atomic_json(output / "train_scalers.json", fit_time_safe_scalers(dataset.prepare_market("train")))
    dist.barrier()
    scalers = json.loads((output / "train_scalers.json").read_text())
    train = dataset.prepare_market("train", scalers=scalers)
    valid = dataset.prepare_market("valid_select", scalers=scalers)
    network = AbsoluteReturnIndexCalibratedModelV1().to(device)
    model = DistributedDataParallel(network, device_ids=[local], output_device=local)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    schedule = _scheduler(optimizer, max(VALIDATION_STEPS))
    history: list[dict[str, Any]] = []
    best, step, cycle = math.inf, 0, 0
    train_huber = torch.zeros(2, dtype=torch.float64, device=device)
    train_bce = torch.zeros_like(train_huber)
    train_count = torch.zeros_like(train_huber)
    while step < max(VALIDATION_STEPS):
        cycle += 1
        sampler = ExactPermutationSampler(len(train), rank=rank, world=world, seed=SEED, cycle=cycle)
        loader = _loader(train, batch_size=64, workers=8, sampler=sampler)
        model.train()
        for batch in loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                returns, logits = model(batch)
                loss, huber, bce = _dual_loss(returns, logits, batch, world=world)
            _, _, mask = _focus(batch)
            train_huber += (huber * mask).sum(dim=0).double()
            train_bce += (bce * mask).sum(dim=0).double()
            train_count += mask.sum(dim=0).double()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step in VALIDATION_STEPS:
                for tensor in (train_huber, train_bce, train_count):
                    dist.all_reduce(tensor)
                if (train_count <= 0).any():
                    raise AbsoluteReturnIndexCalibratedTrainingError("Train window has empty head")
                h_value, b_value = train_huber / train_count, train_bce / train_count
                valid_metric = _valid_loss(model, valid, device, rank=rank, world=world)
                record = {
                    "step": step,
                    "train_window_huber": float(h_value.mean()),
                    "train_window_bce": float(b_value.mean()),
                    "train_window_combined": float(h_value.mean() + BCE_WEIGHT * b_value.mean()),
                    "train_by_horizon": {
                        str(h): {"huber": float(h_value[p]), "bce": float(b_value[p])}
                        for p, h in enumerate(FOCUS_HORIZONS)
                    },
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "valid": valid_metric,
                }
                history.append(record)
                train_huber.zero_(); train_bce.zero_(); train_count.zero_()
                improved = valid_metric["equal_head_standardized_huber"] < best
                if improved:
                    best = valid_metric["equal_head_standardized_huber"]
                if rank == 0:
                    _atomic_json(output / "loss_curve.json", history)
                    if improved:
                        _atomic_checkpoint(
                            output / "best.pt",
                            {
                                "schema_version": "absolute_return_index_calibrated_checkpoint_v1",
                                "origin": origin,
                                "step": step,
                                "model_state": network.state_dict(),
                                "selection_metric": valid_metric,
                                "scalers_sha256": scalers["scaler_sha256"],
                                "parameter_count": network.parameter_count,
                                "world_size": world,
                                "global_batch_size": 64 * world,
                                "precision": "BF16",
                                "april_read": False,
                                "may_read": False,
                                "june_read": False,
                            },
                        )
                model.train()
            if step >= max(VALIDATION_STEPS):
                break
    if rank == 0:
        _atomic_checkpoint(
            output / "last.pt",
            {
                "schema_version": "absolute_return_index_calibrated_resume_v1",
                "origin": origin,
                "step": step,
                "model_state": network.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": schedule.state_dict(),
                "scalers_sha256": scalers["scaler_sha256"],
                "april_read": False,
                "may_read": False,
                "june_read": False,
            },
        )
        _plot_history(history, output)
    dist.barrier()
    if rank == 0:
        evaluation = evaluate_origin(
            root=root, origin=origin, output=output, checkpoint=output / "best.pt", device=device
        )
        raw_segments = {name: dataset.prepare_market(name) for name in ORIGINS[origin]}
        best_record = min(history, key=lambda item: item["valid"]["equal_head_standardized_huber"])
        _atomic_json(
            output / "manifest.json",
            {
                "schema_version": "absolute_return_index_calibrated_origin_manifest_v1",
                "experiment_id": EXPERIMENT_ID,
                "origin": origin,
                "decision": evaluation["origin_gate"],
                "best_checkpoint_sha256": _sha256(output / "best.pt"),
                "last_checkpoint_sha256": _sha256(output / "last.pt"),
                "scaler_sha256": scalers["scaler_sha256"],
                "samples": {name: len(value) for name, value in raw_segments.items()},
                "excluded_by_segment_maturity": {
                    name: value.excluded_by_maturity for name, value in raw_segments.items()
                },
                "validation_steps": list(VALIDATION_STEPS),
                "best_step": int(best_record["step"]),
                "best_valid_equal_head_standardized_huber": float(best),
                "april_read": False,
                "may_read": False,
                "june_read": False,
            },
        )
        print(json.dumps({"origin": origin, "gate": evaluation["origin_gate"]}))
    dist.barrier()


__all__ = ["evaluate_origin", "train_origin"]
