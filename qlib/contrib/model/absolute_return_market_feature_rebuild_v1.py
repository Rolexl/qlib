"""Paired 8-GPU training and January evaluation for market feature variants."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from qlib.contrib.data.absolute_return_market_feature_rebuild_dataset_v1 import (
    FOCUS_HORIZONS,
    FOCUS_POSITIONS,
    MarketFeatureRebuildDataset,
    VARIANT_FEATURES,
    fit_variant_scalers,
    terminal_design,
)
from qlib.contrib.model.absolute_return_index_calibrated_240_480_v1 import (
    BCE_WEIGHT,
    SEED,
    VALIDATION_STEPS,
    _direction_metrics,
    _dual_loss,
    _fit_calibration,
    _focus,
    _plot_history,
    _predict,
    _valid_loss,
)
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
from qlib.contrib.model.patchtst_absolute_return_market_feature_rebuild_v1 import MarketFeatureModel


class MarketFeatureTrainingError(RuntimeError):
    pass


def _ridge_fit(raw, scalers: dict[str, Any]) -> np.ndarray:
    x = terminal_design(raw, scalers)
    coefficients = np.zeros((x.shape[1], len(FOCUS_HORIZONS)), dtype=np.float64)
    penalty = np.eye(x.shape[1]); penalty[0, 0] = 0.0
    for local, source in enumerate(FOCUS_POSITIONS):
        usable = raw.corrected_masks[:, source]
        y = np.asarray(raw.overlay.target[raw.ends, source], dtype=np.float64)
        coefficients[:, local] = np.linalg.solve(x[usable].T @ x[usable] + penalty, x[usable].T @ y[usable])
    return coefficients


def _evaluate(*, root: Path, variant: str, output: Path, checkpoint: Path, device) -> dict[str, Any]:
    dataset = MarketFeatureRebuildDataset(project_root=root, variant=variant)
    scalers = json.loads((output / "train_scalers.json").read_text())
    raw_train = dataset.prepare("train")
    raw_calibration = dataset.prepare("calibration")
    raw_evaluation = dataset.prepare("evaluation")
    calibration_data = dataset.prepare("calibration", scalers=scalers)
    evaluation_data = dataset.prepare("evaluation", scalers=scalers)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = MarketFeatureModel(len(VARIANT_FEATURES[variant])).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    cal_return, cal_logits, cal_target, cal_mask, _ = _predict(model, calibration_data, scalers, device)
    calibration = _fit_calibration(cal_return, cal_logits, cal_target, cal_mask)
    _atomic_json(output / "calibration.json", calibration)
    raw_return, logits, target, mask, ends = _predict(model, evaluation_data, scalers, device)
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))
    coefficients = _ridge_fit(raw_train, scalers)
    ridge_prediction = terminal_design(raw_evaluation, scalers) @ coefficients
    no_info = {
        "zero": np.zeros_like(raw_return),
        "train_mean": np.broadcast_to([scalers["market_target_mean"][str(h)] for h in FOCUS_HORIZONS], raw_return.shape).copy(),
        "train_median": np.broadcast_to([scalers["market_target_median"][str(h)] for h in FOCUS_HORIZONS], raw_return.shape).copy(),
    }
    calendar = raw_evaluation.calendar[ends]
    summary: dict[str, Any] = {"variant": variant, "by_horizon": {}}
    frames = []
    for local, horizon in enumerate(FOCUS_HORIZONS):
        usable = mask[:, local].astype(bool)
        y = target[usable, local].astype(np.float64)
        item = calibration["by_horizon"][str(horizon)]
        calibrated = float(item["return_affine_slope"]) * raw_return[usable, local] + float(item["return_affine_intercept"])
        model_metrics, raw_metrics = _metrics(y, calibrated), _metrics(y, raw_return[usable, local])
        baseline_metrics = {name: _metrics(y, value[usable, local]) for name, value in no_info.items()}
        baseline_metrics["ridge_terminal"] = _metrics(y, ridge_prediction[usable, local])
        best_name = min(no_info, key=lambda name: baseline_metrics[name]["rmse"])
        direction = _direction_metrics(y, probability[usable, local], float(item["probability_threshold"]))
        frame = pd.DataFrame({
            "timestamp": calendar[usable], "date": calendar[usable].date, "variant": variant, "horizon": horizon,
            "target": y, "prediction": calibrated, "raw_return_prediction": raw_return[usable, local],
            "up_probability": probability[usable, local], "zero": no_info["zero"][usable, local],
            "train_mean": no_info["train_mean"][usable, local], "train_median": no_info["train_median"][usable, local],
            "ridge_terminal": ridge_prediction[usable, local],
        })
        frames.append(frame)
        bootstrap = _bootstrap_daily_skill(frame, baseline=best_name, seed=SEED + horizon)
        summary["by_horizon"][str(horizon)] = {
            "raw_return_model": raw_metrics,
            "calibrated_return_model": model_metrics,
            "probability_head": direction,
            "calibration": item,
            "baselines": baseline_metrics,
            "best_no_information_baseline": best_name,
            "raw_rmse_skill_vs_best_no_information": 1 - raw_metrics["rmse"] / baseline_metrics[best_name]["rmse"],
            "calibrated_rmse_skill_vs_best_no_information": 1 - model_metrics["rmse"] / baseline_metrics[best_name]["rmse"],
            "raw_rmse_skill_vs_ridge": 1 - raw_metrics["rmse"] / baseline_metrics["ridge_terminal"]["rmse"],
            "calibrated_rmse_skill_vs_ridge": 1 - model_metrics["rmse"] / baseline_metrics["ridge_terminal"]["rmse"],
            "daily_bootstrap_calibrated_vs_best_no_information": bootstrap,
        }
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_parquet(output / "evaluation_predictions.parquet", index=False)
    daily = []
    for (date, horizon), frame in predictions.groupby(["date", "horizon"], sort=True):
        daily.append({"date": str(date), "horizon": int(horizon), **_metrics(frame["target"].to_numpy(), frame["prediction"].to_numpy())})
    pd.DataFrame(daily).to_csv(output / "daily_metrics.csv", index=False)
    _atomic_json(output / "ridge_coefficients.json", {"alpha": 1.0, "coefficients": coefficients.tolist(), "fit_role": "train_only"})
    summary.update({"schema_version": "absolute_return_market_feature_variant_evaluation_v1", "checkpoint_sha256": _sha256(checkpoint), "april_2026_or_later_read": False})
    _atomic_json(output / "evaluation.json", summary)
    return summary


def train_variant(root: Path, variant: str, output: Path) -> None:
    if variant not in VARIANT_FEATURES:
        raise MarketFeatureTrainingError(f"unknown variant: {variant}")
    rank, world, local, device = _distributed()
    if world != 8:
        raise MarketFeatureTrainingError("formal paired training requires exactly 8 GPUs")
    _seed(SEED + rank)
    dataset = MarketFeatureRebuildDataset(project_root=root, variant=variant)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        _atomic_json(output / "train_scalers.json", fit_variant_scalers(dataset.prepare("train")))
    dist.barrier()
    scalers = json.loads((output / "train_scalers.json").read_text())
    train = dataset.prepare("train", scalers=scalers); valid = dataset.prepare("valid_select", scalers=scalers)
    network = MarketFeatureModel(len(VARIANT_FEATURES[variant])).to(device)
    model = DistributedDataParallel(network, device_ids=[local], output_device=local)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    schedule = _scheduler(optimizer, max(VALIDATION_STEPS))
    history: list[dict[str, Any]] = []; best = math.inf; step = cycle = 0
    train_huber = torch.zeros(2, dtype=torch.float64, device=device)
    train_bce = torch.zeros_like(train_huber); train_count = torch.zeros_like(train_huber)
    while step < max(VALIDATION_STEPS):
        cycle += 1
        sampler = ExactPermutationSampler(len(train), rank=rank, world=world, seed=SEED, cycle=cycle)
        loader = _loader(train, batch_size=64, workers=8, sampler=sampler)
        model.train()
        for batch in loader:
            batch = _move(batch, device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                returns, logits = model(batch); loss, huber, bce = _dual_loss(returns, logits, batch, world=world)
            _, _, mask = _focus(batch)
            train_huber += (huber * mask).sum(dim=0).double(); train_bce += (bce * mask).sum(dim=0).double(); train_count += mask.sum(dim=0).double()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); schedule.step(); step += 1
            if step in VALIDATION_STEPS:
                for tensor in (train_huber, train_bce, train_count): dist.all_reduce(tensor)
                h_value, b_value = train_huber / train_count, train_bce / train_count
                valid_metric = _valid_loss(model, valid, device, rank=rank, world=world)
                record = {"step": step, "train_window_huber": float(h_value.mean()), "train_window_bce": float(b_value.mean()), "train_window_combined": float(h_value.mean() + BCE_WEIGHT * b_value.mean()), "train_by_horizon": {str(h): {"huber": float(h_value[p]), "bce": float(b_value[p])} for p, h in enumerate(FOCUS_HORIZONS)}, "learning_rate": float(optimizer.param_groups[0]["lr"]), "valid": valid_metric}
                history.append(record); train_huber.zero_(); train_bce.zero_(); train_count.zero_()
                improved = valid_metric["equal_head_standardized_huber"] < best
                if improved: best = valid_metric["equal_head_standardized_huber"]
                if rank == 0:
                    _atomic_json(output / "loss_curve.json", history)
                    if improved:
                        _atomic_checkpoint(output / "best.pt", {"schema_version": "absolute_return_market_feature_checkpoint_v1", "variant": variant, "step": step, "model_state": network.state_dict(), "selection_metric": valid_metric, "scalers_sha256": scalers["scaler_sha256"], "parameter_count": network.parameter_count, "world_size": world, "global_batch_size": 64 * world, "precision": "BF16", "april_2026_or_later_read": False})
                model.train()
            if step >= max(VALIDATION_STEPS): break
    if rank == 0:
        _atomic_checkpoint(output / "last.pt", {"schema_version": "absolute_return_market_feature_resume_v1", "variant": variant, "step": step, "model_state": network.state_dict(), "optimizer_state": optimizer.state_dict(), "scheduler_state": schedule.state_dict(), "scalers_sha256": scalers["scaler_sha256"], "april_2026_or_later_read": False})
        _plot_history(history, output)
    dist.barrier()
    if rank == 0:
        evaluation = _evaluate(root=root, variant=variant, output=output, checkpoint=output / "best.pt", device=device)
        raw_segments = {name: dataset.prepare(name) for name in ("train", "valid_select", "calibration", "evaluation")}
        best_record = min(history, key=lambda item: item["valid"]["equal_head_standardized_huber"])
        _atomic_json(output / "manifest.json", {"schema_version": "absolute_return_market_feature_variant_manifest_v1", "experiment_id": "absolute_return_market_feature_rebuild_v1", "variant": variant, "decision": "EVALUATED", "samples": {name: len(data) for name, data in raw_segments.items()}, "excluded_by_segment_maturity": {name: data.excluded_by_maturity for name, data in raw_segments.items()}, "validation_steps": list(VALIDATION_STEPS), "best_step": int(best_record["step"]), "best_valid_equal_head_standardized_huber": float(best), "best_checkpoint_sha256": _sha256(output / "best.pt"), "last_checkpoint_sha256": _sha256(output / "last.pt"), "scaler_sha256": scalers["scaler_sha256"], "evaluation_sha256": _sha256(output / "evaluation.json"), "april_2026_or_later_read": False})
        print(json.dumps({"variant": variant, "best_step": best_record["step"], "evaluation": evaluation["by_horizon"]}, ensure_ascii=False))
    dist.barrier()


__all__ = ["train_variant"]
