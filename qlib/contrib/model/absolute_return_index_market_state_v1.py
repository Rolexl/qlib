"""Eight-GPU bounded market gate with external index sequences."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn import functional
from torch.nn.parallel import DistributedDataParallel

from qlib.contrib.data.absolute_return_index_market_state_v1 import (
    EXPERIMENT_ID,
    baseline_predictions_v1,
    fit_index_market_scalers_v1,
    make_origin_dataset,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import HORIZONS_V2
from qlib.contrib.data.absolute_return_market_state_v1 import ORIGINS_V1
from qlib.contrib.model.absolute_return_market_state_v1 import (
    SEED_V1,
    VALIDATION_STEPS_V1,
    ExactPermutationSampler,
    _atomic_checkpoint,
    _atomic_json,
    _bootstrap_daily_skill,
    _distributed,
    _grouped_metrics,
    _loader,
    _loss,
    _metrics,
    _move,
    _plot_history,
    _predict,
    _scheduler,
    _seed,
    _sha256,
    _valid_loss,
)
from qlib.contrib.model.patchtst_absolute_return_index_market_state_v1 import (
    AbsoluteReturnIndexMarketStateModelV1,
)


class AbsoluteReturnIndexMarketTrainingError(RuntimeError):
    """Raised when the new bounded training contract drifts."""


def evaluate_origin(
    *, root: Path, origin: str, output: Path, checkpoint: Path, device: torch.device
) -> dict[str, Any]:
    dataset = make_origin_dataset(root, origin)
    scalers = json.loads((output / "train_scalers.json").read_text())
    raw_train = dataset.prepare_market("train")
    raw_valid = dataset.prepare_market("valid")
    valid = dataset.prepare_market("valid", scalers=scalers)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = AbsoluteReturnIndexMarketStateModelV1().to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    prediction, target, mask, ends = _predict(model, valid, scalers, device)
    baselines, ridge = baseline_predictions_v1(raw_train, raw_valid, scalers)
    calendar = raw_valid.calendar[ends]
    long_rows: list[pd.DataFrame] = []
    summary: dict[str, Any] = {"by_horizon": {}}
    no_info_names = ("zero", "train_mean", "train_median")
    positive_no_info = positive_ridge = 0
    skills_no_info: list[float] = []
    skills_ridge: list[float] = []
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
        skill_no_info = 1.0 - model_metrics["rmse"] / baseline_metrics[best_no_info]["rmse"]
        skill_ridge = 1.0 - model_metrics["rmse"] / baseline_metrics["ridge_terminal"]["rmse"]
        positive_no_info += int(skill_no_info > 0)
        positive_ridge += int(skill_ridge > 0)
        skills_no_info.append(float(skill_no_info))
        skills_ridge.append(float(skill_ridge))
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
            "schema_version": "absolute_return_index_market_origin_evaluation_v1",
            "experiment_id": EXPERIMENT_ID,
            "origin": origin,
            "checkpoint_sha256": _sha256(checkpoint),
            "macro_rmse_skill_vs_best_no_information": macro_no_info,
            "macro_rmse_skill_vs_ridge": macro_ridge,
            "positive_horizons_vs_best_no_information": int(positive_no_info),
            "positive_horizons_vs_ridge": int(positive_ridge),
            "core_120_240_480_pearson_positive": bool(core_positive),
            "origin_gate": "PASS" if gate else "FAIL",
            "april_read": False,
            "may_read": False,
            "june_read": False,
        }
    )
    _atomic_json(output / "evaluation.json", summary)
    predictions.groupby(["date", "horizon"], sort=True).apply(
        lambda frame: pd.Series(_metrics(frame["target"].to_numpy(), frame["prediction"].to_numpy())),
        include_groups=False,
    ).reset_index().to_csv(output / "daily_metrics.csv", index=False)
    return summary


def train_origin(root: Path, origin: str, output: Path) -> None:
    rank, world, local, device = _distributed()
    _seed(SEED_V1 + rank)
    if origin not in ORIGINS_V1:
        raise AbsoluteReturnIndexMarketTrainingError(f"unknown origin: {origin}")
    dataset = make_origin_dataset(root, origin)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        scalers = fit_index_market_scalers_v1(dataset.prepare_market("train"))
        _atomic_json(output / "train_scalers.json", scalers)
    dist.barrier()
    scalers = json.loads((output / "train_scalers.json").read_text())
    train = dataset.prepare_market("train", scalers=scalers)
    valid = dataset.prepare_market("valid", scalers=scalers)
    network = AbsoluteReturnIndexMarketStateModelV1().to(device)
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
            window_numerator += (detached_error * batch["market_target_mask"]).sum(dim=0).double()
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
                    raise AbsoluteReturnIndexMarketTrainingError("Train window has empty head")
                train_by_head = train_numerator / train_denominator
                valid_metric = _valid_loss(model, valid, device, rank=rank, world=world)
                record = {
                    "step": step,
                    "completed_permutations": float(cycle - 1 + min(1.0, step / max(len(loader), 1))),
                    "train_window_huber": float(train_by_head.mean()),
                    "train_by_horizon": {
                        str(h): float(train_by_head[p]) for p, h in enumerate(HORIZONS_V2)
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
                                "schema_version": "absolute_return_index_market_checkpoint_v1",
                                "origin": origin,
                                "step": step,
                                "selection_metric": valid_metric,
                                "model_state": network.state_dict(),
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
            if step >= max(VALIDATION_STEPS_V1):
                break
    if rank == 0:
        _atomic_checkpoint(
            output / "last.pt",
            {
                "schema_version": "absolute_return_index_market_resume_v1",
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
        _atomic_json(
            output / "manifest.json",
            {
                "schema_version": "absolute_return_index_market_origin_manifest_v1",
                "experiment_id": EXPERIMENT_ID,
                "origin": origin,
                "decision": evaluation["origin_gate"],
                "best_checkpoint_sha256": _sha256(output / "best.pt"),
                "last_checkpoint_sha256": _sha256(output / "last.pt"),
                "scaler_sha256": scalers["scaler_sha256"],
                "index_overlay_manifest_sha256": scalers["index_overlay_manifest_sha256"],
                "train_samples": len(train),
                "valid_samples": len(valid),
                "validation_steps": list(VALIDATION_STEPS_V1),
                "best_step": min(
                    history, key=lambda item: item["valid"]["equal_head_standardized_huber"]
                )["step"],
                "best_valid_equal_head_standardized_huber": best,
                "april_read": False,
                "may_read": False,
                "june_read": False,
            },
        )
        print(json.dumps({"origin": origin, "gate": evaluation["origin_gate"]}))
    dist.barrier()


__all__ = ["evaluate_origin", "train_origin"]
