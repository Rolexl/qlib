"""Eight-GPU residual-only trainer with full January diagnostics."""

from __future__ import annotations

import json
import math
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

from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import DYNAMIC_FEATURES, SLOW_FEATURES
from qlib.contrib.data.absolute_return_residual_feature_rebuild_v1 import (
    EXPERIMENT_ID,
    FOCUS_HORIZONS,
    FOCUS_POSITIONS,
    MARKET_FEATURES,
    ResidualFeatureDataset,
    fit_residual_scalers,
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
from qlib.contrib.model.patchtst_absolute_return_residual_feature_rebuild_v1 import ResidualFeatureModel


SEED = 20260822
VALIDATION_STEPS = (250, 500, 1000, 1500, 2000)
VALIDATION_SAMPLE = 100_000
RIDGE_TRAIN_SAMPLE = 100_000


class ResidualTrainingError(RuntimeError):
    pass


def _focus(batch):
    positions = list(FOCUS_POSITIONS)
    return batch["alpha_targets"][:, positions], batch["raw_alpha_targets"][:, positions], batch["alpha_target_mask"][:, positions]


def _loss(prediction, batch, *, world: int):
    target, _, mask = _focus(batch)
    error = functional.huber_loss(prediction.float(), target.float(), delta=1.0, reduction="none")
    denominator = mask.sum(dim=0, dtype=torch.float64); dist.all_reduce(denominator)
    if (denominator <= 0).any(): raise ResidualTrainingError("optimizer batch has empty residual head")
    return (world * (error * mask).sum(dim=0) / denominator.to(error.dtype)).mean(), error.detach(), mask


def _valid_loss(model, data, device, *, rank: int, world: int):
    loader = _loader(Subset(data, range(rank, len(data), world)), batch_size=128, workers=8)
    numerator = torch.zeros(2, dtype=torch.float64, device=device); denominator = torch.zeros_like(numerator)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16): prediction = model(batch)
            target, _, mask = _focus(batch)
            error = functional.huber_loss(prediction.float(), target.float(), delta=1.0, reduction="none")
            numerator += (error * mask).sum(dim=0).double(); denominator += mask.sum(dim=0).double()
    dist.all_reduce(numerator); dist.all_reduce(denominator)
    values = numerator / denominator
    return {"equal_head_standardized_huber": float(values.mean()), "by_horizon": {str(h): float(values[p]) for p, h in enumerate(FOCUS_HORIZONS)}}


def _plot(history, output: Path):
    steps = [r["step"] for r in history]; best = min(history, key=lambda r: r["valid"]["equal_head_standardized_huber"])["step"]
    fig, ax = plt.subplots(figsize=(9, 5)); ax.plot(steps, [r["train_window_huber"] for r in history], marker="o", label="Train"); ax.plot(steps, [r["valid"]["equal_head_standardized_huber"] for r in history], marker="o", label="Fixed Valid-select sample"); ax.axvline(best, color="black", linestyle="--", label=f"best step {best}"); ax.set(xlabel="optimizer step", ylabel="standardized Huber", title="Residual 240/480 Train/Valid Loss"); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(output / "TRAIN_VALID_LOSS_CURVE.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for p, h in enumerate(FOCUS_HORIZONS):
        axes[p].plot(steps, [r["train_by_horizon"][str(h)] for r in history], marker="o", label="Train"); axes[p].plot(steps, [r["valid"]["by_horizon"][str(h)] for r in history], marker="o", label="Valid"); axes[p].set_title(f"{h}m residual Huber"); axes[p].grid(alpha=.25); axes[p].legend()
    fig.tight_layout(); fig.savefig(output / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png", dpi=160); plt.close(fig)


def _terminal_design(batch, vocab: int):
    stock_usable = batch["available"][:, -1] & ~batch["missing"][:, -1]
    market_usable = batch["market_available"][:, -1] & ~batch["market_missing"][:, -1]
    industry = functional.one_hot(batch["industry_id"].clamp(0, vocab - 1), num_classes=vocab).float()
    minute = batch["minute_index"][:, -1].float(); phase = 2 * math.pi * minute / 240.0
    return torch.cat((torch.ones((len(minute), 1)), batch["values"][:, -1], stock_usable.float(), batch["slow_values"], batch["slow_available"].float(), batch["market_values"][:, -1], market_usable.float(), industry, torch.sin(phase)[:, None], torch.cos(phase)[:, None]), dim=1)


def _fit_ridge(data, vocab: int, output: Path):
    count = min(RIDGE_TRAIN_SAMPLE, len(data)); indices = np.sort(np.random.default_rng(SEED + 17).choice(len(data), count, replace=False)); loader = _loader(Subset(data, indices.tolist()), batch_size=256, workers=8)
    dimension = 1 + 2 * len(DYNAMIC_FEATURES) + 2 * len(SLOW_FEATURES) + 2 * len(MARKET_FEATURES) + vocab + 2
    xtx = np.zeros((2, dimension, dimension), np.float64); xty = np.zeros((dimension, 2), np.float64); rows = np.zeros(2, np.int64)
    for batch in loader:
        x = _terminal_design(batch, vocab).numpy().astype(np.float64); target, _, mask = _focus(batch); y = target.numpy().astype(np.float64); m = mask.numpy()
        for p in range(2):
            use = m[:, p]; xtx[p] += x[use].T @ x[use]; xty[:, p] += x[use].T @ y[use, p]; rows[p] += use.sum()
    penalty = np.eye(dimension); penalty[0, 0] = 0.0
    coefficients = np.column_stack([np.linalg.solve(xtx[p] + penalty, xty[:, p]) for p in range(2)])
    _atomic_json(output / "ridge.json", {"fit_role": "deterministic_train_only_sample", "sample_rows": int(count), "usable_rows": rows.tolist(), "alpha": 1.0, "coefficients": coefficients.tolist()})
    return coefficients


def _prediction_shard(model, data, scalers, coefficients, vocab: int, device, *, rank: int, world: int, output: Path):
    subset = Subset(data, range(rank, len(data), world)); loader = _loader(subset, batch_size=128, workers=8)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("prediction", "target", "mask", "ridge", "momentum", "symbol", "end")}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            on_device = _move(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16): scaled = model(on_device).float().cpu().numpy()
            raw = scaled.copy()
            for p, h in enumerate(FOCUS_HORIZONS):
                stats = scalers["alpha_targets"][str(h)]; raw[:, p] = raw[:, p] * stats["iqr"] + stats["median"]
            _, target, mask = _focus(batch)
            design = _terminal_design(batch, vocab).numpy().astype(np.float64)
            stock_ret5 = batch["values"][:, -1, 1].numpy() * scalers["stock_dynamic"]["stock_ret_5"]["iqr"] + scalers["stock_dynamic"]["stock_ret_5"]["median"]
            market_ret5 = batch["market_values"][:, -1, 1].numpy() * scalers["market_dynamic"]["market_ret_5_ew"]["iqr"] + scalers["market_dynamic"]["market_ret_5_ew"]["median"]
            parts["prediction"].append(raw); parts["target"].append(target.numpy()); parts["mask"].append(mask.numpy()); parts["ridge"].append(design @ coefficients); parts["momentum"].append(stock_ret5 - market_ret5); parts["symbol"].append(batch["symbol_position"].numpy()); parts["end"].append(batch["calendar_index"].numpy())
    np.savez_compressed(output / f"prediction_rank{rank}.npz", **{k: np.concatenate(v) for k, v in parts.items()})


def _average_rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy(np.float64)


def _train_target_means(dataset) -> dict[str, float]:
    """Recompute exact Train residual means without materializing 4.7m sequences."""
    raw = dataset.prepare("train")
    v1 = raw.base.v1
    sums = np.zeros(2, dtype=np.float64); counts = np.zeros(2, dtype=np.int64)
    for position in np.unique(raw.symbol_positions):
        selected = raw.symbol_positions == position
        ends = raw.ends[selected]
        arrays = v1._arrays(int(position))
        for local, (source, horizon) in enumerate(zip(FOCUS_POSITIONS, FOCUS_HORIZONS, strict=True)):
            values = np.asarray(arrays[f"label_return_{horizon}"][ends], dtype=np.float64)
            usable = (
                (arrays[f"label_valid_{horizon}"][ends] > 0.5)
                & np.isfinite(arrays[f"label_target_end_index_{horizon}"][ends])
                & np.isfinite(arrays[f"label_available_index_{horizon}"][ends])
                & (arrays[f"label_target_end_index_{horizon}"][ends] < v1.label_cutoff_index)
                & (arrays[f"label_available_index_{horizon}"][ends] < v1.label_cutoff_index)
                & raw.overlay.target_valid[ends, source]
                & np.isfinite(values)
            )
            residual = values[usable] - raw.overlay.target[ends[usable], source]
            sums[local] += residual.sum(dtype=np.float64); counts[local] += len(residual)
    if (counts <= 0).any():
        raise ResidualTrainingError("Train residual mean has an empty head")
    return {str(h): float(sums[p] / counts[p]) for p, h in enumerate(FOCUS_HORIZONS)}


def _finalize_evaluation(dataset, scalers, coefficients, output: Path):
    shards = [np.load(output / f"prediction_rank{rank}.npz") for rank in range(8)]
    combined = {key: np.concatenate([s[key] for s in shards]) for key in shards[0].files}
    order = np.lexsort((combined["symbol"], combined["end"])); combined = {k: v[order] for k, v in combined.items()}
    raw = dataset.prepare("evaluation"); calendar = raw.provider.calendar[combined["end"]]; symbols = np.asarray(raw.provider.symbols, dtype=object)[combined["symbol"]]
    summary: dict[str, Any] = {"by_horizon": {}}; frames=[]; all_skill=True; all_pearson=True; all_rank=True; positive_ci=0
    train_mean = _train_target_means(dataset)
    train_median = {str(h): float(scalers["alpha_targets"][str(h)]["median"]) for h in FOCUS_HORIZONS}
    for p,h in enumerate(FOCUS_HORIZONS):
        use=combined["mask"][:,p].astype(bool); y=combined["target"][use,p].astype(np.float64); pred=combined["prediction"][use,p].astype(np.float64)
        ridge_stats = scalers["alpha_targets"][str(h)]
        ridge_raw = combined["ridge"][use,p].astype(np.float64) * float(ridge_stats["iqr"]) + float(ridge_stats["median"])
        baselines={"zero":np.zeros(len(y)),"train_mean":np.full(len(y),train_mean[str(h)]),"train_median":np.full(len(y),train_median[str(h)]),"momentum_ret5":combined["momentum"][use].astype(np.float64),"reversal_ret5":-combined["momentum"][use].astype(np.float64),"ridge_terminal":ridge_raw}
        metrics=_metrics(y,pred); baseline_metrics={name:_metrics(y,value) for name,value in baselines.items()}; best_no_info=min(("zero","train_mean","train_median"),key=lambda name:baseline_metrics[name]["rmse"]); skill=1-metrics["rmse"]/baseline_metrics[best_no_info]["rmse"]
        frame=pd.DataFrame({"timestamp":calendar[use],"date":calendar[use].date,"symbol":symbols[use],"horizon":h,"target":y,"prediction":pred,**baselines})
        frame["rank_ic"] = np.nan
        timestamp_ic=[]
        for _,group in frame.groupby("timestamp",sort=False):
            if group["target"].std()>0 and group["prediction"].std()>0: timestamp_ic.append((group["date"].iloc[0],float(np.corrcoef(_average_rank(group["target"].to_numpy()),_average_rank(group["prediction"].to_numpy()))[0,1])))
        daily_rank=pd.DataFrame(timestamp_ic,columns=["date","rank_ic"]).groupby("date")["rank_ic"].mean(); mean_rank=float(daily_rank.mean())
        bootstrap=_bootstrap_daily_skill(frame,baseline=best_no_info,seed=SEED+h); positive_ci += int(bootstrap["ci95_low"]>0); all_skill &= skill>0; all_pearson &= metrics["pearson"]>0; all_rank &= mean_rank>0
        summary["by_horizon"][str(h)]={"model":metrics,"baselines":baseline_metrics,"best_no_information_baseline":best_no_info,"rmse_skill_vs_best_no_information":skill,"rmse_skill_vs_ridge":1-metrics["rmse"]/baseline_metrics["ridge_terminal"]["rmse"],"mean_daily_cross_sectional_rank_ic":mean_rank,"daily_rank_ic_positive_fraction":float((daily_rank>0).mean()),"daily_bootstrap_vs_best_no_information":bootstrap}
        frames.append(frame.drop(columns="rank_ic"))
    gate=bool(all_skill and all_pearson and all_rank and positive_ci>=1); predictions=pd.concat(frames,ignore_index=True); predictions.to_parquet(output/"evaluation_predictions.parquet",index=False)
    daily=[]
    for (date,h),group in predictions.groupby(["date","horizon"],sort=True): daily.append({"date":str(date),"horizon":int(h),**_metrics(group["target"].to_numpy(),group["prediction"].to_numpy())})
    pd.DataFrame(daily).to_csv(output/"daily_metrics.csv",index=False)
    summary.update({"schema_version":"absolute_return_residual_feature_evaluation_v1","decision":"PASS_RESIDUAL_GATE" if gate else "FAIL_RESIDUAL_GATE","positive_day_block_ci_horizons":positive_ci,"evaluation_rows":len(raw),"oracle_market_reconstruction_is_diagnostic_only":True,"april_2026_or_later_read":False})
    _atomic_json(output/"evaluation.json",summary)
    for shard in shards: shard.close()
    return summary


def train(root: Path, output: Path):
    rank,world,local,device=_distributed(); _seed(SEED+rank); dataset=ResidualFeatureDataset(project_root=root)
    if rank==0:
        output.mkdir(parents=True,exist_ok=False); _atomic_json(output/"train_scalers.json",fit_residual_scalers(dataset))
    dist.barrier(); scalers=json.loads((output/"train_scalers.json").read_text()); train_data=dataset.prepare("train",scalers=scalers); valid_full=dataset.prepare("valid_select",scalers=scalers)
    selected=np.sort(np.random.default_rng(SEED+1).choice(len(valid_full),min(VALIDATION_SAMPLE,len(valid_full)),replace=False)); valid=Subset(valid_full,selected.tolist())
    vocab=len(json.loads((root/"data/absolute_return_direct_v1/qlib_provider/industry_vocabulary.json").read_text()))
    network=ResidualFeatureModel(industry_vocab_size=vocab).to(device); model=DistributedDataParallel(network,device_ids=[local],output_device=local); optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-2); schedule=_scheduler(optimizer,max(VALIDATION_STEPS))
    history=[]; best=math.inf; step=cycle=0; numerator=torch.zeros(2,dtype=torch.float64,device=device); denominator=torch.zeros_like(numerator)
    while step<max(VALIDATION_STEPS):
        cycle+=1; sampler=ExactPermutationSampler(len(train_data),rank=rank,world=world,seed=SEED,cycle=cycle); loader=_loader(train_data,batch_size=64,workers=8,sampler=sampler); model.train()
        for batch in loader:
            batch=_move(batch,device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16): prediction=model(batch); loss,error,mask=_loss(prediction,batch,world=world)
            numerator+=(error*mask).sum(dim=0).double(); denominator+=mask.sum(dim=0).double(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step(); schedule.step(); step+=1
            if step in VALIDATION_STEPS:
                dist.all_reduce(numerator); dist.all_reduce(denominator); train_values=numerator/denominator; valid_metric=_valid_loss(model,valid,device,rank=rank,world=world); record={"step":step,"train_window_huber":float(train_values.mean()),"train_by_horizon":{str(h):float(train_values[p]) for p,h in enumerate(FOCUS_HORIZONS)},"valid":valid_metric,"learning_rate":float(optimizer.param_groups[0]["lr"])}; history.append(record); numerator.zero_(); denominator.zero_(); improved=valid_metric["equal_head_standardized_huber"]<best
                if improved: best=valid_metric["equal_head_standardized_huber"]
                if rank==0:
                    _atomic_json(output/"loss_curve.json",history)
                    if improved:_atomic_checkpoint(output/"best.pt",{"schema_version":"absolute_return_residual_feature_checkpoint_v1","step":step,"model_state":network.state_dict(),"selection_metric":valid_metric,"scalers_sha256":scalers["scaler_sha256"],"parameter_count":network.parameter_count,"world_size":world,"global_batch_size":64*world,"precision":"BF16","april_2026_or_later_read":False})
                model.train()
            if step>=max(VALIDATION_STEPS):break
    if rank==0:
        _atomic_checkpoint(output/"last.pt",{"schema_version":"absolute_return_residual_feature_resume_v1","step":step,"model_state":network.state_dict(),"optimizer_state":optimizer.state_dict(),"scheduler_state":schedule.state_dict(),"scalers_sha256":scalers["scaler_sha256"],"april_2026_or_later_read":False}); _plot(history,output)
    dist.barrier(); payload=torch.load(output/"best.pt",map_location="cpu",weights_only=False); network.load_state_dict(payload["model_state"],strict=True)
    if rank==0: coefficients=_fit_ridge(train_data,vocab,output)
    dist.barrier(); coefficients=np.asarray(json.loads((output/"ridge.json").read_text())["coefficients"],np.float64); evaluation_data=dataset.prepare("evaluation",scalers=scalers); _prediction_shard(network,evaluation_data,scalers,coefficients,vocab,device,rank=rank,world=world,output=output); dist.barrier()
    if rank==0:
        evaluation=_finalize_evaluation(dataset,scalers,coefficients,output); best_record=min(history,key=lambda x:x["valid"]["equal_head_standardized_huber"]); _atomic_json(output/"manifest.json",{"schema_version":"absolute_return_residual_feature_manifest_v1","experiment_id":EXPERIMENT_ID,"decision":evaluation["decision"],"samples":{"train":len(train_data),"valid_select_full":len(valid_full),"valid_select_fixed":len(valid),"evaluation":len(evaluation_data)},"validation_steps":list(VALIDATION_STEPS),"best_step":best_record["step"],"best_valid_equal_head_standardized_huber":best,"best_checkpoint_sha256":_sha256(output/"best.pt"),"last_checkpoint_sha256":_sha256(output/"last.pt"),"evaluation_sha256":_sha256(output/"evaluation.json"),"scaler_sha256":scalers["scaler_sha256"],"april_2026_or_later_read":False}); print(json.dumps({"decision":evaluation["decision"],"best_step":best_record["step"],"metrics":evaluation["by_horizon"]},ensure_ascii=False))
    dist.barrier()


__all__=["train"]
