#!/usr/bin/env python3
"""Formal eight-GPU V2 hierarchical 120-minute training and transfer gate."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as functional
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from qlib.contrib.data.cross_sectional_alpha_v1.metrics import cross_sectional_metrics, point_metrics
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v1.sampler import TimeCellDistributedBatchSampler
from qlib.contrib.data.cross_sectional_alpha_v2.dataset import HierarchicalRawDataset, HierarchicalScaledDataset
from qlib.contrib.model.cross_sectional_alpha_v2 import (
    HierarchicalTinyPatchTST,
    deterministic_full_signal_pairwise_logistic_loss,
    within_signal_pairwise_logistic_loss,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v2/config.json"
CONFIG_VALUE = json.loads(CONFIG.read_text(encoding="utf-8"))
RUN = ROOT / CONFIG_VALUE["roots"]["artifact_root"]
PREP = RUN / "preparation"
SANITY = RUN / "sanity/manifest.json"
PROFILE = RUN / "runtime_profile/manifest.json"
BASELINE = RUN / "baselines/manifest.json"
OUTPUT = RUN / "training_120m"
DOC = ROOT / "docs/cross_sectional_alpha_v2"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n"); temporary = Path(stream.name)
    os.replace(temporary, path)


def atomic_torch(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream: temporary = Path(stream.name)
    torch.save(value, temporary); os.replace(temporary, path)


def inputs(batch, device):
    return {name: batch[name].to(device, non_blocking=True) for name in (
        "values", "available", "missing", "padding", "minute_index", "session_index",
        "slow_values", "slow_available", "industry_id",
    )}


def loss_terms(model, batch, device):
    output = model(**inputs(batch, device)).float(); industry, residual = output[:, 0], output[:, 1]; final = industry + residual
    target = batch["target"].to(device, non_blocking=True).float()
    industry_target = batch["industry_component_target"].to(device, non_blocking=True).float()
    residual_target = batch["stock_residual_target"].to(device, non_blocking=True).float()
    final_huber = functional.huber_loss(final, target, delta=1.0)
    industry_huber = functional.huber_loss(industry, industry_target, delta=1.0)
    residual_huber = functional.huber_loss(residual, residual_target, delta=1.0)
    pairwise = within_signal_pairwise_logistic_loss(final, target, batch["calendar_index"].to(device).long())
    total = final_huber + .5 * industry_huber + .5 * residual_huber + .2 * pairwise
    return total, final_huber, industry_huber, residual_huber, pairwise


class RankPartition(Dataset):
    def __init__(self, base, rank, world): self.base = base; self.indices = np.arange(rank, len(base), world, dtype=np.int64)
    def __len__(self): return len(self.indices)
    def __getitem__(self, item): return self.base[int(self.indices[item])]


def eval_loader(data, rank, world, workers):
    return DataLoader(RankPartition(data, rank, world), batch_size=256, shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)


def gather_frame(model, loader, raw, scalers, device, rank, world, tag):
    model.eval(); names = ("prediction", "industry_prediction", "residual_prediction", "target", "industry_target", "residual_target", "raw_target", "calendar_index", "symbol_position", "industry_id", "minute_slot", "turnover_t1", "market_cap_log")
    parts = {name: [] for name in names}; sums = np.zeros(5); local_rows = 0
    target_stats = scalers["hierarchical_targets"]; iqr = float(target_stats["common_iqr"])
    with torch.no_grad():
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16): output = model(**inputs(batch, device)).float()
            industry, residual = output[:, 0], output[:, 1]; final = industry + residual
            target_device = batch["target"].to(device, non_blocking=True).float()
            industry_target_device = batch["industry_component_target"].to(device, non_blocking=True).float()
            residual_target_device = batch["stock_residual_target"].to(device, non_blocking=True).float()
            final_huber = functional.huber_loss(final, target_device, delta=1.0)
            industry_huber = functional.huber_loss(industry, industry_target_device, delta=1.0)
            residual_huber = functional.huber_loss(residual, residual_target_device, delta=1.0)
            pairwise = within_signal_pairwise_logistic_loss(
                final, target_device, batch["calendar_index"].to(device).long()
            )
            values = (
                final_huber + .5 * industry_huber + .5 * residual_huber + .2 * pairwise,
                final_huber, industry_huber, residual_huber, pairwise,
            )
            count = len(batch["target"]); sums += np.asarray([float(value) for value in values]) * count; local_rows += count
            parts["industry_prediction"].append((industry.cpu().numpy() * iqr + float(target_stats["industry_center"])).astype(np.float32))
            parts["residual_prediction"].append((residual.cpu().numpy() * iqr + float(target_stats["residual_center"])).astype(np.float32))
            parts["prediction"].append((final.cpu().numpy() * iqr + float(target_stats["pool_center"])).astype(np.float32))
            parts["industry_target"].append((batch["industry_component_target"].numpy() * iqr + float(target_stats["industry_center"])).astype(np.float32))
            parts["residual_target"].append((batch["stock_residual_target"].numpy() * iqr + float(target_stats["residual_center"])).astype(np.float32))
            parts["target"].append((batch["target"].numpy() * iqr + float(target_stats["pool_center"])).astype(np.float32))
            for name in ("raw_target", "calendar_index", "symbol_position", "industry_id"): parts[name].append(batch[name].numpy())
            parts["minute_slot"].append(batch["minute_index"][:, -1].numpy()); parts["turnover_t1"].append(batch["turnover_t1_raw"].numpy()); parts["market_cap_log"].append(batch["market_cap_log_raw"].numpy())
    totals = torch.tensor([*sums, local_rows], dtype=torch.float64, device=device); dist.all_reduce(totals)
    losses = dict(zip(("total", "final_huber", "industry_huber", "residual_huber", "pairwise"), (totals[:5] / totals[5]).cpu().tolist(), strict=True))
    shard_dir = OUTPUT / ".shards" / tag; shard_dir.mkdir(parents=True, exist_ok=True); np.savez_compressed(shard_dir / f"rank_{rank}.npz", **{name: np.concatenate(values) for name, values in parts.items()}); dist.barrier()
    frame = None
    if rank == 0:
        gathered = {name: [] for name in names}
        for peer in range(world):
            with np.load(shard_dir / f"rank_{peer}.npz") as data:
                for name in names: gathered[name].append(data[name])
        frame = pd.DataFrame({name: np.concatenate(values) for name, values in gathered.items()})
        calendar = frame["calendar_index"].to_numpy(dtype=np.int64); frame["date"] = raw.base.provider.calendar[calendar].normalize().strftime("%Y-%m-%d")
        frame.sort_values(["calendar_index", "symbol_position"], inplace=True, ignore_index=True)
        pairwise = deterministic_full_signal_pairwise_logistic_loss(
            frame["prediction"].to_numpy(dtype=np.float64) / iqr,
            frame["target"].to_numpy(dtype=np.float64) / iqr,
            frame["calendar_index"].to_numpy(dtype=np.int64),
            pairs_per_signal=int(CONFIG_VALUE["training"]["validation_pairwise_pairs_per_signal"]),
            seed=int(CONFIG_VALUE["training"]["validation_pairwise_seed"]),
            minimum_rank_distance=float(CONFIG_VALUE["loss"]["pair_minimum_rank_distance"]),
            temperature=float(CONFIG_VALUE["loss"]["pairwise_temperature"]),
        )
        losses["pairwise"] = pairwise
        losses["total"] = (
            losses["final_huber"] + .5 * losses["industry_huber"]
            + .5 * losses["residual_huber"] + .2 * pairwise
        )
        for peer in range(world): (shard_dir / f"rank_{peer}.npz").unlink()
        shard_dir.rmdir()
    dist.barrier(); return frame, losses


def metric_bundle(frame, seed):
    final_cross, final_signal, final_daily = cross_sectional_metrics(frame, block_length=5, bootstrap_replicates=5000, bootstrap_seed=seed)
    residual_frame = frame.assign(prediction=frame["residual_prediction"], target=frame["residual_target"], raw_target=frame["residual_target"])
    residual_cross, residual_signal, residual_daily = cross_sectional_metrics(residual_frame, block_length=5, bootstrap_replicates=5000, bootstrap_seed=seed + 1)
    return {"point": point_metrics(frame["target"], frame["prediction"]), "cross_sectional": final_cross, "within_industry": residual_cross, "industry_component_point": point_metrics(frame["industry_target"], frame["industry_prediction"]), "stock_residual_point": point_metrics(frame["residual_target"], frame["residual_prediction"])}, final_signal, final_daily, residual_signal, residual_daily


def grouped(frame, segment):
    work = frame.copy(); work["turnover_band"] = pd.cut(work["turnover_t1"], [5, 7.5, 10, 12.5, 15], include_lowest=True).astype(str)
    work["market_cap_band"] = pd.qcut(work["market_cap_log"].replace([np.inf, -np.inf], np.nan).rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    rows = []
    for column in ("date", "minute_slot", "industry_id", "turnover_band", "market_cap_band"):
        for value, group in work.groupby(column, observed=True, dropna=False):
            if len(group) < 20: continue
            rows.append({"segment": segment, "group_type": column, "group_value": str(value), **point_metrics(group["target"], group["prediction"])})
    return pd.DataFrame(rows)


def plot_curves(history, best_step):
    train = [row for row in history if row.get("train_total") is not None]; valid = [row for row in history if row.get("valid_total") is not None]
    for filename, fields, title in (
        ("TRAIN_VALID_LOSS_CURVE.png", [("train_total", "Train total"), ("valid_total", "Valid total")], "V2 Train/Valid composite loss"),
        ("PER_HEAD_TRAIN_VALID_LOSS_CURVES.png", [("train_final_huber", "Train final"), ("valid_final_huber", "Valid final"), ("train_industry_huber", "Train industry"), ("valid_industry_huber", "Valid industry"), ("train_residual_huber", "Train residual"), ("valid_residual_huber", "Valid residual")], "V2 component Train/Valid Huber"),
    ):
        figure, axis = plt.subplots(figsize=(10, 5.5))
        for field, label in fields:
            source = train if field.startswith("train") else valid
            axis.plot([row["global_step"] for row in source], [row[field] for row in source], marker="o" if field.startswith("valid") else None, label=label)
        axis.axvline(best_step, color="tab:red", linestyle="--", label=f"best {best_step}"); axis.grid(alpha=.25); axis.legend(); axis.set(xlabel="optimizer step", ylabel="loss", title=title); figure.tight_layout()
        for root in (OUTPUT, DOC): figure.savefig(root / filename, dpi=180)
        plt.close(figure)


def main():
    dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size(); local = int(os.environ["LOCAL_RANK"])
    if world != 8: raise RuntimeError("V2 formal training requires 8 GPUs")
    torch.cuda.set_device(local); device = torch.device("cuda", local); config = json.loads(CONFIG.read_text()); spec = config["training"]
    seed = spec["seed"]; random.seed(seed + rank); np.random.seed(seed + rank); torch.manual_seed(seed + rank)
    for path, decision in ((PREP / "manifest.json", "PASS_V2_PREPARATION"), (SANITY, "PASS_V2_SANITY"), (PROFILE, "PASS_V2_RUNTIME_PROFILE"), (BASELINE, "PASS_V2_EXACT_POPULATION_BASELINES")):
        if json.loads(path.read_text())["decision"] != decision: raise RuntimeError(f"upstream gate failed: {path}")
    scalers = json.loads((PREP / "train_scalers.json").read_text()); segments = {"train": tuple(config["time_protocol"]["train"]), "select_valid": tuple(config["time_protocol"]["select_valid"]), **{name: tuple(value) for name, value in config["time_protocol"]["temporal_transfer"].items()}}
    raw_train = HierarchicalRawDataset(config_path=CONFIG, start=segments["train"][0], end=segments["train"][1]); train = HierarchicalScaledDataset(raw_train, scalers)
    raw_valid = HierarchicalRawDataset(config_path=CONFIG, start=segments["select_valid"][0], end=segments["select_valid"][1]); valid = HierarchicalScaledDataset(raw_valid, scalers)
    sampler = TimeCellDistributedBatchSampler(raw_train.ends, batch_size_per_rank=spec["batch_size_per_rank"], world_size=world, rank=rank, seed=seed)
    train_loader = DataLoader(train, batch_sampler=sampler, num_workers=spec["workers_per_rank"], pin_memory=True, persistent_workers=True, prefetch_factor=4); valid_loader = eval_loader(valid, rank, world, spec["workers_per_rank"])
    network = HierarchicalTinyPatchTST(industry_vocab_size=int(raw_train.base.provider.catalog["coverage"]["industry_vocabulary"])).to(device); model = DistributedDataParallel(network, device_ids=[local])
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["peak_learning_rate"], weight_decay=spec["weight_decay"]); total_steps = len(sampler) * spec["epochs"]; warmup = round(total_steps * spec["warmup_fraction"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(1e-8, (step + 1) / warmup) if step < warmup else .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))
    contract = {
        "schema_version": "cross_sectional_alpha_v2_training_contract_v2",
        "config_sha256": sha256_file(CONFIG),
        "preparation_sha256": sha256_file(PREP / "manifest.json"),
        "sanity_sha256": sha256_file(SANITY),
        "runtime_sha256": sha256_file(PROFILE),
        "baseline_sha256": sha256_file(BASELINE),
        "seed": seed,
        "steps": total_steps,
        "validation_interval": spec["validation_interval_steps"],
        "validation_population": "full_fixed_select_valid_predictions_huber_and_rank_metrics",
        "validation_pairwise_population": spec["validation_pairwise_population"],
        "validation_pairwise_pairs_per_signal": spec["validation_pairwise_pairs_per_signal"],
        "validation_pairwise_seed": spec["validation_pairwise_seed"],
        "selection": spec["selection"],
        "april_or_later_read": False,
    }
    if rank == 0: OUTPUT.mkdir(parents=True, exist_ok=True); DOC.mkdir(parents=True, exist_ok=True); atomic_json(OUTPUT / "training_contract.json", contract)
    dist.barrier(); history = []; best_key = (-1, -math.inf, -math.inf, -math.inf); best_step = -1; started = time.time()
    initial_frame, initial_losses = gather_frame(model, valid_loader, raw_valid, scalers, device, rank, world, "step_0")
    if rank == 0:
        initial_metrics, *_ = metric_bundle(initial_frame, seed); history.append({"global_step": 0, **{f"valid_{key}": value for key, value in initial_losses.items()}, "valid_daily_rank_ic": initial_metrics["cross_sectional"]["daily_rank_ic"], "selectable": False}); atomic_json(OUTPUT / "loss_curve.json", history)
    running = np.zeros(6); global_step = 0; model.train()
    for epoch in range(spec["epochs"]):
        sampler.set_epoch(epoch)
        for batch_index, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16): values = loss_terms(model, batch, device)
            values[0].backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(), spec["gradient_clip_norm"]); optimizer.step(); scheduler.step(); global_step += 1
            count = len(batch["target"]); running[:5] += np.asarray([float(value.detach()) for value in values]) * count; running[5] += count
            if global_step % spec["validation_interval_steps"] and global_step != total_steps: continue
            aggregate = torch.tensor(running, dtype=torch.float64, device=device); dist.all_reduce(aggregate); train_losses = dict(zip(("total", "final_huber", "industry_huber", "residual_huber", "pairwise"), (aggregate[:5] / aggregate[5]).cpu().tolist(), strict=True)); running[:] = 0
            frame, valid_losses = gather_frame(model, valid_loader, raw_valid, scalers, device, rank, world, f"step_{global_step}")
            metric = 0.0; selected = False
            if rank == 0:
                result, signal, daily, residual_signal, residual_daily = metric_bundle(frame, seed + global_step); cross = result["cross_sectional"]
                eligible = int(cross["top20_minus_middle"] is not None and cross["top20_minus_middle"] > 0); key = (eligible, float(cross["daily_rank_ic"]), -valid_losses["final_huber"], -global_step)
                if key > best_key:
                    best_key = key; best_step = global_step; selected = True
                    frame.to_parquet(OUTPUT / "best_select_valid_predictions.parquet", index=False); signal.to_csv(OUTPUT / "best_select_valid_signal_metrics.csv", index=False); daily.to_csv(OUTPUT / "best_select_valid_daily_metrics.csv", index=False); residual_signal.to_csv(OUTPUT / "best_select_valid_residual_signal_metrics.csv", index=False); residual_daily.to_csv(OUTPUT / "best_select_valid_residual_daily_metrics.csv", index=False); atomic_json(OUTPUT / "best_select_valid_metrics.json", result)
                    atomic_torch(OUTPUT / "best.pt", {"schema_version": "cross_sectional_alpha_v2_checkpoint_v1", "global_step": global_step, "epoch": epoch, "next_batch_index": batch_index + 1, "model": model.module.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "selection_key": key, "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json")})
                atomic_torch(OUTPUT / "latest.pt", {"schema_version": "cross_sectional_alpha_v2_checkpoint_v1", "global_step": global_step, "epoch": epoch, "next_batch_index": batch_index + 1, "model": model.module.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "selection_key": key, "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json")})
                row = {"global_step": global_step, **{f"train_{name}": value for name, value in train_losses.items()}, **{f"valid_{name}": value for name, value in valid_losses.items()}, "valid_daily_rank_ic": cross["daily_rank_ic"], "valid_top10_minus_middle": cross["top10_minus_middle"], "valid_top20_minus_middle": cross["top20_minus_middle"], "valid_within_industry_rank_ic": result["within_industry"]["daily_rank_ic"], "learning_rate": optimizer.param_groups[0]["lr"], "gradient_norm": float(grad), "selected_best": selected}; history.append(row); atomic_json(OUTPUT / "loss_curve.json", history); print(json.dumps(row, ensure_ascii=False), flush=True)
            dist.barrier(); model.train()
    checkpoint = torch.load(OUTPUT / "best.pt", map_location=device, weights_only=False); model.module.load_state_dict(checkpoint["model"]); segment_results = {}; grouped_parts = []
    for number, (name, bounds) in enumerate(segments.items()):
        raw = raw_valid if name == "select_valid" else HierarchicalRawDataset(config_path=CONFIG, start=bounds[0], end=bounds[1]); data = valid if name == "select_valid" else HierarchicalScaledDataset(raw, scalers); loader = valid_loader if name == "select_valid" else eval_loader(data, rank, world, spec["workers_per_rank"])
        frame, losses = gather_frame(model, loader, raw, scalers, device, rank, world, f"final_{name}")
        if rank == 0:
            result, signal, daily, residual_signal, residual_daily = metric_bundle(frame, seed + 20000 + number); result["losses"] = losses; segment_results[name] = result
            frame.to_parquet(OUTPUT / f"{name}_predictions.parquet", index=False); signal.to_csv(OUTPUT / f"{name}_signal_metrics.csv", index=False); daily.to_csv(OUTPUT / f"{name}_daily_metrics.csv", index=False); residual_signal.to_csv(OUTPUT / f"{name}_residual_signal_metrics.csv", index=False); residual_daily.to_csv(OUTPUT / f"{name}_residual_daily_metrics.csv", index=False); grouped_parts.append(grouped(frame, name))
    if rank == 0:
        grouped_frame = pd.concat(grouped_parts, ignore_index=True); grouped_frame.to_csv(OUTPUT / "BEST_CHECKPOINT_GROUPED_METRICS.csv", index=False); grouped_frame.to_csv(DOC / "BEST_CHECKPOINT_GROUPED_METRICS.csv", index=False); plot_curves(history, best_step)
        baseline = json.loads(BASELINE.read_text())["results"]; gate_rows = []
        for name in ("select_valid", "february", "march"):
            cross = segment_results[name]["cross_sectional"]; within = segment_results[name]["within_industry"]; ridge = baseline[name]["final_pool_relative"]["cross_sectional"]
            gate_rows.append({"segment": name, "model_rank_ic": cross["daily_rank_ic"], "ridge_rank_ic": ridge["daily_rank_ic"], "increment": cross["daily_rank_ic"] - ridge["daily_rank_ic"], "rank_ic_block_lower": cross["daily_rank_ic_block_lower_95"], "top10_minus_middle": cross["top10_minus_middle"], "top20_minus_middle": cross["top20_minus_middle"], "within_industry_rank_ic": within["daily_rank_ic"], "within_industry_block_lower": within["daily_rank_ic_block_lower_95"], "top10_absolute": cross["top10_actual_absolute_return"]})
        gate = pd.DataFrame(gate_rows); gate.to_csv(OUTPUT / "continuation_gate.csv", index=False)
        pass_gate = bool((gate["rank_ic_block_lower"] > 0).all() and (gate["top10_minus_middle"] > 0).all() and (gate["top20_minus_middle"] > 0).all() and (gate["within_industry_block_lower"] > 0).all() and (gate["increment"] > 0).sum() >= 2 and gate["increment"].mean() >= .002)
        decision = "PASS_V2_120M_DEVELOPMENT" if pass_gate else "FAIL_V2_120M_STOP_NO_MULTI_HORIZON_NO_APRIL"
        manifest = {"schema_version": "cross_sectional_alpha_v2_training_manifest_v1", "decision": decision, "best_step": best_step, "best_selection_key": best_key, "segments": segment_results, "gate_rows": gate_rows, "runtime_seconds": time.time() - started, "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json"), "best_checkpoint_sha256": sha256_file(OUTPUT / "best.pt"), "latest_checkpoint_sha256": sha256_file(OUTPUT / "latest.pt"), "loss_curve_sha256": sha256_file(OUTPUT / "loss_curve.json"), "april_or_later_read": False, "multi_horizon_refit_strategy_backtest_trading_push_executed": False}; atomic_json(OUTPUT / "manifest.json", manifest)
        point_rows = []
        for name, result in segment_results.items(): point_rows.append({"segment": name, **result["point"], **{f"rank_{key}": value for key, value in result["cross_sectional"].items()}})
        points = pd.DataFrame(point_rows)
        report = f"# Cross-sectional Alpha V2 — 120m训练报告\n\n结论：`{decision}`。最佳checkpoint step `{best_step}`。\n\n## 门禁\n\n{gate.to_markdown(index=False, floatfmt='.6f')}\n\n## 点预测与排序\n\n{points[['segment','rmse','accuracy','balanced_accuracy','auc','mcc','rank_daily_rank_ic','rank_top10_minus_middle','rank_top20_minus_middle','rank_top10_actual_absolute_return']].to_markdown(index=False, floatfmt='.6f')}\n\nApril及以后未读取；未执行多horizon、refit、策略、回测、交易或推送。\n\n![loss](TRAIN_VALID_LOSS_CURVE.png)\n\n![components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"; (DOC / "TRAINING_REPORT.md").write_text(report, encoding="utf-8"); print(json.dumps({"decision": decision, "best_step": best_step}, ensure_ascii=False), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__": main()
