#!/usr/bin/env python3
"""Train and evaluate the bounded 120-minute cross-sectional PatchTST."""

from __future__ import annotations

import hashlib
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
from torch.utils.data import DataLoader, Dataset, Subset

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    CrossSectionalRawDataset,
    CrossSectionalScaledDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v1.metrics import (
    cross_sectional_metrics,
    point_metrics,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v1.sampler import TimeCellDistributedBatchSampler
from qlib.contrib.model.cross_sectional_alpha_v1 import TinyPatchTSTCrossSectional


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "examples/cross_sectional_alpha_v1/config.json"
SCALERS_PATH = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/preparation/train_scalers.json"
SANITY_PATH = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/sanity/manifest.json"
PROFILE_PATH = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/runtime_profile/manifest.json"
BASELINE_PATH = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/baselines/baseline_report.json"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/stage1_120m"
DOC = ROOT / "docs/cross_sectional_alpha_v1"
SEED = 20260822


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _atomic_torch(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    torch.save(value, temporary)
    os.replace(temporary, path)


def _inputs(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: batch[name].to(device, non_blocking=True)
        for name in (
            "values", "available", "missing", "padding", "minute_index",
            "session_index", "slow_values", "slow_available", "industry_id",
        )
    }


def _training_contract(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "cross_sectional_alpha_v1_stage1_training_contract_v1",
        "experiment_id": "cross_sectional_alpha_v1",
        "stage": "bounded_120m_sequence_test",
        "seed": SEED,
        "config_sha256": sha256_file(CONFIG_PATH),
        "scalers_sha256": sha256_file(SCALERS_PATH),
        "sanity_manifest_sha256": sha256_file(SANITY_PATH),
        "runtime_profile_sha256": sha256_file(PROFILE_PATH),
        "baseline_report_sha256": sha256_file(BASELINE_PATH),
        "optimization": config["training"] | {
            "schedule": "linear_warmup_then_cosine_to_zero",
            "initial_checkpoint_not_selectable": True,
            "validation_batch_size_per_rank": 256,
            "bootstrap_block_sessions": 5,
            "bootstrap_replicates": 5000,
        },
        "no_april_or_later_read": True,
        "no_strategy_backtest_trading_refit_push": True,
    }


def _seed(rank: int) -> None:
    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)


class _RankPartition(Dataset):
    def __init__(self, base: Dataset, rank: int, world: int) -> None:
        self.base = base
        self.indices = np.arange(rank, len(base), world, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        return self.base[int(self.indices[item])]


def _loader(dataset: Dataset, *, rank: int, world: int, workers: int) -> DataLoader:
    return DataLoader(
        _RankPartition(dataset, rank, world),
        batch_size=256,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )


def _gather_frame(
    model: DistributedDataParallel,
    loader: DataLoader,
    raw: CrossSectionalRawDataset,
    scalers: dict[str, Any],
    device: torch.device,
    *,
    rank: int,
    world: int,
    tag: str,
) -> tuple[pd.DataFrame | None, float]:
    model.eval()
    parts: dict[str, list[np.ndarray]] = {
        name: [] for name in (
            "prediction", "target", "raw_target", "calendar_index", "symbol_position",
            "industry_id", "minute_slot", "turnover_t1", "market_cap_log",
        )
    }
    loss_sum, rows = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(**_inputs(batch, device)).squeeze(1).float()
            target = batch["target"].to(device, non_blocking=True).float()
            loss_sum += float(functional.huber_loss(prediction, target, delta=1.0, reduction="sum"))
            rows += len(target)
            target_stats = scalers["target"]
            physical = prediction.cpu().numpy() * float(target_stats["iqr"]) + float(target_stats["median"])
            parts["prediction"].append(physical.astype(np.float32))
            parts["target"].append((batch["target"].numpy() * float(target_stats["iqr"]) + float(target_stats["median"])).astype(np.float32))
            for name in ("raw_target", "calendar_index", "symbol_position", "industry_id"):
                parts[name].append(batch[name].numpy())
            parts["minute_slot"].append(batch["minute_index"][:, -1].numpy())
            parts["turnover_t1"].append(batch["turnover_t1_raw"].numpy())
            parts["market_cap_log"].append(batch["market_cap_log_raw"].numpy())
    totals = torch.tensor([loss_sum, float(rows)], dtype=torch.float64, device=device)
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    standardized_huber = float(totals[0] / totals[1])
    shard_dir = OUTPUT / ".evaluation_shards" / tag
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard = shard_dir / f"rank_{rank}.npz"
    np.savez_compressed(shard, **{name: np.concatenate(values) for name, values in parts.items()})
    dist.barrier()
    frame = None
    if rank == 0:
        gathered: dict[str, list[np.ndarray]] = {name: [] for name in parts}
        for peer in range(world):
            with np.load(shard_dir / f"rank_{peer}.npz") as data:
                for name in gathered:
                    gathered[name].append(data[name])
        values = {name: np.concatenate(chunks) for name, chunks in gathered.items()}
        calendar = values["calendar_index"].astype(np.int64)
        frame = pd.DataFrame(values)
        frame["date"] = raw.provider.calendar[calendar].normalize().strftime("%Y-%m-%d")
        frame.sort_values(["calendar_index", "symbol_position"], inplace=True, ignore_index=True)
        for peer in range(world):
            (shard_dir / f"rank_{peer}.npz").unlink()
        shard_dir.rmdir()
    dist.barrier()
    return frame, standardized_huber


def _metrics(frame: pd.DataFrame, *, seed: int) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    cross, signal, daily = cross_sectional_metrics(
        frame,
        block_length=5,
        bootstrap_replicates=5000,
        bootstrap_seed=seed,
    )
    return {"point": point_metrics(frame["target"], frame["prediction"]), "cross_sectional": cross}, signal, daily


def _grouped(frame: pd.DataFrame, segment: str) -> pd.DataFrame:
    work = frame.copy()
    work["turnover_band"] = pd.cut(work["turnover_t1"], [5, 7.5, 10, 12.5, 15], include_lowest=True).astype(str)
    finite_cap = work["market_cap_log"].replace([np.inf, -np.inf], np.nan)
    work["market_cap_band"] = pd.qcut(finite_cap.rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    rows = []
    for column in ("date", "minute_slot", "industry_id", "turnover_band", "market_cap_band"):
        for value, group in work.groupby(column, observed=True, dropna=False):
            if len(group) < 20:
                continue
            metric = point_metrics(group["target"].to_numpy(), group["prediction"].to_numpy())
            rows.append({"segment": segment, "group_type": column, "group_value": str(value), **metric})
    return pd.DataFrame(rows)


def _ridge_metrics() -> dict[str, dict[str, Any]]:
    report = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    return {
        row["segment"]: row["metrics"]
        for row in report["metrics"]
        if row["estimator"] == "streaming_Ridge"
    }


def _plot(history: list[dict[str, Any]]) -> None:
    evaluated = [item for item in history if item.get("valid_standardized_huber") is not None]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    trained = [item for item in history if item.get("train_interval_standardized_huber") is not None]
    axis.plot([x["global_step"] for x in trained], [x["train_interval_standardized_huber"] for x in trained], label="Train 120m")
    axis.plot([x["global_step"] for x in evaluated], [x["valid_standardized_huber"] for x in evaluated], marker="o", label="Valid 120m")
    axis.set(xlabel="optimizer step", ylabel="standardized Huber", title="Cross-sectional 120m Train/Valid loss")
    axis.grid(alpha=.25); axis.legend(); figure.tight_layout()
    figure.savefig(DOC / "TRAIN_VALID_LOSS_CURVE.png", dpi=180); plt.close(figure)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot([x["global_step"] for x in trained], [x["train_interval_standardized_huber"] for x in trained], label="Train h120")
    axis.plot([x["global_step"] for x in evaluated], [x["valid_standardized_huber"] for x in evaluated], marker="o", label="Valid h120")
    axis.set(xlabel="optimizer step", ylabel="standardized Huber", title="Per-head Train/Valid loss (h120)")
    axis.grid(alpha=.25); axis.legend(); figure.tight_layout()
    figure.savefig(DOC / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png", dpi=180); plt.close(figure)


def main() -> None:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError("training contract requires eight GPUs")
    torch.cuda.set_device(local); device = torch.device("cuda", local); _seed(rank)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    scalers = json.loads(SCALERS_PATH.read_text(encoding="utf-8"))
    sanity = json.loads(SANITY_PATH.read_text(encoding="utf-8"))
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    if sanity["decision"] != "PASS_ALL_SANITY_CHECKS" or profile["decision"] != "PASS_RUNTIME_PROFILE":
        raise RuntimeError("pre-training gates are not PASS")
    contract = _training_contract(config)
    if rank == 0:
        OUTPUT.mkdir(parents=True, exist_ok=True); DOC.mkdir(parents=True, exist_ok=True)
        _atomic_json(OUTPUT / "training_contract.json", contract)
    dist.barrier()
    segments = {
        "train": tuple(config["time_protocol"]["train"]),
        "select_valid": tuple(config["time_protocol"]["select_valid"]),
        **{name: tuple(value) for name, value in config["time_protocol"]["temporal_transfer"].items()},
    }
    raw_train = CrossSectionalRawDataset(config_path=CONFIG_PATH, start=segments["train"][0], end=segments["train"][1])
    train = CrossSectionalScaledDataset(raw_train, scalers)
    raw_valid = CrossSectionalRawDataset(config_path=CONFIG_PATH, start=segments["select_valid"][0], end=segments["select_valid"][1])
    valid = CrossSectionalScaledDataset(raw_valid, scalers)
    training = config["training"]
    sampler = TimeCellDistributedBatchSampler(raw_train.ends, batch_size_per_rank=int(training["batch_size_per_rank"]), world_size=world, rank=rank, seed=SEED)
    train_loader = DataLoader(train, batch_sampler=sampler, num_workers=int(training["workers_per_rank"]), pin_memory=True, persistent_workers=True, prefetch_factor=4)
    valid_loader = _loader(valid, rank=rank, world=world, workers=int(training["workers_per_rank"]))
    vocab = int(raw_train.provider.catalog["coverage"]["industry_vocabulary"])
    network = TinyPatchTSTCrossSectional(industry_vocab_size=vocab, horizons=(120,)).to(device)
    model = DistributedDataParallel(network, device_ids=[local], output_device=local)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["peak_learning_rate"]), weight_decay=float(training["weight_decay"]))
    total_steps = len(sampler) * int(training["epochs"]); warmup = max(1, round(total_steps * float(training["warmup_fraction"])))
    def factor(step: int) -> float:
        if step < warmup: return max(1e-8, (step + 1) / warmup)
        return .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    history: list[dict[str, Any]] = []
    best_metric, best_loss, best_step = -math.inf, math.inf, -1
    started = time.time()

    initial_frame, initial_loss = _gather_frame(model, valid_loader, raw_valid, scalers, device, rank=rank, world=world, tag="step_0")
    if rank == 0:
        initial_metrics, _, _ = _metrics(initial_frame, seed=SEED)
        history.append({"global_step": 0, "train_interval_standardized_huber": None, "valid_standardized_huber": initial_loss, "valid_daily_rank_ic": initial_metrics["cross_sectional"]["daily_rank_ic"], "selectable": False})
        _atomic_json(OUTPUT / "loss_curve.json", history)
    interval_loss, interval_rows, interval_grad, interval_batches = 0.0, 0, 0.0, 0
    global_step = 0
    model.train()
    for epoch in range(int(training["epochs"])):
        sampler.set_epoch(epoch)
        for batch_index, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(**_inputs(batch, device)).squeeze(1).float()
                target = batch["target"].to(device, non_blocking=True).float()
                loss = functional.huber_loss(prediction, target, delta=1.0)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]))
            optimizer.step(); scheduler.step(); global_step += 1
            interval_loss += float(loss.detach()) * len(target); interval_rows += len(target)
            interval_grad += float(grad.detach()); interval_batches += 1
            evaluate = global_step % int(training["validation_interval_steps"]) == 0 or global_step == total_steps
            if not evaluate: continue
            aggregate = torch.tensor([interval_loss, interval_rows, interval_grad, interval_batches], dtype=torch.float64, device=device)
            dist.all_reduce(aggregate, op=dist.ReduceOp.SUM)
            frame, valid_loss = _gather_frame(model, valid_loader, raw_valid, scalers, device, rank=rank, world=world, tag=f"step_{global_step}")
            selected = False; metric = 0.0
            if rank == 0:
                result, signal, daily = _metrics(frame, seed=SEED + global_step)
                metric = float(result["cross_sectional"]["daily_rank_ic"])
                better = metric > best_metric or (metric == best_metric and (valid_loss < best_loss or (valid_loss == best_loss and global_step < best_step)))
                if better:
                    best_metric, best_loss, best_step, selected = metric, valid_loss, global_step, True
                    frame.to_parquet(OUTPUT / "best_select_valid_predictions.parquet", index=False)
                    signal.to_csv(OUTPUT / "best_select_valid_signal_metrics.csv", index=False)
                    daily.to_csv(OUTPUT / "best_select_valid_daily_metrics.csv", index=False)
                    _atomic_json(OUTPUT / "best_select_valid_metrics.json", result)
                    _atomic_torch(OUTPUT / "best.pt", {"schema_version": "cross_sectional_alpha_v1_stage1_checkpoint_v1", "global_step": global_step, "epoch": epoch, "next_batch_index": batch_index + 1, "model": model.module.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "selection_metric": metric, "valid_standardized_huber": valid_loss, "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json")})
                _atomic_torch(OUTPUT / "latest.pt", {"schema_version": "cross_sectional_alpha_v1_stage1_checkpoint_v1", "global_step": global_step, "epoch": epoch, "next_batch_index": batch_index + 1, "model": model.module.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "selection_metric": metric, "valid_standardized_huber": valid_loss, "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json")})
                history.append({"global_step": global_step, "train_interval_standardized_huber": float(aggregate[0] / aggregate[1]), "valid_standardized_huber": valid_loss, "valid_daily_rank_ic": metric, "valid_top10_minus_middle": result["cross_sectional"]["top10_minus_middle"], "valid_top10_absolute": result["cross_sectional"]["top10_actual_absolute_return"], "prediction_std": result["point"]["prediction_std"], "prediction_bias": result["point"]["bias"], "target_up_rate": result["point"]["target_up_rate"], "prediction_up_rate": result["point"]["prediction_up_rate"], "gradient_norm_mean": float(aggregate[2] / aggregate[3]), "learning_rate": optimizer.param_groups[0]["lr"], "selected_best": selected})
                _atomic_json(OUTPUT / "loss_curve.json", history)
                print(json.dumps(history[-1], ensure_ascii=False), flush=True)
            sync = torch.tensor([metric, float(selected)], device=device); dist.broadcast(sync, src=0)
            interval_loss = interval_rows = interval_grad = interval_batches = 0
            model.train()
    dist.barrier()
    checkpoint = torch.load(OUTPUT / "best.pt", map_location=device, weights_only=False)
    model.module.load_state_dict(checkpoint["model"], strict=True)
    segment_results: dict[str, Any] = {}; grouped_parts = []
    for number, (name, bounds) in enumerate(segments.items()):
        raw = raw_valid if name == "select_valid" else CrossSectionalRawDataset(config_path=CONFIG_PATH, start=bounds[0], end=bounds[1])
        scaled = valid if name == "select_valid" else CrossSectionalScaledDataset(raw, scalers)
        loader = valid_loader if name == "select_valid" else _loader(scaled, rank=rank, world=world, workers=int(training["workers_per_rank"]))
        frame, huber = _gather_frame(model, loader, raw, scalers, device, rank=rank, world=world, tag=f"final_{name}")
        if rank == 0:
            result, signal, daily = _metrics(frame, seed=SEED + 10000 + number)
            result["standardized_huber"] = huber; segment_results[name] = result
            frame.to_parquet(OUTPUT / f"{name}_predictions.parquet", index=False)
            signal.to_csv(OUTPUT / f"{name}_signal_metrics.csv", index=False); daily.to_csv(OUTPUT / f"{name}_daily_metrics.csv", index=False)
            grouped_parts.append(_grouped(frame, name))
    if rank == 0:
        grouped = pd.concat(grouped_parts, ignore_index=True); grouped.to_csv(DOC / "BEST_CHECKPOINT_GROUPED_METRICS.csv", index=False)
        _plot(history)
        ridge = _ridge_metrics(); gate_rows = []
        for name in ("select_valid", "february", "march"):
            model_cross = segment_results[name]["cross_sectional"]; ridge_cross = ridge[name]["cross_sectional"]
            gate_rows.append({"segment": name, "model_daily_rank_ic": model_cross["daily_rank_ic"], "ridge_daily_rank_ic": ridge_cross["daily_rank_ic"], "rank_ic_increment": model_cross["daily_rank_ic"] - ridge_cross["daily_rank_ic"], "model_top10_minus_middle": model_cross["top10_minus_middle"], "ridge_top10_minus_middle": ridge_cross["top10_minus_middle"], "model_top10_absolute": model_cross["top10_actual_absolute_return"], "block_lower_95": model_cross["daily_rank_ic_block_lower_95"]})
        gate = pd.DataFrame(gate_rows); gate.to_csv(OUTPUT / "continuation_gate.csv", index=False)
        passed = bool((gate["rank_ic_increment"] >= .002).all() and (gate["model_top10_minus_middle"] > 0).all() and (gate["model_top10_minus_middle"] > gate["ridge_top10_minus_middle"]).all() and (gate["model_top10_absolute"] > 0).all() and (gate["block_lower_95"] > 0).all())
        decision = "PASS_STAGE1_CONTINUE_SHARED_60_120_240" if passed else "FAIL_STAGE1_STOP_BEFORE_SHARED_MULTI_HORIZON"
        manifest = {"schema_version": "cross_sectional_alpha_v1_stage1_manifest_v1", "decision": decision, "best_step": best_step, "best_select_valid_daily_rank_ic": best_metric, "runtime_seconds": time.time() - started, "segments": segment_results, "gate_rows": gate_rows, "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json"), "best_checkpoint_sha256": sha256_file(OUTPUT / "best.pt"), "latest_checkpoint_sha256": sha256_file(OUTPUT / "latest.pt"), "loss_curve_sha256": sha256_file(OUTPUT / "loss_curve.json"), "april_or_later_read": False, "strategy_backtest_trading_refit_push_executed": False}
        _atomic_json(OUTPUT / "manifest.json", manifest)
        table = gate.to_markdown(index=False, floatfmt=".6f")
        report = f"""# Cross-sectional Alpha V1 — 120m Stage-1 Report\n\nDecision: `{decision}`\n\nBest checkpoint: step `{best_step}`, January daily Rank IC `{best_metric:.6f}`.\n\n## PatchTST versus frozen Ridge\n\n{table}\n\nThe checkpoint was selected on January only, then frozen for February and March. No April-or-later data were read.\n\n![loss](TRAIN_VALID_LOSS_CURVE.png)\n\n![per-head loss](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"""
        (DOC / "STAGE1_120M_REPORT.md").write_text(report, encoding="utf-8")
        print(json.dumps({"decision": decision, "best_step": best_step, "best_rank_ic": best_metric}, ensure_ascii=False), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
