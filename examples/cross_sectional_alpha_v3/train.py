#!/usr/bin/env python3
"""Formal 8-GPU 120m training for the bounded V3 feature reconstruction."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from examples.cross_sectional_alpha_v2 import train as common
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v1.sampler import TimeCellDistributedBatchSampler
from qlib.contrib.data.cross_sectional_alpha_v3.dataset import V3RawDataset, V3ScaledDataset
from qlib.contrib.model.cross_sectional_alpha_v3 import FeatureReconstructedTinyPatchTST


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v3/config.json"
CONFIG_VALUE = json.loads(CONFIG.read_text(encoding="utf-8"))
RUN = ROOT / CONFIG_VALUE["roots"]["artifact_root"]
PREP = RUN / "preparation"
SANITY = RUN / "sanity/manifest.json"
PROFILE = RUN / "runtime_profile/manifest.json"
OUTPUT = RUN / "training_120m"
DOC = ROOT / CONFIG_VALUE["roots"]["documentation_root"]

# Reuse only generic evaluation/loss utilities.  Their module-level paths and
# validation-pair contract must point at V3 before any utility is called.
common.CONFIG_VALUE = CONFIG_VALUE
common.OUTPUT = OUTPUT
common.DOC = DOC


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def atomic_torch(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    torch.save(value, temporary)
    os.replace(temporary, path)


def plot_curves(history: list[dict[str, object]], best_step: int) -> None:
    train = [row for row in history if row.get("train_total") is not None]
    valid = [row for row in history if row.get("valid_total") is not None]
    figures = (
        (
            "TRAIN_VALID_LOSS_CURVE.png",
            (("train_total", "Train total"), ("valid_total", "Valid total")),
            "V3 Train/Valid composite loss",
        ),
        (
            "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
            (
                ("train_final_huber", "Train final"),
                ("valid_final_huber", "Valid final"),
                ("train_industry_huber", "Train industry"),
                ("valid_industry_huber", "Valid industry"),
                ("train_residual_huber", "Train residual"),
                ("valid_residual_huber", "Valid residual"),
            ),
            "V3 component Train/Valid Huber",
        ),
    )
    for filename, fields, title in figures:
        figure, axis = plt.subplots(figsize=(10, 5.5))
        for field, label in fields:
            source = train if field.startswith("train") else valid
            axis.plot(
                [row["global_step"] for row in source],
                [row[field] for row in source],
                marker="o" if field.startswith("valid") else None,
                label=label,
            )
        axis.axvline(best_step, color="tab:red", linestyle="--", label=f"best {best_step}")
        axis.grid(alpha=0.25)
        axis.legend()
        axis.set(xlabel="optimizer step", ylabel="loss", title=title)
        figure.tight_layout()
        for root in (OUTPUT, DOC):
            root.mkdir(parents=True, exist_ok=True)
            figure.savefig(root / filename, dpi=180)
        plt.close(figure)


def main() -> None:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        raise RuntimeError("V3 formal training requires exactly 8 GPUs")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    spec = config["training"]
    seed = int(spec["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    for path, decision in (
        (PREP / "manifest.json", "PASS_V3_PREPARATION"),
        (SANITY, "PASS_V3_SANITY"),
        (PROFILE, "PASS_V3_RUNTIME_PROFILE"),
    ):
        if json.loads(path.read_text(encoding="utf-8")).get("decision") != decision:
            raise RuntimeError(f"upstream gate failed: {path}")

    v2_config_path = ROOT / config["immutable_v2_inputs"]["v2_config"]
    v2_config = json.loads(v2_config_path.read_text(encoding="utf-8"))
    v2_run = ROOT / v2_config["roots"]["artifact_root"]
    baseline_path = v2_run / "baselines/manifest.json"
    v2_training_path = ROOT / config["immutable_v2_inputs"]["v2_training_manifest"]
    if (
        json.loads(baseline_path.read_text(encoding="utf-8")).get("decision")
        != "PASS_V2_EXACT_POPULATION_BASELINES"
        or sha256_file(v2_training_path)
        != config["immutable_v2_inputs"]["v2_training_manifest_sha256"]
    ):
        raise RuntimeError("V2 comparison identity drift")

    scalers = json.loads((PREP / "train_scalers.json").read_text(encoding="utf-8"))
    inverse_scalers = scalers["base_v2_scalers"]
    segments = {
        "train": tuple(config["time_protocol"]["train"]),
        "select_valid": tuple(config["time_protocol"]["select_valid"]),
        **{
            name: tuple(value)
            for name, value in config["time_protocol"]["temporal_transfer"].items()
        },
    }
    raw_train = V3RawDataset(config_path=CONFIG, start=segments["train"][0], end=segments["train"][1])
    train = V3ScaledDataset(raw_train, scalers)
    raw_valid = V3RawDataset(
        config_path=CONFIG,
        start=segments["select_valid"][0],
        end=segments["select_valid"][1],
    )
    valid = V3ScaledDataset(raw_valid, scalers)
    sampler = TimeCellDistributedBatchSampler(
        raw_train.ends,
        batch_size_per_rank=int(spec["batch_size_per_rank"]),
        world_size=world,
        rank=rank,
        seed=seed,
    )
    train_loader = DataLoader(
        train,
        batch_sampler=sampler,
        num_workers=int(spec["workers_per_rank"]),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    valid_loader = common.eval_loader(valid, rank, world, int(spec["workers_per_rank"]))
    network = FeatureReconstructedTinyPatchTST(
        industry_vocab_size=int(raw_train.provider.catalog["coverage"]["industry_vocabulary"])
    ).to(device)
    model = DistributedDataParallel(network, device_ids=[local])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec["peak_learning_rate"]),
        weight_decay=float(spec["weight_decay"]),
    )
    total_steps = len(sampler) * int(spec["epochs"])
    warmup = round(total_steps * float(spec["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: max(1e-8, (step + 1) / warmup)
        if step < warmup
        else 0.5
        * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))),
    )
    contract = {
        "schema_version": "cross_sectional_alpha_v3_training_contract_v1",
        "config_sha256": sha256_file(CONFIG),
        "preparation_sha256": sha256_file(PREP / "manifest.json"),
        "sanity_sha256": sha256_file(SANITY),
        "runtime_sha256": sha256_file(PROFILE),
        "baseline_sha256": sha256_file(baseline_path),
        "frozen_v2_training_sha256": sha256_file(v2_training_path),
        "seed": seed,
        "steps": total_steps,
        "validation_interval": int(spec["validation_interval_steps"]),
        "validation_population": "full_fixed_select_valid_predictions_huber_and_rank_metrics",
        "validation_pairwise_population": spec["validation_pairwise_population"],
        "validation_pairwise_pairs_per_signal": int(spec["validation_pairwise_pairs_per_signal"]),
        "validation_pairwise_seed": int(spec["validation_pairwise_seed"]),
        "selection": spec["selection"],
        "april_or_later_read": False,
    }
    if rank == 0:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        DOC.mkdir(parents=True, exist_ok=True)
        atomic_json(OUTPUT / "training_contract.json", contract)
    dist.barrier()

    history: list[dict[str, object]] = []
    best_key = (-1, -math.inf, -math.inf, -math.inf)
    best_step = -1
    started = time.time()
    initial_frame, initial_losses = common.gather_frame(
        model, valid_loader, raw_valid, inverse_scalers, device, rank, world, "step_0"
    )
    if rank == 0:
        initial_metrics, *_ = common.metric_bundle(initial_frame, seed)
        history.append(
            {
                "global_step": 0,
                **{f"valid_{key}": value for key, value in initial_losses.items()},
                "valid_daily_rank_ic": initial_metrics["cross_sectional"]["daily_rank_ic"],
                "selectable": False,
            }
        )
        atomic_json(OUTPUT / "loss_curve.json", history)

    running = np.zeros(6, dtype=np.float64)
    global_step = 0
    model.train()
    for epoch in range(int(spec["epochs"])):
        sampler.set_epoch(epoch)
        for batch_index, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                values = common.loss_terms(model, batch, device)
            values[0].backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(spec["gradient_clip_norm"])
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            count = len(batch["target"])
            running[:5] += np.asarray([float(value.detach()) for value in values]) * count
            running[5] += count
            if global_step % int(spec["validation_interval_steps"]) and global_step != total_steps:
                continue

            aggregate = torch.tensor(running, dtype=torch.float64, device=device)
            dist.all_reduce(aggregate)
            train_losses = dict(
                zip(
                    ("total", "final_huber", "industry_huber", "residual_huber", "pairwise"),
                    (aggregate[:5] / aggregate[5]).cpu().tolist(),
                    strict=True,
                )
            )
            running[:] = 0
            frame, valid_losses = common.gather_frame(
                model,
                valid_loader,
                raw_valid,
                inverse_scalers,
                device,
                rank,
                world,
                f"step_{global_step}",
            )
            selected = False
            if rank == 0:
                result, signal, daily, residual_signal, residual_daily = common.metric_bundle(
                    frame, seed + global_step
                )
                cross = result["cross_sectional"]
                eligible = int(cross["top20_minus_middle"] > 0)
                key = (
                    eligible,
                    float(cross["daily_rank_ic"]),
                    -valid_losses["final_huber"],
                    -global_step,
                )
                if key > best_key:
                    best_key = key
                    best_step = global_step
                    selected = True
                    frame.to_parquet(OUTPUT / "best_select_valid_predictions.parquet", index=False)
                    signal.to_csv(OUTPUT / "best_select_valid_signal_metrics.csv", index=False)
                    daily.to_csv(OUTPUT / "best_select_valid_daily_metrics.csv", index=False)
                    residual_signal.to_csv(OUTPUT / "best_select_valid_residual_signal_metrics.csv", index=False)
                    residual_daily.to_csv(OUTPUT / "best_select_valid_residual_daily_metrics.csv", index=False)
                    atomic_json(OUTPUT / "best_select_valid_metrics.json", result)
                    atomic_torch(
                        OUTPUT / "best.pt",
                        {
                            "schema_version": "cross_sectional_alpha_v3_checkpoint_v1",
                            "global_step": global_step,
                            "epoch": epoch,
                            "next_batch_index": batch_index + 1,
                            "model": model.module.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "selection_key": key,
                            "training_contract_sha256": sha256_file(
                                OUTPUT / "training_contract.json"
                            ),
                        },
                    )
                atomic_torch(
                    OUTPUT / "latest.pt",
                    {
                        "schema_version": "cross_sectional_alpha_v3_checkpoint_v1",
                        "global_step": global_step,
                        "epoch": epoch,
                        "next_batch_index": batch_index + 1,
                        "model": model.module.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "selection_key": key,
                        "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json"),
                    },
                )
                row = {
                    "global_step": global_step,
                    **{f"train_{name}": value for name, value in train_losses.items()},
                    **{f"valid_{name}": value for name, value in valid_losses.items()},
                    "valid_daily_rank_ic": cross["daily_rank_ic"],
                    "valid_top10_minus_middle": cross["top10_minus_middle"],
                    "valid_top20_minus_middle": cross["top20_minus_middle"],
                    "valid_within_industry_rank_ic": result["within_industry"]["daily_rank_ic"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "gradient_norm": float(grad),
                    "selected_best": selected,
                }
                history.append(row)
                atomic_json(OUTPUT / "loss_curve.json", history)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            dist.barrier()
            model.train()

    checkpoint = torch.load(OUTPUT / "best.pt", map_location=device, weights_only=False)
    model.module.load_state_dict(checkpoint["model"])
    segment_results: dict[str, object] = {}
    grouped_parts = []
    for number, (name, bounds) in enumerate(segments.items()):
        if name == "select_valid":
            raw, data, loader = raw_valid, valid, valid_loader
        else:
            raw = V3RawDataset(config_path=CONFIG, start=bounds[0], end=bounds[1])
            data = V3ScaledDataset(raw, scalers)
            loader = common.eval_loader(data, rank, world, int(spec["workers_per_rank"]))
        frame, losses = common.gather_frame(
            model, loader, raw, inverse_scalers, device, rank, world, f"final_{name}"
        )
        if rank == 0:
            result, signal, daily, residual_signal, residual_daily = common.metric_bundle(
                frame, seed + 20000 + number
            )
            result["losses"] = losses
            segment_results[name] = result
            frame.to_parquet(OUTPUT / f"{name}_predictions.parquet", index=False)
            signal.to_csv(OUTPUT / f"{name}_signal_metrics.csv", index=False)
            daily.to_csv(OUTPUT / f"{name}_daily_metrics.csv", index=False)
            residual_signal.to_csv(OUTPUT / f"{name}_residual_signal_metrics.csv", index=False)
            residual_daily.to_csv(OUTPUT / f"{name}_residual_daily_metrics.csv", index=False)
            grouped_parts.append(common.grouped(frame, name))

    if rank == 0:
        grouped_frame = pd.concat(grouped_parts, ignore_index=True)
        grouped_frame.to_csv(OUTPUT / "BEST_CHECKPOINT_GROUPED_METRICS.csv", index=False)
        grouped_frame.to_csv(DOC / "BEST_CHECKPOINT_GROUPED_METRICS.csv", index=False)
        plot_curves(history, best_step)

        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["results"]
        v2_training = json.loads(v2_training_path.read_text(encoding="utf-8"))
        gate_rows = []
        for name in ("select_valid", "february", "march"):
            cross = segment_results[name]["cross_sectional"]
            within = segment_results[name]["within_industry"]
            ridge = baseline[name]["final_pool_relative"]["cross_sectional"]
            v2 = v2_training["segments"][name]["cross_sectional"]
            gate_rows.append(
                {
                    "segment": name,
                    "v3_rank_ic": cross["daily_rank_ic"],
                    "v2_rank_ic": v2["daily_rank_ic"],
                    "ridge_rank_ic": ridge["daily_rank_ic"],
                    "v3_minus_v2_rank_ic": cross["daily_rank_ic"] - v2["daily_rank_ic"],
                    "v3_minus_ridge_rank_ic": cross["daily_rank_ic"] - ridge["daily_rank_ic"],
                    "rank_ic_block_lower": cross["daily_rank_ic_block_lower_95"],
                    "top10_minus_middle": cross["top10_minus_middle"],
                    "top20_minus_middle": cross["top20_minus_middle"],
                    "within_industry_rank_ic": within["daily_rank_ic"],
                    "within_industry_block_lower": within["daily_rank_ic_block_lower_95"],
                    "top10_absolute": cross["top10_actual_absolute_return"],
                }
            )
        gate = pd.DataFrame(gate_rows)
        gate.to_csv(OUTPUT / "continuation_gate.csv", index=False)
        pass_gate = bool(
            (gate["rank_ic_block_lower"] > 0).all()
            and (gate["top10_minus_middle"] > 0).all()
            and (gate["top20_minus_middle"] > 0).all()
            and (gate["within_industry_block_lower"] > 0).all()
            and (gate["v3_minus_v2_rank_ic"] > 0).sum() >= 2
            and gate["v3_minus_v2_rank_ic"].mean() > 0
        )
        decision = (
            "PASS_V3_120M_INCREMENTAL_DEVELOPMENT"
            if pass_gate
            else "FAIL_V3_120M_NO_INCREMENTAL_PROMOTION_NO_APRIL"
        )
        manifest = {
            "schema_version": "cross_sectional_alpha_v3_training_manifest_v1",
            "decision": decision,
            "best_step": best_step,
            "best_selection_key": list(best_key),
            "segments": segment_results,
            "gate_rows": gate_rows,
            "runtime_seconds": time.time() - started,
            "training_contract_sha256": sha256_file(OUTPUT / "training_contract.json"),
            "best_checkpoint_sha256": sha256_file(OUTPUT / "best.pt"),
            "latest_checkpoint_sha256": sha256_file(OUTPUT / "latest.pt"),
            "loss_curve_sha256": sha256_file(OUTPUT / "loss_curve.json"),
            "train_valid_curve_sha256": sha256_file(OUTPUT / "TRAIN_VALID_LOSS_CURVE.png"),
            "per_head_curve_sha256": sha256_file(
                OUTPUT / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png"
            ),
            "april_or_later_read": False,
            "multi_horizon_refit_strategy_backtest_trading_push_executed": False,
        }
        atomic_json(OUTPUT / "manifest.json", manifest)

        point_rows = []
        for name, result in segment_results.items():
            point_rows.append(
                {
                    "segment": name,
                    **result["point"],
                    **{f"rank_{key}": value for key, value in result["cross_sectional"].items()},
                }
            )
        points = pd.DataFrame(point_rows)
        report = (
            "# Cross-sectional Alpha V3 — OHLCVA特征重构120m训练报告\n\n"
            f"结论：`{decision}`。最佳checkpoint step `{best_step}`。\n\n"
            "V3保持V2的PIT人口、120m目标、模型宽深、loss、seed和训练参数不变，"
            "只把8项因果OHLCVA重构特征加入分钟序列。\n\n"
            "## V3、V2与Ridge对照\n\n"
            + gate.to_markdown(index=False, floatfmt=".6f")
            + "\n\n## 点预测与排序\n\n"
            + points[
                [
                    "segment", "rmse", "accuracy", "balanced_accuracy", "auc", "mcc",
                    "rank_daily_rank_ic", "rank_top10_minus_middle", "rank_top20_minus_middle",
                    "rank_top10_actual_absolute_return",
                ]
            ].to_markdown(index=False, floatfmt=".6f")
            + "\n\nApril及以后未读取；未执行多horizon、refit、策略、回测、交易或推送。\n\n"
            "![loss](TRAIN_VALID_LOSS_CURVE.png)\n\n"
            "![components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"
        )
        (DOC / "TRAINING_REPORT.md").write_text(report, encoding="utf-8")
        print(json.dumps({"decision": decision, "best_step": best_step}, ensure_ascii=False), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
