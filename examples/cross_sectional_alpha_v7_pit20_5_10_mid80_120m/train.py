#!/usr/bin/env python3
"""Formal V7 120m run: one full PIT signal per logical DDP update."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    BootstrapSpec,
    V5EvaluationError,
    evaluate_comparator,
    evaluate_prediction_frame,
    point_metrics,
)
from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.dataset import (
    V7RawDataset,
    V7ScaledDataset,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import (
    SignalLossConfig,
    reduce_signal_loss_metrics,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    atomic_json,
    atomic_torch,
    build_v5_core_model,
    choose_best,
    enable_bitwise_deterministic_execution,
    formal_prediction_columns,
    forward_zero_supervision_signal,
    gather_prediction_frame,
    global_target_observed_count,
    make_eval_loader,
    make_formal_ddp,
    make_optimizer_scheduler,
    make_train_loader,
    prime_fresh_ddp_reducer_before_restore,
    require_mature_ddp_reducer,
    reset_loader_generator,
    seed_process,
    selection_metrics,
    signal_loss,
    validation_losses,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("training_config.json")
MATERIALIZATION = Path(__file__).with_name("materialization_config.json")
PERIODS = {
    "select_valid": ("2026-01-05", "2026-02-02"),
    "february": ("2026-02-02", "2026-03-02"),
    "march": ("2026-03-02", "2026-04-01"),
}
IMPLEMENTATION = (
    "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/train.py",
    "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/training_config.json",
    "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_config.json",
    "qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/dataset.py",
    "qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/provider.py",
    "qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization.py",
    "qlib/contrib/model/cross_sectional_alpha_v5.py",
    "qlib/contrib/model/cross_sectional_alpha_v5_execution.py",
    "qlib/contrib/model/cross_sectional_alpha_v5_backbone.py",
    "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/evaluation.py",
    "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/sampler.py",
)
LEGACY_RNG_DEVICE_IMPLEMENTATION_DIGEST = "882b5e28c465a2485b8fdf3c4fdfc6fafa8cb07f7f6c23bcb367d79ecb277143"


class V7TrainingError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def broadcast(value: Any, rank: int) -> Any:
    payload = [value if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(value: Mapping[str, Any]) -> None:
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch_cpu = value["torch"]
    torch_cuda = value["cuda"]
    for name, state in (("CPU", torch_cpu), ("CUDA", torch_cuda)):
        if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1:
            raise V7TrainingError(f"{name} RNG tensor drift")
    # ``map_location=device`` also maps the saved CPU RNG bytes to CUDA, while
    # both generator APIs require a CPU ByteTensor.  Moving these tiny state
    # tensors back preserves their bytes and matches the accepted V5 exact-
    # resume implementation.
    torch.set_rng_state(torch_cpu.detach().to(device="cpu", copy=True).contiguous())
    torch.cuda.set_rng_state(
        torch_cuda.detach().to(device="cpu", copy=True).contiguous(),
        device=torch.cuda.current_device(),
    )


def normalize_legacy_rng_device_checkpoint(
    value: Mapping[str, Any], identities: Mapping[str, Any]
) -> tuple[Mapping[str, Any], dict[str, Any] | None]:
    """Accept only the exact pre-fix checkpoint and record its identity migration."""

    stored = value.get("identities")
    if stored == dict(identities):
        return value, None
    expected_legacy = dict(identities)
    expected_legacy["implementation_digest"] = LEGACY_RNG_DEVICE_IMPLEMENTATION_DIGEST
    if stored != expected_legacy:
        return value, None
    migrated = dict(value)
    migrated["identities"] = dict(identities)
    return migrated, {
        "schema_version": "cross_sectional_alpha_v7_rng_device_resume_compatibility_v1",
        "reason": "map_location_cuda_requires_rng_bytetensor_cpu_normalization",
        "legacy_implementation_digest": LEGACY_RNG_DEVICE_IMPLEMENTATION_DIGEST,
        "current_implementation_digest": identities["implementation_digest"],
        "global_step": int(value["global_step"]),
        "consumed_signal_count": int(value["consumed_signal_count"]),
        "optimizer_steps_advanced": 0,
        "april_or_later_read": False,
    }


def make_checkpoint(
    *, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler, sampler: Any,
    global_step: int, consumed: int, history: list[dict[str, Any]],
    best_state: Mapping[str, Any], identities: Mapping[str, Any], world: int,
) -> dict[str, Any]:
    states: list[Any] = [None] * world
    dist.all_gather_object(states, rng_state())
    expected = sampler.epoch * len(sampler.cells) + sampler.next_signal_offset
    if consumed != expected:
        raise V7TrainingError("checkpoint consumed-signal clock drift")
    return {
        "schema_version": "cross_sectional_alpha_v7_exact_resume_v1",
        "experiment_id": "cross_sectional_alpha_v7_pit20_5_10_mid80_120m",
        "identities": dict(identities), "world_size": world,
        "global_step": global_step, "consumed_signal_count": consumed,
        "sampler_state": sampler.state_dict(),
        "model_state": {name: value.detach().cpu().clone() for name, value in model.module.state_dict().items()},
        "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
        "rank_rng_states": states, "history": history, "best_state": dict(best_state),
        "april_or_later_read": False,
    }


def restore_checkpoint(
    value: Mapping[str, Any], *, model: torch.nn.Module,
    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler,
    sampler: Any, identities: Mapping[str, Any], rank: int, world: int,
) -> tuple[int, int, list[dict[str, Any]], dict[str, Any]]:
    if (
        value.get("schema_version") != "cross_sectional_alpha_v7_exact_resume_v1"
        or value.get("experiment_id") != "cross_sectional_alpha_v7_pit20_5_10_mid80_120m"
        or value.get("identities") != dict(identities)
        or value.get("world_size") != world
        or value.get("april_or_later_read") is not False
    ):
        raise V7TrainingError("resume checkpoint identity drift")
    model.module.load_state_dict(value["model_state"], strict=True)
    optimizer.load_state_dict(value["optimizer_state"])
    scheduler.load_state_dict(value["scheduler_state"])
    sampler.load_state_dict(value["sampler_state"])
    restore_rng(value["rank_rng_states"][rank])
    return (
        int(value["global_step"]), int(value["consumed_signal_count"]),
        list(value["history"]), dict(value["best_state"]),
    )


def plot_curves(history: list[dict[str, Any]], best_step: int | None, output: Path, docs: Path) -> dict[str, str]:
    fields = (
        ("TRAIN_VALID_LOSS_CURVE.png", (("train_total", "Train total"), ("valid_total", "Valid total")), "V7 unsmoothed Train/Valid loss"),
        ("PER_HEAD_TRAIN_VALID_LOSS_CURVES.png", (("train_final_huber", "Train final Huber"), ("valid_final_huber", "Valid final Huber"), ("train_industry_huber", "Train industry Huber"), ("valid_industry_huber", "Valid industry Huber"), ("train_residual_huber", "Train residual Huber"), ("valid_residual_huber", "Valid residual Huber"), ("train_pairwise", "Train pairwise"), ("valid_pairwise", "Valid pairwise")), "V7 unsmoothed component losses"),
    )
    result = {}
    steps = [int(row["global_step"]) for row in history]
    for filename, series, title in fields:
        figure, axis = plt.subplots(figsize=(11, 6))
        for key, label in series:
            axis.plot(steps, [float(row[key]) for row in history], marker="o", label=label)
        if best_step is not None:
            axis.axvline(best_step, color="tab:red", linestyle="--", label=f"best={best_step}")
        axis.set(xlabel="global optimizer step", ylabel="loss", title=title)
        axis.grid(alpha=.25); axis.legend(); figure.tight_layout()
        for destination in (output, docs):
            destination.mkdir(parents=True, exist_ok=True)
            figure.savefig(destination / filename, dpi=160)
        plt.close(figure)
        if sha256_file(output / filename) != sha256_file(docs / filename):
            raise V7TrainingError("training curve copy drift")
        result[filename] = sha256_file(output / filename)
    return result


def top20_winner_lift(frame: pd.DataFrame) -> float:
    work = frame.copy()
    work["score_pct"] = work.groupby("calendar_index", sort=False)["prediction"].rank(method="average", pct=True)
    observed = work.loc[work["target_observed"].astype(bool)].copy()
    observed["target_pct"] = observed.groupby("calendar_index", sort=False)["target"].rank(method="average", pct=True)
    values = []
    for _, group in observed.groupby("calendar_index", sort=False):
        selected = group.loc[group["score_pct"] > .8]
        if len(selected):
            values.append(float((selected["target_pct"] > .8).mean()) / .2)
    return float(np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--resume", action="store_true"); args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config.get("experiment_id") != "cross_sectional_alpha_v7_pit20_5_10_mid80_120m" or config["authority"].get("april_or_later_read") is not False:
        raise V7TrainingError("V7 training contract drift")
    deterministic = enable_bitwise_deterministic_execution(config)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size(); local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank); device = torch.device("cuda", local_rank)
    if world != 8 or world != int(config["training"]["world_size"]):
        raise V7TrainingError("formal V7 run requires exactly 8 GPUs")
    output = ROOT / config["artifact_root"]; docs = ROOT / config["documentation_root"]
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True); docs.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    terminal_path = output / "manifest.json"
    if terminal_path.exists():
        if rank == 0: print(terminal_path.read_text(encoding="utf-8"))
        dist.destroy_process_group(); return

    implementations = {path: sha256_file(ROOT / path) for path in IMPLEMENTATION}
    implementation_digest = canonical_hash(implementations)
    materialization_manifest = ROOT / "data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_v1/manifest.json"
    preparation_manifest = ROOT / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/preparation/manifest.json"
    scalers_path = preparation_manifest.parent / "train_scalers.json"
    ridge_manifest = ROOT / config["evaluation"]["same_population_ridge_manifest"]
    for path, decision in ((materialization_manifest, "PASS_V7_POOL_DEPENDENT_MATERIALIZATION"), (preparation_manifest, "PASS_V7_FRESH_TRAIN_ONLY_SCALERS"), (ridge_manifest, "PASS_V7_EXACT_FULL_PIT_RIDGE_BASELINE")):
        if not path.is_file() or json.loads(path.read_text(encoding="utf-8")).get("decision") != decision:
            raise V7TrainingError(f"upstream gate absent: {path}")
    identities = {
        "config_sha256": sha256_file(CONFIG), "implementation_digest": implementation_digest,
        "materialization_manifest_sha256": sha256_file(materialization_manifest),
        "preparation_manifest_sha256": sha256_file(preparation_manifest),
        "train_scalers_sha256": sha256_file(scalers_path), "ridge_manifest_sha256": sha256_file(ridge_manifest),
    }
    if output.exists() and not args.resume and any(output.iterdir()):
        raise V7TrainingError("fresh run refuses non-empty training output")
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
    raw_train = V7RawDataset(config_path=MATERIALIZATION, start="2025-07-01", end="2026-01-05", cache_capacity=int(config["training"]["provider_symbol_cache_capacity"]))
    train = V7ScaledDataset(raw_train, scalers)
    raw_valid = V7RawDataset(
        config_path=MATERIALIZATION,
        start=PERIODS["select_valid"][0],
        end=PERIODS["select_valid"][1],
        cache_capacity=int(config["training"]["provider_symbol_cache_capacity"]),
    )
    valid = V7ScaledDataset(raw_valid, scalers)
    training = config["training"]; seed = int(training["seed"])
    sampler, train_loader = make_train_loader(train, world_size=world, rank=rank, seed=seed, workers=int(training["workers_per_rank"]), prefetch_factor=int(training["prefetch_factor"]))
    valid_loader = make_eval_loader(valid, world_size=world, rank=rank, batch_size=int(training["eval_batch_size_per_rank"]), workers=int(training["workers_per_rank"]), prefetch_factor=int(training["prefetch_factor"]), seed=seed)
    observed_by_signal = raw_train.references.groupby("signal_offset", sort=False, observed=True)["target_observed"].any()
    total_steps = int(observed_by_signal.sum()) * int(training["epochs"])
    seed_process(seed, rank, identical_model_seed=True)
    network = build_v5_core_model(config, industry_vocab_size=int(raw_train.provider.catalog["coverage"]["industry_vocabulary"])).to(device)
    model = make_formal_ddp(network, config, local_rank=local_rank); seed_process(seed, rank)
    optimizer, scheduler = make_optimizer_scheduler(model, config, total_steps=total_steps)
    loss_config = SignalLossConfig.from_mapping(config["loss"])
    history: list[dict[str, Any]] = []; best_state = {"step": -1, "selection_key": None}
    global_step = consumed = zero_supervision = 0; latest_path = output / "latest.pt"
    if args.resume:
        if not latest_path.is_file(): raise V7TrainingError("resume checkpoint absent")
        prime_fresh_ddp_reducer_before_restore(model, optimizer, config)
        input_latest_sha256 = sha256_file(latest_path)
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        checkpoint, compatibility = normalize_legacy_rng_device_checkpoint(checkpoint, identities)
        global_step, consumed, history, best_state = restore_checkpoint(checkpoint, model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, identities=identities, rank=rank, world=world)
        if compatibility is not None and rank == 0:
            atomic_json(
                output / "resume_rng_device_compatibility.json",
                {**compatibility, "input_latest_sha256": input_latest_sha256},
            )
        dist.barrier()
        zero_supervision = consumed - global_step
    elif latest_path.exists():
        raise V7TrainingError("partial run exists; use --resume")

    bootstrap = BootstrapSpec(**config["evaluation"]["bootstrap"])
    running: list[dict[str, float]] = []; gradients: list[float] = []
    interval = int(training["validation_interval_logical_signal_steps"]); started = time.time()
    while sampler.epoch < int(training["epochs"]):
        if sampler.next_signal_offset == len(sampler.cells):
            sampler.set_epoch(sampler.epoch + 1)
            if sampler.epoch >= int(training["epochs"]): break
        model.train(); reset_loader_generator(train_loader)
        for batch in train_loader:
            signal_id = int(torch.unique(batch["calendar_index"]).item())
            if global_target_observed_count(batch, device=device) == 0:
                forward_zero_supervision_signal(model, batch, device=device); sampler.mark_consumed(signal_id); consumed += 1; zero_supervision += 1; continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                distributed_loss = signal_loss(model, batch, device=device, config=loss_config, calendar_size=len(raw_train.provider.calendar))
            distributed_loss.total.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]), foreach=False)
            optimizer.step(); scheduler.step(); sampler.mark_consumed(signal_id); consumed += 1; global_step += 1
            running.append(reduce_signal_loss_metrics(distributed_loss)); gradients.append(float(gradient))
            if global_step % interval and global_step != total_steps: continue
            frame = gather_prediction_frame(model, valid_loader, raw_valid, scalers, device=device, rank=rank, world_size=world, shard_root=output, tag=f"step_{global_step}")
            row = None; selected_now = False
            if rank == 0:
                assert frame is not None
                valid_loss = validation_losses(frame, scalers=scalers, config=loss_config)
                cross, signal_table, daily_table = selection_metrics(frame, bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + global_step}))
                observed = frame["target_observed"].to_numpy(dtype=bool)
                points = point_metrics(frame.loc[observed, "target"].to_numpy(), frame.loc[observed, "prediction"].to_numpy())
                train_loss = {name: float(np.mean([value[name] for value in running])) for name in ("total", "final_huber", "industry_huber", "residual_huber", "pairwise")}
                row = {"global_step": global_step, "supervised_update_step": global_step, "consumed_signal_count": consumed, **{f"train_{name}": value for name, value in train_loss.items()}, **{f"valid_{name}": value for name, value in valid_loss.items()}, "valid_daily_rank_ic": cross["daily_rank_ic"], "valid_top10_minus_middle": cross["top10_minus_middle"], "valid_top20_minus_middle": cross["top20_minus_middle"], "valid_prediction_std": points["prediction_std"], "valid_target_std": points["target_std"], "valid_prediction_bias": points["bias"], "valid_prediction_up_rate": points["prediction_up_rate"], "valid_target_up_rate": points["target_up_rate"], "gradient_norm_max": max(gradients), "learning_rate": float(optimizer.param_groups[0]["lr"]), "selectable": True, "selected_best": False}
                try: chosen, key = choose_best([*history, row], training["selection"])
                except V5EvaluationError: pass
                else:
                    selected_now = int(chosen["global_step"]) == global_step
                    if selected_now:
                        for prior in history: prior["selected_best"] = False
                        row["selected_best"] = True; best_state = {"step": global_step, "selection_key": list(key)}
                        formal_prediction_columns(frame).to_parquet(output / "best_select_valid_predictions.parquet", index=False, compression="zstd")
                        signal_table.to_csv(output / "best_select_valid_signal_metrics.csv", index=False); daily_table.to_csv(output / "best_select_valid_daily_metrics.csv", index=False)
            row = broadcast(row, rank); best_state = broadcast(best_state if rank == 0 else None, rank); history.append(row)
            if rank == 0: atomic_json(output / "loss_curve.json", history); print(json.dumps(row, ensure_ascii=False), flush=True)
            require_mature_ddp_reducer(model, config, context=f"V7 checkpoint step {global_step}")
            checkpoint = make_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, global_step=global_step, consumed=consumed, history=history, best_state=best_state, identities=identities, world=world)
            if rank == 0:
                atomic_torch(latest_path, checkpoint)
                if selected_now: atomic_torch(output / "best.pt", checkpoint)
            dist.barrier(); running.clear(); gradients.clear(); model.train()
        if sampler.next_signal_offset != len(sampler.cells): raise V7TrainingError("Train loader ended before sampler cursor")

    if global_step != total_steps or consumed != len(sampler.cells) * int(training["epochs"]):
        raise V7TrainingError("terminal dual-clock drift")
    if not (output / "best.pt").is_file():
        if rank == 0:
            curves = plot_curves(history, None, output, docs)
            report = "# Cross-sectional Alpha V7 PIT20 5–10 mid80 120m\n\n结论：`FAIL_V7_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP`。\n\n![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)\n\n![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"
            (docs / "TRAINING_REPORT.md").write_text(report, encoding="utf-8")
            atomic_json(terminal_path, {"decision": "FAIL_V7_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP", "identities": identities, "latest_step": global_step, "curves": curves, "april_or_later_read": False})
        dist.barrier(); dist.destroy_process_group(); return
    best = torch.load(output / "best.pt", map_location=device, weights_only=False); model.module.load_state_dict(best["model_state"], strict=True); best_step = int(best["global_step"])
    bundles = {}; predictions = {}; point_rows = []; comparison_rows = []
    ridge_root = ridge_manifest.parent
    for number, (name, bounds) in enumerate(PERIODS.items()):
        if name == "select_valid": raw, scaled, loader = raw_valid, valid, valid_loader
        else:
            raw = V7RawDataset(config_path=MATERIALIZATION, start=bounds[0], end=bounds[1], cache_capacity=int(training["provider_symbol_cache_capacity"])); scaled = V7ScaledDataset(raw, scalers)
            loader = make_eval_loader(scaled, world_size=world, rank=rank, batch_size=int(training["eval_batch_size_per_rank"]), workers=int(training["workers_per_rank"]), prefetch_factor=int(training["prefetch_factor"]), seed=seed)
        frame = gather_prediction_frame(model, loader, raw, scalers, device=device, rank=rank, world_size=world, shard_root=output, tag=f"final_{name}")
        if rank == 0:
            assert frame is not None
            frame = formal_prediction_columns(frame); frame.to_parquet(output / f"{name}_predictions.parquet", index=False, compression="zstd")
            bundle = evaluate_prediction_frame(frame, bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 1000 * number}), minimum_rows_per_industry_cell=5, within_industry_score_column="residual_prediction", within_industry_target_column="residual_target", normal_execution_states=["NORMAL"], blocked_execution_states=["ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED"])
            bundles[name] = bundle; predictions[name] = frame
            for table_name, table in bundle.signal_tables.items(): table.to_csv(output / f"{name}_{table_name}_signal_metrics.csv", index=False)
            for table_name, table in bundle.daily_tables.items(): table.to_csv(output / f"{name}_{table_name}_daily_metrics.csv", index=False)
            ridge = pd.read_parquet(ridge_root / f"{name}_predictions.parquet")
            _, _, _, paired = evaluate_comparator(frame, bundle, ridge, comparator_name="same_population_Ridge", segment=name, score_column="prediction", bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 100_000 + number}), population_policy="exact")
            comparison_rows.extend(paired)
            observed = frame["target_observed"].to_numpy(dtype=bool)
            candidate_point = point_metrics(frame.loc[observed, "target"].to_numpy(), frame.loc[observed, "prediction"].to_numpy())
            ridge_point = point_metrics(ridge.loc[observed, "target"].to_numpy(), ridge.loc[observed, "prediction"].to_numpy())
            point_rows.append({"segment": name, **{f"patchtst_{key}": value for key, value in candidate_point.items()}, "ridge_rmse": ridge_point["rmse"], "rmse_skill_vs_ridge": 1.0 - candidate_point["rmse"] / ridge_point["rmse"], "prediction_std_over_target_std": candidate_point["prediction_std"] / candidate_point["target_std"], "top10_winner_lift": bundle.summary["global"]["top10_lift"], "top20_winner_lift": top20_winner_lift(frame)})
        dist.barrier()
    if rank == 0:
        comparisons = pd.DataFrame(comparison_rows); comparisons.to_csv(output / "ridge_paired_5day_bootstrap.csv", index=False)
        points = pd.DataFrame(point_rows); points.to_csv(output / "point_and_lift_metrics.csv", index=False)
        alpha_pass = all(float(bundles[name].summary["global"][field]) > 0 for name in PERIODS for field in ("daily_rank_ic", "top20_minus_middle"))
        required = comparisons.loc[comparisons["metric"].isin(["rank_ic", "top20_minus_middle"])]
        ridge_increment_pass = len(required) == 6 and bool((required["mean_delta"] > 0).all()) and bool((required.loc[required["metric"].eq("top20_minus_middle"), "block_lower_95"] > 0).all())
        decision = "PASS_V7_PIT_HYPOTHESIS_AND_MODEL_INCREMENT" if alpha_pass and ridge_increment_pass else "FAIL_V7_PIT_HYPOTHESIS_STOP_NO_SWEEP_NO_APRIL"
        curves = plot_curves(history, best_step, output, docs)
        summary_rows = []
        for row in point_rows:
            name = row["segment"]; global_metrics = bundles[name].summary["global"]
            summary_rows.append({"segment": name, "Rank IC": global_metrics["daily_rank_ic"], "Top10-Middle": global_metrics["top10_minus_middle"], "Top20-Middle": global_metrics["top20_minus_middle"], "RMSE skill vs Ridge": row["rmse_skill_vs_ridge"], "pred std / target std": row["prediction_std_over_target_std"], "Top10 winner lift": row["top10_winner_lift"], "Top20 winner lift": row["top20_winner_lift"]})
        table = pd.DataFrame(summary_rows).to_markdown(index=False, floatfmt=".6f")
        report = f"# Cross-sectional Alpha V7 PIT20 5–10 mid80 120m\n\n结论：`{decision}`；best step `{best_step}`。\n\n唯一主动设计变化是每日 V7 PIT membership；所有 pool-dependent Feature、Label、行业分解、pair percentile 与 Train scaler 均按新池重算。\n\n## 冻结结果\n\n{table}\n\nV7 与 Ridge 是同人口模型增量比较；V7 与 V5 只能解释为不同 universe 的整套系统比较。April 及以后未读取；未执行多 horizon、refit、策略、回测、交易或远端推送。\n\n![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)\n\n![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"
        (docs / "TRAINING_REPORT.md").write_text(report, encoding="utf-8")
        files = [{"path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in sorted(output.rglob("*")) if path.is_file() and path != terminal_path]
        manifest = {"schema_version": "cross_sectional_alpha_v7_training_manifest_v1", "experiment_id": config["experiment_id"], "decision": decision, "best_step": best_step, "latest_step": global_step, "identities": identities, "alpha_gate_pass": alpha_pass, "same_population_ridge_increment_gate_pass": ridge_increment_pass, "segments": {name: bundle.summary for name, bundle in bundles.items()}, "point_and_lift_metrics": point_rows, "paired_comparisons": comparison_rows, "curves": curves, "runtime_seconds": time.time() - started, "files": files, "april_or_later_read": False, "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False}
        atomic_json(terminal_path, manifest); print(json.dumps({"decision": decision, "best_step": best_step}, ensure_ascii=False), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
