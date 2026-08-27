#!/usr/bin/env python3
"""Formal V8C full-signal SoftRank 120m run on the frozen V7 PIT population."""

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
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    atomic_json,
    atomic_torch,
    build_v5_core_model,
    choose_best,
    enable_bitwise_deterministic_execution,
    forward_zero_supervision_signal,
    gather_prediction_frame,
    global_target_observed_count,
    make_eval_loader,
    make_formal_ddp,
    make_optimizer_scheduler,
    make_train_loader,
    model_inputs,
    prime_fresh_ddp_reducer_before_restore,
    require_mature_ddp_reducer,
    reset_loader_generator,
    seed_process,
    selection_metrics,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import stable_row_identity
from qlib.contrib.model.cross_sectional_alpha_v8c_softrank import (
    SoftRankLossConfig,
    distributed_full_signal_softrank_loss,
    reduce_softrank_loss_metrics,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("training_config.json")
MATERIALIZATION = ROOT / "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_config.json"
PERIODS = {
    "select_valid": ("2026-01-05", "2026-02-02"),
    "february": ("2026-02-02", "2026-03-02"),
    "march": ("2026-03-02", "2026-04-01"),
}
IMPLEMENTATION = (
    "examples/cross_sectional_alpha_v8c_softrank_120m/train.py",
    "examples/cross_sectional_alpha_v8c_softrank_120m/profile_softrank_ddp.py",
    "examples/cross_sectional_alpha_v8c_softrank_120m/run_sanity.py",
    "examples/cross_sectional_alpha_v8c_softrank_120m/training_config.json",
    "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_config.json",
    "qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/dataset.py",
    "qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/provider.py",
    "qlib/contrib/data/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization.py",
    "qlib/contrib/model/cross_sectional_alpha_v8c_softrank.py",
    "qlib/contrib/model/cross_sectional_alpha_v5_baseline.py",
    "qlib/contrib/model/cross_sectional_alpha_v5_execution.py",
    "qlib/contrib/model/cross_sectional_alpha_v5_backbone.py",
    "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/evaluation.py",
    "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/sampler.py",
)


class V8CTrainingError(RuntimeError):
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
            raise V8CTrainingError(f"{name} RNG tensor drift")
    # ``map_location=device`` also maps the saved CPU RNG bytes to CUDA, while
    # both generator APIs require a CPU ByteTensor.  Moving these tiny state
    # tensors back preserves their bytes and matches the accepted V5 exact-
    # resume implementation.
    torch.set_rng_state(torch_cpu.detach().to(device="cpu", copy=True).contiguous())
    torch.cuda.set_rng_state(
        torch_cuda.detach().to(device="cpu", copy=True).contiguous(),
        device=torch.cuda.current_device(),
    )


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
        raise V8CTrainingError("checkpoint consumed-signal clock drift")
    return {
        "schema_version": "cross_sectional_alpha_v8c_softrank_exact_resume_v1",
        "experiment_id": "cross_sectional_alpha_v8c_softrank_120m",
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
        value.get("schema_version") != "cross_sectional_alpha_v8c_softrank_exact_resume_v1"
        or value.get("experiment_id") != "cross_sectional_alpha_v8c_softrank_120m"
        or value.get("identities") != dict(identities)
        or value.get("world_size") != world
        or value.get("april_or_later_read") is not False
    ):
        raise V8CTrainingError("resume checkpoint identity drift")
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
        ("TRAIN_VALID_LOSS_CURVE.png", (("train_total", "Train total"), ("valid_total", "Valid total")), "V8 unsmoothed Train/Valid loss"),
        ("PER_HEAD_TRAIN_VALID_LOSS_CURVES.png", (("train_soft_spearman_loss", "Train Soft-Spearman loss"), ("valid_soft_spearman_loss", "Valid Soft-Spearman loss"), ("train_return_huber", "Train return Huber"), ("valid_return_huber", "Valid return Huber")), "V8C unsmoothed component losses"),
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
            raise V8CTrainingError("training curve copy drift")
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


def signal_loss_v8c(
    model: torch.nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    config: SoftRankLossConfig,
    calendar_size: int,
) -> Any:
    output = model(**model_inputs(batch, device)).float()
    calendar = batch["calendar_index"].to(device, non_blocking=True).long()
    symbols = batch["symbol_position"].to(device, non_blocking=True).long()
    return distributed_full_signal_softrank_loss(
        output[:, 0],
        output[:, 1],
        target_percentile=batch["target_percentile"]
        .to(device, non_blocking=True)
        .float(),
        return_target=batch["target"].to(device, non_blocking=True).float(),
        outcome_observed=batch["target_observed"].to(device, non_blocking=True),
        signal_id=calendar,
        row_id=stable_row_identity(symbols, calendar, calendar_size=calendar_size),
        config=config,
    )


def gather_v8c_prediction_frame(
    model: torch.nn.Module,
    loader: Any,
    raw: V7RawDataset,
    scalers: Mapping[str, Any],
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    shard_root: Path,
    tag: str,
) -> pd.DataFrame | None:
    """Reuse the governed gather, then apply the frozen V8 head semantics."""

    frame = gather_prediction_frame(
        model,
        loader,
        raw,
        scalers,
        device=device,
        rank=rank,
        world_size=world_size,
        shard_root=shard_root,
        tag=tag,
    )
    if frame is None:
        return None
    scale = float(scalers["targets"]["common_iqr"])
    center = float(scalers["targets"]["pool_relative_center"])
    frame["rank_prediction"] = frame["industry_prediction_scaled"].astype(np.float32)
    frame["return_prediction_scaled"] = frame[
        "residual_prediction_scaled"
    ].astype(np.float32)
    frame["return_prediction"] = (
        frame["return_prediction_scaled"].to_numpy(dtype=np.float64) * scale + center
    ).astype(np.float32)
    # All ranking evaluation consumes this score column.  It is intentionally
    # not inverse-scaled as a return.
    frame["prediction"] = frame["rank_prediction"]
    # The common evaluator requires an explicit score for residual/within-
    # industry diagnostics.  It is the same rank score, not a resurrected V7
    # residual head.
    frame["residual_prediction"] = frame["rank_prediction"]
    return frame


def validation_losses_v8c(
    frame: pd.DataFrame, *, config: SoftRankLossConfig
) -> dict[str, float | int]:
    rows: list[tuple[float, float, float, float]] = []
    population_signals = zero_supervision = 0
    for _, value in frame.groupby("calendar_index", sort=False):
        population_signals += 1
        observed = value["target_observed"].to_numpy(dtype=bool)
        if int(observed.sum()) < 2:
            zero_supervision += 1
            continue
        percentile = value.loc[observed, "target_percentile"].to_numpy(dtype=np.float64)
        score = value.loc[observed, "rank_prediction"].to_numpy(dtype=np.float64)
        standardized = (score - score.mean()) / max(
            float(score.std(ddof=0)), config.score_std_floor
        )
        soft_parts = []
        for left in range(0, len(score), config.pairwise_chunk_rows):
            current = standardized[left : left + config.pairwise_chunk_rows]
            logits = np.clip(
                (current[:, None] - standardized[None, :])
                / config.soft_rank_temperature,
                -60.0,
                60.0,
            )
            comparisons = 1.0 / (1.0 + np.exp(-logits))
            soft_parts.append(
                (comparisons.sum(axis=1) - 0.5) / (len(score) - 1)
            )
        soft_percentile = np.concatenate(soft_parts)
        soft_centered = soft_percentile - soft_percentile.mean()
        target_centered = percentile - percentile.mean()
        correlation = float(
            np.dot(soft_centered, target_centered)
            / np.sqrt(
                np.square(soft_centered).sum()
                * np.square(target_centered).sum()
                + config.correlation_epsilon
            )
        )
        soft_spearman_loss = 1.0 - correlation
        return_error = (
            value.loc[observed, "return_prediction_scaled"].to_numpy(dtype=np.float64)
            - value.loc[observed, "target_scaled"].to_numpy(dtype=np.float64)
        )

        def huber(error: np.ndarray, delta: float) -> float:
            absolute = np.abs(error)
            return float(
                np.where(
                    absolute <= delta,
                    0.5 * np.square(error),
                    delta * (absolute - 0.5 * delta),
                ).mean()
            )

        rows.append(
            (
                soft_spearman_loss,
                huber(return_error, config.return_huber_delta),
                correlation,
                float(soft_percentile.std(ddof=0)),
            )
        )
    if not rows:
        raise V8CTrainingError("fixed Valid has no supervised signal")
    soft_spearman_loss = float(np.mean([row[0] for row in rows]))
    return_huber = float(np.mean([row[1] for row in rows]))
    soft_spearman_correlation = float(np.mean([row[2] for row in rows]))
    soft_rank_std = float(np.mean([row[3] for row in rows]))
    return {
        "total": config.soft_spearman_weight * soft_spearman_loss
        + config.return_weight * return_huber,
        "soft_spearman_loss": soft_spearman_loss,
        "soft_spearman_correlation": soft_spearman_correlation,
        "return_huber": return_huber,
        "soft_rank_std": soft_rank_std,
        "logical_signals": len(rows),
        "population_logical_signals": population_signals,
        "zero_supervision_logical_signals": zero_supervision,
    }


def formal_v8c_prediction_columns(frame: pd.DataFrame) -> pd.DataFrame:
    required = (
        "calendar_index",
        "symbol_position",
        "date",
        "industry_id",
        "prediction",
        "rank_prediction",
        "return_prediction",
        "return_prediction_scaled",
        "residual_prediction",
        "target_percentile",
        "target",
        "residual_target",
        "raw_target",
        "raw_price_outcome_observed",
        "target_observed",
        "signal_population_member",
        "price_outcome_observed",
        "execution_state",
        "minute_slot",
        "turnover_t1",
        "market_cap_log",
    )
    missing = sorted(set(required) - set(frame))
    if missing:
        raise V8CTrainingError(f"formal V8C prediction fields missing: {missing}")
    return frame.loc[:, list(required)].copy()


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--resume", action="store_true"); args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if (
        config.get("experiment_id") != "cross_sectional_alpha_v8c_softrank_120m"
        or config["authority"].get("april_or_later_read") is not False
        or config["authority"].get("loss_weight_search") is not False
        or config["authority"].get("temperature_search") is not False
        or config["authority"].get("soft_rank_approximation_search") is not False
    ):
        raise V8CTrainingError("V8C training contract drift")
    deterministic = enable_bitwise_deterministic_execution(config)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size(); local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank); device = torch.device("cuda", local_rank)
    if world != 8 or world != int(config["training"]["world_size"]):
        raise V8CTrainingError("formal V8C run requires exactly 8 GPUs")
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
    return_ridge_manifest = ROOT / config["evaluation"]["same_population_return_ridge_manifest"]
    rank_ridge_manifest = ROOT / config["evaluation"]["same_population_rank_ridge_manifest"]
    v7_manifest = ROOT / config["evaluation"]["frozen_v7_manifest"]
    v8a_manifest = ROOT / config["evaluation"]["frozen_v8a_manifest"]
    v8b_manifest = ROOT / config["evaluation"]["frozen_v8b_manifest"]
    for path, decision in ((materialization_manifest, "PASS_V7_POOL_DEPENDENT_MATERIALIZATION"), (preparation_manifest, "PASS_V7_FRESH_TRAIN_ONLY_SCALERS"), (return_ridge_manifest, "PASS_V7_EXACT_FULL_PIT_RIDGE_BASELINE"), (rank_ridge_manifest, "PASS_V8A_EXACT_FULL_PIT_RANK_TARGET_RIDGE_BASELINE"), (v7_manifest, "FAIL_V7_PIT_HYPOTHESIS_STOP_NO_SWEEP_NO_APRIL"), (v8a_manifest, "FAIL_V8A_RANK_TARGET_STOP_NO_WEIGHT_SEARCH_NO_APRIL"), (v8b_manifest, "FAIL_V8B_LISTWISE_STOP_NO_TEMPERATURE_OR_WEIGHT_SEARCH_NO_APRIL")):
        if not path.is_file() or json.loads(path.read_text(encoding="utf-8")).get("decision") != decision:
            raise V8CTrainingError(f"upstream gate absent: {path}")
    identities = {
        "config_sha256": sha256_file(CONFIG), "implementation_digest": implementation_digest,
        "materialization_manifest_sha256": sha256_file(materialization_manifest),
        "preparation_manifest_sha256": sha256_file(preparation_manifest),
        "train_scalers_sha256": sha256_file(scalers_path),
        "return_ridge_manifest_sha256": sha256_file(return_ridge_manifest),
        "rank_ridge_manifest_sha256": sha256_file(rank_ridge_manifest),
        "frozen_v7_manifest_sha256": sha256_file(v7_manifest),
        "frozen_v8a_manifest_sha256": sha256_file(v8a_manifest),
        "frozen_v8b_manifest_sha256": sha256_file(v8b_manifest),
    }
    if output.exists() and not args.resume and any(output.iterdir()):
        raise V8CTrainingError("fresh run refuses non-empty training output")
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
    loss_config = SoftRankLossConfig.from_mapping(config["loss"])
    history: list[dict[str, Any]] = []; best_state = {"step": -1, "selection_key": None}
    global_step = consumed = zero_supervision = 0; latest_path = output / "latest.pt"
    if args.resume:
        if not latest_path.is_file(): raise V8CTrainingError("resume checkpoint absent")
        prime_fresh_ddp_reducer_before_restore(model, optimizer, config)
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        global_step, consumed, history, best_state = restore_checkpoint(checkpoint, model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, identities=identities, rank=rank, world=world)
        dist.barrier()
        zero_supervision = consumed - global_step
    elif latest_path.exists():
        raise V8CTrainingError("partial run exists; use --resume")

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
                distributed_loss = signal_loss_v8c(model, batch, device=device, config=loss_config, calendar_size=len(raw_train.provider.calendar))
            distributed_loss.total.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]), foreach=False)
            optimizer.step(); scheduler.step(); sampler.mark_consumed(signal_id); consumed += 1; global_step += 1
            running.append(reduce_softrank_loss_metrics(distributed_loss)); gradients.append(float(gradient))
            if global_step % interval and global_step != total_steps: continue
            frame = gather_v8c_prediction_frame(model, valid_loader, raw_valid, scalers, device=device, rank=rank, world_size=world, shard_root=output, tag=f"step_{global_step}")
            row = None; selected_now = False
            if rank == 0:
                assert frame is not None
                valid_loss = validation_losses_v8c(frame, config=loss_config)
                cross, signal_table, daily_table = selection_metrics(frame, bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + global_step}))
                observed = frame["target_observed"].to_numpy(dtype=bool)
                points = point_metrics(frame.loc[observed, "target"].to_numpy(), frame.loc[observed, "return_prediction"].to_numpy())
                train_loss = {name: float(np.mean([value[name] for value in running])) for name in ("total", "soft_spearman_loss", "soft_spearman_correlation", "return_huber", "soft_rank_std")}
                row = {"global_step": global_step, "supervised_update_step": global_step, "consumed_signal_count": consumed, **{f"train_{name}": value for name, value in train_loss.items()}, **{f"valid_{name}": value for name, value in valid_loss.items()}, "valid_daily_rank_ic": cross["daily_rank_ic"], "valid_top10_minus_middle": cross["top10_minus_middle"], "valid_top20_minus_middle": cross["top20_minus_middle"], "valid_rank_prediction_std": float(frame.loc[observed, "rank_prediction"].std(ddof=0)), "valid_return_prediction_std": points["prediction_std"], "valid_target_std": points["target_std"], "valid_return_prediction_bias": points["bias"], "valid_return_prediction_up_rate": points["prediction_up_rate"], "valid_target_up_rate": points["target_up_rate"], "gradient_norm_max": max(gradients), "learning_rate": float(optimizer.param_groups[0]["lr"]), "selectable": True, "selected_best": False}
                try: chosen, key = choose_best([*history, row], training["selection"])
                except V5EvaluationError: pass
                else:
                    selected_now = int(chosen["global_step"]) == global_step
                    if selected_now:
                        for prior in history: prior["selected_best"] = False
                        row["selected_best"] = True; best_state = {"step": global_step, "selection_key": list(key)}
                        formal_v8c_prediction_columns(frame).to_parquet(output / "best_select_valid_predictions.parquet", index=False, compression="zstd")
                        signal_table.to_csv(output / "best_select_valid_signal_metrics.csv", index=False); daily_table.to_csv(output / "best_select_valid_daily_metrics.csv", index=False)
            row = broadcast(row, rank); best_state = broadcast(best_state if rank == 0 else None, rank); history.append(row)
            if rank == 0: atomic_json(output / "loss_curve.json", history); print(json.dumps(row, ensure_ascii=False), flush=True)
            require_mature_ddp_reducer(model, config, context=f"V8C checkpoint step {global_step}")
            checkpoint = make_checkpoint(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler, global_step=global_step, consumed=consumed, history=history, best_state=best_state, identities=identities, world=world)
            if rank == 0:
                atomic_torch(latest_path, checkpoint)
                if selected_now: atomic_torch(output / "best.pt", checkpoint)
            dist.barrier(); running.clear(); gradients.clear(); model.train()
        if sampler.next_signal_offset != len(sampler.cells): raise V8CTrainingError("Train loader ended before sampler cursor")

    if global_step != total_steps or consumed != len(sampler.cells) * int(training["epochs"]):
        raise V8CTrainingError("terminal dual-clock drift")
    if not (output / "best.pt").is_file():
        if rank == 0:
            curves = plot_curves(history, None, output, docs)
            report = "# Cross-sectional Alpha V8C SoftRank 120m\n\n结论：`FAIL_V8C_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP`。\n\n![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)\n\n![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"
            (docs / "TRAINING_REPORT.md").write_text(report, encoding="utf-8")
            atomic_json(terminal_path, {"decision": "FAIL_V8C_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP", "identities": identities, "latest_step": global_step, "curves": curves, "april_or_later_read": False})
        dist.barrier(); dist.destroy_process_group(); return
    best = torch.load(output / "best.pt", map_location=device, weights_only=False); model.module.load_state_dict(best["model_state"], strict=True); best_step = int(best["global_step"])
    bundles = {}; predictions = {}; point_rows = []; comparison_rows = []
    return_ridge_root = return_ridge_manifest.parent
    rank_ridge_root = rank_ridge_manifest.parent
    for number, (name, bounds) in enumerate(PERIODS.items()):
        if name == "select_valid": raw, scaled, loader = raw_valid, valid, valid_loader
        else:
            raw = V7RawDataset(config_path=MATERIALIZATION, start=bounds[0], end=bounds[1], cache_capacity=int(training["provider_symbol_cache_capacity"])); scaled = V7ScaledDataset(raw, scalers)
            loader = make_eval_loader(scaled, world_size=world, rank=rank, batch_size=int(training["eval_batch_size_per_rank"]), workers=int(training["workers_per_rank"]), prefetch_factor=int(training["prefetch_factor"]), seed=seed)
        frame = gather_v8c_prediction_frame(model, loader, raw, scalers, device=device, rank=rank, world_size=world, shard_root=output, tag=f"final_{name}")
        if rank == 0:
            assert frame is not None
            frame = formal_v8c_prediction_columns(frame); frame.to_parquet(output / f"{name}_predictions.parquet", index=False, compression="zstd")
            bundle = evaluate_prediction_frame(frame, bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 1000 * number}), minimum_rows_per_industry_cell=5, within_industry_score_column="prediction", within_industry_target_column="residual_target", normal_execution_states=["NORMAL"], blocked_execution_states=["ENTRY_LIMIT_LOCKED", "TARGET_LIMIT_LOCKED"])
            bundles[name] = bundle; predictions[name] = frame
            for table_name, table in bundle.signal_tables.items(): table.to_csv(output / f"{name}_{table_name}_signal_metrics.csv", index=False)
            for table_name, table in bundle.daily_tables.items(): table.to_csv(output / f"{name}_{table_name}_daily_metrics.csv", index=False)
            return_ridge = pd.read_parquet(return_ridge_root / f"{name}_predictions.parquet")
            rank_ridge = pd.read_parquet(rank_ridge_root / f"{name}_predictions.parquet")
            for comparator_number, (comparator, comparator_name) in enumerate(((return_ridge, "same_population_return_Ridge"), (rank_ridge, "same_population_rank_target_Ridge"))):
                _, _, _, paired = evaluate_comparator(frame, bundle, comparator, comparator_name=comparator_name, segment=name, score_column="prediction", bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 100_000 + 100 * comparator_number + number}), population_policy="exact")
                comparison_rows.extend(paired)
            observed = frame["target_observed"].to_numpy(dtype=bool)
            candidate_point = point_metrics(frame.loc[observed, "target"].to_numpy(), frame.loc[observed, "return_prediction"].to_numpy())
            ridge_point = point_metrics(return_ridge.loc[observed, "target"].to_numpy(), return_ridge.loc[observed, "prediction"].to_numpy())
            bundle.summary["point"] = {
                **candidate_point,
                "prediction_column": "return_prediction",
                "ranking_score_column": "rank_prediction",
            }
            point_rows.append({"segment": name, **{f"return_head_{key}": value for key, value in candidate_point.items()}, "ridge_rmse": ridge_point["rmse"], "return_head_rmse_skill_vs_ridge": 1.0 - candidate_point["rmse"] / ridge_point["rmse"], "return_prediction_std_over_target_std": candidate_point["prediction_std"] / candidate_point["target_std"], "rank_prediction_std": float(frame.loc[observed, "rank_prediction"].std(ddof=0)), "top10_winner_lift": bundle.summary["global"]["top10_lift"], "top20_winner_lift": top20_winner_lift(frame)})
        dist.barrier()
    if rank == 0:
        comparisons = pd.DataFrame(comparison_rows); comparisons.to_csv(output / "ridge_paired_5day_bootstrap.csv", index=False)
        points = pd.DataFrame(point_rows); points.to_csv(output / "point_and_lift_metrics.csv", index=False)
        alpha_pass = all(float(bundles[name].summary["global"][field]) > 0 for name in PERIODS for field in ("daily_rank_ic", "top20_minus_middle"))
        required = comparisons.loc[comparisons["comparator"].eq("same_population_rank_target_Ridge") & comparisons["metric"].isin(["rank_ic", "top20_minus_middle"])]
        ridge_increment_pass = len(required) == 6 and bool((required["mean_delta"] > 0).all()) and bool((required.loc[required["metric"].eq("top20_minus_middle"), "block_lower_95"] > 0).all())
        decision = "PASS_V8C_SOFT_SPEARMAN_AND_MODEL_INCREMENT" if alpha_pass and ridge_increment_pass else "FAIL_V8C_SOFT_SPEARMAN_STOP_NO_APPROXIMATION_OR_WEIGHT_SEARCH_NO_APRIL"
        curves = plot_curves(history, best_step, output, docs)
        summary_rows = []
        for row in point_rows:
            name = row["segment"]; global_metrics = bundles[name].summary["global"]
            summary_rows.append({"segment": name, "Rank IC": global_metrics["daily_rank_ic"], "Top10-Middle": global_metrics["top10_minus_middle"], "Top20-Middle": global_metrics["top20_minus_middle"], "return RMSE skill vs Ridge": row["return_head_rmse_skill_vs_ridge"], "return pred std / target std": row["return_prediction_std_over_target_std"], "rank score std": row["rank_prediction_std"], "Top10 winner lift": row["top10_winner_lift"], "Top20 winner lift": row["top20_winner_lift"]})
        table = pd.DataFrame(summary_rows).to_markdown(index=False, floatfmt=".6f")
        report = f"# Cross-sectional Alpha V8C SoftRank 120m\n\n结论：`{decision}`；best step `{best_step}`。\n\nV8C 完整复用 V7 PIT20 5–10 mid80 人口、Feature、backbone、容量、seed、optimizer、步数与时间切分；唯一主动变化是在完整 observable list 上用 pairwise-sigmoid SoftRank 近似直接优化 Soft-Spearman。score 先按当前 signal 标准差归一化，近似温度固定为0.1、chunk 128，并保留0.1弱收益Huber；未搜索近似参数或增加模型参数。\n\n## 冻结结果\n\n{table}\n\n排序使用 SoftRank score head；RMSE 使用独立 return head。排序增量主比较是同人口 Rank-Ridge；原 V7 return-Ridge 作为收益尺度与系统级上下文对照。April 及以后未读取；未执行近似常数/权重搜索、multi-horizon、refit、策略、回测、交易或远端推送。\n\n![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)\n\n![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"
        (docs / "TRAINING_REPORT.md").write_text(report, encoding="utf-8")
        files = [{"path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in sorted(output.rglob("*")) if path.is_file() and path != terminal_path]
        manifest = {"schema_version": "cross_sectional_alpha_v8c_softrank_training_manifest_v1", "experiment_id": config["experiment_id"], "decision": decision, "best_step": best_step, "latest_step": global_step, "identities": identities, "alpha_gate_pass": alpha_pass, "same_population_rank_target_ridge_increment_gate_pass": ridge_increment_pass, "return_ridge_role": "context_and_return_head_rmse_baseline", "rank_target_ridge_role": "primary_linear_ranking_increment_gate", "segments": {name: bundle.summary for name, bundle in bundles.items()}, "point_and_lift_metrics": point_rows, "paired_comparisons": comparison_rows, "curves": curves, "runtime_seconds": time.time() - started, "files": files, "april_or_later_read": False, "temperature_search_executed": False, "soft_rank_approximation_search_executed": False, "loss_weight_search_executed": False, "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False}
        atomic_json(terminal_path, manifest); print(json.dumps({"decision": decision, "best_step": best_step}, ensure_ascii=False), flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
