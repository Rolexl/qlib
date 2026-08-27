#!/usr/bin/env python3
"""V5 small-sample memorization and multi-seed shuffled-label null gates."""

from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn import functional
from torch.utils.data import DataLoader, default_collate

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    BootstrapSpec,
    cross_sectional_metrics,
    noncircular_moving_block_summary,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    V5RawDataset,
    V5ScaledDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
    sha256_file,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import (
    SignalLossConfig,
    fixed_global_pair_universe,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    artifact_file_identities,
    atomic_json,
    build_v5_core_model,
    close_v5_array_cache,
    implementation_code_identity,
    load_formal_config,
    model_inputs,
    require_generated_gate,
    reuse_or_reject_gate_output,
    seed_process,
    segment_bounds,
    validate_manifest_files,
    validate_outcome_audit,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"


def local_signal_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device,
    config: SignalLossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    output = model(**model_inputs(batch, device)).float()
    industry, residual = output[:, 0], output[:, 1]
    final = industry + residual
    observed = batch["target_observed"].to(device)
    target = batch["target"].to(device).float()
    industry_target = batch["industry_component_target"].to(device).float()
    residual_target = batch["stock_residual_target"].to(device).float()
    final_huber = functional.huber_loss(
        final[observed], target[observed], delta=config.huber_delta
    )
    industry_huber = functional.huber_loss(
        industry[observed], industry_target[observed], delta=config.huber_delta
    )
    residual_huber = functional.huber_loss(
        residual[observed], residual_target[observed], delta=config.huber_delta
    )
    percentile = batch["target_percentile"].numpy()[batch["target_observed"].numpy()]
    symbols = batch["symbol_position"].numpy()[batch["target_observed"].numpy()]
    signal = int(torch.unique(batch["calendar_index"]).item())
    universe = fixed_global_pair_universe(
        symbols.astype(np.int64),
        percentile,
        signal_id=signal,
        pairs_per_signal=config.pairs_per_signal,
        seed=config.pair_seed,
        minimum_rank_distance=config.minimum_rank_distance,
    )
    if universe.selected_pair_count:
        left = torch.as_tensor(universe.left, device=device)
        right = torch.as_tensor(universe.right, device=device)
        observed_score = final[observed]
        observed_percentile = batch["target_percentile"].to(device)[observed]
        direction = torch.sign(observed_percentile[left] - observed_percentile[right])
        margin = (
            direction
            * (observed_score[left] - observed_score[right])
            / config.pairwise_temperature
        )
        pairwise = functional.softplus(-margin).mean()
    else:
        pairwise = final.sum() * 0
    total = (
        config.final_point_weight * final_huber
        + config.industry_point_weight * industry_huber
        + config.residual_point_weight * residual_huber
        + config.pairwise_weight * pairwise
    )
    return total, {
        "total": float(total.detach()),
        "final_huber": float(final_huber.detach()),
        "industry_huber": float(industry_huber.detach()),
        "residual_huber": float(residual_huber.detach()),
        "pairwise": float(pairwise.detach()),
    }


def fixed_signal_batches(
    data: V5ScaledDataset,
    *,
    rows: int,
    seed: int,
    rows_per_signal: int = 128,
) -> list[dict[str, torch.Tensor]]:
    raw = data.raw
    if rows % rows_per_signal:
        raise RuntimeError("sanity rows must be divisible by rows_per_signal")
    unique, counts = np.unique(raw.ends[raw.target_observed], return_counts=True)
    eligible = unique[counts >= rows_per_signal]
    count = rows // rows_per_signal
    if len(eligible) < count:
        raise RuntimeError("insufficient observed signal cells for bounded sanity")
    rng = np.random.default_rng(seed)
    signals = np.sort(rng.choice(eligible, size=count, replace=False))
    batches = []
    for signal in signals:
        candidates = np.flatnonzero((raw.ends == signal) & raw.target_observed)
        selected = rng.choice(candidates, size=rows_per_signal, replace=False)
        batches.append(default_collate([data[int(index)] for index in selected]))
    return batches


@torch.no_grad()
def evaluate_fixed(
    model: torch.nn.Module,
    batches: list[dict[str, torch.Tensor]],
    *,
    device: torch.device,
    config: SignalLossConfig,
) -> dict[str, float]:
    model.eval()
    values = [
        local_signal_loss(model, batch, device=device, config=config)[1]
        for batch in batches
    ]
    return {name: float(np.mean([row[name] for row in values])) for name in values[0]}


def shuffled_batches(
    batches: list[dict[str, torch.Tensor]], seed: int
) -> list[dict[str, torch.Tensor]]:
    result = copy.deepcopy(batches)
    triples = torch.cat(
        [
            torch.stack(
                (
                    batch["target"],
                    batch["industry_component_target"],
                    batch["stock_residual_target"],
                ),
                dim=1,
            )
            for batch in result
        ]
    )
    permutation = torch.randperm(
        len(triples), generator=torch.Generator().manual_seed(seed)
    )
    shuffled = triples[permutation]
    cursor = 0
    for batch in result:
        size = len(batch["target"])
        values = shuffled[cursor : cursor + size]
        batch["target"] = values[:, 0]
        batch["industry_component_target"] = values[:, 1]
        batch["stock_residual_target"] = values[:, 2]
        order = torch.argsort(torch.argsort(batch["target"], stable=True), stable=True)
        batch["target_percentile"] = order.float() / max(1, size - 1)
        cursor += size
    return result


@torch.no_grad()
def january_prediction_frame(
    model: torch.nn.Module,
    data: V5ScaledDataset,
    *,
    device: torch.device,
    scalers: dict[str, Any],
    workers: int,
    batch_size: int,
) -> pd.DataFrame:
    loader = DataLoader(
        data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=bool(workers),
        prefetch_factor=2 if workers else None,
    )
    model.eval()
    scores: list[np.ndarray] = []
    residual_scores: list[np.ndarray] = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**model_inputs(batch, device)).float()
        scores.append((output[:, 0] + output[:, 1]).cpu().numpy())
        residual_scores.append(output[:, 1].cpu().numpy())
    scaled_score = np.concatenate(scores).astype(np.float64)
    scaled_residual = np.concatenate(residual_scores).astype(np.float64)
    target_stats = scalers["targets"]
    scale = float(target_stats["common_iqr"])
    prediction = scaled_score * scale + float(target_stats["pool_relative_center"])
    residual_prediction = scaled_residual * scale + float(
        target_stats["stock_residual_component_center"]
    )
    reference = data.raw.references
    observed = reference["target_observed"].to_numpy(dtype=bool)
    raw_target = reference["price_return"].to_numpy(dtype=np.float32).copy()
    raw_target[~observed] = np.nan
    return pd.DataFrame(
        {
            "calendar_index": reference["signal_offset"].to_numpy(dtype=np.int32),
            "symbol_position": reference["symbol_position"].to_numpy(dtype=np.int32),
            "date": data.raw.provider.calendar[
                reference["signal_offset"].to_numpy(dtype=np.int64)
            ]
            .normalize()
            .strftime("%Y-%m-%d"),
            "prediction": prediction,
            "residual_prediction": residual_prediction,
            "target": reference["target_pool_relative"].to_numpy(dtype=np.float32),
            "residual_target": reference["target_stock_residual"].to_numpy(
                dtype=np.float32
            ),
            "raw_target": raw_target,
            "signal_population_member": True,
            "price_outcome_observed": observed,
            "execution_state": reference["execution_state"].astype(str).to_numpy(),
        }
    )


def daily_balanced_accuracy(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.loc[frame["price_outcome_observed"]].copy()
    rows = []
    for date, value in work.groupby("date", sort=True):
        truth = value["target"].to_numpy(dtype=np.float64) > 0
        predicted = value["prediction"].to_numpy(dtype=np.float64) > 0
        recall_up = float(predicted[truth].mean()) if truth.any() else math.nan
        recall_down = float((~predicted[~truth]).mean()) if (~truth).any() else math.nan
        rows.append(
            {
                "date": str(date),
                "balanced_accuracy": (recall_up + recall_down) / 2,
                "balanced_accuracy_centered": (recall_up + recall_down) / 2 - 0.5,
            }
        )
    return pd.DataFrame(rows)


def null_metrics(
    frame: pd.DataFrame, *, bootstrap: BootstrapSpec
) -> tuple[dict[str, Any], pd.DataFrame]:
    cross, _, daily = cross_sectional_metrics(frame, bootstrap=bootstrap)
    bacc = daily_balanced_accuracy(frame)
    daily = daily.merge(bacc, on="date", how="inner", validate="one_to_one")
    rank = noncircular_moving_block_summary(
        daily["rank_ic"].to_numpy(dtype=np.float64), spec=bootstrap
    )
    balanced = noncircular_moving_block_summary(
        daily["balanced_accuracy_centered"].to_numpy(dtype=np.float64),
        spec=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + 1}),
    )
    return {
        "daily_rank_ic": cross["daily_rank_ic"],
        "rank_ic_null": rank,
        "daily_balanced_accuracy": float(daily["balanced_accuracy"].mean()),
        "balanced_accuracy_minus_half_null": balanced,
    }, daily


def main() -> None:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    config = load_formal_config(CONFIG)
    if config["authority"].get("sanity") is not True or world != 8:
        raise RuntimeError("V5 sanity requires explicit authority and eight GPUs")
    root = Path(config["roots"]["project_root"])
    _, implementation_digest = implementation_code_identity(config, root)
    output = root / config["roots"]["artifact_root"] / "sanity"
    config_sha = sha256_file(CONFIG)
    # A terminal downstream artifact is reusable only while its prerequisite
    # gate still exists with the same frozen config and implementation identity.
    # Do this before the early-return path so deleting or tampering with the
    # preflight cannot be hidden by an otherwise byte-valid sanity directory.
    require_generated_gate(
        root,
        config["upstream_gates"]["preflight"],
        config_sha256=config_sha,
        implementation_code_identity_sha256=implementation_digest,
        name="preflight",
    )
    existing: dict[str, Any] | None = None
    if rank == 0:
        existing = reuse_or_reject_gate_output(
            output,
            config_sha256=config_sha,
            implementation_code_identity_sha256=implementation_digest,
            terminal_decisions=(
                "PASS_V5_SANITY",
                "FAIL_V5_SMALL_SAMPLE_OVERFIT_IMPLEMENTATION_INVESTIGATION",
                "FAIL_V5_SANITY_STOP",
            ),
        )
        if existing is None:
            output.mkdir(parents=True, exist_ok=True)
    payload = [existing]
    dist.broadcast_object_list(payload, src=0)
    existing = payload[0]
    if existing is not None:
        if rank == 0:
            seeds = [int(value) for value in config["sanity"]["shuffled_label_null"]["seeds"]]
            required = ["small_sample_overfit_curve.json"]
            if existing["decision"] != "FAIL_V5_SMALL_SAMPLE_OVERFIT_IMPLEMENTATION_INVESTIGATION":
                required.extend(
                    name
                    for seed in seeds
                    for name in (
                        f"seed_{seed}.json",
                        f"seed_{seed}_initial_daily.csv",
                        f"seed_{seed}_trained_daily.csv",
                    )
                )
            validate_manifest_files(output, existing.get("files"), required_paths=required)
            print(json.dumps(existing, ensure_ascii=False, indent=2))
        dist.barrier()
        dist.destroy_process_group()
        return
    dist.barrier()
    audit_spec = config["sanity"]["outcome_audit_manifest"]
    materialization_config = json.loads(
        (
            root / config["immutable_data_inputs"]["materialization_config"]["path"]
        ).read_text(encoding="utf-8")
    )
    audit_path, _ = validate_outcome_audit(
        root, audit_spec, materialization_config=materialization_config
    )
    scalers = json.loads(
        (root / config["immutable_data_inputs"]["train_scalers"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    periods = segment_bounds(config)
    raw_train = V5RawDataset(
        config_path=CONFIG,
        start=periods["train"][0],
        end=periods["train"][1],
        cache_capacity=int(config["training"]["provider_symbol_cache_capacity"]),
    )
    train = V5ScaledDataset(raw_train, scalers)
    raw_valid = V5RawDataset(
        config_path=CONFIG,
        start=periods["select_valid"][0],
        end=periods["select_valid"][1],
        cache_capacity=int(config["training"]["provider_symbol_cache_capacity"]),
    )
    valid = V5ScaledDataset(raw_valid, scalers)
    vocabulary = int(raw_train.provider.catalog["coverage"]["industry_vocabulary"])
    loss_config = SignalLossConfig.from_mapping(config["loss"])
    sanity = config["sanity"]
    overfit_spec = sanity["small_sample_overfit"]
    overfit_result: dict[str, Any] | None = None
    if rank == 0:
        batches = fixed_signal_batches(
            train,
            rows=int(overfit_spec["fixed_observed_rows"]),
            seed=int(config["training"]["seed"]),
        )
        seed_process(int(config["training"]["seed"]), 0)
        model = build_v5_core_model(
            config, industry_vocab_size=vocabulary, dropout=0.0
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(overfit_spec["learning_rate"]),
            weight_decay=float(overfit_spec["weight_decay"]),
        )
        initial = evaluate_fixed(model, batches, device=device, config=loss_config)
        curve = [{"step": 0, **initial}]
        started = time.time()
        for step in range(1, int(overfit_spec["maximum_steps"]) + 1):
            batch = batches[(step - 1) % len(batches)]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = local_signal_loss(model, batch, device=device, config=loss_config)
            loss.backward()
            optimizer.step()
            if step % 100 == 0 or step == int(overfit_spec["maximum_steps"]):
                current = evaluate_fixed(
                    model, batches, device=device, config=loss_config
                )
                curve.append({"step": step, **current})
                if (
                    current["final_huber"]
                    < float(overfit_spec["final_final_huber_maximum"])
                    and current["industry_huber"]
                    < float(overfit_spec["final_industry_huber_maximum"])
                    and current["residual_huber"]
                    < float(overfit_spec["final_residual_huber_maximum"])
                ):
                    break
        final = curve[-1]
        passed = bool(
            final["total"]
            < initial["total"]
            * float(overfit_spec["final_total_fraction_of_initial_maximum"])
            and final["final_huber"] < float(overfit_spec["final_final_huber_maximum"])
            and final["industry_huber"]
            < float(overfit_spec["final_industry_huber_maximum"])
            and final["residual_huber"]
            < float(overfit_spec["final_residual_huber_maximum"])
        )
        atomic_json(output / "small_sample_overfit_curve.json", curve)
        overfit_result = {
            "decision": "PASS_V5_SMALL_SAMPLE_OVERFIT"
            if passed
            else "FAIL_V5_SMALL_SAMPLE_OVERFIT_IMPLEMENTATION_INVESTIGATION",
            "rows": int(overfit_spec["fixed_observed_rows"]),
            "dropout": 0.0,
            "steps": int(curve[-1]["step"]),
            "initial": initial,
            "final": final,
            "runtime_seconds": time.time() - started,
        }
    payload = [overfit_result]
    dist.broadcast_object_list(payload, src=0)
    overfit_result = payload[0]
    if not str(overfit_result["decision"]).startswith("PASS"):
        if rank == 0:
            manifest = {
                "schema_version": "cross_sectional_alpha_v5_sanity_manifest_v1",
                "experiment_id": config["experiment_id"],
                "decision": "FAIL_V5_SMALL_SAMPLE_OVERFIT_IMPLEMENTATION_INVESTIGATION",
                "config_sha256": config_sha,
                "implementation_code_identity_sha256": implementation_digest,
                "label_recomputation": {
                    "decision": audit_spec["decision"],
                    "manifest_sha256": sha256_file(audit_path),
                    "full_population_recomputation": True,
                },
                "small_sample_overfit": overfit_result,
                "shuffled_label_null": {
                    "decision": "NOT_RUN_AFTER_SMALL_SAMPLE_IMPLEMENTATION_FAILURE"
                },
                "april_or_later_read": False,
                "formal_model_training_executed": False,
                "refit_strategy_backtest_trading_remote_push_executed": False,
            }
            manifest["files"] = artifact_file_identities(output)
            atomic_json(output / "manifest.json", manifest)
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
        dist.barrier()
        dist.destroy_process_group()
        return
    dist.barrier()

    null_spec = sanity["shuffled_label_null"]
    seeds = [int(value) for value in null_spec["seeds"]]
    if len(seeds) != world or len(set(seeds)) != world:
        raise RuntimeError("V5 shuffled-label seeds must map one-to-one to ranks")
    seed = seeds[rank]
    train_batches = fixed_signal_batches(
        train,
        rows=int(null_spec["training_rows"]),
        seed=int(config["training"]["seed"]) + 17,
    )
    shuffled = shuffled_batches(train_batches, seed)
    # ``fixed_signal_batches`` accesses Train directly in the rank process.
    # DataLoader uses ``fork`` on this host, so retaining that 46-mmap-per-symbol
    # cache would duplicate it into every January worker before the worker builds
    # its own Valid cache and can exhaust ``vm.max_map_count``.  The batches own
    # their tensor bytes; releasing the parent cache cannot change the samples.
    parent_train_cache_cleanup = close_v5_array_cache(raw_train)
    sanity_eval_workers = int(config["training"]["workers_per_rank"])
    # ``seed`` is already the exact rank-mapped, pre-registered model seed.
    seed_process(seed, identical_model_seed=True)
    model = build_v5_core_model(config, industry_vocab_size=vocabulary, dropout=0.0).to(
        device
    )
    bootstrap = BootstrapSpec(
        block_length=5,
        replicates=int(config["evaluation"]["bootstrap"]["replicates"]),
        seed=seed,
    )
    initial_frame = january_prediction_frame(
        model,
        valid,
        device=device,
        scalers=scalers,
        workers=sanity_eval_workers,
        batch_size=int(config["training"]["eval_batch_size_per_rank"]),
    )
    initial_metrics, initial_daily = null_metrics(initial_frame, bootstrap=bootstrap)
    del initial_frame
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(null_spec["learning_rate"]), weight_decay=0.0
    )
    started = time.time()
    for step in range(1, int(null_spec["training_steps"]) + 1):
        batch = shuffled[(step - 1) % len(shuffled)]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = local_signal_loss(model, batch, device=device, config=loss_config)
        loss.backward()
        optimizer.step()
    trained_frame = january_prediction_frame(
        model,
        valid,
        device=device,
        scalers=scalers,
        workers=sanity_eval_workers,
        batch_size=int(config["training"]["eval_batch_size_per_rank"]),
    )
    trained_metrics, trained_daily = null_metrics(trained_frame, bootstrap=bootstrap)
    del trained_frame
    initial_daily.assign(stage="initialization_only").to_csv(
        output / f"seed_{seed}_initial_daily.csv", index=False
    )
    trained_daily.assign(stage="shuffled_label_trained").to_csv(
        output / f"seed_{seed}_trained_daily.csv", index=False
    )
    seed_result = {
        "seed": seed,
        "initialization_only": initial_metrics,
        "shuffled_label_trained": trained_metrics,
        "training_rows": int(null_spec["training_rows"]),
        "training_steps": int(null_spec["training_steps"]),
        "january_eval_workers_per_rank": sanity_eval_workers,
        "parent_train_cache_cleanup_before_valid_fork": parent_train_cache_cleanup,
        "runtime_seconds": time.time() - started,
    }
    atomic_json(output / f"seed_{seed}.json", seed_result)
    dist.barrier()

    if rank == 0:
        seed_results = [
            json.loads((output / f"seed_{value}.json").read_text(encoding="utf-8"))
            for value in seeds
        ]

        def direction(result: dict[str, Any], metric: str) -> int:
            section = result["shuffled_label_trained"][metric]
            if float(section["one_sided_lower_95"]) > 0:
                return 1
            if float(section["one_sided_upper_95"]) < 0:
                return -1
            return 0

        repeats = {}
        leak = False
        for metric in ("rank_ic_null", "balanced_accuracy_minus_half_null"):
            directions = [direction(result, metric) for result in seed_results]
            positive = directions.count(1)
            negative = directions.count(-1)
            repeatable = max(positive, negative) >= int(
                null_spec["repeatable_leakage_minimum_seeds_same_direction"]
            )
            repeats[metric] = {
                "positive_significant_seeds": positive,
                "negative_significant_seeds": negative,
                "repeatable_same_direction": repeatable,
            }
            leak = leak or repeatable
        null_decision = (
            "FAIL_V5_REPEATABLE_SHUFFLED_LABEL_LEAKAGE_INVESTIGATION"
            if leak
            else "PASS_V5_NO_REPEATABLE_SHUFFLED_LABEL_LEAKAGE"
        )
        audit_pass = True
        passed = (
            audit_pass
            and overfit_result["decision"] == "PASS_V5_SMALL_SAMPLE_OVERFIT"
            and null_decision == "PASS_V5_NO_REPEATABLE_SHUFFLED_LABEL_LEAKAGE"
        )
        manifest = {
            "schema_version": "cross_sectional_alpha_v5_sanity_manifest_v1",
            "experiment_id": config["experiment_id"],
            "decision": "PASS_V5_SANITY" if passed else "FAIL_V5_SANITY_STOP",
            "config_sha256": config_sha,
            "implementation_code_identity_sha256": implementation_digest,
            "label_recomputation": {
                "decision": sanity["outcome_audit_manifest"]["decision"]
                if audit_pass
                else "FAIL_V5_OUTCOME_AUDIT_IDENTITY",
                "manifest_sha256": sha256_file(audit_path),
                "full_population_recomputation": True,
            },
            "small_sample_overfit": overfit_result,
            "shuffled_label_null": {
                "decision": null_decision,
                "initialization_only_included": True,
                "seeds": seeds,
                "seed_results": seed_results,
                "repeatable_direction_test": repeats,
                "block_identity": "ordinary_noncircular_moving_block_by_trading_day",
                "horizon_minutes": 120,
            },
            "april_or_later_read": False,
            "formal_model_training_executed": False,
            "refit_strategy_backtest_trading_remote_push_executed": False,
        }
        manifest["files"] = artifact_file_identities(output)
        atomic_json(output / "manifest.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
