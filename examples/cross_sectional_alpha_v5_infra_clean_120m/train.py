#!/usr/bin/env python3
"""Formal eight-GPU, one-signal-one-step V5 120-minute training runner."""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    BootstrapSpec,
    V5EvaluationError,
    bootstrap_spec_from_mapping,
    evaluate_comparator,
    evaluate_gate,
    evaluate_prediction_frame,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.verifier import (
    _assert_formal_upstream_gates,
    parquet_date_bounds_without_data_read,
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
    make_exact_resume_checkpoint,
    reduce_signal_loss_metrics,
    restore_exact_resume_checkpoint,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    V5ExecutionError,
    artifact_file_identities,
    atomic_json,
    atomic_torch,
    build_v5_core_model,
    choose_best,
    enable_bitwise_deterministic_execution,
    exact_tree_equal,
    formal_prediction_columns,
    forward_zero_supervision_signal,
    gather_prediction_frame,
    global_target_observed_count,
    implementation_code_identity,
    load_formal_config,
    make_eval_loader,
    make_formal_ddp,
    make_optimizer_scheduler,
    make_train_loader,
    no_selectable_checkpoint_manifest,
    plot_training_curves,
    prime_fresh_ddp_reducer_before_restore,
    require_generated_gate,
    require_mature_ddp_reducer,
    reset_loader_generator,
    runtime_environment_evidence,
    seed_process,
    segment_bounds,
    selection_metrics,
    signal_loss,
    validate_manifest_files,
    validate_terminal_training_output,
    validation_losses,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="require and restore latest.pt instead of starting a new run",
    )
    return parser.parse_args()


def broadcast_object(value: Any, rank: int) -> Any:
    payload = [value if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def assert_upstream(
    config: dict[str, Any], root: Path, *, implementation_digest: str
) -> dict[str, str]:
    identities: dict[str, str] = {}
    config_sha = sha256_file(CONFIG)
    for name, spec in config["upstream_gates"].items():
        path, value = require_generated_gate(
            root,
            spec,
            config_sha256=config_sha,
            implementation_code_identity_sha256=implementation_digest,
            name=name,
        )
        if name == "same_population_ridge":
            validate_manifest_files(
                path.parent,
                value.get("files"),
                required_paths=(
                    "select_valid_predictions.parquet",
                    "february_predictions.parquet",
                    "march_predictions.parquet",
                ),
            )
        identities[name] = sha256_file(path)
    return identities


def training_data_identity(
    raw: V5RawDataset, config: dict[str, Any], sampler_population_sha256: str
) -> dict[str, Any]:
    immutable = config["immutable_data_inputs"]
    return {
        "materialization_config_sha256": immutable["materialization_config"]["sha256"],
        "materialization_manifest_sha256": immutable["materialization_manifest"][
            "sha256"
        ],
        "preparation_manifest_sha256": immutable["preparation_manifest"]["sha256"],
        "train_scalers_sha256": immutable["train_scalers"]["sha256"],
        "train_reference_sha256": raw.reference_sha256,
        "train_outcome_sha256": raw.outcome_sha256,
        "sampler_population_sha256": sampler_population_sha256,
        "calendar_size": len(raw.provider.calendar),
    }


def read_comparator(path: Path, *, start: str, end: str) -> pd.DataFrame:
    if not path.is_file():
        raise V5ExecutionError(f"comparator prediction absent: {path}")
    minimum, maximum = parquet_date_bounds_without_data_read(path)
    if minimum < start or maximum >= end or maximum >= "2026-04-01":
        raise V5ExecutionError(f"refusing out-of-period comparator read: {path}")
    frame = pd.read_parquet(path)
    if "date" not in frame:
        raise V5ExecutionError(f"comparator date identity absent: {path}")
    dates = frame["date"].astype(str)
    if dates.min() < start or dates.max() >= end or dates.max() >= "2026-04-01":
        raise V5ExecutionError(f"comparator escaped registered period: {path}")
    return frame


def write_bundle_tables(output: Path, segment: str, bundle: Any) -> None:
    for name, frame in bundle.signal_tables.items():
        frame.to_csv(output / f"{segment}_{name}_signal_metrics.csv", index=False)
    for name, frame in bundle.daily_tables.items():
        frame.to_csv(output / f"{segment}_{name}_daily_metrics.csv", index=False)


def resume_event_identities(output: Path) -> list[dict[str, str]]:
    directory = output / "resume_events"
    if not directory.exists():
        return []
    return [
        {
            "path": path.relative_to(output).as_posix(),
            "sha256": sha256_file(path),
        }
        for path in sorted(directory.glob("event-*/manifest.json"))
    ]


def main() -> None:
    args = parse_args()
    config = load_formal_config(CONFIG)
    deterministic_execution = enable_bitwise_deterministic_execution(config)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if config["authority"].get("single_120m_training") is not True:
        raise V5ExecutionError("formal V5 120m training authority absent")
    if world != int(config["training"]["world_size"]):
        raise V5ExecutionError("formal V5 training requires exactly eight ranks")
    root = Path(config["roots"]["project_root"])
    implementation_mapping, implementation_digest = implementation_code_identity(
        config, root
    )
    artifact_root = root / config["roots"]["artifact_root"]
    output = artifact_root / config["evaluation"]["training_subdirectory"]
    documentation = root / config["roots"]["documentation_root"]
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        documentation.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        terminal = validate_terminal_training_output(
            output,
            documentation,
            config_sha256=sha256_file(CONFIG),
            implementation_code_identity_sha256=implementation_digest,
            terminal_decisions=(
                config["terminal_gate"]["pass_decision"],
                config["terminal_gate"]["fail_decision"],
                "FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP",
            ),
        )
        if rank == 0:
            print(json.dumps(terminal, ensure_ascii=False, indent=2))
        dist.barrier()
        dist.destroy_process_group()
        return
    output_entries = list(output.iterdir())
    if args.resume:
        required_partial = {"latest.pt", "training_contract.json", "loss_curve.json"}
        if not required_partial.issubset({path.name for path in output_entries}):
            raise V5ExecutionError("resume requested without complete partial identity")
        partial_contract = json.loads(
            (output / "training_contract.json").read_text(encoding="utf-8")
        )
        if (
            partial_contract.get("config_sha256") != sha256_file(CONFIG)
            or partial_contract.get("implementation_code_identity_sha256")
            != implementation_digest
        ):
            raise V5ExecutionError("partial training contract identity drift")
    elif output_entries:
        raise V5ExecutionError("fresh formal run refuses non-empty partial output")
    formal_document_names = {
        "TRAINING_REPORT.md",
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    }
    if not args.resume and any(
        (documentation / name).exists() for name in formal_document_names
    ):
        raise V5ExecutionError("fresh formal run refuses stale documentation output")

    upstream = assert_upstream(
        config, root, implementation_digest=implementation_digest
    )
    independent_error: str | None = None
    independent_hashes: dict[str, str] | None = None
    if rank == 0:
        try:
            independent_hashes, _, _ = _assert_formal_upstream_gates(
                config,
                root,
                implementation=implementation_mapping,
                implementation_digest=implementation_digest,
            )
        except Exception as error:  # noqa: BLE001 - broadcast fail-closed result
            independent_error = f"{type(error).__name__}: {error}"
    independent_payload: list[Any] = [independent_error, independent_hashes]
    dist.broadcast_object_list(independent_payload, src=0)
    if independent_payload[0] is not None or independent_payload[1] != upstream:
        raise V5ExecutionError(
            "formal upstream independent verification failed before training: "
            f"{independent_payload[0] or 'gate hash mismatch'}"
        )
    scalers_path = root / config["immutable_data_inputs"]["train_scalers"]["path"]
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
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
    training = config["training"]
    seed = int(training["seed"])
    environment = runtime_environment_evidence(
        cache_capacity=int(training["provider_symbol_cache_capacity"]),
        workers_per_rank=int(training["workers_per_rank"]),
        world_size=world,
        loader_pools_per_rank=2,
    )
    if any(
        environment.get(name) != value
        for name, value in deterministic_execution.items()
        if name != "bitwise_exact_resume"
    ):
        raise V5ExecutionError("formal training deterministic environment drift")
    sampler, train_loader = make_train_loader(
        train,
        world_size=world,
        rank=rank,
        seed=seed,
        workers=int(training["workers_per_rank"]),
        prefetch_factor=int(training["prefetch_factor"]),
    )
    valid_loader = make_eval_loader(
        valid,
        world_size=world,
        rank=rank,
        batch_size=int(training["eval_batch_size_per_rank"]),
        workers=int(training["workers_per_rank"]),
        prefetch_factor=int(training["prefetch_factor"]),
        seed=seed,
    )
    signal_count = len(sampler.cells)
    signal_observed = (
        raw_train.references.groupby("signal_offset", sort=False, observed=True)[
            "target_observed"
        ]
        .any()
        .to_dict()
    )
    supervised_signals_per_epoch = int(sum(signal_observed.values()))
    zero_supervision_signals_per_epoch = signal_count - supervised_signals_per_epoch
    expected_zero = int(
        config["population"]["zero_supervision_signal_contract"]["train"]
    )
    if zero_supervision_signals_per_epoch != expected_zero:
        raise V5ExecutionError("Train zero-supervision signal contract drift")
    total_steps = supervised_signals_per_epoch * int(training["epochs"])
    seed_process(seed, rank, identical_model_seed=True)
    network = build_v5_core_model(
        config,
        industry_vocab_size=int(
            raw_train.provider.catalog["coverage"]["industry_vocabulary"]
        ),
    ).to(device)
    model = make_formal_ddp(network, config, local_rank=local_rank)
    seed_process(seed, rank)
    optimizer, scheduler = make_optimizer_scheduler(
        model, config, total_steps=total_steps
    )
    loss_config = SignalLossConfig.from_mapping(config["loss"])
    config_sha = sha256_file(CONFIG)
    data_identity = training_data_identity(raw_train, config, sampler.population_sha256)
    contract = {
        "schema_version": "cross_sectional_alpha_v5_training_contract_v2",
        "experiment_id": config["experiment_id"],
        "config_sha256": config_sha,
        "implementation_code_sha256": implementation_mapping,
        "implementation_code_identity_sha256": implementation_digest,
        "upstream_gate_sha256": upstream,
        "data_identity": data_identity,
        "world_size": world,
        "precision": "BF16",
        "full_population_signals_per_epoch": signal_count,
        "supervised_update_steps_per_epoch": supervised_signals_per_epoch,
        "zero_supervision_signals_per_epoch": zero_supervision_signals_per_epoch,
        "total_supervised_update_steps": total_steps,
        "consumed_signal_clock": training["consumed_signal_clock"],
        "supervised_update_clock": training["supervised_update_clock"],
        "zero_supervision_forward": training["zero_supervision_forward"],
        "environment": environment,
        "deterministic_execution": deterministic_execution,
        "distributed_execution": training["distributed_execution"],
        "resume_execution": {
            "fresh_start_reducer_priming": False,
            "resume_reducer_priming": True,
            "post_restore_full_checkpoint_tree_exact_required": True,
            "immutable_resume_event_required_when_applied": True,
        },
        "validation_interval": int(
            training["validation_interval_logical_signal_steps"]
        ),
        "selection": training["selection"],
        "loss": config["loss"],
        "april_or_later_read": False,
    }
    contract_path = output / "training_contract.json"
    if (
        args.resume
        and json.loads(contract_path.read_text(encoding="utf-8")) != contract
    ):
        raise V5ExecutionError("resume training contract payload drift")
    if rank == 0 and not args.resume:
        atomic_json(contract_path, contract)
    dist.barrier()

    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] = {"step": -1, "selection_key": None}
    global_step = 0
    consumed_signal_count = 0
    zero_supervision_signals = 0
    latest_path = output / "latest.pt"
    resume_reducer_priming: dict[str, Any] = {"applied": False}
    if args.resume:
        if not latest_path.is_file():
            raise V5ExecutionError("--resume requested but latest.pt is absent")
        input_latest_sha256 = sha256_file(latest_path)
        resume_reducer_priming = prime_fresh_ddp_reducer_before_restore(
            model,
            optimizer,
            config,
        )
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        progress = restore_exact_resume_checkpoint(
            checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            expected_config_sha256=config_sha,
            expected_implementation_code_identity_sha256=implementation_digest,
            expected_data_identity=data_identity,
        )
        global_step = int(progress["global_step"])
        consumed_signal_count = int(progress["consumed_signal_count"])
        zero_supervision_signals = consumed_signal_count - global_step
        history = list(progress["history"])
        best_state = dict(progress["best_state"])
        require_mature_ddp_reducer(
            model, config, context="formal resume restored boundary"
        )
        restored_boundary = make_exact_resume_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=sampler,
            global_step=global_step,
            consumed_signal_count=consumed_signal_count,
            config_sha256=config_sha,
            implementation_code_identity_sha256=implementation_digest,
            data_identity=data_identity,
            history=history,
            best_state=best_state,
        )
        event_payload = [str(uuid.uuid4()) if rank == 0 else None]
        dist.broadcast_object_list(event_payload, src=0)
        event_id = str(event_payload[0])
        event_directory = output / "resume_events" / f"event-{event_id}"
        if rank == 0:
            if event_directory.exists():
                raise V5ExecutionError("resume event identity collision")
            event_directory.mkdir(parents=True)
            atomic_torch(event_directory / "input_boundary.pt", checkpoint)
            atomic_torch(
                event_directory / "restored_boundary.pt", restored_boundary
            )
        dist.barrier()
        restored_boundary_exact: bool | None = None
        if rank == 0:
            input_cpu = torch.load(
                event_directory / "input_boundary.pt",
                map_location="cpu",
                weights_only=False,
            )
            restored_cpu = torch.load(
                event_directory / "restored_boundary.pt",
                map_location="cpu",
                weights_only=False,
            )
            restored_boundary_exact = exact_tree_equal(input_cpu, restored_cpu)
        exact_payload = [restored_boundary_exact]
        dist.broadcast_object_list(exact_payload, src=0)
        resume_reducer_priming = {
            **resume_reducer_priming,
            "checkpoint_and_rank_rng_restored_after_priming": bool(
                exact_payload[0]
            ),
            "post_restore_full_checkpoint_tree_exact": bool(exact_payload[0]),
        }
        gathered_priming: list[Any] = [None for _ in range(world)]
        dist.all_gather_object(
            gathered_priming,
            {
                "rank": rank,
                "pid": os.getpid(),
                "reducer_priming": resume_reducer_priming,
            },
        )
        if rank == 0:
            event_manifest = {
                "schema_version": "cross_sectional_alpha_v5_training_resume_event_v1",
                "decision": (
                    "PASS_V5_TRAINING_RESUME_EVENT"
                    if exact_payload[0] is True
                    else "FAIL_V5_TRAINING_RESUME_EVENT"
                ),
                "event_id": event_id,
                "config_sha256": config_sha,
                "implementation_code_identity_sha256": implementation_digest,
                "data_identity": data_identity,
                "world_size": world,
                "input_latest_sha256": input_latest_sha256,
                "input_boundary_sha256": sha256_file(
                    event_directory / "input_boundary.pt"
                ),
                "restored_boundary_sha256": sha256_file(
                    event_directory / "restored_boundary.pt"
                ),
                "post_restore_full_checkpoint_tree_exact": bool(exact_payload[0]),
                "supervised_update_step": global_step,
                "consumed_signal_count": consumed_signal_count,
                "rank_priming_evidence": gathered_priming,
                "april_or_later_read": False,
                "files": artifact_file_identities(event_directory),
            }
            atomic_json(event_directory / "manifest.json", event_manifest)
        dist.barrier()
        if exact_payload[0] is not True:
            raise V5ExecutionError("formal resume restored-boundary tree drift")
    elif latest_path.exists():
        raise V5ExecutionError("partial V5 run exists; use --resume explicitly")

    bootstrap = bootstrap_spec_from_mapping(config["evaluation"]["bootstrap"])
    validation_interval = int(training["validation_interval_logical_signal_steps"])
    running: list[dict[str, float | int]] = []
    gradient_norms: list[float] = []
    started = time.time()
    epoch = sampler.epoch
    while epoch < int(training["epochs"]):
        if sampler.next_signal_offset == len(sampler.cells):
            epoch += 1
            if epoch >= int(training["epochs"]):
                break
            sampler.set_epoch(epoch)
        model.train()
        reset_loader_generator(train_loader)
        for batch in train_loader:
            local_signal = torch.unique(batch["calendar_index"])
            if len(local_signal) != 1:
                raise V5ExecutionError("one optimizer update contains multiple signals")
            signal_id = int(local_signal.item())
            global_observed = global_target_observed_count(batch, device=device)
            if global_observed == 0:
                zero_metrics = forward_zero_supervision_signal(
                    model, batch, device=device
                )
                sampler.mark_consumed(signal_id)
                consumed_signal_count += 1
                zero_supervision_signals += 1
                if zero_metrics["global_population_rows"] <= 0:
                    raise V5ExecutionError("zero-supervision PIT cell is empty")
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                distributed_loss = signal_loss(
                    model,
                    batch,
                    device=device,
                    config=loss_config,
                    calendar_size=len(raw_train.provider.calendar),
                )
            distributed_loss.total.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(training["gradient_clip_norm"]),
                foreach=False,
            )
            optimizer.step()
            scheduler.step()
            sampler.mark_consumed(signal_id)
            consumed_signal_count += 1
            global_step += 1
            metrics = reduce_signal_loss_metrics(distributed_loss)
            running.append(metrics)
            gradient_tensor = torch.tensor(float(gradient), device=device)
            dist.all_reduce(gradient_tensor, op=dist.ReduceOp.MAX)
            gradient_norms.append(float(gradient_tensor.item()))
            if global_step % validation_interval and global_step != total_steps:
                continue

            frame = gather_prediction_frame(
                model,
                valid_loader,
                raw_valid,
                scalers,
                device=device,
                rank=rank,
                world_size=world,
                shard_root=output,
                tag=f"step_{global_step}",
            )
            row: dict[str, Any] | None = None
            selected_now = False
            if rank == 0:
                assert frame is not None
                valid_losses = validation_losses(
                    frame, scalers=scalers, config=loss_config
                )
                cross, signal_table, daily_table = selection_metrics(
                    frame,
                    bootstrap=BootstrapSpec(
                        **{**bootstrap.__dict__, "seed": bootstrap.seed + global_step}
                    ),
                )
                train_losses = {
                    name: float(np.mean([float(value[name]) for value in running]))
                    for name in (
                        "total",
                        "final_huber",
                        "industry_huber",
                        "residual_huber",
                        "pairwise",
                    )
                }
                row = {
                    "global_step": global_step,
                    "supervised_update_step": global_step,
                    "consumed_signal_count": consumed_signal_count,
                    "zero_supervision_signals_consumed": zero_supervision_signals,
                    **{f"train_{name}": value for name, value in train_losses.items()},
                    **{f"valid_{name}": value for name, value in valid_losses.items()},
                    "train_logical_signals": len(running),
                    "valid_daily_rank_ic": cross["daily_rank_ic"],
                    "valid_top10_minus_middle": cross["top10_minus_middle"],
                    "valid_top20_minus_middle": cross["top20_minus_middle"],
                    "valid_top20_coverage": cross["top20_coverage"],
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "gradient_norm_max": max(gradient_norms),
                    "selectable": True,
                    "selected_best": False,
                }
                proposed = [*history, row]
                try:
                    selected_row, selection_key = choose_best(
                        proposed, training["selection"]
                    )
                except V5EvaluationError:
                    selected_now = False
                else:
                    selected_now = int(selected_row["global_step"]) == global_step
                    row["selected_best"] = selected_now
                    if selected_now:
                        # ``loss_curve.json`` is an audit artifact, so it must
                        # identify exactly one currently selected checkpoint.
                        # Superseded historical best rows are retained, but no
                        # longer carry the active-best flag.
                        for prior in history:
                            prior["selected_best"] = False
                        best_state = {
                            "step": global_step,
                            "selection_key": list(selection_key),
                        }
                        formal_prediction_columns(frame).to_parquet(
                            output / "best_select_valid_predictions.parquet",
                            index=False,
                        )
                        signal_table.to_csv(
                            output / "best_select_valid_signal_metrics.csv", index=False
                        )
                        daily_table.to_csv(
                            output / "best_select_valid_daily_metrics.csv", index=False
                        )
            row = broadcast_object(row, rank)
            best_state = broadcast_object(best_state if rank == 0 else None, rank)
            assert isinstance(row, dict)
            history.append(row)
            if rank == 0:
                atomic_json(output / "loss_curve.json", history)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            require_mature_ddp_reducer(
                model, config, context=f"formal checkpoint step {global_step}"
            )
            checkpoint = make_exact_resume_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                sampler=sampler,
                global_step=global_step,
                consumed_signal_count=consumed_signal_count,
                config_sha256=config_sha,
                implementation_code_identity_sha256=implementation_digest,
                data_identity=data_identity,
                history=history,
                best_state=best_state,
            )
            if rank == 0:
                atomic_torch(latest_path, checkpoint)
                if selected_now:
                    atomic_torch(output / "best.pt", checkpoint)
            dist.barrier()
            running.clear()
            gradient_norms.clear()
            model.train()
        # DataLoader exhausted exactly at the sampler's committed end cursor.
        if sampler.next_signal_offset != len(sampler.cells):
            raise V5ExecutionError("Train loader ended before its signal cursor")

    expected_consumed = signal_count * int(training["epochs"])
    if (
        consumed_signal_count != expected_consumed
        or global_step != total_steps
        or zero_supervision_signals
        != zero_supervision_signals_per_epoch * int(training["epochs"])
    ):
        raise V5ExecutionError("formal Train dual-clock accounting drift")
    require_mature_ddp_reducer(
        model, config, context="formal terminal latest checkpoint"
    )
    final_latest = make_exact_resume_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        global_step=global_step,
        consumed_signal_count=consumed_signal_count,
        config_sha256=config_sha,
        implementation_code_identity_sha256=implementation_digest,
        data_identity=data_identity,
        history=history,
        best_state=best_state,
    )
    if rank == 0:
        atomic_torch(latest_path, final_latest)
    dist.barrier()

    if not (output / "best.pt").is_file() or int(best_state["step"]) <= 0:
        if rank == 0:
            curve_hashes = plot_training_curves(
                history,
                best_step=None,
                artifact_root=output,
                documentation_root=documentation,
            )
            terminal = no_selectable_checkpoint_manifest(
                config_sha256=config_sha,
                implementation_code_identity_sha256=implementation_digest,
                training_contract_sha256=sha256_file(output / "training_contract.json"),
                latest_checkpoint_sha256=sha256_file(latest_path),
                loss_curve_sha256=sha256_file(output / "loss_curve.json"),
                curve_hashes=curve_hashes,
                supervised_update_step=global_step,
                consumed_signal_count=consumed_signal_count,
                zero_supervision_signals=zero_supervision_signals,
                runtime_seconds=time.time() - started,
            )
            (documentation / "TRAINING_REPORT.md").write_text(
                "# Cross-sectional Alpha V5 infrastructure-clean 120m\n\n"
                "结论：`FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP`。"
                "January 全量验证中没有 checkpoint 满足严格 `daily Rank IC > 0`，"
                "因此按预注册合同停止，未读取 February/March。\n\n"
                "![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)\n\n"
                "![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n",
                encoding="utf-8",
            )
            terminal["documentation_artifact_sha256"] = {
                name: sha256_file(documentation / name)
                for name in (
                    "TRAINING_REPORT.md",
                    "TRAIN_VALID_LOSS_CURVE.png",
                    "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
                )
            }
            terminal["implementation_code_sha256"] = implementation_mapping
            terminal["environment"] = environment
            terminal["deterministic_execution"] = deterministic_execution
            terminal["distributed_execution"] = training["distributed_execution"]
            terminal["resume_requested_at_start"] = bool(args.resume)
            terminal["resume_events"] = resume_event_identities(output)
            terminal["resume_reducer_priming"] = resume_reducer_priming
            terminal["files"] = artifact_file_identities(output)
            atomic_json(manifest_path, terminal)
            print(json.dumps(terminal, ensure_ascii=False), flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return
    best = torch.load(output / "best.pt", map_location=device, weights_only=False)
    model.module.load_state_dict(best["model_state"], strict=True)
    best_step = int(best["global_step"])

    bundles: dict[str, Any] = {}
    predictions: dict[str, pd.DataFrame] = {}
    zero_supervision_by_segment: dict[str, int] = {}
    for number, name in enumerate(("select_valid", "february", "march")):
        if name == "select_valid":
            raw_segment, segment_data, segment_loader = raw_valid, valid, valid_loader
        else:
            bounds = periods[name]
            raw_segment = V5RawDataset(
                config_path=CONFIG,
                start=bounds[0],
                end=bounds[1],
                cache_capacity=int(training["provider_symbol_cache_capacity"]),
            )
            segment_data = V5ScaledDataset(raw_segment, scalers)
            segment_loader = make_eval_loader(
                segment_data,
                world_size=world,
                rank=rank,
                batch_size=int(training["eval_batch_size_per_rank"]),
                workers=int(training["workers_per_rank"]),
                prefetch_factor=int(training["prefetch_factor"]),
                seed=seed,
            )
        segment_zero = int(
            raw_segment.references.groupby("signal_offset", sort=False, observed=True)[
                "target_observed"
            ]
            .sum()
            .eq(0)
            .sum()
        )
        expected_segment_zero = int(
            config["population"]["zero_supervision_signal_contract"][name]
        )
        if segment_zero != expected_segment_zero:
            raise V5ExecutionError(f"{name} zero-supervision identity drift")
        zero_supervision_by_segment[name] = segment_zero
        frame = gather_prediction_frame(
            model,
            segment_loader,
            raw_segment,
            scalers,
            device=device,
            rank=rank,
            world_size=world,
            shard_root=output,
            tag=f"final_{name}",
        )
        if rank == 0:
            assert frame is not None
            frame = formal_prediction_columns(frame)
            frame.to_parquet(output / f"{name}_predictions.parquet", index=False)
            bundle = evaluate_prediction_frame(
                frame,
                bootstrap=BootstrapSpec(
                    **{**bootstrap.__dict__, "seed": bootstrap.seed + 1000 * number}
                ),
                minimum_rows_per_industry_cell=int(
                    config["evaluation"]["minimum_rows_per_industry_cell"]
                ),
                within_industry_score_column=config["evaluation"][
                    "within_industry_score_column"
                ],
                within_industry_target_column=config["evaluation"][
                    "within_industry_target_column"
                ],
                normal_execution_states=config["evaluation"]["normal_execution_states"],
                blocked_execution_states=config["evaluation"][
                    "blocked_execution_states"
                ],
            )
            bundles[name] = bundle
            predictions[name] = frame
            write_bundle_tables(output, name, bundle)
        dist.barrier()

    if rank == 0:
        comparison_rows: list[dict[str, Any]] = []
        for comparator_number, (comparator_name, comparator_spec) in enumerate(
            config["evaluation"]["comparators"].items()
        ):
            policy = comparator_spec["population_policy"]
            for segment_number, name in enumerate(
                ("select_valid", "february", "march")
            ):
                bounds = periods[name]
                comparator_path = root / comparator_spec["prediction_files"][name]
                comparator = read_comparator(
                    comparator_path, start=bounds[0], end=bounds[1]
                )
                if policy == "exact_identity_intersection":
                    comparator = comparator.loc[
                        :,
                        [
                            "calendar_index",
                            "symbol_position",
                            comparator_spec["score_column"],
                        ],
                    ].copy()
                _, _, _, rows = evaluate_comparator(
                    predictions[name],
                    bundles[name],
                    comparator,
                    comparator_name=comparator_name,
                    segment=name,
                    score_column=comparator_spec["score_column"],
                    bootstrap=BootstrapSpec(
                        **{
                            **bootstrap.__dict__,
                            "seed": bootstrap.seed
                            + 100_000 * (comparator_number + 1)
                            + 1000 * segment_number,
                        }
                    ),
                    population_policy=policy,
                    minimum_candidate_coverage=float(
                        comparator_spec.get("minimum_candidate_coverage", 0.0)
                    ),
                )
                comparison_rows.extend(rows)
        comparisons = pd.DataFrame(comparison_rows)
        comparisons.to_csv(output / "comparator_paired_metrics.csv", index=False)
        gate = evaluate_gate(bundles, comparisons, config["terminal_gate"])
        gate_rows = [
            value | {"requirement": requirement["name"]}
            for requirement in gate["requirements"]
            for value in requirement["values"]
        ]
        pd.DataFrame(gate_rows).to_csv(output / "terminal_gate.csv", index=False)
        curve_hashes = plot_training_curves(
            history,
            best_step=best_step,
            artifact_root=output,
            documentation_root=documentation,
        )
        prediction_hashes = {
            "best_select_valid": sha256_file(
                output / "best_select_valid_predictions.parquet"
            ),
            **{
                name: sha256_file(output / f"{name}_predictions.parquet")
                for name in ("select_valid", "february", "march")
            },
        }
        segments_summary = {name: bundle.summary for name, bundle in bundles.items()}
        manifest = {
            "schema_version": "cross_sectional_alpha_v5_training_manifest_v1",
            "experiment_id": config["experiment_id"],
            "decision": gate["decision"],
            "best_step": best_step,
            "best_selection_key": best_state["selection_key"],
            "latest_step": global_step,
            "latest_supervised_update_step": global_step,
            "consumed_signal_count": consumed_signal_count,
            "full_population_signals_per_epoch": signal_count,
            "supervised_update_steps_per_epoch": supervised_signals_per_epoch,
            "zero_supervision_signals": zero_supervision_signals,
            "zero_supervision_signals_per_epoch": zero_supervision_signals_per_epoch,
            "zero_supervision_minute_slot": config["population"][
                "zero_supervision_signal_contract"
            ]["minute_slot"],
            "zero_supervision_signals_by_evaluation_segment": zero_supervision_by_segment,
            "segments": segments_summary,
            "comparisons": comparisons.to_dict("records"),
            "gate": gate,
            "runtime_seconds": time.time() - started,
            "config_sha256": config_sha,
            "implementation_code_identity_sha256": implementation_digest,
            "implementation_code_sha256": implementation_mapping,
            "training_contract_sha256": sha256_file(output / "training_contract.json"),
            "best_checkpoint_sha256": sha256_file(output / "best.pt"),
            "latest_checkpoint_sha256": sha256_file(output / "latest.pt"),
            "loss_curve_sha256": sha256_file(output / "loss_curve.json"),
            "training_curve_sha256": curve_hashes,
            "prediction_file_sha256": prediction_hashes,
            "environment": environment,
            "deterministic_execution": deterministic_execution,
            "distributed_execution": training["distributed_execution"],
            "resume_requested_at_start": bool(args.resume),
            "resume_events": resume_event_identities(output),
            "resume_reducer_priming": resume_reducer_priming,
            "transfer_periods_read": ["february", "march"],
            "all_signal_population_rows_forwarded": True,
            "point_and_pair_supervision_observed_only": True,
            "prediction_mask_semantics": {
                "price_outcome_observed": "effective relative-target evaluation mask equal to target_observed",
                "raw_price_outcome_observed": "raw entry/exit price observability diagnostic",
                "unobserved_target_fields": "NaN",
            },
            "april_or_later_read": False,
            "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False,
        }
        rows = []
        for name, bundle in bundles.items():
            rows.append(
                {
                    "segment": name,
                    "daily_rank_ic": bundle.summary["global"]["daily_rank_ic"],
                    "rank_ic_block_lower_95": bundle.summary["global"][
                        "daily_rank_ic_block_lower_95"
                    ],
                    "top10_minus_middle": bundle.summary["global"][
                        "top10_minus_middle"
                    ],
                    "top20_minus_middle": bundle.summary["global"][
                        "top20_minus_middle"
                    ],
                    "top20_coverage": bundle.summary["global"]["top20_coverage"],
                }
            )
        table = pd.DataFrame(rows).to_markdown(index=False, floatfmt=".6f")
        report = (
            "# Cross-sectional Alpha V5 infrastructure-clean 120m\n\n"
            f"结论：`{gate['decision']}`；best supervised update step `{best_step}`。\n\n"
            "V5使用完整signal-time PIT人口打分，point/pair loss仅在可观测price outcome上计算；"
            "checkpoint仅由完整January的Top20−Middle主指标选择。\n\n"
            "## 冻结checkpoint结果\n\n"
            + table
            + "\n\nApril及以后未读取；未执行multi-horizon、refit、策略、回测、交易或远端推送。\n\n"
            "![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)\n\n"
            "![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)\n"
        )
        (documentation / "TRAINING_REPORT.md").write_text(report, encoding="utf-8")
        manifest["documentation_artifact_sha256"] = {
            name: sha256_file(documentation / name)
            for name in (
                "TRAINING_REPORT.md",
                "TRAIN_VALID_LOSS_CURVE.png",
                "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
            )
        }
        manifest["files"] = artifact_file_identities(output)
        atomic_json(manifest_path, manifest)
        print(
            json.dumps(
                {"decision": gate["decision"], "best_step": best_step},
                ensure_ascii=False,
            ),
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
