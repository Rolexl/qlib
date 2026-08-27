#!/usr/bin/env python3
"""Fresh-process, eight-rank exact-resume probe for formal V5 training.

Run this file as two separate ``torchrun`` jobs, in order::

    CUBLAS_WORKSPACE_CONFIG=:4096:8 torchrun --standalone --nproc_per_node=8 \
      examples/cross_sectional_alpha_v5_infra_clean_120m/fresh_resume_probe.py \
      --phase reference
    CUBLAS_WORKSPACE_CONFIG=:4096:8 torchrun --standalone --nproc_per_node=8 \
      examples/cross_sectional_alpha_v5_infra_clean_120m/fresh_resume_probe.py \
      --phase replay

The reference job advances the real Train loader from its frozen origin to the
first adjacent zero-supervision then supervised signal pair.  It checkpoints at
that boundary and records the state after executing the pair.  The replay job
constructs every object in fresh processes, restores the boundary checkpoint,
executes the same pair, and requires bitwise equality of the complete resulting
checkpoint tree and of every rank's batch/loss/clock evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.sampler import (
    FullSignalDistributedBatchSampler,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    V5RawDataset,
    V5ScaledDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
    canonical_json,
    sha256_file,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import (
    SignalLossConfig,
    make_exact_resume_checkpoint,
    restore_exact_resume_checkpoint,
)
from qlib.contrib.model.cross_sectional_alpha_v5_execution import (
    V5ExecutionError,
    artifact_file_identities,
    atomic_json,
    atomic_torch,
    build_v5_core_model,
    enable_bitwise_deterministic_execution,
    exact_tree_equal,
    forward_zero_supervision_signal,
    global_target_observed_count,
    implementation_code_identity,
    load_formal_config,
    make_formal_ddp,
    make_optimizer_scheduler,
    make_train_loader,
    prime_fresh_ddp_reducer_before_restore,
    require_generated_gate,
    require_mature_ddp_reducer,
    reset_loader_generator,
    seed_process,
    segment_bounds,
    signal_loss,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
PASS_DECISION = "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE"
FAIL_DECISION = "FAIL_V5_FRESH_PROCESS_EXACT_RESUME_PROBE"


@dataclass
class ProbeClocks:
    consumed_signal_count: int = 0
    supervised_update_step: int = 0
    zero_supervision_signals: int = 0

    def evidence(self) -> dict[str, int]:
        if (
            self.consumed_signal_count
            != self.supervised_update_step + self.zero_supervision_signals
        ):
            raise V5ExecutionError("fresh-resume dual-clock accounting drift")
        return {
            "consumed_signal_count": int(self.consumed_signal_count),
            "supervised_update_step": int(self.supervised_update_step),
            "zero_supervision_signals": int(self.zero_supervision_signals),
        }


@dataclass
class FormalObjects:
    config: Mapping[str, Any]
    raw: V5RawDataset
    sampler: FullSignalDistributedBatchSampler
    loader: torch.utils.data.DataLoader[dict[str, torch.Tensor]]
    model: DistributedDataParallel
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LambdaLR
    loss_config: SignalLossConfig
    data_identity: dict[str, Any]
    observed_by_signal: dict[int, bool]
    total_supervised_steps: int
    gradient_clip_norm: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("reference", "replay"))
    return parser.parse_args()


def _process_identity(*, rank: int, local_rank: int) -> dict[str, Any]:
    stat = Path("/proc/self/stat").read_text(encoding="utf-8").strip()
    closing = stat.rfind(")")
    fields = stat[closing + 1 :].split()
    if closing < 0 or len(fields) < 20:
        raise V5ExecutionError("cannot establish fresh-resume process identity")
    boot_id = (
        Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    )
    cmdline = Path("/proc/self/cmdline").read_bytes()
    return {
        "rank": int(rank),
        "local_rank": int(local_rank),
        "pid": int(os.getpid()),
        "parent_pid": int(os.getppid()),
        # After ``comm``, index zero is proc-stat field 3; starttime is field 22.
        "process_start_time_ticks": int(fields[19]),
        "boot_id": boot_id,
        "hostname": socket.gethostname(),
        "python_executable": sys.executable,
        "cmdline_sha256": hashlib.sha256(cmdline).hexdigest(),
        "torchelastic_run_id": os.environ.get("TORCHELASTIC_RUN_ID"),
    }


def _tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    metadata = canonical_json({"dtype": str(tensor.dtype), "shape": list(tensor.shape)})
    try:
        payload = tensor.numpy().tobytes(order="C")
    except TypeError:
        payload = tensor.view(torch.uint8).numpy().tobytes(order="C")
    digest = hashlib.sha256()
    digest.update(metadata)
    digest.update(payload)
    return digest.hexdigest()


def _batch_identity(
    batch: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    if not batch or any(
        not isinstance(value, torch.Tensor) for value in batch.values()
    ):
        raise V5ExecutionError("fresh-resume batch schema is not tensor-only")
    fields = {name: _tensor_sha256(batch[name]) for name in sorted(batch)}
    return {
        "all_fields_sha256": hashlib.sha256(canonical_json(fields)).hexdigest(),
        "field_count": len(fields),
        "field_sha256": fields,
    }


def _gradient_tree_sha256(model: DistributedDataParallel) -> str:
    fields = {
        name: None if parameter.grad is None else _tensor_sha256(parameter.grad)
        for name, parameter in model.named_parameters()
    }
    return hashlib.sha256(canonical_json(fields)).hexdigest()


def _training_data_identity(
    raw: V5RawDataset,
    config: Mapping[str, Any],
    sampler_population_sha256: str,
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


def _make_formal_objects(
    config: Mapping[str, Any],
    *,
    rank: int,
    world: int,
    local_rank: int,
) -> FormalObjects:
    training = config["training"]
    workers = int(training["workers_per_rank"])
    if world != 8 or workers != 8:
        raise V5ExecutionError(
            "fresh-resume probe requires exactly eight ranks and eight workers per rank"
        )
    root = Path(config["roots"]["project_root"])
    scalers_path = root / config["immutable_data_inputs"]["train_scalers"]["path"]
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
    train_start, train_end = segment_bounds(config)["train"]
    if train_end > "2026-04-01":
        raise V5ExecutionError("fresh-resume probe refused April-or-later data")
    raw = V5RawDataset(
        config_path=CONFIG,
        start=train_start,
        end=train_end,
        cache_capacity=int(training["provider_symbol_cache_capacity"]),
    )
    data = V5ScaledDataset(raw, scalers)
    seed = int(training["seed"])
    sampler, loader = make_train_loader(
        data,
        world_size=world,
        rank=rank,
        seed=seed,
        workers=workers,
        prefetch_factor=int(training["prefetch_factor"]),
    )
    observed_by_signal = {
        int(signal): bool(observed)
        for signal, observed in (
            raw.references.groupby("signal_offset", sort=False, observed=True)[
                "target_observed"
            ]
            .any()
            .to_dict()
            .items()
        )
    }
    supervised_per_epoch = int(sum(observed_by_signal.values()))
    expected_zero = int(
        config["population"]["zero_supervision_signal_contract"]["train"]
    )
    if len(sampler.cells) - supervised_per_epoch != expected_zero:
        raise V5ExecutionError("fresh-resume Train zero-supervision identity drift")
    total_steps = supervised_per_epoch * int(training["epochs"])
    device = torch.device("cuda", local_rank)
    seed_process(seed, rank, identical_model_seed=True)
    network = build_v5_core_model(
        config,
        industry_vocab_size=int(
            raw.provider.catalog["coverage"]["industry_vocabulary"]
        ),
    ).to(device)
    model = make_formal_ddp(network, config, local_rank=local_rank)
    seed_process(seed, rank)
    optimizer, scheduler = make_optimizer_scheduler(
        model, config, total_steps=total_steps
    )
    return FormalObjects(
        config=config,
        raw=raw,
        sampler=sampler,
        loader=loader,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_config=SignalLossConfig.from_mapping(config["loss"]),
        data_identity=_training_data_identity(raw, config, sampler.population_sha256),
        observed_by_signal=observed_by_signal,
        total_supervised_steps=total_steps,
        gradient_clip_norm=float(training["gradient_clip_norm"]),
    )


def _global_signal_identity(signal: int, *, device: torch.device) -> None:
    minimum = torch.tensor(signal, dtype=torch.int64, device=device)
    maximum = minimum.clone()
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if int(minimum.item()) != signal or int(maximum.item()) != signal:
        raise V5ExecutionError("fresh-resume ranks consumed different signals")


def _execute_signal(
    objects: FormalObjects,
    batch: dict[str, torch.Tensor],
    clocks: ProbeClocks,
    *,
    device: torch.device,
    expected_supervised: bool | None,
    record_batch: bool,
) -> dict[str, Any] | None:
    local_signals = torch.unique(batch["calendar_index"])
    if len(local_signals) != 1:
        raise V5ExecutionError("fresh-resume logical batch spans multiple signals")
    signal = int(local_signals.item())
    _global_signal_identity(signal, device=device)
    observed = global_target_observed_count(batch, device=device)
    supervised = observed > 0
    if expected_supervised is not None and supervised is not expected_supervised:
        raise V5ExecutionError("fresh-resume probe supervision sequence drift")
    before = clocks.evidence()
    loss_hex: str | None = None
    loss_value: float | None = None
    gradient_norm_hex: str | None = None
    gradient_tree_sha256: str | None = None
    if not supervised:
        forward_zero_supervision_signal(objects.model, batch, device=device)
        objects.sampler.mark_consumed(signal)
        clocks.consumed_signal_count += 1
        clocks.zero_supervision_signals += 1
    else:
        objects.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            distributed_loss = signal_loss(
                objects.model,
                batch,
                device=device,
                config=objects.loss_config,
                calendar_size=len(objects.raw.provider.calendar),
            )
        distributed_loss.total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            objects.model.parameters(),
            objects.gradient_clip_norm,
            foreach=False,
        )
        gradient_tree_sha256 = _gradient_tree_sha256(objects.model)
        objects.optimizer.step()
        objects.scheduler.step()
        objects.sampler.mark_consumed(signal)
        clocks.consumed_signal_count += 1
        clocks.supervised_update_step += 1
        loss_value = float(distributed_loss.total.detach().item())
        loss_hex = loss_value.hex()
        gradient_norm_hex = float(gradient.detach().item()).hex()
    after = clocks.evidence()
    if not record_batch:
        return None
    return {
        "signal_id": signal,
        "supervised": supervised,
        "global_observed_rows": int(observed),
        "batch": _batch_identity(batch),
        "loss": loss_value,
        "loss_hex": loss_hex,
        "gradient_norm_hex": gradient_norm_hex,
        "gradient_tree_sha256": gradient_tree_sha256,
        "clocks_before": before,
        "clocks_after": after,
    }


def _checkpoint(
    objects: FormalObjects,
    clocks: ProbeClocks,
    *,
    config_sha256: str,
    implementation_digest: str,
) -> dict[str, object]:
    require_mature_ddp_reducer(
        objects.model,
        objects.config,
        context="fresh-resume checkpoint",
    )
    return make_exact_resume_checkpoint(
        model=objects.model,
        optimizer=objects.optimizer,
        scheduler=objects.scheduler,
        sampler=objects.sampler,
        global_step=clocks.supervised_update_step,
        consumed_signal_count=clocks.consumed_signal_count,
        config_sha256=config_sha256,
        implementation_code_identity_sha256=implementation_digest,
        data_identity=objects.data_identity,
        history=[],
        best_state={"step": -1, "selection_key": None},
    )


def _first_zero_supervised_pair(objects: FormalObjects) -> tuple[int, int, int]:
    ordered = objects.sampler.ordered_signal_ids()
    for offset in range(len(ordered) - 1):
        first, second = int(ordered[offset]), int(ordered[offset + 1])
        if not objects.observed_by_signal[first] and objects.observed_by_signal[second]:
            return offset, first, second
    raise V5ExecutionError("Train has no zero-supervision to supervised adjacent pair")


def _rank_file(output: Path, phase: str, rank: int) -> Path:
    return output / "ranks" / f"{phase}_rank_{rank}.json"


def _process_key(value: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        value.get("hostname"),
        value.get("boot_id"),
        value.get("pid"),
        value.get("process_start_time_ticks"),
    )


def _comparable_rank_evidence(value: Mapping[str, Any]) -> dict[str, Any]:
    names = (
        "config_sha256",
        "implementation_code_identity_sha256",
        "probe_runner_sha256",
        "data_identity",
        "world_size",
        "workers_per_rank",
        "probe_offset",
        "probe_signal_sequence",
        "signals_advanced_before_boundary",
        "boundary_clocks",
        "steps",
        "after_clocks",
        "reducer_ready_before_probe",
        "april_or_later_read",
    )
    return {name: value.get(name) for name in names}


def _expected_replay_reducer_priming(
    config: Mapping[str, Any],
) -> dict[str, Any]:
    spec = config["training"]["distributed_execution"][
        "fresh_resume_reducer_priming"
    ]
    return {
        "applied": True,
        "forward_backward_passes": int(spec["forward_backward_passes"]),
        "synthetic_rows_per_rank": int(spec["synthetic_rows_per_rank"]),
        "precision": str(spec["precision"]),
        "optimizer_steps": int(spec["optimizer_steps"]),
        "before_has_rebuilt_buckets": False,
        "after_has_rebuilt_buckets": True,
        "model_state_unchanged": True,
        "optimizer_state_empty": True,
        "all_gradients_none": True,
        "scheduler_steps": 0,
        "sampler_advances": 0,
        "consumed_signal_clock_advances": 0,
        "supervised_update_clock_advances": 0,
        "restore_required_after_priming": True,
        "checkpoint_and_rank_rng_restored_after_priming": True,
        "post_restore_full_checkpoint_tree_exact": True,
    }


def _write_rank_evidence(
    *,
    output: Path,
    phase: str,
    job_uuid: str,
    process_identity: Mapping[str, Any],
    rank: int,
    world: int,
    workers: int,
    config_sha256: str,
    implementation_digest: str,
    runner_sha256: str,
    objects: FormalObjects,
    probe_offset: int,
    pair: tuple[int, int],
    boundary_clocks: Mapping[str, int],
    steps: list[dict[str, Any]],
    clocks: ProbeClocks,
    reducer_priming: Mapping[str, Any],
    reducer_ready_before_probe: bool,
) -> dict[str, Any]:
    evidence = {
        "schema_version": "cross_sectional_alpha_v5_fresh_resume_rank_evidence_v2",
        "phase": phase,
        "job_uuid": job_uuid,
        "process_identity": dict(process_identity),
        "rank": rank,
        "world_size": world,
        "workers_per_rank": workers,
        "config_sha256": config_sha256,
        "implementation_code_identity_sha256": implementation_digest,
        "probe_runner_sha256": runner_sha256,
        "data_identity": objects.data_identity,
        "probe_offset": probe_offset,
        "probe_signal_sequence": list(pair),
        "signals_advanced_before_boundary": probe_offset,
        "boundary_clocks": dict(boundary_clocks),
        "steps": steps,
        "after_clocks": clocks.evidence(),
        "reducer_priming": dict(reducer_priming),
        "reducer_ready_before_probe": bool(reducer_ready_before_probe),
        "april_or_later_read": False,
    }
    atomic_json(_rank_file(output, phase, rank), evidence)
    return evidence


def _reference_expected_files(world: int) -> set[str]:
    return {
        "resume_probe.pt",
        "reference_after.pt",
        "reference_evidence.json",
        *(f"ranks/reference_rank_{rank}.json" for rank in range(world)),
    }


def _guard_output(output: Path, *, phase: str, rank: int, world: int) -> None:
    error: str | None = None
    if rank == 0:
        try:
            existing = (
                {
                    path.relative_to(output).as_posix()
                    for path in output.rglob("*")
                    if path.is_file()
                }
                if output.exists()
                else set()
            )
            if phase == "reference":
                if existing:
                    raise V5ExecutionError(
                        "fresh reference refuses non-empty probe output"
                    )
                (output / "ranks").mkdir(parents=True, exist_ok=True)
            elif existing != _reference_expected_files(world):
                raise V5ExecutionError(
                    "fresh replay requires the exact completed reference file set"
                )
        except Exception as exc:  # noqa: BLE001 - broadcast fail-closed status
            error = f"{type(exc).__name__}: {exc}"
    payload = [error]
    dist.broadcast_object_list(payload, src=0)
    if payload[0] is not None:
        raise V5ExecutionError(str(payload[0]))
    dist.barrier()


def _job_uuid(rank: int) -> str:
    payload = [str(uuid.uuid4()) if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    if not isinstance(payload[0], str):
        raise V5ExecutionError("fresh-resume job identity broadcast failed")
    return payload[0]


def _reference_phase(
    *,
    config: Mapping[str, Any],
    output: Path,
    rank: int,
    world: int,
    local_rank: int,
    job_uuid: str,
    process_identity: Mapping[str, Any],
    deterministic: Mapping[str, Any],
    implementation_mapping: Mapping[str, Any],
    implementation_digest: str,
    config_sha256: str,
    runner_sha256: str,
) -> None:
    objects = _make_formal_objects(
        config, rank=rank, world=world, local_rank=local_rank
    )
    probe_offset, zero_signal, supervised_signal = _first_zero_supervised_pair(objects)
    reset_loader_generator(objects.loader)
    iterator = iter(objects.loader)
    clocks = ProbeClocks()
    objects.model.train()
    for _ in range(probe_offset):
        _execute_signal(
            objects,
            next(iterator),
            clocks,
            device=torch.device("cuda", local_rank),
            expected_supervised=None,
            record_batch=False,
        )
    reducer_ready_before_probe = bool(
        getattr(objects.model, "_has_rebuilt_buckets", False)
    )
    if not reducer_ready_before_probe:
        raise V5ExecutionError("reference DDP reducer did not mature naturally")
    boundary_clocks = clocks.evidence()
    boundary = _checkpoint(
        objects,
        clocks,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
    )
    if rank == 0:
        atomic_torch(output / "resume_probe.pt", boundary)
    dist.barrier()
    zero_step = _execute_signal(
        objects,
        next(iterator),
        clocks,
        device=torch.device("cuda", local_rank),
        expected_supervised=False,
        record_batch=True,
    )
    supervised_step = _execute_signal(
        objects,
        next(iterator),
        clocks,
        device=torch.device("cuda", local_rank),
        expected_supervised=True,
        record_batch=True,
    )
    assert zero_step is not None and supervised_step is not None
    if [zero_step["signal_id"], supervised_step["signal_id"]] != [
        zero_signal,
        supervised_signal,
    ]:
        raise V5ExecutionError("reference probe signal identity drift")
    after = _checkpoint(
        objects,
        clocks,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
    )
    if rank == 0:
        atomic_torch(output / "reference_after.pt", after)
    _write_rank_evidence(
        output=output,
        phase="reference",
        job_uuid=job_uuid,
        process_identity=process_identity,
        rank=rank,
        world=world,
        workers=int(config["training"]["workers_per_rank"]),
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
        runner_sha256=runner_sha256,
        objects=objects,
        probe_offset=probe_offset,
        pair=(zero_signal, supervised_signal),
        boundary_clocks=boundary_clocks,
        steps=[zero_step, supervised_step],
        clocks=clocks,
        reducer_priming={"applied": False},
        reducer_ready_before_probe=reducer_ready_before_probe,
    )
    dist.barrier()
    if rank == 0:
        ranks = [
            json.loads(_rank_file(output, "reference", value).read_text("utf-8"))
            for value in range(world)
        ]
        if len({_process_key(value["process_identity"]) for value in ranks}) != world:
            raise V5ExecutionError("reference rank process identities are not unique")
        if any(value.get("reducer_priming") != {"applied": False} for value in ranks):
            raise V5ExecutionError("reference must not prime its mature DDP reducer")
        first = _comparable_rank_evidence(ranks[0])
        for value in ranks[1:]:
            comparable = _comparable_rank_evidence(value)
            for name in (
                "config_sha256",
                "implementation_code_identity_sha256",
                "probe_runner_sha256",
                "data_identity",
                "world_size",
                "workers_per_rank",
                "probe_offset",
                "probe_signal_sequence",
                "signals_advanced_before_boundary",
                "boundary_clocks",
                "after_clocks",
                "reducer_ready_before_probe",
                "april_or_later_read",
            ):
                if comparable[name] != first[name]:
                    raise V5ExecutionError(f"reference rank evidence drift: {name}")
        evidence = {
            "schema_version": "cross_sectional_alpha_v5_fresh_resume_reference_v2",
            "decision": "READY_FOR_V5_FRESH_PROCESS_REPLAY",
            "experiment_id": config["experiment_id"],
            "job_uuid": job_uuid,
            "config_sha256": config_sha256,
            "implementation_code_sha256": dict(implementation_mapping),
            "implementation_code_identity_sha256": implementation_digest,
            "probe_runner_sha256": runner_sha256,
            "deterministic_execution": dict(deterministic),
            "data_identity": objects.data_identity,
            "world_size": world,
            "workers_per_rank": int(config["training"]["workers_per_rank"]),
            "train_period": list(segment_bounds(config)["train"]),
            "probe_offset": probe_offset,
            "probe_signal_sequence": [zero_signal, supervised_signal],
            "boundary_clocks": boundary_clocks,
            "after_clocks": clocks.evidence(),
            "rank_evidence_sha256": {
                str(value): sha256_file(_rank_file(output, "reference", value))
                for value in range(world)
            },
            "resume_probe_sha256": sha256_file(output / "resume_probe.pt"),
            "reference_after_sha256": sha256_file(output / "reference_after.pt"),
            "rank_process_identities": [value["process_identity"] for value in ranks],
            "reducer_priming": {"applied": False},
            "reducer_ready_before_probe": reducer_ready_before_probe,
            "reducer_maturity_source": "natural_supervised_backward",
            "april_or_later_read": False,
        }
        atomic_json(output / "reference_evidence.json", evidence)
        print(json.dumps(evidence, ensure_ascii=False, indent=2), flush=True)
    dist.barrier()


def _validate_reference(
    *,
    output: Path,
    config: Mapping[str, Any],
    rank: int,
    world: int,
    config_sha256: str,
    implementation_digest: str,
    runner_sha256: str,
    deterministic: Mapping[str, Any],
) -> dict[str, Any]:
    evidence: dict[str, Any] | None = None
    error: str | None = None
    if rank == 0:
        try:
            path = output / "reference_evidence.json"
            evidence = json.loads(path.read_text(encoding="utf-8"))
            if (
                evidence.get("schema_version")
                != "cross_sectional_alpha_v5_fresh_resume_reference_v2"
                or evidence.get("decision") != "READY_FOR_V5_FRESH_PROCESS_REPLAY"
                or evidence.get("experiment_id") != config["experiment_id"]
                or evidence.get("config_sha256") != config_sha256
                or evidence.get("implementation_code_sha256")
                != config["implementation_code_sha256"]
                or evidence.get("implementation_code_identity_sha256")
                != implementation_digest
                or evidence.get("probe_runner_sha256") != runner_sha256
                or evidence.get("deterministic_execution") != dict(deterministic)
                or evidence.get("world_size") != world
                or evidence.get("workers_per_rank") != 8
                or evidence.get("reducer_priming") != {"applied": False}
                or evidence.get("reducer_ready_before_probe") is not True
                or evidence.get("reducer_maturity_source")
                != "natural_supervised_backward"
                or evidence.get("april_or_later_read") is not False
                or evidence.get("train_period") != list(segment_bounds(config)["train"])
            ):
                raise V5ExecutionError("fresh-resume reference identity drift")
            if evidence.get("resume_probe_sha256") != sha256_file(
                output / "resume_probe.pt"
            ) or evidence.get("reference_after_sha256") != sha256_file(
                output / "reference_after.pt"
            ):
                raise V5ExecutionError("fresh-resume reference checkpoint byte drift")
            expected_rank_hashes = {
                str(value): sha256_file(_rank_file(output, "reference", value))
                for value in range(world)
            }
            if evidence.get("rank_evidence_sha256") != expected_rank_hashes:
                raise V5ExecutionError("fresh-resume reference rank byte drift")
        except Exception as exc:  # noqa: BLE001 - broadcast fail-closed status
            error = f"{type(exc).__name__}: {exc}"
    payload: list[Any] = [error, evidence]
    dist.broadcast_object_list(payload, src=0)
    if payload[0] is not None or not isinstance(payload[1], dict):
        raise V5ExecutionError(str(payload[0] or "reference broadcast failed"))
    return payload[1]


def _replay_phase(
    *,
    config: Mapping[str, Any],
    output: Path,
    rank: int,
    world: int,
    local_rank: int,
    job_uuid: str,
    process_identity: Mapping[str, Any],
    deterministic: Mapping[str, Any],
    implementation_mapping: Mapping[str, Any],
    implementation_digest: str,
    config_sha256: str,
    runner_sha256: str,
) -> None:
    reference = _validate_reference(
        output=output,
        config=config,
        rank=rank,
        world=world,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
        runner_sha256=runner_sha256,
        deterministic=deterministic,
    )
    if reference["job_uuid"] == job_uuid:
        raise V5ExecutionError("reference and replay job identities are equal")
    objects = _make_formal_objects(
        config, rank=rank, world=world, local_rank=local_rank
    )
    reducer_priming = prime_fresh_ddp_reducer_before_restore(
        objects.model,
        objects.optimizer,
        config,
    )
    checkpoint = torch.load(
        output / "resume_probe.pt",
        map_location=torch.device("cuda", local_rank),
        weights_only=False,
    )
    restored = restore_exact_resume_checkpoint(
        checkpoint,
        model=objects.model,
        optimizer=objects.optimizer,
        scheduler=objects.scheduler,
        sampler=objects.sampler,
        expected_config_sha256=config_sha256,
        expected_implementation_code_identity_sha256=implementation_digest,
        expected_data_identity=objects.data_identity,
    )
    clocks = ProbeClocks(
        consumed_signal_count=int(restored["consumed_signal_count"]),
        supervised_update_step=int(restored["supervised_update_step"]),
        zero_supervision_signals=int(restored["consumed_signal_count"])
        - int(restored["supervised_update_step"]),
    )
    boundary_clocks = clocks.evidence()
    restored_boundary = _checkpoint(
        objects,
        clocks,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
    )
    if rank == 0:
        atomic_torch(output / "replay_restored_boundary.pt", restored_boundary)
    dist.barrier()
    restored_boundary_exact: bool | None = None
    if rank == 0:
        original_cpu = torch.load(
            output / "resume_probe.pt", map_location="cpu", weights_only=False
        )
        restored_cpu = torch.load(
            output / "replay_restored_boundary.pt",
            map_location="cpu",
            weights_only=False,
        )
        restored_boundary_exact = exact_tree_equal(original_cpu, restored_cpu)
    exact_payload = [restored_boundary_exact]
    dist.broadcast_object_list(exact_payload, src=0)
    if exact_payload[0] is not True:
        raise V5ExecutionError("fresh replay restored-boundary tree drift")
    reducer_ready_before_probe = bool(
        getattr(objects.model, "_has_rebuilt_buckets", False)
    )
    reducer_priming = {
        **reducer_priming,
        "checkpoint_and_rank_rng_restored_after_priming": True,
        "post_restore_full_checkpoint_tree_exact": True,
    }
    if (
        reducer_priming != _expected_replay_reducer_priming(config)
        or not reducer_ready_before_probe
    ):
        raise V5ExecutionError("fresh replay reducer priming evidence drift")
    probe_offset, zero_signal, supervised_signal = _first_zero_supervised_pair(objects)
    if (
        objects.sampler.next_signal_offset != probe_offset
        or [zero_signal, supervised_signal] != reference["probe_signal_sequence"]
        or boundary_clocks != reference["boundary_clocks"]
        or objects.data_identity != reference["data_identity"]
    ):
        raise V5ExecutionError("fresh replay restored the wrong Train boundary")
    reset_loader_generator(objects.loader)
    iterator = iter(objects.loader)
    objects.model.train()
    zero_step = _execute_signal(
        objects,
        next(iterator),
        clocks,
        device=torch.device("cuda", local_rank),
        expected_supervised=False,
        record_batch=True,
    )
    supervised_step = _execute_signal(
        objects,
        next(iterator),
        clocks,
        device=torch.device("cuda", local_rank),
        expected_supervised=True,
        record_batch=True,
    )
    assert zero_step is not None and supervised_step is not None
    after = _checkpoint(
        objects,
        clocks,
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
    )
    if rank == 0:
        atomic_torch(output / "replay_after.pt", after)
    _write_rank_evidence(
        output=output,
        phase="replay",
        job_uuid=job_uuid,
        process_identity=process_identity,
        rank=rank,
        world=world,
        workers=int(config["training"]["workers_per_rank"]),
        config_sha256=config_sha256,
        implementation_digest=implementation_digest,
        runner_sha256=runner_sha256,
        objects=objects,
        probe_offset=probe_offset,
        pair=(zero_signal, supervised_signal),
        boundary_clocks=boundary_clocks,
        steps=[zero_step, supervised_step],
        clocks=clocks,
        reducer_priming=reducer_priming,
        reducer_ready_before_probe=reducer_ready_before_probe,
    )
    dist.barrier()
    decision: str | None = None
    manifest: dict[str, Any] | None = None
    if rank == 0:
        reference_ranks = [
            json.loads(_rank_file(output, "reference", value).read_text("utf-8"))
            for value in range(world)
        ]
        replay_ranks = [
            json.loads(_rank_file(output, "replay", value).read_text("utf-8"))
            for value in range(world)
        ]
        expected_priming = _expected_replay_reducer_priming(config)
        reducer_priming_exact = bool(
            all(
                value.get("reducer_priming") == {"applied": False}
                for value in reference_ranks
            )
            and all(
                value.get("reducer_priming") == expected_priming
                for value in replay_ranks
            )
        )
        evidence_exact = all(
            _comparable_rank_evidence(old) == _comparable_rank_evidence(new)
            for old, new in zip(reference_ranks, replay_ranks, strict=True)
        )
        reference_processes = {
            _process_key(value["process_identity"]) for value in reference_ranks
        }
        replay_processes = {
            _process_key(value["process_identity"]) for value in replay_ranks
        }
        process_identities_disjoint = bool(
            len(reference_processes) == world
            and len(replay_processes) == world
            and reference_processes.isdisjoint(replay_processes)
        )
        reference_after = torch.load(
            output / "reference_after.pt", map_location="cpu", weights_only=False
        )
        replay_after = torch.load(
            output / "replay_after.pt", map_location="cpu", weights_only=False
        )
        checkpoint_tree_exact = exact_tree_equal(reference_after, replay_after)
        decision = (
            PASS_DECISION
            if checkpoint_tree_exact
            and restored_boundary_exact
            and evidence_exact
            and reducer_priming_exact
            and process_identities_disjoint
            and reference["job_uuid"] != job_uuid
            else FAIL_DECISION
        )
        replay_evidence = {
            "schema_version": "cross_sectional_alpha_v5_fresh_resume_replay_v2",
            "decision": decision,
            "experiment_id": config["experiment_id"],
            "job_uuid": job_uuid,
            "reference_job_uuid": reference["job_uuid"],
            "config_sha256": config_sha256,
            "implementation_code_sha256": dict(implementation_mapping),
            "implementation_code_identity_sha256": implementation_digest,
            "probe_runner_sha256": runner_sha256,
            "deterministic_execution": dict(deterministic),
            "data_identity": objects.data_identity,
            "world_size": world,
            "workers_per_rank": int(config["training"]["workers_per_rank"]),
            "train_period": list(segment_bounds(config)["train"]),
            "probe_offset": probe_offset,
            "probe_signal_sequence": [zero_signal, supervised_signal],
            "boundary_clocks": boundary_clocks,
            "after_clocks": clocks.evidence(),
            "checkpoint_tree_exact": checkpoint_tree_exact,
            "restored_boundary_tree_exact": restored_boundary_exact,
            "per_rank_batch_loss_clock_evidence_exact": evidence_exact,
            "fresh_resume_reducer_priming_all_ranks": reducer_priming_exact,
            "fresh_resume_reducer_priming_contract": config["training"][
                "distributed_execution"
            ]["fresh_resume_reducer_priming"],
            "process_identities_disjoint": process_identities_disjoint,
            "reducer_ready_before_probe": reducer_ready_before_probe,
            "rank_evidence_sha256": {
                str(value): sha256_file(_rank_file(output, "replay", value))
                for value in range(world)
            },
            "rank_process_identities": [
                value["process_identity"] for value in replay_ranks
            ],
            "replay_after_sha256": sha256_file(output / "replay_after.pt"),
            "replay_restored_boundary_sha256": sha256_file(
                output / "replay_restored_boundary.pt"
            ),
            "april_or_later_read": False,
        }
        atomic_json(output / "replay_evidence.json", replay_evidence)
        manifest = {
            "schema_version": "cross_sectional_alpha_v5_fresh_resume_manifest_v2",
            "decision": decision,
            "experiment_id": config["experiment_id"],
            "probe_sequence": ["zero_supervision", "supervised"],
            "two_independent_torchrun_jobs": process_identities_disjoint
            and reference["job_uuid"] != job_uuid,
            "world_size_each_job": world,
            "workers_per_rank": int(config["training"]["workers_per_rank"]),
            "precision": config["training"]["precision"],
            "checkpoint_tree_exact": checkpoint_tree_exact,
            "restored_boundary_tree_exact": restored_boundary_exact,
            "per_rank_batch_loss_clock_evidence_exact": evidence_exact,
            "fresh_resume_reducer_priming_all_ranks": reducer_priming_exact,
            "fresh_resume_reducer_priming_contract": config["training"][
                "distributed_execution"
            ]["fresh_resume_reducer_priming"],
            "process_identities_disjoint": process_identities_disjoint,
            "reducer_ready_before_probe": reducer_ready_before_probe,
            "reference_job_uuid": reference["job_uuid"],
            "replay_job_uuid": job_uuid,
            "config_sha256": config_sha256,
            "implementation_code_sha256": dict(implementation_mapping),
            "implementation_code_identity_sha256": implementation_digest,
            "probe_runner_sha256": runner_sha256,
            "deterministic_execution": dict(deterministic),
            "data_identity": objects.data_identity,
            "train_period": list(segment_bounds(config)["train"]),
            "probe_offset": probe_offset,
            "probe_signal_sequence": [zero_signal, supervised_signal],
            "boundary_clocks": boundary_clocks,
            "after_clocks": clocks.evidence(),
            "boundary_checkpoint_sha256": sha256_file(output / "resume_probe.pt"),
            "replay_restored_boundary_sha256": sha256_file(
                output / "replay_restored_boundary.pt"
            ),
            "reference_after_sha256": sha256_file(output / "reference_after.pt"),
            "replay_after_sha256": sha256_file(output / "replay_after.pt"),
            "reference_evidence_sha256": sha256_file(
                output / "reference_evidence.json"
            ),
            "replay_evidence_sha256": sha256_file(output / "replay_evidence.json"),
            "april_or_later_read": False,
            "bounded_resume_probe_updates_executed": True,
            "formal_candidate_training_executed": False,
            "refit_strategy_backtest_trading_remote_push_executed": False,
        }
        manifest["files"] = artifact_file_identities(output)
        atomic_json(output / "manifest.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    payload: list[Any] = [decision, manifest]
    dist.broadcast_object_list(payload, src=0)
    dist.barrier()
    if payload[0] != PASS_DECISION:
        raise V5ExecutionError(str(payload[0] or FAIL_DECISION))


def main() -> None:
    args = parse_args()
    config = load_formal_config(CONFIG)
    deterministic = enable_bitwise_deterministic_execution(config)
    dist.init_process_group("nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        if world != int(config["training"]["world_size"]) or world != 8:
            raise V5ExecutionError("fresh-resume probe requires one eight-rank job")
        if config["authority"].get("fresh_resume_probe") is not True:
            raise V5ExecutionError("fresh-resume probe authority is absent")
        if (
            config["authority"].get("april_or_later_read") is not False
            or config["authority"].get("refit_strategy_backtest_trading_remote_push")
            is not False
        ):
            raise V5ExecutionError("fresh-resume execution boundary widened")
        root = Path(config["roots"]["project_root"])
        implementation_mapping, implementation_digest = implementation_code_identity(
            config, root
        )
        config_sha256 = sha256_file(CONFIG)
        runner_sha256 = sha256_file(Path(__file__).resolve())
        for gate_name in ("preflight", "sanity"):
            require_generated_gate(
                root,
                config["upstream_gates"][gate_name],
                config_sha256=config_sha256,
                implementation_code_identity_sha256=implementation_digest,
                name=f"fresh_resume/{gate_name}",
            )
        probe_spec = config["runtime_profile"].get("fresh_process_resume_probe")
        if (
            not isinstance(probe_spec, Mapping)
            or set(probe_spec) != {"path", "decision"}
            or probe_spec["decision"] != PASS_DECISION
        ):
            raise V5ExecutionError("fresh-resume probe output contract drift")
        manifest_path = (root / str(probe_spec["path"])).resolve()
        if (
            not manifest_path.is_relative_to(root.resolve())
            or manifest_path.name != "manifest.json"
        ):
            raise V5ExecutionError("fresh-resume probe output escaped project root")
        output = manifest_path.parent
        _guard_output(output, phase=args.phase, rank=rank, world=world)
        job_uuid = _job_uuid(rank)
        process_identity = _process_identity(rank=rank, local_rank=local_rank)
        common = {
            "config": config,
            "output": output,
            "rank": rank,
            "world": world,
            "local_rank": local_rank,
            "job_uuid": job_uuid,
            "process_identity": process_identity,
            "deterministic": deterministic,
            "implementation_mapping": implementation_mapping,
            "implementation_digest": implementation_digest,
            "config_sha256": config_sha256,
            "runner_sha256": runner_sha256,
        }
        if args.phase == "reference":
            _reference_phase(**common)
        else:
            _replay_phase(**common)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
