#!/usr/bin/env python3
"""Real eight-GPU BF16/DataLoader/global-pair/exact-resume V5 profile."""

from __future__ import annotations

import copy
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    bootstrap_spec_from_mapping,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.verifier import (
    _assert_fresh_resume_probe,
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
    gather_prediction_frame,
    global_target_observed_count,
    implementation_code_identity,
    load_formal_config,
    make_eval_loader,
    make_formal_ddp,
    make_optimizer_scheduler,
    make_train_loader,
    require_generated_gate,
    require_mature_ddp_reducer,
    reset_loader_generator,
    reuse_or_reject_gate_output,
    runtime_environment_evidence,
    seed_process,
    segment_bounds,
    selection_metrics,
    signal_loss,
    validate_manifest_files,
    validation_losses,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v5_infra_clean_120m/config.json"
PROC_ROOT = Path("/proc")
CGROUP_ROOT = Path("/sys/fs/cgroup")
SMAPS_REQUIRED_KIB_FIELDS = {
    "Rss",
    "Pss",
    "Pss_Anon",
    "Pss_File",
    "Pss_Shmem",
    "Private_Clean",
    "Private_Dirty",
    "Private_Hugetlb",
}
CGROUP_EVENT_FIELDS = {"low", "high", "max", "oom", "oom_kill"}


def _proc_status(pid: int, *, proc_root: Path = PROC_ROOT) -> dict[str, str]:
    path = Path(proc_root) / str(int(pid)) / "status"
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            result[name] = value.strip()
    return result


def _status_kib(status: dict[str, str], name: str) -> int:
    raw = status.get(name, "0 kB").split()
    return int(raw[0]) if raw else 0


def _direct_children(parent_pid: int, *, proc_root: Path = PROC_ROOT) -> list[int]:
    children: list[int] = []
    for path in Path(proc_root).glob("[0-9]*/status"):
        try:
            status = _proc_status(int(path.parent.name), proc_root=proc_root)
        except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
            continue
        if int(status.get("PPid", "-1")) == int(parent_pid):
            children.append(int(path.parent.name))
    return sorted(children)


def _read_smaps_rollup(pid: int, *, proc_root: Path = PROC_ROOT) -> dict[str, int]:
    path = Path(proc_root) / str(int(pid)) / "smaps_rollup"
    fields: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        if name not in SMAPS_REQUIRED_KIB_FIELDS:
            continue
        parts = value.strip().split()
        if len(parts) != 2 or parts[1] != "kB":
            raise V5ExecutionError(f"invalid smaps_rollup field for pid {pid}: {name}")
        fields[name] = int(parts[0]) * 1024
    missing = SMAPS_REQUIRED_KIB_FIELDS - set(fields)
    if missing:
        raise V5ExecutionError(
            f"smaps_rollup fields missing for pid {pid}: {sorted(missing)}"
        )
    return fields


def _unified_cgroup_path(pid: int, *, proc_root: Path = PROC_ROOT) -> str:
    path = Path(proc_root) / str(int(pid)) / "cgroup"
    matches = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            matches.append(parts[2])
    if len(matches) != 1 or not matches[0].startswith("/"):
        raise V5ExecutionError(f"pid {pid} has no unique unified cgroup v2 path")
    return matches[0]


def _process_resources(
    pid: int, *, proc_root: Path = PROC_ROOT
) -> dict[str, int | str]:
    status = _proc_status(pid, proc_root=proc_root)
    proc = Path(proc_root) / str(int(pid))
    smaps = _read_smaps_rollup(pid, proc_root=proc_root)
    missing_status = {"VmRSS", "VmSize", "Threads"} - set(status)
    if missing_status:
        raise V5ExecutionError(
            f"process status fields missing for pid {pid}: {sorted(missing_status)}"
        )
    status_rss = _status_kib(status, "VmRSS") * 1024
    virtual = _status_kib(status, "VmSize") * 1024
    threads = int(status["Threads"])
    if status_rss <= 0 or virtual <= 0 or threads <= 0:
        raise V5ExecutionError(f"invalid process status values for pid {pid}")
    if smaps["Rss"] <= 0 or smaps["Pss"] <= 0:
        raise V5ExecutionError(f"invalid process smaps values for pid {pid}")
    if smaps["Private_Hugetlb"] != 0:
        raise V5ExecutionError(f"unsupported private HugeTLB accounting for pid {pid}")
    with (proc / "maps").open(encoding="utf-8") as stream:
        vma_count = sum(1 for _ in stream)
    fd_count = len(list((proc / "fd").iterdir()))
    if vma_count <= 0 or fd_count <= 0:
        raise V5ExecutionError(f"invalid process maps/fd inventory for pid {pid}")
    uss = smaps["Private_Clean"] + smaps["Private_Dirty"]
    return {
        "pid": int(pid),
        "rss_bytes": smaps["Rss"],
        "pss_bytes": smaps["Pss"],
        "pss_anon_bytes": smaps["Pss_Anon"],
        "pss_file_bytes": smaps["Pss_File"],
        "pss_shmem_bytes": smaps["Pss_Shmem"],
        "uss_bytes": uss,
        "private_hugetlb_bytes": smaps["Private_Hugetlb"],
        "status_vm_rss_bytes": status_rss,
        "virtual_bytes": virtual,
        "threads": threads,
        "fd_count": fd_count,
        "vma_count": vma_count,
        "cgroup_v2_path": _unified_cgroup_path(pid, proc_root=proc_root),
    }


def _read_single_int(path: Path) -> int:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw or not raw.isdecimal():
        raise V5ExecutionError(f"invalid integer cgroup field: {path}")
    return int(raw)


def _read_cgroup_limit(path: Path) -> int | None:
    raw = path.read_text(encoding="utf-8").strip()
    if raw == "max":
        return None
    if not raw or not raw.isdecimal():
        raise V5ExecutionError(f"invalid cgroup limit field: {path}")
    return int(raw)


def _read_cgroup_events(path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdecimal():
            raise V5ExecutionError(f"invalid cgroup event row: {path}")
        values[parts[0]] = int(parts[1])
    missing = CGROUP_EVENT_FIELDS - set(values)
    if missing:
        raise V5ExecutionError(f"cgroup event fields missing: {sorted(missing)}")
    return {name: values[name] for name in sorted(CGROUP_EVENT_FIELDS)}


def _cgroup_v2_snapshot(
    pid: int, *, proc_root: Path = PROC_ROOT, cgroup_root: Path = CGROUP_ROOT
) -> dict[str, Any]:
    controllers = (Path(cgroup_root) / "cgroup.controllers").read_text(encoding="utf-8")
    if "memory" not in controllers.split():
        raise V5ExecutionError("cgroup v2 memory controller is unavailable")
    leaf = _unified_cgroup_path(pid, proc_root=proc_root)
    resolved_root = Path(cgroup_root).resolve()
    resolved_leaf = (resolved_root / leaf.lstrip("/")).resolve()
    if not resolved_leaf.is_relative_to(resolved_root):
        raise V5ExecutionError("cgroup v2 path escaped the mounted hierarchy")
    levels: list[dict[str, Any]] = []
    current = resolved_leaf
    while current != resolved_root:
        current_path = current / "memory.current"
        if not current_path.is_file():
            raise V5ExecutionError(f"cgroup v2 memory files missing: {current}")
        levels.append(
            {
                "path": "/" + str(current.relative_to(resolved_root)),
                "memory_current_bytes": _read_single_int(current_path),
                "memory_max_bytes": _read_cgroup_limit(current / "memory.max"),
                "memory_high_bytes": _read_cgroup_limit(current / "memory.high"),
                "memory_swap_current_bytes": _read_single_int(
                    current / "memory.swap.current"
                ),
                "memory_swap_max_bytes": _read_cgroup_limit(
                    current / "memory.swap.max"
                ),
                "events_local": _read_cgroup_events(current / "memory.events.local"),
            }
        )
        current = current.parent
    if not levels or levels[0]["path"] != leaf:
        raise V5ExecutionError("cgroup v2 hierarchy identity drift")
    return {"version": 2, "leaf_path": leaf, "levels": levels}


def _cgroup_evidence(
    before: dict[str, Any], after: dict[str, Any], *, host_available_bytes: int
) -> dict[str, Any]:
    if (
        before.get("version") != 2
        or after.get("version") != 2
        or before.get("leaf_path") != after.get("leaf_path")
    ):
        raise V5ExecutionError("cgroup v2 before/after identity drift")
    before_levels = before.get("levels")
    after_levels = after.get("levels")
    if not isinstance(before_levels, list) or not isinstance(after_levels, list):
        raise V5ExecutionError("cgroup v2 level evidence missing")
    before_by_path = {value["path"]: value for value in before_levels}
    after_by_path = {value["path"]: value for value in after_levels}
    if set(before_by_path) != set(after_by_path):
        raise V5ExecutionError("cgroup v2 hierarchy changed during profile")
    levels: list[dict[str, Any]] = []
    headroom_candidates = [(int(host_available_bytes), "host_mem_available")]
    maximum_swap = 0
    events_zero = True
    for path in (value["path"] for value in after_levels):
        old = before_by_path[path]
        new = after_by_path[path]
        for name in ("memory_max_bytes", "memory_high_bytes", "memory_swap_max_bytes"):
            if old[name] != new[name]:
                raise V5ExecutionError(
                    f"cgroup v2 limit changed during profile: {path}"
                )
        delta = {
            name: int(new["events_local"][name]) - int(old["events_local"][name])
            for name in sorted(CGROUP_EVENT_FIELDS)
        }
        if any(value < 0 for value in delta.values()):
            raise V5ExecutionError(f"cgroup v2 event counter decreased: {path}")
        if any(value != 0 for value in delta.values()):
            events_zero = False
        maximum_swap = max(maximum_swap, int(new["memory_swap_current_bytes"]))
        current = int(new["memory_current_bytes"])
        for field in ("memory_max_bytes", "memory_high_bytes"):
            limit = new[field]
            if limit is not None:
                headroom_candidates.append((int(limit) - current, f"{path}:{field}"))
        levels.append(
            {
                **new,
                "events_local_before": old["events_local"],
                "events_local_after": new["events_local"],
                "events_local_delta": delta,
            }
        )
        levels[-1].pop("events_local")
    effective_headroom, source = min(headroom_candidates, key=lambda item: item[0])
    return {
        "version": 2,
        "leaf_path": after["leaf_path"],
        "levels": levels,
        "effective_headroom_bytes": int(effective_headroom),
        "effective_headroom_source": source,
        "maximum_swap_current_bytes": int(maximum_swap),
        "events_local_deltas_zero": bool(events_zero),
    }


def _local_process_tree_resources(
    cgroup_before: dict[str, Any],
    *,
    proc_root: Path = PROC_ROOT,
    cgroup_root: Path = CGROUP_ROOT,
) -> dict[str, Any]:
    rank_pid = os.getpid()
    worker_pids = _direct_children(rank_pid, proc_root=proc_root)
    records = [_process_resources(rank_pid, proc_root=proc_root)] + [
        _process_resources(pid, proc_root=proc_root) for pid in worker_pids
    ]
    meminfo = {}
    for line in (Path(proc_root) / "meminfo").read_text(encoding="utf-8").splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            meminfo[name] = value.strip()
    if "MemAvailable" not in meminfo or "MemTotal" not in meminfo:
        raise V5ExecutionError("host MemAvailable/MemTotal evidence is missing")
    host_available = _status_kib(meminfo, "MemAvailable") * 1024
    host_total = _status_kib(meminfo, "MemTotal") * 1024
    cgroup_after = _cgroup_v2_snapshot(
        rank_pid, proc_root=proc_root, cgroup_root=cgroup_root
    )
    cgroup = _cgroup_evidence(
        cgroup_before, cgroup_after, host_available_bytes=host_available
    )
    if any(value["cgroup_v2_path"] != cgroup["leaf_path"] for value in records):
        raise V5ExecutionError("profiled process escaped the rank cgroup v2 leaf")
    return {
        "rank": dist.get_rank(),
        "rank_pid": rank_pid,
        "direct_worker_pids": worker_pids,
        "direct_worker_processes": len(worker_pids),
        "processes": records,
        "tree_rss_bytes": int(sum(value["rss_bytes"] for value in records)),
        "tree_pss_bytes": int(sum(value["pss_bytes"] for value in records)),
        "tree_uss_bytes": int(sum(value["uss_bytes"] for value in records)),
        "tree_pss_anon_bytes": int(sum(value["pss_anon_bytes"] for value in records)),
        "tree_pss_file_bytes": int(sum(value["pss_file_bytes"] for value in records)),
        "tree_pss_shmem_bytes": int(sum(value["pss_shmem_bytes"] for value in records)),
        "maximum_process_vma_count": int(max(value["vma_count"] for value in records)),
        "maximum_process_fd_count": int(max(value["fd_count"] for value in records)),
        "host_mem_total_bytes": host_total,
        "host_mem_available_bytes": host_available,
        "cgroup_v2": cgroup,
    }


def cloned_state(
    model: DistributedDataParallel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> dict[str, Any]:
    return {
        "model": {
            name: value.detach().cpu().clone()
            for name, value in model.module.state_dict().items()
        },
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "scheduler": copy.deepcopy(scheduler.state_dict()),
    }


def main() -> None:
    config = load_formal_config(CONFIG)
    deterministic_execution = enable_bitwise_deterministic_execution(config)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if config["authority"].get("runtime_profile") is not True or world != 8:
        raise V5ExecutionError("V5 runtime profile requires authority and eight GPUs")
    root = Path(config["roots"]["project_root"])
    _, implementation_digest = implementation_code_identity(config, root)
    config_sha = sha256_file(CONFIG)
    for name in ("preflight", "sanity"):
        require_generated_gate(
            root,
            config["upstream_gates"][name],
            config_sha256=config_sha,
            implementation_code_identity_sha256=implementation_digest,
            name=name,
        )
    fresh_spec = config["runtime_profile"].get("fresh_process_resume_probe")
    if not isinstance(fresh_spec, Mapping):
        raise V5ExecutionError("fresh-process resume gate contract is absent")
    fresh_path, fresh_manifest = require_generated_gate(
        root,
        fresh_spec,
        config_sha256=config_sha,
        implementation_code_identity_sha256=implementation_digest,
        name="fresh_process_resume_probe",
    )
    validate_manifest_files(
        fresh_path.parent,
        fresh_manifest.get("files"),
        required_paths=(
            "resume_probe.pt",
            "reference_after.pt",
            "replay_after.pt",
            "reference_evidence.json",
            "replay_evidence.json",
        ),
    )
    fresh_audit: dict[str, Any] | None = None
    fresh_audit_error: str | None = None
    if rank == 0:
        try:
            fresh_audit = _assert_fresh_resume_probe(config, root)
        except Exception as error:  # noqa: BLE001 - broadcast fail-closed result
            fresh_audit_error = f"{type(error).__name__}: {error}"
    fresh_payload: list[Any] = [fresh_audit_error, fresh_audit]
    dist.broadcast_object_list(fresh_payload, src=0)
    if fresh_payload[0] is not None or not isinstance(fresh_payload[1], dict):
        raise V5ExecutionError(
            "independent fresh-process resume verification failed: "
            f"{fresh_payload[0] or 'missing audit'}"
        )
    fresh_audit = fresh_payload[1]
    fresh_resume_exact = bool(
        fresh_manifest.get("checkpoint_tree_exact") is True
        and fresh_manifest.get("per_rank_batch_loss_clock_evidence_exact") is True
        and fresh_manifest.get("process_identities_disjoint") is True
        and fresh_manifest.get("two_independent_torchrun_jobs") is True
        and fresh_audit.get("checkpoint_resume_exact") is True
        and fresh_audit.get("per_rank_batch_loss_clock_evidence_exact") is True
        and fresh_audit.get("process_identities_disjoint") is True
        and fresh_audit.get("two_independent_torchrun_jobs") is True
        and fresh_audit.get("manifest_sha256") == sha256_file(fresh_path)
    )
    if not fresh_resume_exact:
        raise V5ExecutionError("fresh-process exact-resume evidence is incomplete")
    output = root / config["roots"]["artifact_root"] / "runtime_profile"
    existing: dict[str, Any] | None = None
    if rank == 0:
        existing = reuse_or_reject_gate_output(
            output,
            config_sha256=config_sha,
            implementation_code_identity_sha256=implementation_digest,
            terminal_decisions=(
                "PASS_V5_8GPU_BF16_RUNTIME_PROFILE",
                "FAIL_V5_RUNTIME_RESOURCE_OR_EXACT_RESUME",
            ),
        )
    payload = [existing]
    dist.broadcast_object_list(payload, src=0)
    existing = payload[0]
    if existing is not None:
        if rank == 0:
            validate_manifest_files(
                output, existing.get("files"), required_paths=("resume_probe.pt",)
            )
            print(json.dumps(existing, ensure_ascii=False, indent=2))
        dist.barrier()
        dist.destroy_process_group()
        return
    cgroup_before = _cgroup_v2_snapshot(os.getpid())
    scalers_path = root / config["immutable_data_inputs"]["train_scalers"]["path"]
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
    periods = segment_bounds(config)
    raw = V5RawDataset(
        config_path=CONFIG,
        start=periods["train"][0],
        end=periods["train"][1],
        cache_capacity=int(config["training"]["provider_symbol_cache_capacity"]),
    )
    data = V5ScaledDataset(raw, scalers)
    training = config["training"]
    profile = config["runtime_profile"]
    workers = int(training["workers_per_rank"])
    if workers < int(profile["minimum_workers_per_rank"]):
        raise V5ExecutionError("V5 profile does not use enough real DataLoader workers")
    environment = runtime_environment_evidence(
        cache_capacity=int(training["provider_symbol_cache_capacity"]),
        workers_per_rank=workers,
        world_size=world,
        loader_pools_per_rank=2,
    )
    if any(
        environment.get(name) != value
        for name, value in deterministic_execution.items()
        if name != "bitwise_exact_resume"
    ):
        raise V5ExecutionError("runtime profile deterministic environment drift")
    seed = int(training["seed"])
    sampler, loader = make_train_loader(
        data,
        world_size=world,
        rank=rank,
        seed=seed,
        workers=workers,
        prefetch_factor=int(training["prefetch_factor"]),
    )
    raw_valid = V5RawDataset(
        config_path=CONFIG,
        start=periods["select_valid"][0],
        end=periods["select_valid"][1],
        cache_capacity=int(training["provider_symbol_cache_capacity"]),
    )
    valid = V5ScaledDataset(raw_valid, scalers)
    valid_loader = make_eval_loader(
        valid,
        world_size=world,
        rank=rank,
        batch_size=int(training["eval_batch_size_per_rank"]),
        workers=workers,
        prefetch_factor=int(training["prefetch_factor"]),
        seed=seed,
    )
    observed_by_signal = (
        raw.references.groupby("signal_offset", sort=False, observed=True)[
            "target_observed"
        ]
        .any()
        .to_dict()
    )
    supervised_steps_per_epoch = int(sum(observed_by_signal.values()))
    zero_signals_per_epoch = len(sampler.cells) - supervised_steps_per_epoch
    expected_zero = int(
        config["population"]["zero_supervision_signal_contract"]["train"]
    )
    if zero_signals_per_epoch != expected_zero:
        raise V5ExecutionError("V5 profile zero-supervision identity drift")
    total_steps = supervised_steps_per_epoch * int(training["epochs"])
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
    loss_config = SignalLossConfig.from_mapping(config["loss"])
    data_identity = {
        "train_reference_sha256": raw.reference_sha256,
        "train_outcome_sha256": raw.outcome_sha256,
        "sampler_population_sha256": sampler.population_sha256,
        "materialization_manifest_sha256": config["immutable_data_inputs"][
            "materialization_manifest"
        ]["sha256"],
    }
    reset_loader_generator(loader)
    iterator = iter(loader)
    warmup = int(profile["warmup_logical_signals"])
    measured = int(profile["measured_logical_signals"])
    minimum_batches = int(
        profile["minimum_train_batches_per_worker_before_measurement"]
    )
    if warmup < workers * minimum_batches:
        raise V5ExecutionError(
            "runtime warmup does not cover the frozen per-worker cache steady state"
        )
    if (
        profile.get("profile_one_full_fixed_january_validation") is not True
        or profile.get("require_train_and_validation_worker_pools_alive") is not True
        or int(profile.get("exact_resume_probe_next_signals", -1)) != 2
        or profile.get("exact_resume_probe_sequence")
        != ["zero_supervision", "supervised"]
    ):
        raise V5ExecutionError("runtime validation/resume profile contract drift")
    local_rows = 0
    started: float | None = None
    torch.cuda.reset_peak_memory_stats(device)

    consumed_signal_count = 0
    supervised_update_step = 0
    zero_supervision_signals = 0

    def update(batch: dict[str, torch.Tensor]) -> tuple[int, float | None, bool]:
        nonlocal consumed_signal_count, supervised_update_step
        nonlocal zero_supervision_signals
        signal = int(torch.unique(batch["calendar_index"]).item())
        observed = global_target_observed_count(batch, device=device)
        if observed == 0:
            forward_zero_supervision_signal(model, batch, device=device)
            sampler.mark_consumed(signal)
            consumed_signal_count += 1
            zero_supervision_signals += 1
            return signal, None, False
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            value = signal_loss(
                model,
                batch,
                device=device,
                config=loss_config,
                calendar_size=len(raw.provider.calendar),
            )
        value.total.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float(training["gradient_clip_norm"]),
            foreach=False,
        )
        optimizer.step()
        scheduler.step()
        sampler.mark_consumed(signal)
        consumed_signal_count += 1
        supervised_update_step += 1
        return signal, float(value.total.detach()), True

    for step in range(1, warmup + measured + 1):
        batch = next(iterator)
        _, _, _ = update(batch)
        if step == warmup:
            torch.cuda.synchronize(device)
            dist.barrier()
            started = time.perf_counter()
        elif step > warmup:
            local_rows += len(batch["target"])
    torch.cuda.synchronize(device)
    dist.barrier()
    assert started is not None
    elapsed = time.perf_counter() - started
    rows_tensor = torch.tensor(local_rows, dtype=torch.float64, device=device)
    elapsed_tensor = torch.tensor(elapsed, dtype=torch.float64, device=device)
    dist.all_reduce(rows_tensor)
    dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)

    # Exercise the exact full fixed-January validation path once.  This both
    # measures the dominant eval250 cost and brings the second persistent
    # DataLoader worker pool to its real steady state before host-resource
    # evidence is sampled.
    dist.barrier()
    validation_started = time.perf_counter()
    validation_frame = gather_prediction_frame(
        model,
        valid_loader,
        raw_valid,
        scalers,
        device=device,
        rank=rank,
        world_size=world,
        shard_root=output,
        tag="runtime_full_fixed_january",
    )
    validation_loss_profile: dict[str, float | int] | None = None
    validation_selection_profile: dict[str, Any] | None = None
    if rank == 0:
        if validation_frame is None or len(validation_frame) != len(raw_valid):
            raise V5ExecutionError(
                "runtime full fixed-January validation is incomplete"
            )
        validation_loss_profile = validation_losses(
            validation_frame, scalers=scalers, config=loss_config
        )
        validation_selection_profile, _, _ = selection_metrics(
            validation_frame,
            bootstrap=bootstrap_spec_from_mapping(config["evaluation"]["bootstrap"]),
        )
    torch.cuda.synchronize(device)
    dist.barrier()
    validation_elapsed = time.perf_counter() - validation_started
    validation_elapsed_tensor = torch.tensor(
        validation_elapsed, dtype=torch.float64, device=device
    )
    dist.all_reduce(validation_elapsed_tensor, op=dist.ReduceOp.MAX)
    peak_tensor = torch.tensor(
        torch.cuda.max_memory_allocated(device), dtype=torch.float64, device=device
    )
    dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
    model.train()

    ordered = sampler.ordered_signal_ids()
    probe_offset = next(
        (
            offset
            for offset in range(sampler.next_signal_offset, len(ordered) - 1)
            if not bool(observed_by_signal[int(ordered[offset])])
            and bool(observed_by_signal[int(ordered[offset + 1])])
        ),
        None,
    )
    if probe_offset is None:
        raise V5ExecutionError("no zero-then-supervised exact-resume probe exists")
    while sampler.next_signal_offset < probe_offset:
        update(next(iterator))

    checkpoint_path = output / "resume_probe.pt"
    require_mature_ddp_reducer(
        model, config, context="runtime same-process checkpoint"
    )
    checkpoint = make_exact_resume_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        global_step=supervised_update_step,
        consumed_signal_count=consumed_signal_count,
        config_sha256=config_sha,
        implementation_code_identity_sha256=implementation_digest,
        data_identity=data_identity,
        history=[],
        best_state={"step": -1, "selection_key": None},
    )
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        atomic_torch(checkpoint_path, checkpoint)
    dist.barrier()
    probe_zero_batch = next(iterator)
    zero_signal_a, zero_loss_a, zero_supervised_a = update(probe_zero_batch)
    probe_supervised_batch = next(iterator)
    signal_a, loss_a, supervised_a = update(probe_supervised_batch)
    state_a = cloned_state(model, optimizer, scheduler)
    clocks_a = (consumed_signal_count, supervised_update_step, zero_supervision_signals)
    del iterator
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    restored = restore_exact_resume_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=sampler,
        expected_config_sha256=config_sha,
        expected_implementation_code_identity_sha256=implementation_digest,
        expected_data_identity=data_identity,
    )
    if int(restored["global_step"]) != int(checkpoint["supervised_update_step"]) or int(
        restored["consumed_signal_count"]
    ) != int(checkpoint["consumed_signal_count"]):
        raise V5ExecutionError("V5 profile restored the wrong committed step")
    supervised_update_step = int(restored["supervised_update_step"])
    consumed_signal_count = int(restored["consumed_signal_count"])
    zero_supervision_signals = consumed_signal_count - supervised_update_step
    reset_loader_generator(loader)
    iterator = iter(loader)
    repeated_zero_batch = next(iterator)
    zero_signal_b, zero_loss_b, zero_supervised_b = update(repeated_zero_batch)
    repeated_supervised_batch = next(iterator)
    signal_b, loss_b, supervised_b = update(repeated_supervised_batch)
    state_b = cloned_state(model, optimizer, scheduler)
    clocks_b = (consumed_signal_count, supervised_update_step, zero_supervision_signals)
    exact_local = int(
        zero_signal_a == zero_signal_b
        and zero_loss_a is None
        and zero_loss_b is None
        and not zero_supervised_a
        and not zero_supervised_b
        and signal_a == signal_b
        and loss_a == loss_b
        and supervised_a
        and supervised_b
        and clocks_a == clocks_b
        and exact_tree_equal(state_a, state_b)
    )
    exact_tensor = torch.tensor(exact_local, device=device)
    dist.all_reduce(exact_tensor, op=dist.ReduceOp.MIN)

    # Sample host resources after both persistent loader pools and the exact-resume
    # path have run. RSS remains diagnostic only: fork-shared anonymous pages and
    # the same read-only provider file pages appear in every worker's RSS. PSS is
    # the physical-footprint denominator because the kernel apportions those pages.
    local_resources = _local_process_tree_resources(cgroup_before)
    resource_parts: list[dict[str, Any] | None] = [None] * world
    dist.all_gather_object(resource_parts, local_resources)
    expected_direct_workers = workers * 2
    resource_records = [value for value in resource_parts if value is not None]
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    total_profiled_tree_rss = int(
        sum(value["tree_rss_bytes"] for value in resource_records)
    )
    total_profiled_tree_pss = int(
        sum(value["tree_pss_bytes"] for value in resource_records)
    )
    total_profiled_tree_uss = int(
        sum(value["tree_uss_bytes"] for value in resource_records)
    )
    total_profiled_tree_pss_anon = int(
        sum(value["tree_pss_anon_bytes"] for value in resource_records)
    )
    total_profiled_tree_pss_file = int(
        sum(value["tree_pss_file_bytes"] for value in resource_records)
    )
    total_profiled_tree_pss_shmem = int(
        sum(value["tree_pss_shmem_bytes"] for value in resource_records)
    )
    minimum_host_available = int(
        min(value["host_mem_available_bytes"] for value in resource_records)
    )
    minimum_cgroup_headroom = int(
        min(
            value["cgroup_v2"]["effective_headroom_bytes"] for value in resource_records
        )
    )
    maximum_cgroup_swap = int(
        max(
            value["cgroup_v2"]["maximum_swap_current_bytes"]
            for value in resource_records
        )
    )
    cgroup_events_zero = all(
        value["cgroup_v2"]["events_local_deltas_zero"] for value in resource_records
    )
    processes = [
        process for value in resource_records for process in value["processes"]
    ]
    process_pids = [int(value["pid"]) for value in processes]
    smaps_invariants_safe = all(
        int(value["uss_bytes"]) <= int(value["pss_bytes"]) + page_size
        and int(value["pss_bytes"]) <= int(value["rss_bytes"]) + page_size
        and abs(
            int(value["pss_bytes"])
            - int(value["pss_anon_bytes"])
            - int(value["pss_file_bytes"])
            - int(value["pss_shmem_bytes"])
        )
        <= page_size
        for value in processes
    )
    minimum_ratio = float(profile["minimum_host_available_to_profiled_tree_pss_ratio"])
    absolute_headroom = int(profile["minimum_host_available_bytes"])
    local_resource_safe = int(
        len(resource_records) == world
        and len(process_pids) == len(set(process_pids))
        and all(
            value["direct_worker_processes"] == expected_direct_workers
            and value["maximum_process_vma_count"]
            <= float(profile["maximum_process_vma_fraction"])
            * int(environment["host_vm_max_map_count"])
            and value["maximum_process_fd_count"]
            <= float(profile["maximum_process_fd_fraction"])
            * int(environment["nofile_soft_limit"])
            for value in resource_records
        )
        and smaps_invariants_safe
        and cgroup_events_zero
        and maximum_cgroup_swap == 0
        and minimum_host_available >= absolute_headroom
        and minimum_host_available >= minimum_ratio * total_profiled_tree_pss
        and minimum_cgroup_headroom >= absolute_headroom
        and minimum_cgroup_headroom >= minimum_ratio * total_profiled_tree_pss
    )
    resource_safe_tensor = torch.tensor(local_resource_safe, device=device)
    dist.all_reduce(resource_safe_tensor, op=dist.ReduceOp.MIN)
    if rank == 0:
        throughput = float(rows_tensor.item() / elapsed_tensor.item())
        logical_steps_per_second = measured / float(elapsed_tensor.item())
        validation_seconds = float(validation_elapsed_tensor.item())
        validation_interval = int(training["validation_interval_logical_signal_steps"])
        formal_validation_runs = total_steps // validation_interval + int(
            total_steps % validation_interval != 0
        )
        train_seconds = len(sampler.cells) / logical_steps_per_second
        validation_seconds_total = validation_seconds * formal_validation_runs
        resource_safe = bool(int(resource_safe_tensor.item()))
        manifest = {
            "schema_version": "cross_sectional_alpha_v5_runtime_profile_v1",
            "experiment_id": config["experiment_id"],
            "decision": "PASS_V5_8GPU_BF16_RUNTIME_PROFILE"
            if int(exact_tensor.item()) and fresh_resume_exact and resource_safe
            else "FAIL_V5_RUNTIME_RESOURCE_OR_EXACT_RESUME",
            "config_sha256": config_sha,
            "implementation_code_identity_sha256": implementation_digest,
            "world_size": world,
            "precision": "BF16",
            "workers_per_rank": workers,
            "persistent_loader_pools_per_rank": 2,
            "total_worker_processes": expected_direct_workers * world,
            "logical_update": training["logical_update"],
            "consumed_signal_clock": training["consumed_signal_clock"],
            "supervised_update_clock": training["supervised_update_clock"],
            "warmup_logical_signals": warmup,
            "measured_logical_signals": measured,
            "minimum_train_batches_per_worker_before_measurement": minimum_batches,
            "global_rows_per_second": throughput,
            "logical_signal_steps_per_second": logical_steps_per_second,
            "formal_logical_signals_per_epoch": len(sampler.cells),
            "formal_supervised_updates_per_epoch": supervised_steps_per_epoch,
            "formal_zero_supervision_signals_per_epoch": zero_signals_per_epoch,
            "estimated_train_epoch_seconds_before_validation": train_seconds,
            "full_fixed_january_validation_profiled": True,
            "full_fixed_january_population_rows": len(raw_valid),
            "full_fixed_january_validation_seconds": validation_seconds,
            "full_fixed_january_validation_loss": validation_loss_profile,
            "full_fixed_january_selection_metrics": validation_selection_profile,
            "formal_full_fixed_january_validation_runs": formal_validation_runs,
            "estimated_validation_seconds_total": validation_seconds_total,
            "estimated_train_plus_validation_seconds_before_transfer": train_seconds
            + validation_seconds_total,
            "eta_excludes_final_transfer_and_artifact_serialization": True,
            "peak_memory_bytes_per_gpu_max": int(peak_tensor.item()),
            "checkpoint_resume_exact": bool(
                int(exact_tensor.item()) and fresh_resume_exact
            ),
            "same_process_rewind_exact": bool(int(exact_tensor.item())),
            "same_process_reducer_priming_applied": False,
            "same_process_reducer_state_preserved": True,
            "fresh_process_checkpoint_resume_exact": fresh_resume_exact,
            "fresh_process_independently_verified": True,
            "fresh_process_resume_probe_manifest_sha256": sha256_file(fresh_path),
            "resume_probe_zero_signal": zero_signal_a,
            "resume_probe_following_supervised_signal": signal_a,
            "resume_probe_checkpoint_consumed_signal_count": checkpoint[
                "consumed_signal_count"
            ],
            "resume_probe_checkpoint_supervised_update_step": checkpoint[
                "supervised_update_step"
            ],
            "resume_probe_checkpoint_sha256": sha256_file(checkpoint_path),
            "train_reference_sha256": raw.reference_sha256,
            "environment": environment,
            "deterministic_execution": deterministic_execution,
            "distributed_execution": training["distributed_execution"],
            "steady_state_process_resources_by_rank": resource_records,
            "expected_direct_worker_processes_per_rank": expected_direct_workers,
            "smaps_page_size_bytes": page_size,
            "total_profiled_process_tree_rss_bytes": total_profiled_tree_rss,
            "total_profiled_process_tree_pss_bytes": total_profiled_tree_pss,
            "total_profiled_process_tree_uss_bytes": total_profiled_tree_uss,
            "total_profiled_process_tree_pss_anon_bytes": (
                total_profiled_tree_pss_anon
            ),
            "total_profiled_process_tree_pss_file_bytes": (
                total_profiled_tree_pss_file
            ),
            "total_profiled_process_tree_pss_shmem_bytes": (
                total_profiled_tree_pss_shmem
            ),
            "minimum_observed_host_available_bytes": minimum_host_available,
            "minimum_observed_effective_cgroup_headroom_bytes": (
                minimum_cgroup_headroom
            ),
            "maximum_observed_cgroup_swap_current_bytes": maximum_cgroup_swap,
            "cgroup_memory_event_deltas_zero": cgroup_events_zero,
            "smaps_uss_pss_rss_invariants_safe": smaps_invariants_safe,
            "maximum_process_vma_fraction": profile["maximum_process_vma_fraction"],
            "maximum_process_fd_fraction": profile["maximum_process_fd_fraction"],
            "minimum_host_available_bytes": profile["minimum_host_available_bytes"],
            "minimum_host_available_to_profiled_tree_pss_ratio": profile[
                "minimum_host_available_to_profiled_tree_pss_ratio"
            ],
            "steady_state_host_resource_safe": resource_safe,
            "estimated_vm_map_headroom_safe": bool(
                environment["estimated_vm_map_margin_per_worker"] > 0
            ),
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
