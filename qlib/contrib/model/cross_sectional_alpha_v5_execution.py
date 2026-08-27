"""Formal execution helpers for the infrastructure-clean 120-minute V5 run.

The module is deliberately experiment-specific and fail closed. It binds the
source-semantics-v2 V5 dataset to the self-contained V5 Tiny PatchTST while
keeping future outcome availability as a supervision mask only. No function in
this module reads a period beginning on or after 2026-04-01.

Reading map:

1. deterministic runtime, atomic artifacts and identity evidence;
2. frozen formal-config and upstream-audit validation;
3. DDP construction, exact resume and optimizer/scheduler construction;
4. full-signal DataLoaders, supervision and distributed prediction gathering;
5. fixed-Valid evaluation, checkpoint selection, plots and terminal verification.

The actual training loop remains in the experiment ``examples/.../train.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import resource
import sys
import tempfile
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    BootstrapSpec,
    cross_sectional_metrics,
    select_checkpoint,
)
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
from qlib.contrib.model.cross_sectional_alpha_v5_backbone import (
    HierarchicalTinyPatchTST,
)
from qlib.contrib.model.cross_sectional_alpha_v5 import (
    SignalLossConfig,
    distributed_full_signal_loss,
    fixed_global_pair_universe,
    stable_row_identity,
)

EXPERIMENT_ID = "cross_sectional_alpha_v5_infra_clean_120m"
FORMAL_CONFIG_SCHEMA = "cross_sectional_alpha_v5_infra_clean_120m_config_v1"
UNREAD_CUTOFF = "2026-04-01"
DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
MODEL_INPUTS = (
    "values",
    "available",
    "missing",
    "padding",
    "minute_index",
    "session_index",
    "slow_values",
    "slow_available",
    "industry_id",
)
IMPLEMENTATION_PATHS = {
    "sampler": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/sampler.py",
    "model": "qlib/contrib/model/cross_sectional_alpha_v5.py",
    "backbone": "qlib/contrib/model/cross_sectional_alpha_v5_backbone.py",
    "execution": "qlib/contrib/model/cross_sectional_alpha_v5_execution.py",
    "evaluation": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/evaluation.py",
    "verifier": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean/verifier.py",
    "dataset": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/dataset.py",
    "provider": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/provider.py",
    "materialization_implementation": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/materialization.py",
    "population_implementation": "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/population.py",
    "preflight_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/run_preflight.py",
    "sanity_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/run_sanity.py",
    "runtime_profile_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/profile_runtime.py",
    "fresh_resume_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/fresh_resume_probe.py",
    "baseline_model": "qlib/contrib/model/cross_sectional_alpha_v5_baseline.py",
    "baseline_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/evaluate_baselines.py",
    "training_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/train.py",
    "verification_runner": "examples/cross_sectional_alpha_v5_infra_clean_120m/verify.py",
}


class V5ExecutionError(RuntimeError):
    """Raised when a formal V5 execution identity or boundary drifts."""


# ---------------------------------------------------------------------------
# 1. Deterministic runtime, atomic artifacts and identity evidence
# ---------------------------------------------------------------------------


def bitwise_deterministic_policy() -> dict[str, bool | str]:
    """Return a fresh copy of the immutable CUDA/resume execution policy."""

    return {
        "cublas_workspace_config": DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
        "torch_deterministic_algorithms": True,
        "torch_deterministic_warn_only": False,
        "cudnn_benchmark": False,
        "bitwise_exact_resume": True,
    }


def enable_bitwise_deterministic_execution(
    config: Mapping[str, Any],
) -> dict[str, bool | str]:
    """Enable and attest the frozen bitwise-resume CUDA execution policy.

    The launch environment must set ``CUBLAS_WORKSPACE_CONFIG`` before the
    Python process imports torch.  This helper is intentionally a second
    fail-closed check:
    it binds that pre-import bootstrap to the formal config, enables PyTorch's
    deterministic algorithm guard before NCCL/CUDA initialization, and returns
    evidence suitable for the runtime and training manifests.
    """

    training = config.get("training")
    if not isinstance(training, Mapping):
        raise V5ExecutionError("deterministic training contract is absent")
    expected = bitwise_deterministic_policy()
    if any(training.get(name) != value for name, value in expected.items()):
        raise V5ExecutionError("bitwise deterministic training contract drift")
    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        != DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG
    ):
        raise V5ExecutionError(
            "CUBLAS_WORKSPACE_CONFIG was not fixed before torch import"
        )

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    evidence: dict[str, bool | str] = {
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "torch_deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "torch_deterministic_warn_only": bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "bitwise_exact_resume": bool(training["bitwise_exact_resume"]),
    }
    if evidence != expected:
        raise V5ExecutionError("bitwise deterministic runtime activation failed")
    return evidence


def atomic_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial-{os.getpid()}"
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def atomic_torch(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    torch.save(value, temporary)
    os.replace(temporary, path)


def exact_tree_equal(left: Any, right: Any) -> bool:
    """Compare checkpoint state trees without tolerances or device assumptions."""

    if isinstance(left, torch.Tensor):
        return (
            isinstance(right, torch.Tensor)
            and left.dtype == right.dtype
            and tuple(left.shape) == tuple(right.shape)
            and torch.equal(left.detach().cpu(), right.detach().cpu())
        )
    if isinstance(left, np.ndarray):
        return (
            isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and tuple(left.shape) == tuple(right.shape)
            and left.tobytes(order="C") == right.tobytes(order="C")
        )
    if isinstance(left, np.generic):
        return isinstance(right, type(left)) and left.tobytes() == right.tobytes()
    if isinstance(left, Mapping):
        return (
            isinstance(right, Mapping)
            and list(left.keys()) == list(right.keys())
            and all(exact_tree_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(exact_tree_equal(a, b) for a, b in zip(left, right, strict=True))
        )
    return type(left) is type(right) and left == right


def artifact_file_identities(
    directory: Path, *, excluded: Sequence[str] = ("manifest.json",)
) -> list[dict[str, Any]]:
    """Hash every supporting artifact under a terminal gate directory."""

    directory = Path(directory).resolve()
    excluded_names = {str(value) for value in excluded}
    return [
        {
            "path": path.relative_to(directory).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and path.relative_to(directory).as_posix() not in excluded_names
    ]


def seed_process(
    seed: int, rank: int = 0, *, identical_model_seed: bool = False
) -> None:
    value = int(seed) if identical_model_seed else int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value % (2**32))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(value)


def _assert_file_identity(root: Path, item: Mapping[str, Any], name: str) -> Path:
    if not {"path", "sha256"}.issubset(item):
        raise V5ExecutionError(f"missing immutable identity: {name}")
    path = (root / str(item["path"])).resolve()
    if not path.is_file() or sha256_file(path) != str(item["sha256"]):
        raise V5ExecutionError(f"immutable input byte drift: {name}")
    return path


def implementation_code_identity(
    config: Mapping[str, Any], root: Path, *, verify: bool = True
) -> tuple[dict[str, dict[str, str]], str]:
    mapping = config.get("implementation_code_sha256")
    if not isinstance(mapping, Mapping) or set(mapping) != set(IMPLEMENTATION_PATHS):
        raise V5ExecutionError("formal implementation code label set drift")
    normalized: dict[str, dict[str, str]] = {}
    for label, expected_path in IMPLEMENTATION_PATHS.items():
        item = mapping[label]
        if not isinstance(item, Mapping) or set(item) != {"path", "sha256"}:
            raise V5ExecutionError(f"implementation code identity drift: {label}")
        if item["path"] != expected_path:
            raise V5ExecutionError(f"implementation code path drift: {label}")
        resolved = (Path(root) / expected_path).resolve()
        if not resolved.is_relative_to(Path(root).resolve()):
            raise V5ExecutionError(f"implementation code escaped project root: {label}")
        if verify and (
            not resolved.is_file() or sha256_file(resolved) != str(item["sha256"])
        ):
            raise V5ExecutionError(f"implementation code byte drift: {label}")
        normalized[label] = {
            "path": expected_path,
            "sha256": str(item["sha256"]),
        }
    digest = hashlib.sha256(canonical_json(normalized)).hexdigest()
    return normalized, digest


def close_v5_array_cache(raw: V5RawDataset) -> dict[str, int]:
    """Close a completed phase's provider memmaps without changing data bytes.

    One cached symbol owns 46 independent memmaps.  The formal 1024-symbol
    cache is safe in isolation, but retaining caches from multiple periods (or
    inheriting a parent Train cache into forked Valid workers) exceeds the
    host's per-process ``vm.max_map_count`` despite ample physical memory.
    Validate the private cache shape before releasing it so this infrastructure
    remediation remains fail closed and cannot silently mask dataset drift.
    """

    cache = getattr(raw, "_cache", None)
    if not isinstance(cache, OrderedDict):
        raise V5ExecutionError("V5 raw dataset mmap cache identity drift")
    records: list[tuple[dict[str, np.memmap], list[Any]]] = []
    for arrays in cache.values():
        if not isinstance(arrays, dict) or len(arrays) != 46:
            raise V5ExecutionError("V5 cached provider field geometry drift")
        mappings: list[Any] = []
        for array in arrays.values():
            mapping = getattr(array, "_mmap", None)
            if not isinstance(array, np.memmap) or mapping is None or mapping.closed:
                raise V5ExecutionError("V5 cached provider mmap state drift")
            mappings.append(mapping)
        records.append((arrays, mappings))
    symbols = len(records)
    while cache:
        cache.popitem(last=False)
    for _, mappings in records:
        for mapping in mappings:
            mapping.close()
    return {"symbols_closed": symbols, "memmaps_closed": symbols * 46}


def runtime_environment_evidence(
    *,
    cache_capacity: int,
    workers_per_rank: int,
    world_size: int,
    loader_pools_per_rank: int,
) -> dict[str, Any]:
    if loader_pools_per_rank < 1:
        raise V5ExecutionError("runtime loader-pool count must be positive")
    vm_path = Path("/proc/sys/vm/max_map_count")
    vm_max = int(vm_path.read_text(encoding="utf-8").strip())
    arrays_per_symbol = 46
    maps_per_worker = int(cache_capacity) * arrays_per_symbol
    soft_fd, hard_fd = resource.getrlimit(resource.RLIMIT_NOFILE)
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "gpu_models": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
        "world_size": int(world_size),
        "workers_per_rank_per_loader": int(workers_per_rank),
        "persistent_loader_pools_per_rank": int(loader_pools_per_rank),
        "total_worker_processes": int(world_size)
        * int(workers_per_rank)
        * int(loader_pools_per_rank),
        "provider_symbol_cache_capacity": int(cache_capacity),
        "provider_arrays_per_cached_symbol": arrays_per_symbol,
        "estimated_vm_maps_per_worker": maps_per_worker,
        "host_vm_max_map_count": vm_max,
        "estimated_vm_map_margin_per_worker": vm_max - maps_per_worker,
        "estimated_vm_map_fraction_per_worker": maps_per_worker / vm_max,
        "nofile_soft_limit": int(soft_fd),
        "nofile_hard_limit": int(hard_fd),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "torch_deterministic_warn_only": bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


# ---------------------------------------------------------------------------
# 2. Frozen formal config and upstream audit validation
# ---------------------------------------------------------------------------


def load_formal_config(
    path: Path,
    *,
    verify_data_inputs: bool = True,
    verify_implementation: bool = True,
) -> dict[str, Any]:
    """Load the exact V5 contract and reject widened time or execution authority."""

    path = Path(path).resolve()
    value = json.loads(path.read_text(encoding="utf-8"))
    expected_authority = {
        "preflight": True,
        "same_population_baselines": True,
        "sanity": True,
        "runtime_profile": True,
        "fresh_resume_probe": True,
        "single_120m_training": True,
        "february_march_frozen_transfer": True,
        "multi_horizon": False,
        "april_or_later_read": False,
        "refit_strategy_backtest_trading_remote_push": False,
    }
    if (
        value.get("schema_version") != FORMAL_CONFIG_SCHEMA
        or value.get("experiment_id") != EXPERIMENT_ID
        or value.get("time_protocol", {}).get("april_or_later_read") is not False
        or value.get("evaluation", {}).get("unread_cutoff") != UNREAD_CUTOFF
        or value.get("authority") != expected_authority
    ):
        raise V5ExecutionError("formal V5 identity or terminal boundary drift")
    root = Path(value.get("roots", {}).get("project_root", "")).resolve()
    if root != path.parents[2]:
        raise V5ExecutionError("formal V5 project root drift")
    if verify_implementation:
        if value.get("contract_state") != "FROZEN_FOR_EXECUTION":
            raise V5ExecutionError("formal V5 implementation identity remains unfrozen")
        implementation_code_identity(value, root, verify=True)
    expected_periods = {
        "train": ("2025-07-01", "2026-01-05"),
        "select_valid": ("2026-01-05", "2026-02-02"),
        "february": ("2026-02-02", "2026-03-02"),
        "march": ("2026-03-02", "2026-04-01"),
    }
    actual = value["time_protocol"]
    periods = {
        "train": tuple(actual["train"]),
        "select_valid": tuple(actual["select_valid"]),
        **{
            name: tuple(bounds) for name, bounds in actual["development_stress"].items()
        },
    }
    if periods != expected_periods or any(
        end > UNREAD_CUTOFF for _, end in periods.values()
    ):
        raise V5ExecutionError("formal V5 time protocol drift")
    model = value.get("model", {})
    expected_model = {
        "identity": "V5_HierarchicalTinyPatchTST_dynamic12_slow5_industry",
        "lookback": 480,
        "patch_length": 30,
        "patch_stride": 15,
        "d_model": 64,
        "encoder_layers": 2,
        "attention_heads": 4,
        "dropout": 0.1,
        "outputs": ["industry_component", "stock_residual"],
        "final_score": "sum_of_two_outputs",
        "v3_feature_or_model_reuse": False,
    }
    if model != expected_model:
        raise V5ExecutionError("V5 must use the exact frozen V5 core topology")
    expected_target = {
        "horizon_minutes": 120,
        "research_outcome": "source_semantics_v2_VWAP1_price_return",
        "final_estimand": "stock_price_return_minus_same_signal_observed_pool_median",
        "industry_component": "same_signal_observed_industry_median_minus_observed_pool_median",
        "stock_residual": "stock_price_return_minus_same_signal_observed_industry_median",
        "component_sum_exact": True,
        "execution_aware_net_return_claimed": False,
        "limit_locked_with_observable_entry_and_exit_vwap_included": True,
        "missing_suspended_or_action_crossing_supervision_excluded": True,
        "execution_state_is_diagnostic_not_tradability_claim": True,
        "research_price_return_not_executable_or_net": True,
        "target_clipping": False,
    }
    if value.get("target") != expected_target:
        raise V5ExecutionError("formal V5 target/outcome contract drift")
    training = value.get("training", {})
    if (
        int(training.get("world_size", -1)) != 8
        or training.get("precision") != "BF16"
        or int(training.get("validation_interval_logical_signal_steps", -1)) != 250
        or int(training.get("provider_symbol_cache_capacity", -1)) != 1024
        or training.get("logical_update") != "one_complete_supervised_signal_time"
        or training.get("consumed_signal_clock")
        != "every_complete_full_PIT_signal_forward"
        or training.get("supervised_update_clock")
        != "only_signals_with_at_least_one_observed_target"
        or training.get("zero_supervision_forward")
        != "eval_mode_no_grad_full_population_finite_check_no_optimizer_no_scheduler"
        or training.get("all_signal_population_rows_forwarded") is not True
        or training.get("point_and_pair_supervision_observed_only") is not True
        or training.get("save_best_and_latest_exact_resume") is not True
        or training.get("cublas_workspace_config")
        != DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG
        or training.get("torch_deterministic_algorithms") is not True
        or training.get("torch_deterministic_warn_only") is not False
        or training.get("cudnn_benchmark") is not False
        or training.get("bitwise_exact_resume") is not True
    ):
        raise V5ExecutionError("formal V5 training topology drift")
    distributed_execution = training.get("distributed_execution")
    if distributed_execution != {
        "ddp": {
            "broadcast_buffers": True,
            "find_unused_parameters": False,
            "gradient_as_bucket_view": False,
            "static_graph": False,
            "bucket_cap_mb": 25,
            "init_sync": True,
        },
        "fresh_resume_reducer_priming": {
            "enabled": True,
            "applicable_only_to": [
                "fresh_probe_replay",
                "formal_training_resume",
            ],
            "forbidden_for": [
                "fresh_probe_reference",
                "formal_training_fresh_start",
                "runtime_profile_same_process_rewind",
            ],
            "forward_backward_passes": 2,
            "synthetic_rows_per_rank": 1,
            "lookback": 480,
            "dynamic_channels": 12,
            "slow_channels": 5,
            "precision": "BF16",
            "train_mode": True,
            "synthetic_input_identity": (
                "zero_values_available_true_missing_false_padding_false_"
                "indices_zero_industry_zero"
            ),
            "synthetic_backward_objective": "sum_all_two_head_outputs_fp32",
            "optimizer_steps": 0,
            "scheduler_steps": 0,
            "sampler_advances": 0,
            "consumed_signal_clock_advances": 0,
            "supervised_update_clock_advances": 0,
            "clear_grad_set_to_none": True,
            "restore_checkpoint_and_rank_rng_after_priming": True,
            "post_restore_full_checkpoint_tree_exact": True,
            "require_rebuilt_buckets": True,
            "require_model_state_unchanged": True,
            "require_optimizer_state_empty": True,
            "require_all_gradients_none": True,
        },
        "optimizer": {"name": "AdamW", "foreach": False, "fused": False},
        "gradient_clip_foreach": False,
        "resumable_checkpoint_requires_mature_reducer": True,
    }:
        raise V5ExecutionError("formal V5 distributed execution contract drift")
    priming = distributed_execution["fresh_resume_reducer_priming"]
    if (
        int(priming["lookback"]) != int(model["lookback"])
        or int(priming["dynamic_channels"])
        != len(value.get("features", {}).get("dynamic_order", ()))
        or int(priming["slow_channels"])
        != len(value.get("features", {}).get("slow_numeric_order", ()))
    ):
        raise V5ExecutionError("fresh reducer priming/model geometry drift")
    selection = training.get("selection", {})
    if selection != {
        "primary_field": "valid_top20_minus_middle",
        "rank_ic_constraint_field": "valid_daily_rank_ic",
        "minimum_rank_ic": 0.0,
        "constraint_operator": "gt",
        "top10_tiebreak_field": "valid_top10_minus_middle",
        "step_field": "supervised_update_step",
        "fallback_when_no_checkpoint_satisfies_rank_ic": False,
    }:
        raise V5ExecutionError("formal V5 selector drift")
    ridge = value.get("baselines", {}).get("ridge", {})
    if ridge != {
        "identity": "same_full_PIT_population_streaming_endpoint_Ridge",
        "fit_population": "Train_observed_price_targets_only",
        "prediction_population": "all_mature_PIT_rows",
        "alpha_objective": "mean_squared_error_plus_alpha_l2_no_intercept_penalty",
        "alpha_grid_mean_objective": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
        "streaming_chunk_rows": 32768,
        "selection_period": "January_only",
        "selection": "same_Top20_primary_RankIC_constraint_Top10_earlier_tiebreak",
        "no_positive_rank_ic_fallback": {
            "enabled": True,
            "primary_field": "valid_top20_minus_middle",
            "top10_tiebreak_field": "valid_top10_minus_middle",
            "final_tiebreak": "smaller_alpha",
            "role": "baseline_identity_only_not_candidate_or_upstream_performance_gate",
        },
    }:
        raise V5ExecutionError("formal Ridge comparator contract drift")
    runtime_profile = value.get("runtime_profile", {})
    if runtime_profile != {
        "required_world_size": 8,
        "required_precision": "BF16",
        "minimum_workers_per_rank": 2,
        "warmup_logical_signals": 128,
        "measured_logical_signals": 32,
        "minimum_train_batches_per_worker_before_measurement": 16,
        "profile_one_full_fixed_january_validation": True,
        "require_train_and_validation_worker_pools_alive": True,
        "maximum_process_vma_fraction": 0.85,
        "maximum_process_fd_fraction": 0.80,
        "minimum_host_available_bytes": 68_719_476_736,
        "minimum_host_available_to_profiled_tree_pss_ratio": 2.0,
        "exact_resume_probe_next_signals": 2,
        "exact_resume_probe_sequence": ["zero_supervision", "supervised"],
        "fresh_process_resume_probe": {
            "path": (
                "artifacts/cross_sectional_alpha_v5_infra_clean_120m/"
                "run_v1/fresh_resume_probe_v2/manifest.json"
            ),
            "decision": "PASS_V5_FRESH_PROCESS_EXACT_RESUME_PROBE",
        },
    }:
        raise V5ExecutionError("formal runtime-profile contract drift")
    SignalLossConfig.from_mapping(value["loss"])
    if verify_data_inputs:
        if value.get("contract_state") != "FROZEN_FOR_EXECUTION":
            raise V5ExecutionError("formal V5 data identities remain unfrozen")
        identities = value.get("immutable_data_inputs", {})
        materialization = _assert_file_identity(
            root, identities["materialization_config"], "materialization config"
        )
        _assert_file_identity(
            root, identities["materialization_manifest"], "materialization manifest"
        )
        _assert_file_identity(
            root, identities["preparation_manifest"], "preparation manifest"
        )
        _assert_file_identity(root, identities["train_scalers"], "Train scalers")
        # The dataset independently resolves and verifies this same pin.
        if (
            materialization
            != (root / identities["materialization_config"]["path"]).resolve()
        ):
            raise V5ExecutionError("materialization config resolution drift")
    return value


def validate_outcome_audit(
    root: Path,
    audit_spec: Mapping[str, Any],
    *,
    materialization_config: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Validate the no-training audit's bytes and nested execution boundaries."""

    if not {"path", "sha256", "decision"}.issubset(audit_spec):
        raise V5ExecutionError("outcome audit identity is incomplete")
    upstream = materialization_config.get("inputs", {}).get(
        "outcome_population_audit_manifest", {}
    )
    if (
        upstream.get("path") != audit_spec["path"]
        or upstream.get("sha256") != audit_spec["sha256"]
    ):
        raise V5ExecutionError("outcome audit/materialization identity drift")
    path = (Path(root) / str(audit_spec["path"])).resolve()
    if not path.is_file() or sha256_file(path) != str(audit_spec["sha256"]):
        raise V5ExecutionError("outcome audit manifest byte drift")
    audit = json.loads(path.read_text(encoding="utf-8"))
    execution = audit.get("execution")
    scope = audit.get("scope")
    if not isinstance(execution, Mapping) or not isinstance(scope, Mapping):
        raise V5ExecutionError("outcome audit nested boundary schema is missing")
    if (
        audit.get("schema_version")
        != "cross_sectional_alpha_v5_outcome_population_audit_manifest_v1"
        or audit.get("experiment_id") != EXPERIMENT_ID
        or audit.get("decision") != audit_spec["decision"]
        or scope.get("end_exclusive") != UNREAD_CUTOFF
        or scope.get("april_or_later_read") is not False
        or execution.get("model_training") is not False
        or execution.get("checkpoint_selection") is not False
        or execution.get("feature_or_sequence_materialization") is not False
        or execution.get("april_or_later_read") is not False
        or execution.get("strategy_backtest_trading") is not False
        or execution.get("remote_push") is not False
    ):
        raise V5ExecutionError("V5 no-training outcome audit gate failed")
    return path, audit


# ---------------------------------------------------------------------------
# 3. DDP construction, exact resume and optimizer/scheduler
# ---------------------------------------------------------------------------


def segment_bounds(config: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    protocol = config["time_protocol"]
    return {
        "train": tuple(protocol["train"]),
        "select_valid": tuple(protocol["select_valid"]),
        **{
            name: tuple(value) for name, value in protocol["development_stress"].items()
        },
    }


def model_inputs(
    batch: Mapping[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {name: batch[name].to(device, non_blocking=True) for name in MODEL_INPUTS}


def make_formal_ddp(
    network: nn.Module,
    config: Mapping[str, Any],
    *,
    local_rank: int,
) -> DistributedDataParallel:
    """Construct the one accepted DDP topology for profile, probe and training."""

    spec = config["training"]["distributed_execution"]["ddp"]
    return DistributedDataParallel(
        network,
        device_ids=[int(local_rank)],
        broadcast_buffers=bool(spec["broadcast_buffers"]),
        find_unused_parameters=bool(spec["find_unused_parameters"]),
        gradient_as_bucket_view=bool(spec["gradient_as_bucket_view"]),
        static_graph=bool(spec["static_graph"]),
        bucket_cap_mb=int(spec["bucket_cap_mb"]),
        init_sync=bool(spec["init_sync"]),
    )


def prime_fresh_ddp_reducer_before_restore(
    model: DistributedDataParallel,
    optimizer: torch.optim.Optimizer,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Mature a newly constructed DDP reducer before restoring committed state.

    PyTorch rebuilds reducer buckets after observing the first real backward.
    That runtime state is not part of a checkpoint.  A fresh process therefore
    performs two synthetic BF16 forward/backward passes without an optimizer
    step, clears gradients, and only then restores model/optimizer/RNG state.
    The operation is execution-only and must never advance either data clock.
    """

    spec = config["training"]["distributed_execution"][
        "fresh_resume_reducer_priming"
    ]
    if (
        not isinstance(model, DistributedDataParallel)
        or spec.get("enabled") is not True
        or int(spec.get("forward_backward_passes", -1)) != 2
        or int(spec.get("optimizer_steps", -1)) != 0
        or spec.get("precision") != "BF16"
        or spec.get("train_mode") is not True
        or spec.get("synthetic_backward_objective")
        != "sum_all_two_head_outputs_fp32"
        or spec.get("clear_grad_set_to_none") is not True
        or spec.get("restore_checkpoint_and_rank_rng_after_priming") is not True
    ):
        raise V5ExecutionError("fresh DDP reducer priming contract drift")
    if optimizer.state:
        raise V5ExecutionError("fresh reducer priming requires an empty optimizer")
    before_rebuilt = bool(getattr(model, "_has_rebuilt_buckets", False))
    if before_rebuilt:
        raise V5ExecutionError("fresh DDP reducer was already rebuilt before priming")
    device = next(model.parameters()).device
    if device.type != "cuda" or not dist.is_initialized():
        raise V5ExecutionError("fresh reducer priming requires initialized CUDA DDP")
    rows = int(spec["synthetic_rows_per_rank"])
    lookback = int(spec["lookback"])
    dynamic = int(spec["dynamic_channels"])
    slow = int(spec["slow_channels"])
    inputs = {
        "values": torch.zeros((rows, lookback, dynamic), device=device),
        "available": torch.ones(
            (rows, lookback, dynamic), dtype=torch.bool, device=device
        ),
        "missing": torch.zeros(
            (rows, lookback, dynamic), dtype=torch.bool, device=device
        ),
        "padding": torch.zeros((rows, lookback), dtype=torch.bool, device=device),
        "minute_index": torch.zeros(
            (rows, lookback), dtype=torch.long, device=device
        ),
        "session_index": torch.zeros(
            (rows, lookback), dtype=torch.long, device=device
        ),
        "slow_values": torch.zeros((rows, slow), device=device),
        "slow_available": torch.ones((rows, slow), dtype=torch.bool, device=device),
        "industry_id": torch.zeros(rows, dtype=torch.long, device=device),
    }
    parameter_before = {
        name: value.detach().clone() for name, value in model.module.state_dict().items()
    }
    was_training = model.training
    model.train()
    for _ in range(int(spec["forward_backward_passes"])):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**inputs)
            loss = output.float().sum()
        loss.backward()
    torch.cuda.synchronize(device)
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    model.train(was_training)
    after_rebuilt = bool(getattr(model, "_has_rebuilt_buckets", False))
    unchanged = all(
        torch.equal(value, model.module.state_dict()[name])
        for name, value in parameter_before.items()
    )
    gradients_cleared = all(value.grad is None for value in model.parameters())
    if (
        (spec.get("require_rebuilt_buckets") is True and not after_rebuilt)
        or (spec.get("require_model_state_unchanged") is True and not unchanged)
        or (spec.get("require_optimizer_state_empty") is True and optimizer.state)
        or (
            spec.get("require_all_gradients_none") is True
            and not gradients_cleared
        )
    ):
        raise V5ExecutionError("fresh DDP reducer priming failed closed")
    return {
        "applied": True,
        "forward_backward_passes": int(spec["forward_backward_passes"]),
        "synthetic_rows_per_rank": rows,
        "precision": str(spec["precision"]),
        "optimizer_steps": 0,
        "before_has_rebuilt_buckets": before_rebuilt,
        "after_has_rebuilt_buckets": after_rebuilt,
        "model_state_unchanged": unchanged,
        "optimizer_state_empty": not bool(optimizer.state),
        "all_gradients_none": gradients_cleared,
        "scheduler_steps": 0,
        "sampler_advances": 0,
        "consumed_signal_clock_advances": 0,
        "supervised_update_clock_advances": 0,
        "restore_required_after_priming": True,
    }


def require_mature_ddp_reducer(
    model: DistributedDataParallel,
    config: Mapping[str, Any],
    *,
    context: str,
) -> None:
    """Reject a resumable boundary whose DDP reducer has not rebuilt buckets."""

    required = config["training"]["distributed_execution"].get(
        "resumable_checkpoint_requires_mature_reducer"
    )
    if (
        required is not True
        or not isinstance(model, DistributedDataParallel)
        or not bool(getattr(model, "_has_rebuilt_buckets", False))
    ):
        raise V5ExecutionError(f"{context} requires a mature DDP reducer")


def build_v5_core_model(
    config: Mapping[str, Any], *, industry_vocab_size: int, dropout: float | None = None
) -> HierarchicalTinyPatchTST:
    configured = float(config["model"]["dropout"])
    return HierarchicalTinyPatchTST(
        industry_vocab_size=int(industry_vocab_size),
        dropout=configured if dropout is None else float(dropout),
    )


def make_optimizer_scheduler(
    model: nn.Module, config: Mapping[str, Any], *, total_steps: int
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    spec = config["training"]
    if total_steps <= 0:
        raise V5ExecutionError("total logical signal steps must be positive")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec["peak_learning_rate"]),
        weight_decay=float(spec["weight_decay"]),
        foreach=False,
        fused=False,
    )
    warmup = max(1, round(total_steps * float(spec["warmup_fraction"])))

    def multiplier(step: int) -> float:
        if step < warmup:
            return max(1e-8, (step + 1) / warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


# ---------------------------------------------------------------------------
# 4. Full-signal loaders, supervision and distributed prediction gathering
# ---------------------------------------------------------------------------


class RankPartition(Dataset[dict[str, torch.Tensor]]):
    """Deterministic disjoint evaluation shard; never filters future outcomes."""

    def __init__(self, base: Dataset[dict[str, torch.Tensor]], rank: int, world: int):
        if world <= 0 or not 0 <= rank < world:
            raise V5ExecutionError("invalid evaluation topology")
        self.base = base
        self.indices = np.arange(rank, len(base), world, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        return self.base[int(self.indices[int(item)])]


def make_train_loader(
    data: V5ScaledDataset,
    *,
    world_size: int,
    rank: int,
    seed: int,
    workers: int,
    prefetch_factor: int,
) -> tuple[FullSignalDistributedBatchSampler, DataLoader[dict[str, torch.Tensor]]]:
    sampler = FullSignalDistributedBatchSampler(
        data.raw.ends,
        world_size=world_size,
        rank=rank,
        seed=seed,
    )
    generator_seed = int(seed) + 10_000_019 * int(rank) + 0x51A1
    generator = torch.Generator().manual_seed(generator_seed)
    loader = DataLoader(
        data,
        batch_sampler=sampler,
        num_workers=int(workers),
        pin_memory=True,
        persistent_workers=bool(workers),
        prefetch_factor=int(prefetch_factor) if workers else None,
        generator=generator,
    )
    loader._v5_generator_seed = generator_seed
    return sampler, loader


def make_eval_loader(
    data: V5ScaledDataset,
    *,
    world_size: int,
    rank: int,
    batch_size: int,
    workers: int,
    prefetch_factor: int,
    seed: int,
) -> DataLoader[dict[str, torch.Tensor]]:
    generator_seed = int(seed) + 10_000_019 * int(rank) + 0xE7A1
    generator = torch.Generator().manual_seed(generator_seed)
    loader = DataLoader(
        RankPartition(data, rank, world_size),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(workers),
        pin_memory=True,
        persistent_workers=bool(workers),
        prefetch_factor=int(prefetch_factor) if workers else None,
        generator=generator,
    )
    loader._v5_generator_seed = generator_seed
    return loader


def reset_loader_generator(loader: DataLoader[Any]) -> None:
    """Reset the worker-seed stream without touching model/global RNG state."""

    seed = getattr(loader, "_v5_generator_seed", None)
    if seed is None or loader.generator is None:
        raise V5ExecutionError("V5 DataLoader generator identity is missing")
    loader.generator.manual_seed(int(seed))


def signal_loss(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    config: SignalLossConfig,
    calendar_size: int,
) -> Any:
    output = model(**model_inputs(batch, device)).float()
    industry, residual = output[:, 0], output[:, 1]
    calendar = batch["calendar_index"].to(device, non_blocking=True).long()
    symbols = batch["symbol_position"].to(device, non_blocking=True).long()
    row_id = stable_row_identity(symbols, calendar, calendar_size=calendar_size)
    return distributed_full_signal_loss(
        industry,
        residual,
        target=batch["target"].to(device, non_blocking=True).float(),
        industry_target=batch["industry_component_target"]
        .to(device, non_blocking=True)
        .float(),
        residual_target=batch["stock_residual_target"]
        .to(device, non_blocking=True)
        .float(),
        target_percentile=batch["target_percentile"]
        .to(device, non_blocking=True)
        .float(),
        outcome_observed=batch["target_observed"].to(device, non_blocking=True),
        signal_id=calendar,
        row_id=row_id,
        config=config,
    )


def global_target_observed_count(
    batch: Mapping[str, torch.Tensor], *, device: torch.device, group: Any = None
) -> int:
    count = torch.tensor(
        int(batch["target_observed"].sum().item()),
        dtype=torch.int64,
        device=device,
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(count, op=dist.ReduceOp.SUM, group=group)
    return int(count.item())


@torch.no_grad()
def forward_zero_supervision_signal(
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    group: Any = None,
) -> dict[str, int]:
    """Forward a globally unsupervised full PIT cell without changing RNG/state."""

    local_observed = torch.tensor(
        int(batch["target_observed"].sum().item()),
        dtype=torch.int64,
        device=device,
    )
    local_rows = torch.tensor(
        len(batch["target_observed"]), dtype=torch.int64, device=device
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(local_observed, op=dist.ReduceOp.SUM, group=group)
        dist.all_reduce(local_rows, op=dist.ReduceOp.SUM, group=group)
    if int(local_observed.item()) != 0:
        raise V5ExecutionError("zero-supervision forward received an observed target")
    was_training = model.training
    model.eval()
    try:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            output = model(**model_inputs(batch, device))
        finite = torch.tensor(
            int(bool(torch.isfinite(output).all())), dtype=torch.int64, device=device
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=group)
        if not int(finite.item()):
            raise V5ExecutionError(
                "zero-supervision full-population score is nonfinite"
            )
    finally:
        model.train(was_training)
    return {
        "global_population_rows": int(local_rows.item()),
        "global_observed_rows": 0,
    }


def _inverse_predictions(
    industry: np.ndarray, residual: np.ndarray, scalers: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = scalers["targets"]
    scale = float(target["common_iqr"])
    industry_raw = industry * scale + float(target["industry_component_center"])
    residual_raw = residual * scale + float(target["stock_residual_component_center"])
    final_raw = industry_raw + residual_raw
    return industry_raw, residual_raw, final_raw


def _save_rank_shard(path: Path, values: Mapping[str, list[np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        name: np.concatenate(parts) if parts else np.empty(0)
        for name, parts in values.items()
    }
    temporary = path.parent / f".{path.name}.partial-{os.getpid()}"
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


@torch.no_grad()
def gather_prediction_frame(
    model: nn.Module,
    loader: DataLoader[dict[str, torch.Tensor]],
    raw: V5RawDataset,
    scalers: Mapping[str, Any],
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    shard_root: Path,
    tag: str,
) -> pd.DataFrame | None:
    """Forward every PIT row and gather one exact identity frame on rank zero."""

    model.eval()
    reset_loader_generator(loader)
    names = (
        "calendar_index",
        "symbol_position",
        "industry_id",
        "prediction_scaled",
        "industry_prediction_scaled",
        "residual_prediction_scaled",
        "target_scaled",
        "industry_target_scaled",
        "residual_target_scaled",
        "target_percentile",
        "target_observed",
        "minute_slot",
        "turnover_t1",
        "market_cap_log",
    )
    parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for batch in loader:
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            output = model(**model_inputs(batch, device)).float()
        industry = output[:, 0]
        residual = output[:, 1]
        values = {
            "prediction_scaled": industry + residual,
            "industry_prediction_scaled": industry,
            "residual_prediction_scaled": residual,
        }
        for name, tensor in values.items():
            parts[name].append(tensor.detach().cpu().numpy().astype(np.float32))
        mapping = {
            "calendar_index": batch["calendar_index"],
            "symbol_position": batch["symbol_position"],
            "industry_id": batch["industry_id"],
            "target_scaled": batch["target"],
            "industry_target_scaled": batch["industry_component_target"],
            "residual_target_scaled": batch["stock_residual_target"],
            "target_percentile": batch["target_percentile"],
            "target_observed": batch["target_observed"],
            "minute_slot": batch["minute_index"][:, -1],
            "turnover_t1": batch["turnover_t1_raw"],
            "market_cap_log": batch["market_cap_log_raw"],
        }
        for name, tensor in mapping.items():
            parts[name].append(tensor.numpy())
    shard_dir = Path(shard_root) / ".shards" / str(tag)
    shard = shard_dir / f"rank_{rank}.npz"
    _save_rank_shard(shard, parts)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    frame: pd.DataFrame | None = None
    if rank == 0:
        gathered: dict[str, list[np.ndarray]] = {name: [] for name in names}
        for peer in range(world_size):
            peer_path = shard_dir / f"rank_{peer}.npz"
            with np.load(peer_path) as value:
                for name in names:
                    gathered[name].append(value[name])
        frame = pd.DataFrame(
            {name: np.concatenate(value) for name, value in gathered.items()}
        )
        frame.sort_values(
            ["calendar_index", "symbol_position"], kind="mergesort", inplace=True
        )
        frame.reset_index(drop=True, inplace=True)
        reference = raw.references.rename(columns={"signal_offset": "calendar_index"})
        reference = reference.sort_values(
            ["calendar_index", "symbol_position"], kind="mergesort"
        ).reset_index(drop=True)
        identities = ["calendar_index", "symbol_position"]
        if len(frame) != len(reference) or not frame[identities].equals(
            reference[identities]
        ):
            raise V5ExecutionError("gathered prediction/full PIT population drift")
        industry_raw, residual_raw, final_raw = _inverse_predictions(
            frame["industry_prediction_scaled"].to_numpy(dtype=np.float64),
            frame["residual_prediction_scaled"].to_numpy(dtype=np.float64),
            scalers,
        )
        observed = reference["target_observed"].to_numpy(dtype=bool)
        if not np.array_equal(observed, frame["target_observed"].to_numpy(dtype=bool)):
            raise V5ExecutionError("gathered outcome mask drift")
        frame["industry_prediction"] = industry_raw.astype(np.float32)
        frame["residual_prediction"] = residual_raw.astype(np.float32)
        frame["prediction"] = final_raw.astype(np.float32)
        frame["target"] = reference["target_pool_relative"].to_numpy(dtype=np.float32)
        frame["industry_target"] = reference["target_industry_component"].to_numpy(
            dtype=np.float32
        )
        frame["residual_target"] = reference["target_stock_residual"].to_numpy(
            dtype=np.float32
        )
        raw_target = reference["price_return"].to_numpy(dtype=np.float32).copy()
        raw_target[~observed] = np.nan
        frame["raw_target"] = raw_target
        if "raw_price_outcome_observed" not in reference:
            raise V5ExecutionError("reference lost raw audit price-observation mask")
        frame["raw_price_outcome_observed"] = reference[
            "raw_price_outcome_observed"
        ].to_numpy(dtype=bool)
        frame["target_observed"] = observed
        frame["price_outcome_observed"] = observed
        frame["signal_population_member"] = True
        frame["execution_state"] = reference["execution_state"].astype(str).to_numpy()
        frame["date"] = (
            raw.provider.calendar[frame["calendar_index"].to_numpy(dtype=np.int64)]
            .normalize()
            .strftime("%Y-%m-%d")
        )
        component_error = np.abs(
            frame["industry_prediction"].to_numpy(dtype=np.float64)
            + frame["residual_prediction"].to_numpy(dtype=np.float64)
            - frame["prediction"].to_numpy(dtype=np.float64)
        )
        if float(component_error.max(initial=0.0)) > 2e-7:
            raise V5ExecutionError("prediction component sum drift")
        for peer in range(world_size):
            (shard_dir / f"rank_{peer}.npz").unlink()
        shard_dir.rmdir()
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return frame


# ---------------------------------------------------------------------------
# 5. Fixed-Valid evaluation, selection, plots and terminal verification
# ---------------------------------------------------------------------------


def validation_losses(
    frame: pd.DataFrame, *, scalers: Mapping[str, Any], config: SignalLossConfig
) -> dict[str, float | int]:
    """Recompute the logical-signal objective from a complete gathered frame."""

    observed = frame["price_outcome_observed"].to_numpy(dtype=bool)
    if not observed.any():
        raise V5ExecutionError("validation has no observed price outcomes")
    rows: list[dict[str, float]] = []
    population_signals = 0
    zero_supervision_signals = 0
    for signal, value in frame.groupby("calendar_index", sort=False):
        population_signals += 1
        keep = value["price_outcome_observed"].to_numpy(dtype=bool)
        if not keep.any():
            zero_supervision_signals += 1
            continue
        final = value["prediction_scaled"].to_numpy(dtype=np.float64)[keep]
        industry = value["industry_prediction_scaled"].to_numpy(dtype=np.float64)[keep]
        residual = value["residual_prediction_scaled"].to_numpy(dtype=np.float64)[keep]
        target = value["target_scaled"].to_numpy(dtype=np.float64)[keep]
        industry_target = value["industry_target_scaled"].to_numpy(dtype=np.float64)[
            keep
        ]
        residual_target = value["residual_target_scaled"].to_numpy(dtype=np.float64)[
            keep
        ]

        def huber(error: np.ndarray) -> float:
            absolute = np.abs(error)
            delta = config.huber_delta
            return float(
                np.where(
                    absolute <= delta,
                    0.5 * np.square(error),
                    delta * (absolute - 0.5 * delta),
                ).mean()
            )

        row_ids = value["symbol_position"].to_numpy(dtype=np.int64)[keep] * (
            int(frame["calendar_index"].max()) + 1
        ) + int(signal)
        percentile = value["target_percentile"].to_numpy(dtype=np.float64)[keep]
        universe = fixed_global_pair_universe(
            row_ids,
            percentile,
            signal_id=int(signal),
            pairs_per_signal=config.pairs_per_signal,
            seed=config.pair_seed,
            minimum_rank_distance=config.minimum_rank_distance,
        )
        if universe.selected_pair_count:
            direction = np.sign(percentile[universe.left] - percentile[universe.right])
            margin = (
                direction
                * (final[universe.left] - final[universe.right])
                / config.pairwise_temperature
            )
            pairwise = float(np.logaddexp(0.0, -margin).mean())
        else:
            pairwise = 0.0
        final_huber = huber(final - target)
        industry_huber = huber(industry - industry_target)
        residual_huber = huber(residual - residual_target)
        total = (
            config.final_point_weight * final_huber
            + config.industry_point_weight * industry_huber
            + config.residual_point_weight * residual_huber
            + config.pairwise_weight * pairwise
        )
        rows.append(
            {
                "total": total,
                "final_huber": final_huber,
                "industry_huber": industry_huber,
                "residual_huber": residual_huber,
                "pairwise": pairwise,
            }
        )
    result = {
        name: float(np.mean([row[name] for row in rows]))
        for name in (
            "total",
            "final_huber",
            "industry_huber",
            "residual_huber",
            "pairwise",
        )
    }
    return result | {
        "logical_signals": len(rows),
        "population_logical_signals": population_signals,
        "supervised_logical_signals": len(rows),
        "zero_supervision_logical_signals": zero_supervision_signals,
        "population_rows": len(frame),
        "observed_rows": int(observed.sum()),
    }


def selection_metrics(
    frame: pd.DataFrame, *, bootstrap: BootstrapSpec
) -> tuple[dict[str, float | int | None], pd.DataFrame, pd.DataFrame]:
    summary, signal, daily = cross_sectional_metrics(frame, bootstrap=bootstrap)
    return summary, signal, daily


def choose_best(
    history: Sequence[Mapping[str, Any]], selection: Mapping[str, Any]
) -> tuple[Mapping[str, Any], tuple[float, float, float]]:
    selectable = [row for row in history if row.get("selectable") is True]
    return select_checkpoint(selectable, selection)


def plot_training_curves(
    history: Sequence[Mapping[str, Any]],
    *,
    best_step: int | None,
    artifact_root: Path,
    documentation_root: Path,
) -> dict[str, str]:
    """Write unsmoothed composite and component curves to both required roots."""

    records = [row for row in history if row.get("train_total") is not None]
    if not records:
        raise V5ExecutionError("loss curve contains no Train/Valid records")
    destinations = (Path(artifact_root), Path(documentation_root))
    for destination in destinations:
        destination.mkdir(parents=True, exist_ok=True)
    figures = (
        (
            "TRAIN_VALID_LOSS_CURVE.png",
            (("train_total", "Train total"), ("valid_total", "Valid total")),
            "V5 unsmoothed Train/Valid composite loss",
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
                ("train_pairwise", "Train pairwise"),
                ("valid_pairwise", "Valid pairwise"),
            ),
            "V5 unsmoothed component Train/Valid losses",
        ),
    )
    hashes: dict[str, str] = {}
    for filename, fields, title in figures:
        figure, axis = plt.subplots(figsize=(11, 6))
        steps = [int(row["supervised_update_step"]) for row in records]
        for field, label in fields:
            axis.plot(
                steps, [float(row[field]) for row in records], marker="o", label=label
            )
        if best_step is not None:
            axis.axvline(
                best_step,
                color="tab:red",
                linestyle="--",
                label=f"best {best_step}",
            )
        axis.set(xlabel="supervised update step", ylabel="loss", title=title)
        axis.grid(alpha=0.25)
        axis.legend(ncol=2)
        figure.tight_layout()
        for destination in destinations:
            figure.savefig(destination / filename, dpi=180)
        plt.close(figure)
        artifact = destinations[0] / filename
        documentation = destinations[1] / filename
        if sha256_file(artifact) != sha256_file(documentation):
            raise V5ExecutionError(
                f"training curve documentation copy drift: {filename}"
            )
        hashes[filename] = sha256_file(artifact)
    return hashes


def no_selectable_checkpoint_manifest(
    *,
    config_sha256: str,
    implementation_code_identity_sha256: str,
    training_contract_sha256: str,
    latest_checkpoint_sha256: str,
    loss_curve_sha256: str,
    curve_hashes: Mapping[str, str],
    supervised_update_step: int,
    consumed_signal_count: int,
    zero_supervision_signals: int,
    runtime_seconds: float,
) -> dict[str, Any]:
    """Build the fail-closed terminal record before any transfer-period read."""

    return {
        "schema_version": "cross_sectional_alpha_v5_training_manifest_v1",
        "experiment_id": EXPERIMENT_ID,
        "decision": "FAIL_V5_NO_SELECTABLE_JANUARY_CHECKPOINT_STOP",
        "reason": "no January checkpoint satisfied strict daily RankIC > 0",
        "best_step": None,
        "latest_supervised_update_step": int(supervised_update_step),
        "consumed_signal_count": int(consumed_signal_count),
        "zero_supervision_signals": int(zero_supervision_signals),
        "transfer_periods_read": [],
        "config_sha256": str(config_sha256),
        "implementation_code_identity_sha256": str(implementation_code_identity_sha256),
        "training_contract_sha256": str(training_contract_sha256),
        "latest_checkpoint_sha256": str(latest_checkpoint_sha256),
        "loss_curve_sha256": str(loss_curve_sha256),
        "training_curve_sha256": dict(curve_hashes),
        "all_signal_population_rows_forwarded": True,
        "point_and_pair_supervision_observed_only": True,
        "april_or_later_read": False,
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False,
        "runtime_seconds": float(runtime_seconds),
    }


def formal_prediction_columns(frame: pd.DataFrame) -> pd.DataFrame:
    required = (
        "calendar_index",
        "symbol_position",
        "date",
        "industry_id",
        "prediction",
        "industry_prediction",
        "residual_prediction",
        "target",
        "industry_target",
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
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise V5ExecutionError(f"formal prediction fields missing: {missing}")
    return frame.loc[:, list(required)].copy()


def upstream_gate(
    root: Path,
    identity: Mapping[str, Any],
    *,
    expected_decision: str,
    name: str,
) -> tuple[Path, dict[str, Any]]:
    path = _assert_file_identity(root, identity, name)
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("decision") != expected_decision
        or value.get("april_or_later_read") is not False
    ):
        raise V5ExecutionError(f"upstream gate failed: {name}")
    return path, value


def reuse_or_reject_gate_output(
    output: Path,
    *,
    config_sha256: str,
    implementation_code_identity_sha256: str,
    terminal_decisions: Sequence[str],
) -> dict[str, Any] | None:
    """Return an exact terminal artifact or reject every partial/mismatched root."""

    output = Path(output)
    if not output.exists() or not any(output.iterdir()):
        return None
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise V5ExecutionError(f"non-empty partial gate output: {output}")
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        value.get("config_sha256") != str(config_sha256)
        or value.get("implementation_code_identity_sha256")
        != str(implementation_code_identity_sha256)
        or value.get("decision") not in set(terminal_decisions)
        or value.get("april_or_later_read") is not False
    ):
        raise V5ExecutionError(f"existing gate output identity drift: {output}")
    return value


def require_generated_gate(
    root: Path,
    spec: Mapping[str, Any],
    *,
    config_sha256: str,
    implementation_code_identity_sha256: str,
    name: str,
) -> tuple[Path, dict[str, Any]]:
    if set(spec) != {"path", "decision"}:
        raise V5ExecutionError(f"generated gate spec drift: {name}")
    path = (Path(root) / str(spec["path"])).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise V5ExecutionError(f"generated gate absent: {name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("decision") != spec["decision"]
        or value.get("config_sha256") != str(config_sha256)
        or value.get("implementation_code_identity_sha256")
        != str(implementation_code_identity_sha256)
        or value.get("april_or_later_read") is not False
    ):
        raise V5ExecutionError(f"generated gate identity drift: {name}")
    return path, value


def validate_terminal_training_output(
    output: Path,
    documentation: Path,
    *,
    config_sha256: str,
    implementation_code_identity_sha256: str,
    terminal_decisions: Sequence[str],
) -> dict[str, Any]:
    """Validate a completed formal training root before idempotent reuse."""

    output, documentation = Path(output), Path(documentation)
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise V5ExecutionError("terminal training manifest is absent")
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        value.get("config_sha256") != str(config_sha256)
        or value.get("implementation_code_identity_sha256")
        != str(implementation_code_identity_sha256)
        or value.get("decision") not in set(terminal_decisions)
        or value.get("april_or_later_read") is not False
    ):
        raise V5ExecutionError("terminal training manifest identity drift")
    implementation_mapping = value.get("implementation_code_sha256")
    if not isinstance(implementation_mapping, Mapping) or hashlib.sha256(
        canonical_json(implementation_mapping)
    ).hexdigest() != str(implementation_code_identity_sha256):
        raise V5ExecutionError("terminal implementation mapping identity drift")
    environment = value.get("environment")
    deterministic = value.get("deterministic_execution")
    expected_deterministic = bitwise_deterministic_policy()
    if (
        not isinstance(environment, Mapping)
        or deterministic != expected_deterministic
        or any(
            environment.get(name) != expected
            for name, expected in expected_deterministic.items()
            if name != "bitwise_exact_resume"
        )
    ):
        raise V5ExecutionError("terminal runtime environment evidence is absent")

    required = {
        "training_contract.json": value.get("training_contract_sha256"),
        "latest.pt": value.get("latest_checkpoint_sha256"),
        "loss_curve.json": value.get("loss_curve_sha256"),
    }
    if value.get("best_step") is not None:
        required["best.pt"] = value.get("best_checkpoint_sha256")
    for name, digest in required.items():
        path = output / name
        if (
            not isinstance(digest, str)
            or not path.is_file()
            or sha256_file(path) != digest
        ):
            raise V5ExecutionError(f"terminal training artifact drift: {name}")
    curves = value.get("training_curve_sha256")
    if not isinstance(curves, Mapping) or set(curves) != {
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    }:
        raise V5ExecutionError("terminal training curve identity drift")
    for name, digest in curves.items():
        for root in (output, documentation):
            path = root / name
            if not path.is_file() or sha256_file(path) != str(digest):
                raise V5ExecutionError(f"terminal training curve byte drift: {name}")
    documentation_hashes = value.get("documentation_artifact_sha256")
    if not isinstance(documentation_hashes, Mapping) or set(documentation_hashes) != {
        "TRAINING_REPORT.md",
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    }:
        raise V5ExecutionError("terminal documentation identity drift")
    for name, digest in documentation_hashes.items():
        path = documentation / name
        if not path.is_file() or sha256_file(path) != str(digest):
            raise V5ExecutionError(f"terminal documentation byte drift: {name}")
    predictions = value.get("prediction_file_sha256")
    if value.get("best_step") is None:
        if predictions not in (None, {}):
            raise V5ExecutionError("failed pre-transfer run contains predictions")
    else:
        expected = {"best_select_valid", "select_valid", "february", "march"}
        if not isinstance(predictions, Mapping) or set(predictions) != expected:
            raise V5ExecutionError("terminal prediction identity drift")
        names = {
            "best_select_valid": "best_select_valid_predictions.parquet",
            "select_valid": "select_valid_predictions.parquet",
            "february": "february_predictions.parquet",
            "march": "march_predictions.parquet",
        }
        for label, filename in names.items():
            path = output / filename
            if not path.is_file() or sha256_file(path) != str(predictions[label]):
                raise V5ExecutionError(f"terminal prediction byte drift: {label}")
    required_inventory = [
        "training_contract.json",
        "latest.pt",
        "loss_curve.json",
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
    ]
    if value.get("best_step") is not None:
        required_inventory.extend(
            (
                "best.pt",
                "best_select_valid_predictions.parquet",
                "select_valid_predictions.parquet",
                "february_predictions.parquet",
                "march_predictions.parquet",
            )
        )
    validate_manifest_files(
        output,
        value.get("files"),
        required_paths=required_inventory,
    )
    return value


def validate_manifest_files(
    directory: Path,
    entries: Any,
    *,
    required_paths: Sequence[str] = (),
) -> set[str]:
    if not isinstance(entries, list):
        raise V5ExecutionError("manifest file identities are absent")
    directory = Path(directory).resolve()
    seen: set[str] = set()
    for item in entries:
        if not isinstance(item, Mapping) or not {"path", "bytes", "sha256"}.issubset(
            item
        ):
            raise V5ExecutionError("manifest file identity schema drift")
        relative = Path(str(item["path"]))
        artifact = (directory / relative).resolve()
        if (
            relative.is_absolute()
            or not artifact.is_relative_to(directory)
            or not artifact.is_file()
            or artifact.stat().st_size != int(item["bytes"])
            or sha256_file(artifact) != str(item["sha256"])
        ):
            raise V5ExecutionError(f"manifest artifact byte drift: {relative}")
        seen.add(relative.as_posix())
    if not set(required_paths).issubset(seen):
        raise V5ExecutionError("manifest required artifacts are incomplete")
    actual = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.relative_to(directory).as_posix() != "manifest.json"
    }
    if actual != seen:
        raise V5ExecutionError("manifest supporting artifact set drift")
    return seen


__all__ = [
    "EXPERIMENT_ID",
    "FORMAL_CONFIG_SCHEMA",
    "MODEL_INPUTS",
    "UNREAD_CUTOFF",
    "RankPartition",
    "V5ExecutionError",
    "artifact_file_identities",
    "atomic_json",
    "atomic_torch",
    "bitwise_deterministic_policy",
    "build_v5_core_model",
    "choose_best",
    "close_v5_array_cache",
    "enable_bitwise_deterministic_execution",
    "exact_tree_equal",
    "formal_prediction_columns",
    "forward_zero_supervision_signal",
    "gather_prediction_frame",
    "global_target_observed_count",
    "implementation_code_identity",
    "load_formal_config",
    "make_eval_loader",
    "make_formal_ddp",
    "make_optimizer_scheduler",
    "make_train_loader",
    "model_inputs",
    "no_selectable_checkpoint_manifest",
    "plot_training_curves",
    "prime_fresh_ddp_reducer_before_restore",
    "require_generated_gate",
    "require_mature_ddp_reducer",
    "reset_loader_generator",
    "reuse_or_reject_gate_output",
    "runtime_environment_evidence",
    "seed_process",
    "segment_bounds",
    "selection_metrics",
    "signal_loss",
    "upstream_gate",
    "validate_manifest_files",
    "validate_outcome_audit",
    "validate_terminal_training_output",
    "validation_losses",
]
