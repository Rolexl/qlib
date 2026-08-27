"""Clean signal-level loss and exact-resume infrastructure for Alpha V5.

This module deliberately contains no dataset paths, experiment authority, or
training entry point.  It provides reusable primitives that a separately frozen
V5 contract can bind without changing any V1--V4 implementation or artifact.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_gather as differentiable_all_gather
from torch.nn import functional

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.sampler import (
    FullSignalDistributedBatchSampler,
)


class CrossSectionalV5InfrastructureError(RuntimeError):
    """Raised when a V5 training-infrastructure identity is inconsistent."""


@dataclass(frozen=True)
class SignalLossConfig:
    """Fully frozen loss parameters; no training constant is implicit."""

    final_point_weight: float
    industry_point_weight: float
    residual_point_weight: float
    pairwise_weight: float
    huber_delta: float
    minimum_rank_distance: float
    pairwise_temperature: float
    pairs_per_signal: int
    pair_seed: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> SignalLossConfig:
        expected_top = {"point_loss", "weights", "pairwise"}
        if set(value) != expected_top:
            raise CrossSectionalV5InfrastructureError("loss config top-level drift")
        point = value["point_loss"]
        weights = value["weights"]
        pairwise = value["pairwise"]
        if not isinstance(point, Mapping) or set(point) != {"type", "delta"}:
            raise CrossSectionalV5InfrastructureError("point-loss config drift")
        if str(point["type"]).lower() != "huber":
            raise CrossSectionalV5InfrastructureError("V5 point loss must be Huber")
        if not isinstance(weights, Mapping) or set(weights) != {
            "final",
            "industry",
            "residual",
            "pairwise",
        }:
            raise CrossSectionalV5InfrastructureError("loss-weight config drift")
        if not isinstance(pairwise, Mapping) or set(pairwise) != {
            "minimum_rank_distance",
            "temperature",
            "pairs_per_signal",
            "seed",
        }:
            raise CrossSectionalV5InfrastructureError("pairwise config drift")
        result = cls(
            final_point_weight=float(weights["final"]),
            industry_point_weight=float(weights["industry"]),
            residual_point_weight=float(weights["residual"]),
            pairwise_weight=float(weights["pairwise"]),
            huber_delta=float(point["delta"]),
            minimum_rank_distance=float(pairwise["minimum_rank_distance"]),
            pairwise_temperature=float(pairwise["temperature"]),
            pairs_per_signal=int(pairwise["pairs_per_signal"]),
            pair_seed=int(pairwise["seed"]),
        )
        if (
            min(
                result.final_point_weight,
                result.industry_point_weight,
                result.residual_point_weight,
                result.pairwise_weight,
            )
            < 0
            or result.huber_delta <= 0
            or not 0 < result.minimum_rank_distance <= 1
            or result.pairwise_temperature <= 0
            or result.pairs_per_signal <= 0
        ):
            raise CrossSectionalV5InfrastructureError("invalid loss parameter")
        return result


@dataclass(frozen=True)
class FixedPairUniverse:
    """A deterministic subset of the globally eligible pair universe."""

    left: np.ndarray
    right: np.ndarray
    eligible_pair_count: int

    @property
    def selected_pair_count(self) -> int:
        return len(self.left)


@dataclass
class DistributedSignalLoss:
    """Backward scalar plus exact numerators for globally reduced logging."""

    total: torch.Tensor
    final_numerator_local: torch.Tensor
    industry_numerator_local: torch.Tensor
    residual_numerator_local: torch.Tensor
    pairwise_numerator_local: torch.Tensor
    population_count_global: int
    observed_count_global: int
    selected_pair_count_global: int
    eligible_pair_count_global: int
    config: SignalLossConfig


def stable_row_identity(
    symbol_position: torch.Tensor,
    calendar_index: torch.Tensor,
    *,
    calendar_size: int,
) -> torch.Tensor:
    """Build a collision-free row identity from governed integer coordinates."""

    if calendar_size <= 0 or symbol_position.shape != calendar_index.shape:
        raise CrossSectionalV5InfrastructureError("invalid stable row coordinates")
    symbol = symbol_position.to(torch.int64)
    calendar = calendar_index.to(torch.int64)
    if symbol.ndim != 1 or symbol.lt(0).any() or calendar.lt(0).any():
        raise CrossSectionalV5InfrastructureError("invalid stable row coordinate")
    if calendar.ge(calendar_size).any():
        raise CrossSectionalV5InfrastructureError("calendar coordinate out of range")
    return symbol * int(calendar_size) + calendar


def _eligible_pair_count(percentile: np.ndarray, distance: float) -> int:
    ordered = np.sort(percentile, kind="stable")
    count = 0
    right = 1
    for left in range(len(ordered)):
        right = max(right, left + 1)
        while right < len(ordered) and ordered[right] - ordered[left] < distance:
            right += 1
        count += len(ordered) - right
    return int(count)


def fixed_global_pair_universe(
    row_id: np.ndarray,
    target_percentile: np.ndarray,
    *,
    signal_id: int,
    pairs_per_signal: int,
    seed: int,
    minimum_rank_distance: float,
) -> FixedPairUniverse:
    """Select a fixed, row-order-invariant sample from all eligible global pairs.

    The inputs must already represent the complete signal cross-section. Rows are
    first sorted by their stable identity. If the eligible universe is larger than
    the quota, rejection sampling draws uniformly from unordered row pairs without
    replacement using ``(seed, signal_id)``. The returned denominator is therefore
    the exact number of selected *global* pairs, never a per-rank mean.
    """

    rows = np.asarray(row_id, dtype=np.int64)
    percentile = np.asarray(target_percentile, dtype=np.float64)
    if (
        rows.ndim != 1
        or percentile.shape != rows.shape
        or not len(rows)
        or len(np.unique(rows)) != len(rows)
        or not np.isfinite(percentile).all()
        or np.any((percentile < 0) | (percentile > 1))
        or pairs_per_signal <= 0
        or not 0 < minimum_rank_distance <= 1
    ):
        raise CrossSectionalV5InfrastructureError("invalid global pair population")
    order = np.argsort(rows, kind="stable")
    percentile = percentile[order]
    eligible_count = _eligible_pair_count(percentile, minimum_rank_distance)
    quota = min(int(pairs_per_signal), eligible_count)
    if quota == 0:
        empty = np.empty(0, dtype=np.int64)
        return FixedPairUniverse(empty, empty, eligible_count)

    if eligible_count <= pairs_per_signal:
        left, right = np.triu_indices(len(rows), k=1)
        keep = np.abs(percentile[left] - percentile[right]) >= minimum_rank_distance
        selected_left, selected_right = left[keep], right[keep]
    else:
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(seed) & 0xFFFFFFFF, int(signal_id) & 0xFFFFFFFF, 0xFA17]
            )
        )
        selected: dict[int, None] = {}
        attempts = 0
        size = len(rows)
        while len(selected) < quota:
            draw = max(1024, 3 * (quota - len(selected)))
            first = rng.integers(0, size, size=draw, dtype=np.int64)
            second = rng.integers(0, size, size=draw, dtype=np.int64)
            left = np.minimum(first, second)
            right = np.maximum(first, second)
            keep = (left != right) & (
                np.abs(percentile[left] - percentile[right]) >= minimum_rank_distance
            )
            for code in (left[keep] * size + right[keep]).tolist():
                selected.setdefault(int(code), None)
                if len(selected) == quota:
                    break
            attempts += 1
            if attempts > 1000:
                raise CrossSectionalV5InfrastructureError(
                    "unable to sample global eligible pairs"
                )
        codes = np.fromiter(selected, dtype=np.int64, count=quota)
        selected_left, selected_right = codes // size, codes % size

    # Convert the sorted-row positions back to the original gathered order.
    return FixedPairUniverse(
        order[selected_left].astype(np.int64, copy=False),
        order[selected_right].astype(np.int64, copy=False),
        eligible_count,
    )


def _topology(group: Any = None) -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(group), dist.get_rank(group)
    return 1, 0


def _gather_variable_signal(
    score: torch.Tensor,
    metadata: tuple[torch.Tensor, ...],
    *,
    group: Any = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], list[int]]:
    world, _ = _topology(group)
    if score.ndim != 1 or not len(score):
        raise CrossSectionalV5InfrastructureError("empty local signal shard")
    if any(value.ndim != 1 or len(value) != len(score) for value in metadata):
        raise CrossSectionalV5InfrastructureError("signal metadata shape drift")
    if world == 1:
        return score, metadata, [len(score)]

    count = torch.tensor([len(score)], dtype=torch.int64, device=score.device)
    count_parts = [torch.empty_like(count) for _ in range(world)]
    dist.all_gather(count_parts, count, group=group)
    counts = [int(value.item()) for value in count_parts]
    if min(counts) <= 0:
        raise CrossSectionalV5InfrastructureError("empty distributed signal shard")
    maximum = max(counts)

    padded_score = functional.pad(score, (0, maximum - len(score)))
    score_parts = differentiable_all_gather(padded_score, group=group)
    gathered_score = torch.cat(
        [value[:size] for value, size in zip(score_parts, counts, strict=True)]
    )

    gathered_metadata: list[torch.Tensor] = []
    for value in metadata:
        padded = functional.pad(value, (0, maximum - len(value)))
        parts = [torch.empty_like(padded) for _ in range(world)]
        dist.all_gather(parts, padded, group=group)
        gathered_metadata.append(
            torch.cat([part[:size] for part, size in zip(parts, counts, strict=True)])
        )
    return gathered_score, tuple(gathered_metadata), counts


def distributed_full_signal_loss(
    industry_prediction: torch.Tensor,
    residual_prediction: torch.Tensor,
    *,
    target: torch.Tensor,
    industry_target: torch.Tensor,
    residual_target: torch.Tensor,
    target_percentile: torch.Tensor,
    outcome_observed: torch.Tensor,
    signal_id: torch.Tensor,
    row_id: torch.Tensor,
    config: SignalLossConfig,
    group: Any = None,
) -> DistributedSignalLoss:
    """Compute one globally normalized loss for one distributed signal time.

    This function assumes the model is wrapped in DDP. Every signal-time PIT row
    must be forwarded and supplied here, including rows whose future outcome is
    censored or unavailable. ``outcome_observed`` is used only as a supervision
    mask: point losses and the fixed pair universe use observed outcomes, while
    full-population scores and cardinality remain auditable.

    Local point-loss sums are scaled by ``world_size / global_observed_count`` so
    DDP's gradient average is the exact observed-outcome mean. Pair scores are
    differentiably all-gathered; each globally fixed observed-outcome pair is
    owned by exactly one rank and the same scaling makes DDP's final gradient the
    exact selected-global-pair mean.
    """

    tensors = (
        industry_prediction,
        residual_prediction,
        target,
        industry_target,
        residual_target,
        target_percentile,
        outcome_observed,
        signal_id,
        row_id,
    )
    if any(value.ndim != 1 for value in tensors):
        raise CrossSectionalV5InfrastructureError("signal loss expects vectors")
    if len({len(value) for value in tensors}) != 1 or not len(target):
        raise CrossSectionalV5InfrastructureError("signal loss shape drift")
    # BF16 is a forward-pass policy; loss arithmetic and rank-distance eligibility
    # stay in FP32 to avoid boundary drift around the frozen percentile threshold.
    industry_prediction = industry_prediction.float()
    residual_prediction = residual_prediction.float()
    if outcome_observed.dtype != torch.bool:
        raise CrossSectionalV5InfrastructureError("outcome mask must be boolean")
    if (
        not torch.isfinite(industry_prediction).all()
        or not torch.isfinite(residual_prediction).all()
    ):
        raise CrossSectionalV5InfrastructureError("signal prediction is nonfinite")
    observed = outcome_observed
    observed_targets = (
        target[observed],
        industry_target[observed],
        residual_target[observed],
        target_percentile[observed],
    )
    if not all(torch.isfinite(value).all() for value in observed_targets):
        raise CrossSectionalV5InfrastructureError(
            "observed outcome supervision is nonfinite"
        )

    final_prediction = industry_prediction + residual_prediction
    if bool(observed.any()):
        final_numerator = functional.huber_loss(
            final_prediction[observed],
            target[observed],
            delta=config.huber_delta,
            reduction="sum",
        )
        industry_numerator = functional.huber_loss(
            industry_prediction[observed],
            industry_target[observed],
            delta=config.huber_delta,
            reduction="sum",
        )
        residual_numerator = functional.huber_loss(
            residual_prediction[observed],
            residual_target[observed],
            delta=config.huber_delta,
            reduction="sum",
        )
    else:
        # A rank-local shard may contain no observed rows even when another rank
        # does. Keep a graph-connected local zero until the global mask is known.
        graph_zero = (industry_prediction.sum() + residual_prediction.sum()) * 0.0
        final_numerator = graph_zero
        industry_numerator = graph_zero
        residual_numerator = graph_zero

    global_score, metadata, counts = _gather_variable_signal(
        final_prediction,
        (
            target_percentile.to(torch.float32),
            outcome_observed,
            signal_id.long(),
            row_id.long(),
        ),
        group=group,
    )
    global_percentile, global_observed, global_signal_id, global_row_id = metadata
    unique_signal = torch.unique(global_signal_id)
    if len(unique_signal) != 1:
        raise CrossSectionalV5InfrastructureError(
            "DDP ranks are not processing the same signal time"
        )
    if len(torch.unique(global_row_id)) != len(global_row_id):
        raise CrossSectionalV5InfrastructureError(
            "global signal row identity collision"
        )

    observed_positions = torch.nonzero(global_observed, as_tuple=False).flatten()
    if not len(observed_positions):
        raise CrossSectionalV5InfrastructureError(
            "globally zero-supervision signal must use the no-grad forward path"
        )
    universe = fixed_global_pair_universe(
        global_row_id[observed_positions].detach().cpu().numpy(),
        global_percentile[observed_positions].detach().cpu().numpy(),
        signal_id=int(unique_signal.item()),
        pairs_per_signal=config.pairs_per_signal,
        seed=config.pair_seed,
        minimum_rank_distance=config.minimum_rank_distance,
    )
    world, rank = _topology(group)
    owned = np.arange(universe.selected_pair_count) % world == rank
    left = observed_positions[
        torch.as_tensor(universe.left[owned], device=global_score.device)
    ]
    right = observed_positions[
        torch.as_tensor(universe.right[owned], device=global_score.device)
    ]
    if len(left):
        direction = torch.sign(global_percentile[left] - global_percentile[right])
        margin = (
            direction
            * (global_score[left] - global_score[right])
            / config.pairwise_temperature
        )
        pairwise_numerator = functional.softplus(-margin).sum()
    else:
        pairwise_numerator = global_score.sum() * 0

    population_count = int(sum(counts))
    observed_count = len(observed_positions)
    point_scale = world / observed_count
    pair_scale = (
        world / universe.selected_pair_count if universe.selected_pair_count else 0.0
    )
    total = (
        point_scale
        * (
            config.final_point_weight * final_numerator
            + config.industry_point_weight * industry_numerator
            + config.residual_point_weight * residual_numerator
        )
        + pair_scale * config.pairwise_weight * pairwise_numerator
    )
    return DistributedSignalLoss(
        total=total,
        final_numerator_local=final_numerator.detach(),
        industry_numerator_local=industry_numerator.detach(),
        residual_numerator_local=residual_numerator.detach(),
        pairwise_numerator_local=pairwise_numerator.detach(),
        population_count_global=population_count,
        observed_count_global=observed_count,
        selected_pair_count_global=universe.selected_pair_count,
        eligible_pair_count_global=universe.eligible_pair_count,
        config=config,
    )


def reduce_signal_loss_metrics(
    value: DistributedSignalLoss, *, group: Any = None
) -> dict[str, float | int]:
    """Reduce exact loss numerators for logging; never log rank-local means."""

    numerators = torch.stack(
        (
            value.final_numerator_local,
            value.industry_numerator_local,
            value.residual_numerator_local,
            value.pairwise_numerator_local,
        )
    ).to(torch.float64)
    world, _ = _topology(group)
    if world > 1:
        dist.all_reduce(numerators, op=dist.ReduceOp.SUM, group=group)
    point_denominator = value.observed_count_global
    pair_denominator = value.selected_pair_count_global
    if point_denominator:
        final = float(numerators[0].item() / point_denominator)
        industry = float(numerators[1].item() / point_denominator)
        residual = float(numerators[2].item() / point_denominator)
    else:
        final = industry = residual = 0.0
    pairwise = (
        float(numerators[3].item() / pair_denominator) if pair_denominator else 0.0
    )
    config = value.config
    total = (
        config.final_point_weight * final
        + config.industry_point_weight * industry
        + config.residual_point_weight * residual
        + config.pairwise_weight * pairwise
    )
    return {
        "total": total,
        "final_huber": final,
        "industry_huber": industry,
        "residual_huber": residual,
        "pairwise": pairwise,
        "global_population_rows": value.population_count_global,
        "global_observed_rows": point_denominator,
        "global_selected_pairs": pair_denominator,
        "global_eligible_pairs": value.eligible_pair_count_global,
    }


def capture_rng_state() -> dict[str, object]:
    """Capture every RNG stream required for exact continuation on one rank."""

    cuda_device = torch.cuda.current_device() if torch.cuda.is_available() else None
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu().clone(),
        "torch_cuda_device": cuda_device,
        "torch_cuda": (
            torch.cuda.get_rng_state(cuda_device).cpu().clone()
            if cuda_device is not None
            else None
        ),
    }


def _cpu_rng_byte_tensor(value: object, *, name: str) -> torch.Tensor:
    """Normalize RNG bytes after a device-mapped ``torch.load``.

    Formal checkpoints are loaded with ``map_location=device`` so model and
    optimizer tensors are restored efficiently.  That also moves the saved CPU
    RNG tensor onto CUDA, while both CPU and CUDA generator ``set_state`` APIs
    require a CPU ByteTensor.  Preserve the bytes exactly and fail closed on
    any dtype/shape drift before moving only these small state tensors back.
    """

    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.uint8
        or value.ndim != 1
    ):
        raise CrossSectionalV5InfrastructureError(f"{name} RNG tensor drift")
    return value.detach().to(device="cpu", copy=True).contiguous()


def restore_rng_state(value: Mapping[str, object]) -> None:
    if set(value) != {
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda_device",
        "torch_cuda",
    }:
        raise CrossSectionalV5InfrastructureError("RNG checkpoint schema drift")
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(_cpu_rng_byte_tensor(value["torch_cpu"], name="CPU"))
    cuda_state = value["torch_cuda"]
    cuda_device = value["torch_cuda_device"]
    if cuda_state is not None:
        if not torch.cuda.is_available() or torch.cuda.current_device() != cuda_device:
            raise CrossSectionalV5InfrastructureError("CUDA RNG topology drift")
        torch.cuda.set_rng_state(
            _cpu_rng_byte_tensor(cuda_state, name="CUDA"), device=cuda_device
        )
    elif cuda_device is not None:
        raise CrossSectionalV5InfrastructureError("CUDA RNG checkpoint drift")


def _all_rank_rng_states(group: Any = None) -> list[dict[str, object]]:
    local = capture_rng_state()
    world, _ = _topology(group)
    if world == 1:
        return [local]
    gathered: list[dict[str, object] | None] = [None] * world
    dist.all_gather_object(gathered, local, group=group)
    if any(value is None for value in gathered):
        raise CrossSectionalV5InfrastructureError("rank RNG gather failed")
    return [value for value in gathered if value is not None]


def _base_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _nonnegative_checkpoint_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CrossSectionalV5InfrastructureError(f"{name} checkpoint clock drift")
    return int(value)


def _finite_scalar(value: object, *, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise CrossSectionalV5InfrastructureError(f"{name} is not scalar")
        result = float(value.detach().item())
    elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    ):
        result = float(value)
    else:
        raise CrossSectionalV5InfrastructureError(f"{name} is not numeric")
    if not np.isfinite(result):
        raise CrossSectionalV5InfrastructureError(f"{name} is nonfinite")
    return result


def _validate_optimizer_scheduler_clock(
    optimizer_state: object,
    scheduler_state: object,
    *,
    global_step: int,
    phase: str,
) -> None:
    """Bind AdamW and LambdaLR state to the committed supervised clock."""

    if not isinstance(optimizer_state, Mapping):
        raise CrossSectionalV5InfrastructureError(
            f"{phase} optimizer checkpoint state drift"
        )
    states = optimizer_state.get("state")
    param_groups = optimizer_state.get("param_groups")
    if (
        not isinstance(states, Mapping)
        or not isinstance(param_groups, list)
        or not param_groups
    ):
        raise CrossSectionalV5InfrastructureError(
            f"{phase} AdamW checkpoint schema drift"
        )
    parameter_ids: list[object] = []
    optimizer_lrs: list[float] = []
    for index, parameter_group in enumerate(param_groups):
        if not isinstance(parameter_group, Mapping) or not isinstance(
            parameter_group.get("params"), list
        ):
            raise CrossSectionalV5InfrastructureError(
                f"{phase} AdamW parameter-group schema drift"
            )
        parameter_ids.extend(parameter_group["params"])
        optimizer_lrs.append(
            _finite_scalar(
                parameter_group.get("lr"), name=f"{phase} AdamW group {index} lr"
            )
        )
    if len(parameter_ids) != len(set(parameter_ids)) or not set(states).issubset(
        parameter_ids
    ):
        raise CrossSectionalV5InfrastructureError(
            f"{phase} AdamW parameter identity drift"
        )
    if global_step == 0:
        if states:
            raise CrossSectionalV5InfrastructureError(
                f"{phase} AdamW state exists before the first update"
            )
    elif not states:
        raise CrossSectionalV5InfrastructureError(
            f"{phase} AdamW state is absent after supervised updates"
        )
    for parameter_id, state in states.items():
        if not isinstance(state, Mapping) or "step" not in state:
            raise CrossSectionalV5InfrastructureError(
                f"{phase} AdamW updated-parameter step is absent: {parameter_id}"
            )
        step = _finite_scalar(
            state["step"], name=f"{phase} AdamW parameter {parameter_id} step"
        )
        if not step.is_integer() or int(step) != global_step:
            raise CrossSectionalV5InfrastructureError(
                f"{phase} AdamW updated-parameter step drift: {parameter_id}"
            )

    if not isinstance(scheduler_state, Mapping):
        raise CrossSectionalV5InfrastructureError(
            f"{phase} scheduler checkpoint state drift"
        )
    last_epoch = scheduler_state.get("last_epoch")
    step_count = scheduler_state.get("_step_count")
    last_lrs = scheduler_state.get("_last_lr")
    if (
        isinstance(last_epoch, bool)
        or not isinstance(last_epoch, int)
        or last_epoch != global_step
    ):
        raise CrossSectionalV5InfrastructureError(f"{phase} scheduler last_epoch drift")
    if (
        isinstance(step_count, bool)
        or not isinstance(step_count, int)
        or step_count != global_step + 1
    ):
        raise CrossSectionalV5InfrastructureError(
            f"{phase} scheduler _step_count drift"
        )
    if not isinstance(last_lrs, list) or len(last_lrs) != len(optimizer_lrs):
        raise CrossSectionalV5InfrastructureError(
            f"{phase} scheduler _last_lr schema drift"
        )
    scheduler_lrs = [
        _finite_scalar(value, name=f"{phase} scheduler group {index} _last_lr")
        for index, value in enumerate(last_lrs)
    ]
    if scheduler_lrs != optimizer_lrs:
        raise CrossSectionalV5InfrastructureError(
            f"{phase} scheduler/optimizer learning-rate drift"
        )


def make_exact_resume_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    sampler: FullSignalDistributedBatchSampler,
    global_step: int,
    consumed_signal_count: int,
    config_sha256: str,
    implementation_code_identity_sha256: str,
    data_identity: Mapping[str, object],
    history: list[dict[str, object]],
    best_state: Mapping[str, object],
    group: Any = None,
) -> dict[str, object]:
    """Create a checkpoint that can continue exactly on the same topology.

    Every rank must call this function because RNG states are gathered. Only rank
    zero should atomically write the returned payload.
    """

    world, _ = _topology(group)
    base = _base_model(model)
    expected_consumed = sampler.epoch * len(sampler.cells) + sampler.next_signal_offset
    if int(consumed_signal_count) != expected_consumed:
        raise CrossSectionalV5InfrastructureError(
            "resume checkpoint consumed-signal clock drift"
        )
    if not 0 <= int(global_step) <= int(consumed_signal_count):
        raise CrossSectionalV5InfrastructureError(
            "resume checkpoint supervised-update clock drift"
        )
    return {
        "schema_version": "cross_sectional_alpha_v5_exact_resume_v1",
        "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
        "config_sha256": str(config_sha256),
        "implementation_code_identity_sha256": str(implementation_code_identity_sha256),
        "data_identity": copy.deepcopy(dict(data_identity)),
        "world_size": world,
        "global_step": int(global_step),
        "supervised_update_step": int(global_step),
        "consumed_signal_count": int(consumed_signal_count),
        "sampler_state": sampler.state_dict(),
        "model_state": {
            key: tensor.detach().cpu().clone()
            for key, tensor in base.state_dict().items()
        },
        "optimizer_state": copy.deepcopy(optimizer.state_dict()),
        "scheduler_state": copy.deepcopy(scheduler.state_dict()),
        "rank_rng_states": _all_rank_rng_states(group),
        "history": copy.deepcopy(history),
        "best_state": copy.deepcopy(dict(best_state)),
        "april_or_later_read": False,
    }


def restore_exact_resume_checkpoint(
    checkpoint: Mapping[str, object],
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    sampler: FullSignalDistributedBatchSampler,
    expected_config_sha256: str,
    expected_implementation_code_identity_sha256: str,
    expected_data_identity: Mapping[str, object],
    group: Any = None,
) -> dict[str, object]:
    """Validate identities, restore all state, and return committed progress."""

    world, rank = _topology(group)
    global_step = _nonnegative_checkpoint_int(
        checkpoint.get("global_step"), name="global_step"
    )
    supervised_update_step = _nonnegative_checkpoint_int(
        checkpoint.get("supervised_update_step"), name="supervised_update_step"
    )
    consumed_signal_count = _nonnegative_checkpoint_int(
        checkpoint.get("consumed_signal_count"), name="consumed_signal_count"
    )
    if (
        checkpoint.get("schema_version") != "cross_sectional_alpha_v5_exact_resume_v1"
        or checkpoint.get("experiment_id")
        != "cross_sectional_alpha_v5_infra_clean_120m"
        or checkpoint.get("config_sha256") != expected_config_sha256
        or checkpoint.get("implementation_code_identity_sha256")
        != expected_implementation_code_identity_sha256
        or checkpoint.get("data_identity") != dict(expected_data_identity)
        or checkpoint.get("world_size") != world
        or checkpoint.get("april_or_later_read") is not False
    ):
        raise CrossSectionalV5InfrastructureError("resume checkpoint identity drift")
    if (
        supervised_update_step != global_step
        or not 0 <= supervised_update_step <= consumed_signal_count
    ):
        raise CrossSectionalV5InfrastructureError("resume checkpoint clock drift")
    rank_states = checkpoint.get("rank_rng_states")
    if not isinstance(rank_states, list) or len(rank_states) != world:
        raise CrossSectionalV5InfrastructureError("rank RNG checkpoint drift")
    _validate_optimizer_scheduler_clock(
        checkpoint.get("optimizer_state"),
        checkpoint.get("scheduler_state"),
        global_step=global_step,
        phase="checkpoint",
    )
    _base_model(model).load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    _validate_optimizer_scheduler_clock(
        optimizer.state_dict(),
        scheduler.state_dict(),
        global_step=global_step,
        phase="restored",
    )
    sampler.load_state_dict(checkpoint["sampler_state"])
    expected_consumed = sampler.epoch * len(sampler.cells) + sampler.next_signal_offset
    if (
        consumed_signal_count != expected_consumed
        or not 0 <= supervised_update_step <= consumed_signal_count
    ):
        raise CrossSectionalV5InfrastructureError("restored resume clocks drift")
    restore_rng_state(rank_states[rank])
    return {
        "global_step": global_step,
        "supervised_update_step": supervised_update_step,
        "consumed_signal_count": consumed_signal_count,
        "history": copy.deepcopy(checkpoint["history"]),
        "best_state": copy.deepcopy(checkpoint["best_state"]),
    }


__all__ = [
    "CrossSectionalV5InfrastructureError",
    "DistributedSignalLoss",
    "FixedPairUniverse",
    "SignalLossConfig",
    "capture_rng_state",
    "distributed_full_signal_loss",
    "fixed_global_pair_universe",
    "make_exact_resume_checkpoint",
    "reduce_signal_loss_metrics",
    "restore_exact_resume_checkpoint",
    "restore_rng_state",
    "stable_row_identity",
]
