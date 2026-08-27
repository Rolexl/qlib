"""Full-signal Listwise objective for V8B on the frozen V7 PIT population."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as differentiable_all_gather
from torch.nn import functional


class V8BListwiseLossError(RuntimeError):
    """Raised when the frozen V8B objective or signal identity drifts."""


@dataclass(frozen=True)
class ListwiseLossConfig:
    listwise_weight: float
    return_weight: float
    target_temperature: float
    score_temperature: float
    return_huber_delta: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ListwiseLossConfig":
        if set(value) != {
            "type",
            "heads",
            "weights",
            "temperatures",
            "target_transform",
            "return_huber_delta",
        }:
            raise V8BListwiseLossError("V8B loss top-level drift")
        if value["type"] != "full_signal_listwise_with_weak_return":
            raise V8BListwiseLossError("V8B loss identity drift")
        if value["heads"] != {
            "head_0": "listwise_rank_score",
            "head_1": "standardized_pool_relative_return",
        }:
            raise V8BListwiseLossError("V8B head semantics drift")
        if value["target_transform"] != {
            "source": "complete_signal_target_percentile",
            "center": 0.5,
            "winsorization": False,
            "outcome_observable_only_for_supervision": True,
        }:
            raise V8BListwiseLossError("V8B target transform drift")
        result = cls(
            listwise_weight=float(value["weights"]["listwise"]),
            return_weight=float(value["weights"]["return"]),
            target_temperature=float(value["temperatures"]["target"]),
            score_temperature=float(value["temperatures"]["score"]),
            return_huber_delta=float(value["return_huber_delta"]),
        )
        if (
            set(value["weights"]) != {"listwise", "return"}
            or set(value["temperatures"]) != {"target", "score"}
            or (
                result.listwise_weight,
                result.return_weight,
                result.target_temperature,
                result.score_temperature,
                result.return_huber_delta,
            )
            != (1.0, 0.1, 1.0, 1.0, 1.0)
        ):
            raise V8BListwiseLossError("V8B frozen constants drift")
        return result


@dataclass
class DistributedListwiseLoss:
    total: torch.Tensor
    listwise_cross_entropy: torch.Tensor
    return_numerator_local: torch.Tensor
    population_count_global: int
    observed_count_global: int
    target_entropy: float
    config: ListwiseLossConfig


def _topology(group: Any = None) -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(group), dist.get_rank(group)
    return 1, 0


def _gather_variable(
    score: torch.Tensor,
    metadata: tuple[torch.Tensor, ...],
    *,
    group: Any = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], list[int]]:
    world, _ = _topology(group)
    if score.ndim != 1 or not len(score):
        raise V8BListwiseLossError("empty local signal shard")
    if any(value.ndim != 1 or len(value) != len(score) for value in metadata):
        raise V8BListwiseLossError("signal metadata geometry drift")
    if world == 1:
        return score, metadata, [len(score)]
    count = torch.tensor([len(score)], dtype=torch.int64, device=score.device)
    count_parts = [torch.empty_like(count) for _ in range(world)]
    dist.all_gather(count_parts, count, group=group)
    counts = [int(value.item()) for value in count_parts]
    maximum = max(counts)
    score_parts = differentiable_all_gather(
        functional.pad(score, (0, maximum - len(score))), group=group
    )
    gathered_score = torch.cat(
        [value[:size] for value, size in zip(score_parts, counts, strict=True)]
    )
    gathered_metadata: list[torch.Tensor] = []
    for value in metadata:
        padded = functional.pad(value, (0, maximum - len(value)))
        parts = [torch.empty_like(padded) for _ in range(world)]
        dist.all_gather(parts, padded, group=group)
        gathered_metadata.append(
            torch.cat(
                [part[:size] for part, size in zip(parts, counts, strict=True)]
            )
        )
    return gathered_score, tuple(gathered_metadata), counts


def distributed_full_signal_listwise_loss(
    rank_score: torch.Tensor,
    return_prediction: torch.Tensor,
    *,
    target_percentile: torch.Tensor,
    return_target: torch.Tensor,
    outcome_observed: torch.Tensor,
    signal_id: torch.Tensor,
    row_id: torch.Tensor,
    config: ListwiseLossConfig,
    group: Any = None,
) -> DistributedListwiseLoss:
    """Compute one globally normalized complete-list objective.

    Every rank evaluates the identical globally gathered Listwise CE.  The
    differentiable all-gather backward sums those copies, after which DDP's
    parameter-gradient average yields the exact single-global-list gradient.
    The row-local return term is multiplied by world before DDP averaging.
    """

    tensors = (
        rank_score,
        return_prediction,
        target_percentile,
        return_target,
        outcome_observed,
        signal_id,
        row_id,
    )
    if any(value.ndim != 1 for value in tensors) or len({len(v) for v in tensors}) != 1:
        raise V8BListwiseLossError("V8B signal geometry drift")
    if not len(rank_score) or outcome_observed.dtype != torch.bool:
        raise V8BListwiseLossError("V8B signal is empty or mask is invalid")
    rank_score = rank_score.float()
    return_prediction = return_prediction.float()
    if not torch.isfinite(rank_score).all() or not torch.isfinite(return_prediction).all():
        raise V8BListwiseLossError("V8B prediction is nonfinite")

    observed_local = outcome_observed
    if bool(observed_local.any()):
        local_returns = return_target[observed_local].float()
        if not torch.isfinite(local_returns).all():
            raise V8BListwiseLossError("V8B return supervision is nonfinite")
        return_numerator = functional.huber_loss(
            return_prediction[observed_local],
            local_returns,
            delta=config.return_huber_delta,
            reduction="sum",
        )
    else:
        return_numerator = (rank_score.sum() + return_prediction.sum()) * 0.0

    global_score, metadata, counts = _gather_variable(
        rank_score,
        (
            target_percentile.float(),
            outcome_observed,
            signal_id.long(),
            row_id.long(),
        ),
        group=group,
    )
    global_percentile, global_observed, global_signal, global_rows = metadata
    if len(torch.unique(global_signal)) != 1:
        raise V8BListwiseLossError("DDP ranks process different signal times")
    if len(torch.unique(global_rows)) != len(global_rows):
        raise V8BListwiseLossError("global row identity contains duplicates")
    positions = torch.nonzero(global_observed, as_tuple=False).flatten()
    if not len(positions):
        raise V8BListwiseLossError(
            "zero-supervision signal must use the no-grad forward path"
        )
    percentile = global_percentile[positions]
    if (
        not torch.isfinite(percentile).all()
        or percentile.lt(0).any()
        or percentile.gt(1).any()
    ):
        raise V8BListwiseLossError("observed percentile supervision is invalid")
    target_logits = (percentile - 0.5) / config.target_temperature
    target_distribution = torch.softmax(target_logits, dim=0).detach()
    score_log_probability = torch.log_softmax(
        global_score[positions] / config.score_temperature, dim=0
    )
    listwise = -(target_distribution * score_log_probability).sum()
    target_entropy = float(
        -(target_distribution * torch.log(target_distribution)).sum().item()
    )
    world, _ = _topology(group)
    observed_count = len(positions)
    total = (
        config.listwise_weight * listwise
        + world
        * config.return_weight
        * return_numerator
        / observed_count
    )
    return DistributedListwiseLoss(
        total=total,
        listwise_cross_entropy=listwise.detach(),
        return_numerator_local=return_numerator.detach(),
        population_count_global=sum(counts),
        observed_count_global=observed_count,
        target_entropy=target_entropy,
        config=config,
    )


def reduce_listwise_loss_metrics(
    value: DistributedListwiseLoss, *, group: Any = None
) -> dict[str, float | int]:
    return_numerator = value.return_numerator_local.to(torch.float64).clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(return_numerator, op=dist.ReduceOp.SUM, group=group)
    returns = float(return_numerator.item() / value.observed_count_global)
    listwise = float(value.listwise_cross_entropy.item())
    return {
        "total": value.config.listwise_weight * listwise
        + value.config.return_weight * returns,
        "listwise_cross_entropy": listwise,
        "return_huber": returns,
        "target_entropy": value.target_entropy,
        "global_population_rows": value.population_count_global,
        "global_observed_rows": value.observed_count_global,
    }


__all__ = [
    "DistributedListwiseLoss",
    "ListwiseLossConfig",
    "V8BListwiseLossError",
    "distributed_full_signal_listwise_loss",
    "reduce_listwise_loss_metrics",
]
