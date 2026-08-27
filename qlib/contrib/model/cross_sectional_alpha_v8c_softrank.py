"""Full-signal SoftRank/Soft-Spearman objective for V8C.

The only supervised ranking population is the outcome-observable subset of a
complete signal-time PIT cross-section.  All PIT members are still forwarded
and receive scores before the supervision mask is applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as differentiable_all_gather
from torch.nn import functional


class V8CSoftRankLossError(RuntimeError):
    """Raised when the frozen V8C objective or signal identity drifts."""


@dataclass(frozen=True)
class SoftRankLossConfig:
    soft_spearman_weight: float
    return_weight: float
    score_std_floor: float
    soft_rank_temperature: float
    pairwise_chunk_rows: int
    correlation_epsilon: float
    return_huber_delta: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SoftRankLossConfig":
        if set(value) != {
            "type",
            "heads",
            "weights",
            "soft_rank",
            "target_transform",
            "correlation_epsilon",
            "return_huber_delta",
        }:
            raise V8CSoftRankLossError("V8C loss top-level drift")
        if value["type"] != "full_signal_soft_spearman_with_weak_return":
            raise V8CSoftRankLossError("V8C loss identity drift")
        if value["heads"] != {
            "head_0": "soft_spearman_rank_score",
            "head_1": "standardized_pool_relative_return",
        }:
            raise V8CSoftRankLossError("V8C head semantics drift")
        if value["target_transform"] != {
            "source": "complete_signal_target_percentile",
            "center": 0.5,
            "winsorization": False,
            "outcome_observable_only_for_supervision": True,
        }:
            raise V8CSoftRankLossError("V8C target transform drift")
        if value["soft_rank"] != {
            "method": "pairwise_sigmoid",
            "score_standardization": "signal_mean_std_detached_scale",
            "score_std_floor": 0.001,
            "temperature": 0.1,
            "pairwise_chunk_rows": 128,
        }:
            raise V8CSoftRankLossError("V8C soft-rank approximation drift")
        result = cls(
            soft_spearman_weight=float(value["weights"]["soft_spearman"]),
            return_weight=float(value["weights"]["return"]),
            score_std_floor=float(value["soft_rank"]["score_std_floor"]),
            soft_rank_temperature=float(value["soft_rank"]["temperature"]),
            pairwise_chunk_rows=int(value["soft_rank"]["pairwise_chunk_rows"]),
            correlation_epsilon=float(value["correlation_epsilon"]),
            return_huber_delta=float(value["return_huber_delta"]),
        )
        if (
            set(value["weights"]) != {"soft_spearman", "return"}
            or (
                result.soft_spearman_weight,
                result.return_weight,
                result.score_std_floor,
                result.soft_rank_temperature,
                result.pairwise_chunk_rows,
                result.correlation_epsilon,
                result.return_huber_delta,
            )
            != (1.0, 0.1, 0.001, 0.1, 128, 1e-6, 1.0)
        ):
            raise V8CSoftRankLossError("V8C frozen constants drift")
        return result


@dataclass
class DistributedSoftRankLoss:
    total: torch.Tensor
    soft_spearman_loss: torch.Tensor
    soft_spearman_correlation: torch.Tensor
    return_numerator_local: torch.Tensor
    population_count_global: int
    observed_count_global: int
    soft_rank_std: float
    config: SoftRankLossConfig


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
        raise V8CSoftRankLossError("empty local signal shard")
    if any(value.ndim != 1 or len(value) != len(score) for value in metadata):
        raise V8CSoftRankLossError("signal metadata geometry drift")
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


def pairwise_sigmoid_soft_percentile(
    score: torch.Tensor, *, config: SoftRankLossConfig
) -> torch.Tensor:
    """Return differentiable ascending percentiles with bounded memory.

    The per-signal standard deviation is detached: it fixes a local unit for
    the frozen temperature without allowing the objective to game its own
    normalization scale.  Pairwise rows are chunked, but no pairs are sampled.
    """

    if score.ndim != 1 or len(score) < 2 or not torch.isfinite(score).all():
        raise V8CSoftRankLossError("soft-rank score geometry is invalid")
    centered = score - score.mean()
    scale = score.std(unbiased=False).detach().clamp_min(config.score_std_floor)
    standardized = centered / scale
    rows: list[torch.Tensor] = []
    for left in range(0, len(score), config.pairwise_chunk_rows):
        current = standardized[left : left + config.pairwise_chunk_rows]
        comparisons = torch.sigmoid(
            (current[:, None] - standardized[None, :])
            / config.soft_rank_temperature
        )
        rows.append((comparisons.sum(dim=1) - 0.5) / (len(score) - 1))
    return torch.cat(rows)


def soft_spearman(
    soft_percentile: torch.Tensor,
    target_percentile: torch.Tensor,
    *,
    epsilon: float,
) -> torch.Tensor:
    if (
        soft_percentile.ndim != 1
        or target_percentile.ndim != 1
        or len(soft_percentile) != len(target_percentile)
        or len(soft_percentile) < 2
    ):
        raise V8CSoftRankLossError("soft-Spearman geometry is invalid")
    left = soft_percentile - soft_percentile.mean()
    right = target_percentile - target_percentile.mean()
    denominator = torch.sqrt(
        left.square().sum() * right.square().sum() + epsilon
    )
    return (left * right).sum() / denominator


def distributed_full_signal_softrank_loss(
    rank_score: torch.Tensor,
    return_prediction: torch.Tensor,
    *,
    target_percentile: torch.Tensor,
    return_target: torch.Tensor,
    outcome_observed: torch.Tensor,
    signal_id: torch.Tensor,
    row_id: torch.Tensor,
    config: SoftRankLossConfig,
    group: Any = None,
) -> DistributedSoftRankLoss:
    """Compute one globally normalized complete-signal Soft-Spearman loss."""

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
        raise V8CSoftRankLossError("V8C signal geometry drift")
    if not len(rank_score) or outcome_observed.dtype != torch.bool:
        raise V8CSoftRankLossError("V8C signal is empty or mask is invalid")
    rank_score = rank_score.float()
    return_prediction = return_prediction.float()
    if not torch.isfinite(rank_score).all() or not torch.isfinite(return_prediction).all():
        raise V8CSoftRankLossError("V8C prediction is nonfinite")

    observed_local = outcome_observed
    if bool(observed_local.any()):
        local_returns = return_target[observed_local].float()
        if not torch.isfinite(local_returns).all():
            raise V8CSoftRankLossError("V8C return supervision is nonfinite")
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
        raise V8CSoftRankLossError("DDP ranks process different signal times")
    if len(torch.unique(global_rows)) != len(global_rows):
        raise V8CSoftRankLossError("global row identity contains duplicates")
    positions = torch.nonzero(global_observed, as_tuple=False).flatten()
    if len(positions) < 2:
        raise V8CSoftRankLossError(
            "zero-supervision or singleton signal must use the no-grad forward path"
        )
    percentile = global_percentile[positions]
    if (
        not torch.isfinite(percentile).all()
        or percentile.lt(0).any()
        or percentile.gt(1).any()
    ):
        raise V8CSoftRankLossError("observed percentile supervision is invalid")
    soft_percentile = pairwise_sigmoid_soft_percentile(
        global_score[positions], config=config
    )
    correlation = soft_spearman(
        soft_percentile,
        percentile.detach(),
        epsilon=config.correlation_epsilon,
    )
    rank_loss = 1.0 - correlation
    world, _ = _topology(group)
    observed_count = len(positions)
    total = (
        config.soft_spearman_weight * rank_loss
        + world * config.return_weight * return_numerator / observed_count
    )
    return DistributedSoftRankLoss(
        total=total,
        soft_spearman_loss=rank_loss.detach(),
        soft_spearman_correlation=correlation.detach(),
        return_numerator_local=return_numerator.detach(),
        population_count_global=sum(counts),
        observed_count_global=observed_count,
        soft_rank_std=float(soft_percentile.detach().std(unbiased=False).item()),
        config=config,
    )


def reduce_softrank_loss_metrics(
    value: DistributedSoftRankLoss, *, group: Any = None
) -> dict[str, float | int]:
    return_numerator = value.return_numerator_local.to(torch.float64).clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(return_numerator, op=dist.ReduceOp.SUM, group=group)
    returns = float(return_numerator.item() / value.observed_count_global)
    rank_loss = float(value.soft_spearman_loss.item())
    return {
        "total": value.config.soft_spearman_weight * rank_loss
        + value.config.return_weight * returns,
        "soft_spearman_loss": rank_loss,
        "soft_spearman_correlation": float(
            value.soft_spearman_correlation.item()
        ),
        "return_huber": returns,
        "soft_rank_std": value.soft_rank_std,
        "global_population_rows": value.population_count_global,
        "global_observed_rows": value.observed_count_global,
    }


__all__ = [
    "DistributedSoftRankLoss",
    "SoftRankLossConfig",
    "V8CSoftRankLossError",
    "distributed_full_signal_softrank_loss",
    "pairwise_sigmoid_soft_percentile",
    "reduce_softrank_loss_metrics",
    "soft_spearman",
]
