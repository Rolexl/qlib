"""Full-signal LambdaRank/NDCG@20% objective for V8D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather as differentiable_all_gather
from torch.nn import functional


class V8DLambdaRankLossError(RuntimeError):
    """Raised when the frozen V8D objective or signal identity drifts."""


@dataclass(frozen=True)
class LambdaRankLossConfig:
    lambdarank_weight: float
    return_weight: float
    cutoff_fraction: float
    score_temperature: float
    pairwise_chunk_rows: int
    return_huber_delta: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LambdaRankLossConfig":
        if set(value) != {
            "type",
            "heads",
            "weights",
            "lambda_rank",
            "target_transform",
            "return_huber_delta",
        }:
            raise V8DLambdaRankLossError("V8D loss top-level drift")
        if value["type"] != "full_signal_lambdarank_ndcg_at_20_with_weak_return":
            raise V8DLambdaRankLossError("V8D loss identity drift")
        if value["heads"] != {
            "head_0": "lambdarank_ndcg_at_20_score",
            "head_1": "standardized_pool_relative_return",
        }:
            raise V8DLambdaRankLossError("V8D head semantics drift")
        if value["target_transform"] != {
            "source": "complete_signal_target_percentile",
            "center": 0.5,
            "winsorization": False,
            "outcome_observable_only_for_supervision": True,
        }:
            raise V8DLambdaRankLossError("V8D target transform drift")
        if value["lambda_rank"] != {
            "relevance": "complete_signal_target_percentile",
            "gain": "two_power_relevance_minus_one",
            "discount": "inverse_log2_position_plus_two",
            "cutoff_fraction": 0.2,
            "score_temperature": 1,
            "normalization": "sum_absolute_delta_ndcg",
            "pair_direction": "strictly_higher_relevance_over_lower",
            "pair_sampling": False,
            "pairwise_chunk_rows": 128,
            "predicted_position_tie_break": "row_id_ascending",
        }:
            raise V8DLambdaRankLossError("V8D relevance/gain/discount drift")
        result = cls(
            lambdarank_weight=float(value["weights"]["lambdarank"]),
            return_weight=float(value["weights"]["return"]),
            cutoff_fraction=float(value["lambda_rank"]["cutoff_fraction"]),
            score_temperature=float(value["lambda_rank"]["score_temperature"]),
            pairwise_chunk_rows=int(value["lambda_rank"]["pairwise_chunk_rows"]),
            return_huber_delta=float(value["return_huber_delta"]),
        )
        if (
            set(value["weights"]) != {"lambdarank", "return"}
            or (
                result.lambdarank_weight,
                result.return_weight,
                result.cutoff_fraction,
                result.score_temperature,
                result.pairwise_chunk_rows,
                result.return_huber_delta,
            )
            != (1.0, 0.1, 0.2, 1.0, 128, 1.0)
        ):
            raise V8DLambdaRankLossError("V8D frozen constants drift")
        return result


@dataclass
class DistributedLambdaRankLoss:
    total: torch.Tensor
    lambdarank_loss: torch.Tensor
    lambda_weight_sum: torch.Tensor
    return_numerator_local: torch.Tensor
    population_count_global: int
    observed_count_global: int
    cutoff_count: int
    active_pair_count: int
    ndcg_at_cutoff: float
    config: LambdaRankLossConfig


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
        raise V8DLambdaRankLossError("empty local signal shard")
    if any(value.ndim != 1 or len(value) != len(score) for value in metadata):
        raise V8DLambdaRankLossError("signal metadata geometry drift")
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


def predicted_positions(score: torch.Tensor, row_id: torch.Tensor) -> torch.Tensor:
    """Return detached zero-based descending positions with a stable tie-break."""

    if score.ndim != 1 or row_id.shape != score.shape or len(score) < 2:
        raise V8DLambdaRankLossError("predicted-position geometry is invalid")
    score_numpy = score.detach().cpu().numpy().astype(np.float64, copy=False)
    rows_numpy = row_id.detach().cpu().numpy().astype(np.int64, copy=False)
    order = np.lexsort((rows_numpy, -score_numpy))
    position = np.empty(len(score), dtype=np.int64)
    position[order] = np.arange(len(score), dtype=np.int64)
    return torch.as_tensor(position, dtype=torch.long, device=score.device)


def lambdarank_ndcg_at_cutoff(
    score: torch.Tensor,
    relevance: torch.Tensor,
    row_id: torch.Tensor,
    *,
    config: LambdaRankLossConfig,
) -> tuple[torch.Tensor, torch.Tensor, int, int, float]:
    """Compute all non-zero Delta-NDCG ordered pairs without pair sampling."""

    if (
        score.ndim != 1
        or relevance.shape != score.shape
        or row_id.shape != score.shape
        or len(score) < 2
        or not torch.isfinite(score).all()
        or not torch.isfinite(relevance).all()
        or relevance.lt(0).any()
        or relevance.gt(1).any()
    ):
        raise V8DLambdaRankLossError("LambdaRank geometry or relevance is invalid")
    count = len(score)
    cutoff = max(1, int(np.ceil(config.cutoff_fraction * count)))
    position = predicted_positions(score, row_id)
    discount = torch.zeros(count, dtype=torch.float32, device=score.device)
    inside = position < cutoff
    discount[inside] = 1.0 / torch.log2(position[inside].float() + 2.0)
    gain = torch.pow(2.0, relevance.float()) - 1.0
    ideal_gain = torch.sort(gain.detach(), descending=True).values
    ideal_position = torch.arange(cutoff, dtype=torch.float32, device=score.device)
    ideal_discount = 1.0 / torch.log2(ideal_position + 2.0)
    ideal_dcg = (ideal_gain[:cutoff] * ideal_discount).sum().clamp_min(1e-12)
    current_dcg = (gain.detach() * discount).sum()
    ndcg = float((current_dcg / ideal_dcg).item())

    numerator = score.sum() * 0.0
    weight_sum = score.new_zeros(())
    active_pairs = 0
    for left in range(0, count, config.pairwise_chunk_rows):
        right = min(left + config.pairwise_chunk_rows, count)
        left_relevance = relevance[left:right, None]
        higher = left_relevance > relevance[None, :]
        gain_difference = gain[left:right, None] - gain[None, :]
        discount_difference = (
            discount[left:right, None] - discount[None, :]
        ).abs()
        weights = (gain_difference * discount_difference / ideal_dcg).detach()
        active = higher & weights.gt(0)
        if bool(active.any()):
            pair_loss = functional.softplus(
                -(score[left:right, None] - score[None, :])
                / config.score_temperature
            )
            numerator = numerator + (weights[active] * pair_loss[active]).sum()
            weight_sum = weight_sum + weights[active].sum()
            active_pairs += int(active.sum().item())
    if active_pairs == 0 or not bool(weight_sum.gt(0)):
        raise V8DLambdaRankLossError("LambdaRank has no active Delta-NDCG pairs")
    return numerator / weight_sum, weight_sum.detach(), cutoff, active_pairs, ndcg


def distributed_full_signal_lambdarank_loss(
    rank_score: torch.Tensor,
    return_prediction: torch.Tensor,
    *,
    target_percentile: torch.Tensor,
    return_target: torch.Tensor,
    outcome_observed: torch.Tensor,
    signal_id: torch.Tensor,
    row_id: torch.Tensor,
    config: LambdaRankLossConfig,
    group: Any = None,
) -> DistributedLambdaRankLoss:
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
        raise V8DLambdaRankLossError("V8D signal geometry drift")
    if not len(rank_score) or outcome_observed.dtype != torch.bool:
        raise V8DLambdaRankLossError("V8D signal is empty or mask is invalid")
    rank_score = rank_score.float()
    return_prediction = return_prediction.float()
    if not torch.isfinite(rank_score).all() or not torch.isfinite(return_prediction).all():
        raise V8DLambdaRankLossError("V8D prediction is nonfinite")

    observed_local = outcome_observed
    if bool(observed_local.any()):
        local_returns = return_target[observed_local].float()
        if not torch.isfinite(local_returns).all():
            raise V8DLambdaRankLossError("V8D return supervision is nonfinite")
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
        raise V8DLambdaRankLossError("DDP ranks process different signal times")
    if len(torch.unique(global_rows)) != len(global_rows):
        raise V8DLambdaRankLossError("global row identity contains duplicates")
    positions = torch.nonzero(global_observed, as_tuple=False).flatten()
    if len(positions) < 2:
        raise V8DLambdaRankLossError(
            "zero-supervision or singleton signal must use the no-grad forward path"
        )
    percentile = global_percentile[positions]
    rank_loss, weight_sum, cutoff, active_pairs, ndcg = lambdarank_ndcg_at_cutoff(
        global_score[positions],
        percentile.detach(),
        global_rows[positions],
        config=config,
    )
    world, _ = _topology(group)
    observed_count = len(positions)
    total = (
        config.lambdarank_weight * rank_loss
        + world * config.return_weight * return_numerator / observed_count
    )
    return DistributedLambdaRankLoss(
        total=total,
        lambdarank_loss=rank_loss.detach(),
        lambda_weight_sum=weight_sum,
        return_numerator_local=return_numerator.detach(),
        population_count_global=sum(counts),
        observed_count_global=observed_count,
        cutoff_count=cutoff,
        active_pair_count=active_pairs,
        ndcg_at_cutoff=ndcg,
        config=config,
    )


def reduce_lambdarank_loss_metrics(
    value: DistributedLambdaRankLoss, *, group: Any = None
) -> dict[str, float | int]:
    return_numerator = value.return_numerator_local.to(torch.float64).clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(return_numerator, op=dist.ReduceOp.SUM, group=group)
    returns = float(return_numerator.item() / value.observed_count_global)
    rank_loss = float(value.lambdarank_loss.item())
    return {
        "total": value.config.lambdarank_weight * rank_loss
        + value.config.return_weight * returns,
        "lambdarank_loss": rank_loss,
        "return_huber": returns,
        "lambda_weight_sum": float(value.lambda_weight_sum.item()),
        "ndcg_at_20": value.ndcg_at_cutoff,
        "cutoff_count": value.cutoff_count,
        "active_pair_count": value.active_pair_count,
        "global_population_rows": value.population_count_global,
        "global_observed_rows": value.observed_count_global,
    }


__all__ = [
    "DistributedLambdaRankLoss",
    "LambdaRankLossConfig",
    "V8DLambdaRankLossError",
    "distributed_full_signal_lambdarank_loss",
    "lambdarank_ndcg_at_cutoff",
    "predicted_positions",
    "reduce_lambdarank_loss_metrics",
]
