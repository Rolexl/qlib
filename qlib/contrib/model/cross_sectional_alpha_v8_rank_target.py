"""Rank-target regression objective for the frozen V7 PIT population.

The existing two scalar heads are re-labelled without changing model capacity:
head 0 predicts the complete-signal target percentile and head 1 predicts the
standardized pool-relative 120-minute return.  Every DDP logical update still
represents one complete signal-time population; future observability is only a
supervision mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional

from qlib.contrib.model.cross_sectional_alpha_v5_baseline import (
    RidgeFit,
    V5BaselineError,
    _endpoint_base_design,
    _indices_by_symbol,
    base_design_width,
    design_width,
)


class V8RankTargetLossError(RuntimeError):
    """Raised when the frozen rank-target objective drifts."""


@dataclass(frozen=True)
class RankTargetLossConfig:
    rank_weight: float
    return_weight: float
    rank_huber_delta: float
    return_huber_delta: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RankTargetLossConfig":
        if set(value) != {"type", "heads", "weights", "huber_delta"}:
            raise V8RankTargetLossError("rank-target loss top-level drift")
        if value["type"] != "rank_target_regression_with_weak_return":
            raise V8RankTargetLossError("rank-target loss identity drift")
        if value["heads"] != {
            "head_0": "target_percentile",
            "head_1": "standardized_pool_relative_return",
        }:
            raise V8RankTargetLossError("rank-target head semantics drift")
        if set(value["weights"]) != {"rank", "return"} or set(
            value["huber_delta"]
        ) != {"rank", "return"}:
            raise V8RankTargetLossError("rank-target parameter labels drift")
        result = cls(
            rank_weight=float(value["weights"]["rank"]),
            return_weight=float(value["weights"]["return"]),
            rank_huber_delta=float(value["huber_delta"]["rank"]),
            return_huber_delta=float(value["huber_delta"]["return"]),
        )
        if (
            (result.rank_weight, result.return_weight) != (1.0, 0.1)
            or result.rank_huber_delta != 1.0
            or result.return_huber_delta != 1.0
        ):
            raise V8RankTargetLossError("rank-target frozen constants drift")
        return result


@dataclass
class DistributedRankTargetLoss:
    total: torch.Tensor
    rank_numerator_local: torch.Tensor
    return_numerator_local: torch.Tensor
    population_count_global: int
    observed_count_global: int
    config: RankTargetLossConfig


def _global_count(value: int, *, device: torch.device, group: Any = None) -> int:
    count = torch.tensor(value, dtype=torch.int64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(count, op=dist.ReduceOp.SUM, group=group)
    return int(count.item())


def distributed_rank_target_loss(
    rank_prediction: torch.Tensor,
    return_prediction: torch.Tensor,
    *,
    target_percentile: torch.Tensor,
    return_target: torch.Tensor,
    outcome_observed: torch.Tensor,
    signal_id: torch.Tensor,
    config: RankTargetLossConfig,
    group: Any = None,
) -> DistributedRankTargetLoss:
    """Compute the exact observed-row mean under DDP gradient averaging."""

    tensors = (
        rank_prediction,
        return_prediction,
        target_percentile,
        return_target,
        outcome_observed,
        signal_id,
    )
    if any(value.ndim != 1 for value in tensors) or len({len(v) for v in tensors}) != 1:
        raise V8RankTargetLossError("rank-target signal geometry drift")
    if not len(rank_prediction) or outcome_observed.dtype != torch.bool:
        raise V8RankTargetLossError("rank-target signal is empty or mask is invalid")
    rank_prediction = rank_prediction.float()
    return_prediction = return_prediction.float()
    if not torch.isfinite(rank_prediction).all() or not torch.isfinite(
        return_prediction
    ).all():
        raise V8RankTargetLossError("rank-target prediction is nonfinite")

    # Every rank must process a shard of the same complete signal-time cell.
    local_min = signal_id.long().min()
    local_max = signal_id.long().max()
    if int(local_min.item()) != int(local_max.item()):
        raise V8RankTargetLossError("rank-local batch mixes signal times")
    if dist.is_available() and dist.is_initialized():
        low, high = local_min.clone(), local_max.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN, group=group)
        dist.all_reduce(high, op=dist.ReduceOp.MAX, group=group)
        if int(low.item()) != int(high.item()):
            raise V8RankTargetLossError("DDP ranks process different signal times")

    observed = outcome_observed
    if bool(observed.any()):
        percentile = target_percentile[observed].float()
        returns = return_target[observed].float()
        if (
            not torch.isfinite(percentile).all()
            or not torch.isfinite(returns).all()
            or percentile.lt(0).any()
            or percentile.gt(1).any()
        ):
            raise V8RankTargetLossError("observed rank-target supervision is invalid")
        rank_numerator = functional.huber_loss(
            rank_prediction[observed],
            percentile,
            delta=config.rank_huber_delta,
            reduction="sum",
        )
        return_numerator = functional.huber_loss(
            return_prediction[observed],
            returns,
            delta=config.return_huber_delta,
            reduction="sum",
        )
    else:
        graph_zero = (rank_prediction.sum() + return_prediction.sum()) * 0.0
        rank_numerator = graph_zero
        return_numerator = graph_zero

    population_count = _global_count(len(rank_prediction), device=rank_prediction.device, group=group)
    observed_count = _global_count(int(observed.sum().item()), device=rank_prediction.device, group=group)
    if observed_count <= 0:
        raise V8RankTargetLossError(
            "zero-supervision signal must use the no-grad forward path"
        )
    world = dist.get_world_size(group) if dist.is_available() and dist.is_initialized() else 1
    scale = world / observed_count
    total = scale * (
        config.rank_weight * rank_numerator
        + config.return_weight * return_numerator
    )
    return DistributedRankTargetLoss(
        total=total,
        rank_numerator_local=rank_numerator.detach(),
        return_numerator_local=return_numerator.detach(),
        population_count_global=population_count,
        observed_count_global=observed_count,
        config=config,
    )


def reduce_rank_target_loss_metrics(
    value: DistributedRankTargetLoss, *, group: Any = None
) -> dict[str, float | int]:
    numerators = torch.stack(
        (value.rank_numerator_local, value.return_numerator_local)
    ).to(torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(numerators, op=dist.ReduceOp.SUM, group=group)
    rank = float(numerators[0].item() / value.observed_count_global)
    returns = float(numerators[1].item() / value.observed_count_global)
    return {
        "total": value.config.rank_weight * rank
        + value.config.return_weight * returns,
        "rank_huber": rank,
        "return_huber": returns,
        "global_population_rows": value.population_count_global,
        "global_observed_rows": value.observed_count_global,
    }


def fit_streaming_rank_ridge(
    dataset: Any,
    scalers: Mapping[str, Any],
    *,
    industry_vocab_size: int,
    alphas: Sequence[float],
    chunk_rows: int = 32768,
) -> RidgeFit:
    """Fit the frozen endpoint Ridge directly to complete-signal percentile.

    This intentionally mirrors the governed return-Ridge design and solver.
    The only semantic change is the observed Train target: ``target_percentile``
    in [0, 1], with no return scaling or future-population redefinition.
    """

    candidates = tuple(float(value) for value in alphas)
    if not candidates or any(
        value <= 0 or not np.isfinite(value) for value in candidates
    ):
        raise V5BaselineError("Rank-Ridge alpha grid must be finite and positive")
    if len(set(candidates)) != len(candidates) or chunk_rows <= 0:
        raise V5BaselineError("Rank-Ridge alpha/chunk identity drift")
    width = design_width(industry_vocab_size)
    base_width = base_design_width()
    base_xtx = np.zeros((base_width, base_width), dtype=np.float64)
    base_industry_xtx = np.zeros(
        (base_width, industry_vocab_size), dtype=np.float64
    )
    industry_counts = np.zeros(industry_vocab_size, dtype=np.float64)
    base_xty = np.zeros(base_width, dtype=np.float64)
    industry_xty = np.zeros(industry_vocab_size, dtype=np.float64)
    observed = np.asarray(dataset.target_observed, dtype=bool)
    target = dataset.references["target_percentile"].to_numpy(dtype=np.float64)
    rows = 0
    for _, symbol_indices in _indices_by_symbol(dataset):
        selected = symbol_indices[observed[symbol_indices]]
        for left in range(0, len(selected), chunk_rows):
            chunk = selected[left : left + chunk_rows]
            if not len(chunk):
                continue
            design, industry, _ = _endpoint_base_design(
                dataset,
                scalers,
                chunk,
                industry_vocab_size=industry_vocab_size,
            )
            y = target[chunk]
            if (
                not np.isfinite(y).all()
                or np.any(y < 0.0)
                or np.any(y > 1.0)
            ):
                raise V5BaselineError("observed Rank-Ridge target is invalid")
            base_xtx += design.T @ design
            base_xty += design.T @ y
            np.add.at(industry_counts, industry, 1.0)
            np.add.at(industry_xty, industry, y)
            for identity in np.unique(industry):
                base_industry_xtx[:, identity] += design[
                    industry == identity
                ].sum(axis=0)
            rows += len(chunk)
    if rows <= width:
        raise V5BaselineError("Rank-Ridge Train population is underdetermined")
    xtx = np.zeros((width, width), dtype=np.float64)
    xtx[:base_width, :base_width] = base_xtx
    xtx[:base_width, base_width:] = base_industry_xtx
    xtx[base_width:, :base_width] = base_industry_xtx.T
    xtx[base_width:, base_width:] = np.diag(industry_counts)
    xty = np.concatenate((base_xty, industry_xty))
    xtx /= rows
    xty /= rows
    penalty = np.ones(width, dtype=np.float64)
    penalty[0] = 0.0
    coefficients: list[np.ndarray] = []
    for alpha in candidates:
        system = xtx.copy()
        system.flat[:: width + 1] += alpha * penalty
        try:
            coefficients.append(np.linalg.solve(system, xty))
        except np.linalg.LinAlgError as error:
            raise V5BaselineError(
                f"Rank-Ridge solve failed at alpha={alpha}"
            ) from error
    matrix = np.column_stack(coefficients)
    if not np.isfinite(matrix).all():
        raise V5BaselineError("Rank-Ridge coefficient is non-finite")
    return RidgeFit(
        alphas=candidates,
        coefficients=matrix,
        observed_train_rows=rows,
        design_width=width,
        objective_identity=(
            "target_percentile_mean_squared_error_plus_alpha_l2_"
            "no_intercept_penalty"
        ),
    )


def predict_streaming_rank_ridge(
    dataset: Any,
    scalers: Mapping[str, Any],
    fit: RidgeFit,
    *,
    industry_vocab_size: int,
    chunk_rows: int = 32768,
) -> np.ndarray:
    """Score every PIT member without applying return-target inverse scaling."""

    scores = np.empty((len(dataset), len(fit.alphas)), dtype=np.float64)
    for _, symbol_indices in _indices_by_symbol(dataset):
        for left in range(0, len(symbol_indices), chunk_rows):
            chunk = symbol_indices[left : left + chunk_rows]
            design, industry, _ = _endpoint_base_design(
                dataset,
                scalers,
                chunk,
                industry_vocab_size=industry_vocab_size,
            )
            base_width = design.shape[1]
            scores[chunk] = (
                design @ fit.coefficients[:base_width]
                + fit.coefficients[base_width + industry]
            )
    if not np.isfinite(scores).all():
        raise V5BaselineError("full-population Rank-Ridge score is non-finite")
    return scores


__all__ = [
    "DistributedRankTargetLoss",
    "RankTargetLossConfig",
    "V8RankTargetLossError",
    "distributed_rank_target_loss",
    "fit_streaming_rank_ridge",
    "predict_streaming_rank_ridge",
    "reduce_rank_target_loss_metrics",
]
