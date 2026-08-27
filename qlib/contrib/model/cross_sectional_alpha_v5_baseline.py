"""Streaming same-population Ridge and diagnostic baselines for V5.

The design matrix contains only signal-time observable endpoint values from the
V5 frozen information set. Normal equations are accumulated over observed Train
targets, while every mature PIT row receives a score in validation and temporal
transfer periods.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    V5EvaluationError,
    select_checkpoint,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    DYNAMIC_FEATURES,
    POOL_DYNAMIC_FEATURES,
    SLOW_FEATURES,
    V5RawDataset,
)


class V5BaselineError(RuntimeError):
    """Raised when the Ridge population, feature or target identity drifts."""


@dataclass(frozen=True)
class RidgeFit:
    alphas: tuple[float, ...]
    coefficients: np.ndarray
    observed_train_rows: int
    design_width: int
    objective_identity: str


def select_ridge_alpha(
    rows: Sequence[Mapping[str, Any]],
    strict_selector: Mapping[str, Any],
    fallback_spec: Mapping[str, Any],
) -> tuple[Mapping[str, Any], tuple[float, float, float], bool]:
    """Select Ridge without turning baseline performance into an upstream gate.

    Ridge first uses the candidate's strict January selector.  If every alpha
    violates the strictly-positive Rank-IC constraint, the comparator still
    needs a deterministic, January-only identity.  That baseline-only fallback
    ranks finite rows by Top20-minus-Middle, then Top10-minus-Middle, then the
    smaller alpha.  It does not make the Ridge baseline or PatchTST pass.
    """

    expected_fallback = {
        "enabled": True,
        "primary_field": "valid_top20_minus_middle",
        "top10_tiebreak_field": "valid_top10_minus_middle",
        "final_tiebreak": "smaller_alpha",
        "role": "baseline_identity_only_not_candidate_or_upstream_performance_gate",
    }
    if dict(fallback_spec) != expected_fallback:
        raise V5BaselineError("Ridge no-positive-RankIC fallback contract drift")
    try:
        selected, key = select_checkpoint(rows, strict_selector)
        return selected, key, False
    except V5EvaluationError as error:
        if "no checkpoint satisfies" not in str(error):
            raise V5BaselineError("Ridge strict selector failed unexpectedly") from error
    fields = (
        expected_fallback["primary_field"],
        expected_fallback["top10_tiebreak_field"],
        "alpha",
    )
    eligible: list[tuple[tuple[float, float, float], Mapping[str, Any]]] = []
    for row in rows:
        try:
            top20, top10, alpha = (float(row[field]) for field in fields)
        except (KeyError, TypeError, ValueError) as error:
            raise V5BaselineError("Ridge fallback row is missing a numeric field") from error
        if not np.isfinite([top20, top10, alpha]).all() or alpha <= 0:
            raise V5BaselineError("Ridge fallback row contains a non-finite field")
        eligible.append(((top20, top10, -alpha), row))
    if not eligible:
        raise V5BaselineError("Ridge fallback has no alpha candidates")
    key, selected = max(eligible, key=lambda item: item[0])
    return selected, key, True


def design_width(industry_vocab_size: int) -> int:
    # intercept + dynamic values/available/missing + slow values/available + industry one-hot
    return (
        1
        + 3 * len(DYNAMIC_FEATURES)
        + 2 * len(SLOW_FEATURES)
        + int(industry_vocab_size)
    )


def base_design_width() -> int:
    return 1 + 3 * len(DYNAMIC_FEATURES) + 2 * len(SLOW_FEATURES)


def _scale_numpy(
    raw: np.ndarray, usable: np.ndarray, stats: Mapping[str, Any]
) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float64).copy()
    valid = np.asarray(usable, dtype=bool) & np.isfinite(value)
    if bool(stats["clip"]):
        value = np.clip(value, float(stats["lower"]), float(stats["upper"]))
    value = (value - float(stats["median"])) / float(stats["iqr"])
    value[~valid] = 0.0
    return value


def _indices_by_symbol(dataset: V5RawDataset) -> Iterator[tuple[int, np.ndarray]]:
    order = np.argsort(dataset.symbol_positions, kind="stable")
    values = dataset.symbol_positions[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(values)) + 1, len(order)]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        indices = order[left:right]
        yield int(values[left]), indices


def _endpoint_base_design(
    dataset: V5RawDataset,
    scalers: Mapping[str, Any],
    indices: np.ndarray,
    *,
    industry_vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct dense numeric features plus a sparse industry coordinate."""

    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or not len(indices):
        raise V5BaselineError("endpoint design received an empty index set")
    positions = dataset.symbol_positions[indices]
    if len(np.unique(positions)) != 1:
        raise V5BaselineError("endpoint design chunk must contain one stock")
    position = int(positions[0])
    ends = dataset.ends[indices]
    arrays = dataset._arrays(position)
    dynamic_values: list[np.ndarray] = []
    dynamic_available: list[np.ndarray] = []
    dynamic_missing: list[np.ndarray] = []
    raw_ret5: np.ndarray | None = None
    for feature in DYNAMIC_FEATURES:
        if feature in POOL_DYNAMIC_FEATURES:
            raw = np.asarray(getattr(dataset.overlay, feature)[ends], dtype=np.float64)
            available = np.isfinite(raw)
            missing = ~available
        else:
            raw = np.asarray(arrays[feature][ends], dtype=np.float64)
            available = np.asarray(arrays[f"{feature}__available"][ends] > 0.5)
            missing = np.asarray(arrays[f"{feature}__data_missing"][ends] > 0.5)
        usable = available & ~missing & np.isfinite(raw)
        dynamic_values.append(_scale_numpy(raw, usable, scalers["dynamic"][feature]))
        dynamic_available.append(available.astype(np.float64))
        dynamic_missing.append((missing | ~np.isfinite(raw)).astype(np.float64))
        if feature == "stock_ret_5":
            raw_ret5 = np.where(usable, raw, 0.0)

    ordinals = dataset.overlay.session_ordinal[ends]
    slow_values: list[np.ndarray] = []
    slow_available: list[np.ndarray] = []
    for feature in SLOW_FEATURES:
        if feature == "turnover_t1":
            raw = np.asarray(
                dataset.overlay.turnover_t1[position, ordinals], dtype=np.float64
            )
            available = np.asarray(
                dataset.overlay.turnover_t1_available[position, ordinals], dtype=bool
            ) & np.isfinite(raw)
        else:
            raw = np.asarray(arrays[feature][ends], dtype=np.float64)
            available = (
                (arrays[f"{feature}__available"][ends] > 0.5)
                & (arrays[f"{feature}__data_missing"][ends] <= 0.5)
                & np.isfinite(raw)
            )
        slow_values.append(_scale_numpy(raw, available, scalers["slow"][feature]))
        slow_available.append(available.astype(np.float64))

    industry = np.asarray(arrays["industry_id"][ends], dtype=np.int64)
    if np.any((industry < 0) | (industry >= industry_vocab_size)):
        raise V5BaselineError("endpoint PIT industry escaped vocabulary")
    width = base_design_width()
    design = np.zeros((len(indices), width), dtype=np.float64)
    cursor = 0
    design[:, cursor] = 1.0
    cursor += 1
    for values in (
        dynamic_values,
        dynamic_available,
        dynamic_missing,
        slow_values,
        slow_available,
    ):
        count = len(values)
        design[:, cursor : cursor + count] = np.column_stack(values)
        cursor += count
    if cursor != width or not np.isfinite(design).all() or raw_ret5 is None:
        raise V5BaselineError("endpoint Ridge design geometry drift")
    return design, industry, raw_ret5.astype(np.float64, copy=False)


def endpoint_design(
    dataset: V5RawDataset,
    scalers: Mapping[str, Any],
    indices: np.ndarray,
    *,
    industry_vocab_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the explicit design, primarily for bounded parity tests."""

    base, industry, ret5 = _endpoint_base_design(
        dataset,
        scalers,
        indices,
        industry_vocab_size=industry_vocab_size,
    )
    design = np.zeros(
        (len(base), design_width(industry_vocab_size)), dtype=np.float64
    )
    design[:, : base.shape[1]] = base
    design[
        np.arange(len(base)), base.shape[1] + industry
    ] = 1.0
    return design, ret5


def fit_streaming_ridge(
    dataset: V5RawDataset,
    scalers: Mapping[str, Any],
    *,
    industry_vocab_size: int,
    alphas: Sequence[float],
    chunk_rows: int = 32768,
) -> RidgeFit:
    """Fit normalized-objective Ridge on observed Train targets only."""

    candidates = tuple(float(value) for value in alphas)
    if not candidates or any(
        value <= 0 or not np.isfinite(value) for value in candidates
    ):
        raise V5BaselineError("Ridge alpha grid must be finite and positive")
    if len(set(candidates)) != len(candidates) or chunk_rows <= 0:
        raise V5BaselineError("Ridge alpha/chunk identity drift")
    width = design_width(industry_vocab_size)
    base_width = base_design_width()
    base_xtx = np.zeros((base_width, base_width), dtype=np.float64)
    base_industry_xtx = np.zeros(
        (base_width, industry_vocab_size), dtype=np.float64
    )
    industry_counts = np.zeros(industry_vocab_size, dtype=np.float64)
    base_xty = np.zeros(base_width, dtype=np.float64)
    industry_xty = np.zeros(industry_vocab_size, dtype=np.float64)
    rows = 0
    target_stats = scalers["targets"]
    center = float(target_stats["pool_relative_center"])
    scale = float(target_stats["common_iqr"])
    observed = dataset.target_observed
    target = dataset.references["target_pool_relative"].to_numpy(dtype=np.float64)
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
            y = (target[chunk] - center) / scale
            if not np.isfinite(y).all():
                raise V5BaselineError("observed Ridge target is non-finite")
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
        raise V5BaselineError("Ridge Train population is underdetermined")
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
    coefficients = []
    for alpha in candidates:
        system = xtx.copy()
        system.flat[:: width + 1] += alpha * penalty
        try:
            coefficients.append(np.linalg.solve(system, xty))
        except np.linalg.LinAlgError as error:
            raise V5BaselineError(f"Ridge solve failed at alpha={alpha}") from error
    result = np.column_stack(coefficients)
    if not np.isfinite(result).all():
        raise V5BaselineError("Ridge coefficient is non-finite")
    return RidgeFit(
        alphas=candidates,
        coefficients=result,
        observed_train_rows=rows,
        design_width=width,
        objective_identity="mean_squared_error_plus_alpha_l2_no_intercept_penalty",
    )


def predict_ridge_and_diagnostics(
    dataset: V5RawDataset,
    scalers: Mapping[str, Any],
    fit: RidgeFit,
    *,
    industry_vocab_size: int,
    chunk_rows: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.empty((len(dataset), len(fit.alphas)), dtype=np.float64)
    momentum = np.empty(len(dataset), dtype=np.float64)
    for _, symbol_indices in _indices_by_symbol(dataset):
        for left in range(0, len(symbol_indices), chunk_rows):
            chunk = symbol_indices[left : left + chunk_rows]
            design, industry, ret5 = _endpoint_base_design(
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
            momentum[chunk] = ret5
    target = scalers["targets"]
    scores = scores * float(target["common_iqr"]) + float(
        target["pool_relative_center"]
    )
    if not np.isfinite(scores).all() or not np.isfinite(momentum).all():
        raise V5BaselineError("full-population baseline score is non-finite")
    return scores, momentum


def baseline_prediction_frame(
    dataset: V5RawDataset,
    score: np.ndarray,
    *,
    score_name: str,
) -> pd.DataFrame:
    values = np.asarray(score, dtype=np.float64)
    if values.shape != (len(dataset),) or not np.isfinite(values).all():
        raise V5BaselineError("baseline score population drift")
    reference = dataset.references
    observed = reference["target_observed"].to_numpy(dtype=bool)
    target = reference["target_pool_relative"].to_numpy(dtype=np.float32).copy()
    residual_target = reference["target_stock_residual"].to_numpy(
        dtype=np.float32
    ).copy()
    target[~observed] = np.nan
    residual_target[~observed] = np.nan
    raw_target = reference["price_return"].to_numpy(dtype=np.float32).copy()
    raw_target[~observed] = np.nan
    result = pd.DataFrame(
        {
            "calendar_index": reference["signal_offset"].to_numpy(dtype=np.int32),
            "symbol_position": reference["symbol_position"].to_numpy(dtype=np.int32),
            "date": dataset.provider.calendar[
                reference["signal_offset"].to_numpy(dtype=np.int64)
            ]
            .normalize()
            .strftime("%Y-%m-%d"),
            "industry_id": reference["industry_id"].to_numpy(dtype=np.int16),
            score_name: values,
            "prediction": values,
            "target": target,
            "residual_target": residual_target,
            "raw_target": raw_target,
            "signal_population_member": True,
            "raw_price_outcome_observed": reference[
                "raw_price_outcome_observed"
            ].to_numpy(dtype=bool),
            "target_observed": observed,
            "price_outcome_observed": observed,
            "execution_state": reference["execution_state"].astype(str).to_numpy(),
        }
    )
    if result.duplicated(["calendar_index", "symbol_position"]).any():
        raise V5BaselineError("baseline prediction identity contains duplicates")
    return result


__all__ = [
    "RidgeFit",
    "V5BaselineError",
    "base_design_width",
    "baseline_prediction_frame",
    "design_width",
    "endpoint_design",
    "fit_streaming_ridge",
    "predict_ridge_and_diagnostics",
    "select_ridge_alpha",
]
