"""Stable-rank checkpoint selector for future cross-sectional experiments.

The selector deliberately separates checkpoint selection from the final tail
promotion gate.  It uses only the frozen checkpoint-selection period.  Top20
is an eligibility guardrail, not a quantity to maximize.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Mapping

import numpy as np
import pandas as pd


class NoSelectableCheckpoint(RuntimeError):
    """Raised when no checkpoint passes all pre-registered eligibility gates."""


@dataclass(frozen=True)
class StableSelectorSpec:
    block_count: int = 4
    minimum_positive_rank_blocks: int = 3
    minimum_overall_rank_ic: float = 0.0
    minimum_overall_top20_minus_middle: float = 0.0
    mad_penalty: float = 0.5
    near_best_rule: str = "exact_block_resample_one_se"
    fallback_when_no_checkpoint_is_eligible: bool = False

    def validate(self) -> None:
        if self.block_count < 2:
            raise ValueError("block_count must be at least two")
        if not 1 <= self.minimum_positive_rank_blocks <= self.block_count:
            raise ValueError("minimum_positive_rank_blocks is inconsistent")
        if self.mad_penalty < 0:
            raise ValueError("mad_penalty must be non-negative")
        if self.near_best_rule != "exact_block_resample_one_se":
            raise ValueError("unsupported near-best rule")
        if self.fallback_when_no_checkpoint_is_eligible:
            raise ValueError("stable selector forbids fallback")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_daily_metrics(daily: pd.DataFrame, spec: StableSelectorSpec) -> pd.DataFrame:
    spec.validate()
    required = {"date", "rank_ic", "top20_minus_middle"}
    missing = required.difference(daily.columns)
    if missing:
        raise ValueError(f"daily metrics missing columns: {sorted(missing)}")
    frame = daily.loc[:, sorted(required)].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame = frame.sort_values("date", kind="mergesort").reset_index(drop=True)
    if frame["date"].duplicated().any():
        raise ValueError("daily metrics must have one row per date")
    if len(frame) < spec.block_count:
        raise ValueError("daily metrics have fewer dates than blocks")
    values = frame[["rank_ic", "top20_minus_middle"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("daily metrics contain non-finite values")
    return frame


def _robust_score(values: np.ndarray, penalty: float) -> tuple[float, float, float]:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return median - penalty * mad, median, mad


def _exact_resample_se(values: np.ndarray, penalty: float) -> float:
    """Exact n-out-of-n block-resampling SE of the robust score.

    Four blocks imply only 4**4=256 resamples, so no random seed or Monte
    Carlo approximation is needed.
    """

    count = len(values)
    samples = np.fromiter(
        (
            _robust_score(values[np.asarray(indices, dtype=np.int64)], penalty)[0]
            for indices in product(range(count), repeat=count)
        ),
        dtype=np.float64,
        count=count**count,
    )
    return float(samples.std(ddof=1)) if len(samples) > 1 else 0.0


def checkpoint_block_summary(
    daily: pd.DataFrame,
    *,
    step: int,
    spec: StableSelectorSpec = StableSelectorSpec(),
) -> tuple[dict[str, object], pd.DataFrame]:
    """Summarize one checkpoint using contiguous selection-period date blocks."""

    frame = _validate_daily_metrics(daily, spec)
    positions = np.array_split(np.arange(len(frame), dtype=np.int64), spec.block_count)
    block_rows: list[dict[str, object]] = []
    for block_id, indices in enumerate(positions, start=1):
        block = frame.iloc[indices]
        block_rows.append(
            {
                "step": int(step),
                "block_id": block_id,
                "start_date": block["date"].iloc[0].date().isoformat(),
                "end_date": block["date"].iloc[-1].date().isoformat(),
                "trading_days": int(len(block)),
                "rank_ic": float(block["rank_ic"].mean()),
                "top20_minus_middle": float(block["top20_minus_middle"].mean()),
            }
        )
    blocks = pd.DataFrame(block_rows)
    block_rank = blocks["rank_ic"].to_numpy(dtype=np.float64)
    score, median, mad = _robust_score(block_rank, spec.mad_penalty)
    score_se = _exact_resample_se(block_rank, spec.mad_penalty)
    overall_rank = float(frame["rank_ic"].mean())
    overall_top20 = float(frame["top20_minus_middle"].mean())
    positive_blocks = int((block_rank > 0.0).sum())
    eligible = bool(
        overall_rank > spec.minimum_overall_rank_ic
        and positive_blocks >= spec.minimum_positive_rank_blocks
        and overall_top20 >= spec.minimum_overall_top20_minus_middle
    )
    summary: dict[str, object] = {
        "step": int(step),
        "trading_days": int(len(frame)),
        "overall_rank_ic": overall_rank,
        "overall_top20_minus_middle": overall_top20,
        "positive_rank_blocks": positive_blocks,
        "required_positive_rank_blocks": spec.minimum_positive_rank_blocks,
        "block_rank_ic_median": median,
        "block_rank_ic_mad": mad,
        "robust_rank_score": score,
        "robust_rank_score_exact_resample_se": score_se,
        "eligible": eligible,
        "eligibility_reason": (
            "PASS"
            if eligible
            else ";".join(
                reason
                for condition, reason in (
                    (overall_rank <= spec.minimum_overall_rank_ic, "OVERALL_RANK_IC_GATE"),
                    (
                        positive_blocks < spec.minimum_positive_rank_blocks,
                        "POSITIVE_BLOCK_COUNT_GATE",
                    ),
                    (
                        overall_top20 < spec.minimum_overall_top20_minus_middle,
                        "TOP20_GUARDRAIL",
                    ),
                )
                if condition
            )
        ),
    }
    return summary, blocks


def select_stable_checkpoint(
    candidates: Mapping[int, pd.DataFrame],
    *,
    spec: StableSelectorSpec = StableSelectorSpec(),
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Select the earliest checkpoint within one SE of the best robust score."""

    summaries: list[dict[str, object]] = []
    block_frames: list[pd.DataFrame] = []
    for step in sorted(candidates):
        summary, blocks = checkpoint_block_summary(candidates[step], step=step, spec=spec)
        summaries.append(summary)
        block_frames.append(blocks)
    table = pd.DataFrame(summaries).sort_values("step", kind="mergesort").reset_index(drop=True)
    eligible = table.loc[table["eligible"]].copy()
    if eligible.empty:
        raise NoSelectableCheckpoint("NO_SELECTABLE_CHECKPOINT")
    best_position = eligible["robust_rank_score"].astype(float).idxmax()
    best = eligible.loc[best_position]
    tolerance = float(best["robust_rank_score_exact_resample_se"])
    threshold = float(best["robust_rank_score"]) - tolerance
    near_best = eligible.loc[eligible["robust_rank_score"].astype(float) >= threshold]
    selected_step = int(near_best["step"].min())
    table["near_best_threshold"] = threshold
    table["within_one_se_of_best"] = (
        table["eligible"] & (table["robust_rank_score"].astype(float) >= threshold)
    )
    table["selected"] = table["step"].astype(int).eq(selected_step)
    selected = table.loc[table["selected"]].iloc[0].to_dict()
    selected["raw_best_step"] = int(best["step"])
    selected["selection_rule"] = (
        "eligible_then_max_robust_rank_score_then_earliest_within_exact_resample_one_se"
    )
    return selected, table, pd.concat(block_frames, ignore_index=True)
