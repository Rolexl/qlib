"""Time-safe datasets for the bounded 240/480-minute index market experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset

from qlib.contrib.data.absolute_return_direct_v1.dataset import scaler_sha256
from qlib.contrib.data.absolute_return_index_market_state_v1 import (
    RawIndexMarketDatasetV1,
    ScaledIndexMarketDatasetV1,
    fit_index_market_scalers_v1,
)
from qlib.contrib.data.absolute_return_index_target_alignment_v1 import (
    segment_maturity_mask,
)
from qlib.contrib.data.absolute_return_market_residual_v1.dataset import (
    CourageStrictV2Dataset,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
)


EXPERIMENT_ID: Final[str] = "absolute_return_index_calibrated_240_480_v1"
FOCUS_HORIZONS: Final[tuple[int, int]] = (240, 480)
FOCUS_POSITIONS: Final[tuple[int, int]] = tuple(HORIZONS_V2.index(h) for h in FOCUS_HORIZONS)
ORIGINS: Final[dict[str, dict[str, tuple[str, str]]]] = {
    "origin_2026_01": {
        "train": ("2025-07-01", "2025-11-03"),
        "valid_select": ("2025-11-03", "2025-12-01"),
        "calibration": ("2025-12-01", "2026-01-05"),
        "evaluation": ("2026-01-05", "2026-02-02"),
    },
    "origin_2026_02": {
        "train": ("2025-07-01", "2025-12-01"),
        "valid_select": ("2025-12-01", "2026-01-05"),
        "calibration": ("2026-01-05", "2026-02-02"),
        "evaluation": ("2026-02-02", "2026-03-02"),
    },
    "origin_2026_03": {
        "train": ("2025-07-01", "2026-01-05"),
        "valid_select": ("2026-01-05", "2026-02-02"),
        "calibration": ("2026-02-02", "2026-03-02"),
        "evaluation": ("2026-03-02", "2026-04-01"),
    },
}


class AbsoluteReturnIndexCalibratedDataError(RuntimeError):
    """Raised when split-local label maturity or experiment identity drifts."""


class TimeSafeRawIndexMarketDataset(TorchDataset[dict[str, torch.Tensor]]):
    """Apply split-local target maturity before exposing any market sample."""

    def __init__(self, *, project_root: Path, raw: RawIndexMarketDatasetV1) -> None:
        self.project_root = project_root.resolve()
        self.raw = raw
        maturity = segment_maturity_mask(self.project_root, raw)
        original = np.asarray(raw.overlay.target_valid[raw.ends], dtype=bool)
        corrected = original & maturity
        keep = corrected[:, list(FOCUS_POSITIONS)].any(axis=1)
        self.raw_indices = np.flatnonzero(keep).astype(np.int64)
        self.corrected_masks = corrected[keep]
        self.ends = raw.ends[keep]
        self.provider = raw.provider
        self.calendar = raw.calendar
        self.overlay = raw.overlay
        self.external = raw.external
        self.start, self.end = raw.start, raw.end
        self.excluded_by_maturity = {
            str(h): int(np.sum(original[:, p] & ~maturity[:, p]))
            for p, h in enumerate(HORIZONS_V2)
        }
        if not len(self.ends):
            raise AbsoluteReturnIndexCalibratedDataError("segment has no mature focus target")

    def __len__(self) -> int:
        return len(self.raw_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.raw[int(self.raw_indices[index])]
        mask = torch.from_numpy(self.corrected_masks[index].copy())
        target = item["market_targets"].clone()
        raw_target = item["raw_market_targets"].clone()
        target[~mask] = 0.0
        raw_target[~mask] = 0.0
        return item | {
            "market_targets": target,
            "raw_market_targets": raw_target,
            "market_target_mask": mask,
        }


class IndexCalibratedDataset:
    def __init__(self, *, project_root: Path, origin: str) -> None:
        if origin not in ORIGINS:
            raise AbsoluteReturnIndexCalibratedDataError(f"unknown origin: {origin}")
        if ORIGINS[origin]["evaluation"][1] > "2026-04-01":
            raise AbsoluteReturnIndexCalibratedDataError("experiment crossed April")
        self.project_root = project_root.resolve()
        self.base = CourageStrictV2Dataset(
            provider_root=self.project_root / "data/absolute_return_direct_v1/qlib_provider",
            overlay_root=self.project_root
            / "data/absolute_return_market_residual_v1/train_march_market_overlay",
            segments=ORIGINS[origin],
        )
        self.external_root = (
            self.project_root / "data/absolute_return_index_market_state_v1/index_overlay"
        )

    def prepare_market(self, segment: str, *, scalers: dict[str, Any] | None = None):
        raw = RawIndexMarketDatasetV1(
            base=self.base.prepare_market(segment), overlay_root=self.external_root
        )
        safe = TimeSafeRawIndexMarketDataset(project_root=self.project_root, raw=raw)
        return safe if scalers is None else ScaledIndexMarketDatasetV1(raw=safe, scalers=scalers)


def make_origin_dataset(project_root: Path, origin: str) -> IndexCalibratedDataset:
    return IndexCalibratedDataset(project_root=project_root, origin=origin)


def fit_time_safe_scalers(raw: TimeSafeRawIndexMarketDataset) -> dict[str, Any]:
    """Fit all learned statistics from the mature Train targets only."""
    result = fit_index_market_scalers_v1(raw)
    stats: dict[str, dict[str, Any]] = {}
    means: dict[str, float] = {}
    medians: dict[str, float] = {}
    from qlib.contrib.data.absolute_return_direct_v1.dataset import _stats

    for position, horizon in enumerate(HORIZONS_V2):
        usable = raw.corrected_masks[:, position]
        values = np.asarray(raw.overlay.target[raw.ends[usable], position], dtype=np.float64)
        if not len(values):
            raise AbsoluteReturnIndexCalibratedDataError(f"empty mature Train target: {horizon}")
        stats[str(horizon)] = _stats(values, clip=False)
        means[str(horizon)] = float(values.mean())
        medians[str(horizon)] = float(np.median(values))
    result.update(
        {
            "schema_version": "absolute_return_index_calibrated_240_480_scalers_v1",
            "market_targets": stats,
            "market_target_mean": means,
            "market_target_median": medians,
            "segment_maturity_applied": True,
            "focus_horizons": list(FOCUS_HORIZONS),
            "april_read": False,
            "may_read": False,
            "june_read": False,
        }
    )
    result.pop("scaler_sha256", None)
    result["scaler_sha256"] = scaler_sha256(result)
    return result


__all__ = [
    "EXPERIMENT_ID",
    "FOCUS_HORIZONS",
    "FOCUS_POSITIONS",
    "ORIGINS",
    "AbsoluteReturnIndexCalibratedDataError",
    "IndexCalibratedDataset",
    "TimeSafeRawIndexMarketDataset",
    "fit_time_safe_scalers",
    "make_origin_dataset",
]
