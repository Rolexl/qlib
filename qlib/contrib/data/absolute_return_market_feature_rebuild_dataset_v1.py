"""Variant datasets for the paired market feature rebuild experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset

from qlib.contrib.data.absolute_return_direct_v1.dataset import _merged_intervals, _scale, _stats, scaler_sha256
from qlib.contrib.data.absolute_return_index_calibrated_240_480_v1 import (
    FOCUS_HORIZONS,
    FOCUS_POSITIONS,
    IndexCalibratedDataset,
    fit_time_safe_scalers,
)
from qlib.contrib.data.absolute_return_index_market_state_v1 import ALL_MARKET_FEATURES_V1
from qlib.contrib.data.absolute_return_market_feature_rebuild_v1 import ETF_FEATURES, OVERLAY_FEATURES, _sha256


VARIANT_FEATURES: Final[dict[str, tuple[str, ...]]] = {
    "control31": tuple(ALL_MARKET_FEATURES_V1),
    "etf46": (*ALL_MARKET_FEATURES_V1, *ETF_FEATURES),
    "enhanced54": (*ALL_MARKET_FEATURES_V1, *OVERLAY_FEATURES),
}
SEGMENTS: Final[dict[str, tuple[str, str]]] = {
    "train": ("2025-07-01", "2025-11-03"),
    "valid_select": ("2025-11-03", "2025-12-01"),
    "calibration": ("2025-12-01", "2026-01-05"),
    "evaluation": ("2026-01-05", "2026-02-02"),
}


class MarketFeatureDatasetError(RuntimeError):
    pass


class FeatureOverlay:
    def __init__(self, root: Path, provider) -> None:
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise MarketFeatureDatasetError("feature overlay manifest absent")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("decision") != "PASS_RESEARCH_ETF_AND_PIT_INDUSTRY_OVERLAY":
            raise MarketFeatureDatasetError("feature overlay not accepted")
        if self.manifest.get("april_2026_or_later_read"):
            raise MarketFeatureDatasetError("future data entered overlay")
        records = {item["path"]: item for item in self.manifest["files"]}
        for name in ("calendar_ns.npy", "context.npy", "available.npy", "missing.npy"):
            if name not in records or _sha256(self.root / name) != records[name]["sha256"]:
                raise MarketFeatureDatasetError(f"overlay hash drift: {name}")
        calendar = np.load(self.root / "calendar_ns.npy", mmap_mode="r")
        expected = provider.calendar.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        if not np.array_equal(calendar, expected):
            raise MarketFeatureDatasetError("overlay calendar drift")
        self.context = np.load(self.root / "context.npy", mmap_mode="r")
        self.available = np.load(self.root / "available.npy", mmap_mode="r")
        self.missing = np.load(self.root / "missing.npy", mmap_mode="r")
        if self.context.shape != (len(expected), len(OVERLAY_FEATURES)):
            raise MarketFeatureDatasetError("overlay geometry drift")


class RawMarketVariant(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(self, *, base, feature_overlay: FeatureOverlay, variant: str) -> None:
        if variant not in VARIANT_FEATURES:
            raise MarketFeatureDatasetError(f"unknown variant: {variant}")
        self.base, self.feature_overlay, self.variant = base, feature_overlay, variant
        self.extra_count = len(VARIANT_FEATURES[variant]) - len(ALL_MARKET_FEATURES_V1)
        self.ends, self.calendar, self.provider, self.overlay = base.ends, base.calendar, base.provider, base.overlay
        self.start, self.end = base.start, base.end
        self.corrected_masks = base.corrected_masks
        self.excluded_by_maturity = base.excluded_by_maturity

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.base[index]
        if self.extra_count == 0:
            return item
        end = int(item["calendar_index"]); start = end - 1199
        values = np.asarray(self.feature_overlay.context[start:end + 1, :self.extra_count], dtype=np.float32).copy()
        available = np.asarray(self.feature_overlay.available[start:end + 1, :self.extra_count], dtype=bool).copy()
        missing = np.asarray(self.feature_overlay.missing[start:end + 1, :self.extra_count], dtype=bool).copy()
        return item | {
            "market_values": torch.cat((item["market_values"], torch.from_numpy(values)), dim=1),
            "market_available": torch.cat((item["market_available"], torch.from_numpy(available)), dim=1),
            "market_missing": torch.cat((item["market_missing"], torch.from_numpy(missing)), dim=1),
        }


class ScaledMarketVariant(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(self, *, raw: RawMarketVariant, scalers: dict[str, Any]) -> None:
        self.raw, self.scalers = raw, scalers

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.raw[index]
        values = item["market_values"].clone()
        _scale(values, item["market_available"] & ~item["market_missing"], [self.scalers["market_dynamic"][name] for name in VARIANT_FEATURES[self.raw.variant]])
        targets = item["market_targets"].clone()
        for local, horizon in enumerate(FOCUS_HORIZONS):
            source = FOCUS_POSITIONS[local]
            if item["market_target_mask"][source]:
                stats = self.scalers["market_targets"][str(horizon)]
                targets[source] = (targets[source] - stats["median"]) / stats["iqr"]
            else:
                targets[source] = 0.0
        return item | {"market_values": values, "market_targets": targets}


class MarketFeatureRebuildDataset:
    def __init__(self, *, project_root: Path, variant: str) -> None:
        self.project_root, self.variant = project_root.resolve(), variant
        base = IndexCalibratedDataset(project_root=self.project_root, origin="origin_2026_01")
        # The original January origin has exactly the same four bounded segments.
        self.base = base
        self.overlay_root = self.project_root / "data/absolute_return_market_feature_rebuild_v1/market_overlay"

    def prepare(self, segment: str, *, scalers: dict[str, Any] | None = None):
        raw_base = self.base.prepare_market(segment)
        overlay = FeatureOverlay(self.overlay_root, raw_base.provider)
        raw = RawMarketVariant(base=raw_base, feature_overlay=overlay, variant=self.variant)
        return raw if scalers is None else ScaledMarketVariant(raw=raw, scalers=scalers)


def fit_variant_scalers(raw: RawMarketVariant) -> dict[str, Any]:
    base_scalers = fit_time_safe_scalers(raw.base)
    chunks = {name: [] for name in VARIANT_FEATURES[raw.variant]}
    base_values = np.concatenate((raw.base.overlay.context, raw.base.external.context), axis=1)
    base_available = np.concatenate((raw.base.overlay.context_available, raw.base.external.available), axis=1)
    base_missing = np.concatenate((raw.base.overlay.context_missing, raw.base.external.missing), axis=1)
    if raw.extra_count:
        values = np.concatenate((base_values, raw.feature_overlay.context[:, :raw.extra_count]), axis=1)
        available = np.concatenate((base_available, raw.feature_overlay.available[:, :raw.extra_count]), axis=1)
        missing = np.concatenate((base_missing, raw.feature_overlay.missing[:, :raw.extra_count]), axis=1)
    else:
        values, available, missing = base_values, base_available, base_missing
    for start, stop in _merged_intervals(raw.ends):
        for position, name in enumerate(VARIANT_FEATURES[raw.variant]):
            part = np.asarray(values[start:stop, position])
            usable = available[start:stop, position] & ~missing[start:stop, position] & np.isfinite(part)
            if usable.any():
                chunks[name].append(part[usable].astype(np.float64))
    base_scalers.update({
        "schema_version": "absolute_return_market_feature_variant_scalers_v1",
        "variant": raw.variant,
        "market_feature_order": list(VARIANT_FEATURES[raw.variant]),
        "market_dynamic": {name: _stats(np.concatenate(parts), clip=True) for name, parts in chunks.items()},
        "feature_overlay_manifest_sha256": _sha256(raw.feature_overlay.root / "manifest.json"),
        "april_2026_or_later_read": False,
    })
    base_scalers.pop("scaler_sha256", None)
    base_scalers["scaler_sha256"] = scaler_sha256(base_scalers)
    return base_scalers


def terminal_design(raw: RawMarketVariant, scalers: dict[str, Any]) -> np.ndarray:
    ends = raw.ends
    base_values = np.concatenate((raw.base.overlay.context[ends], raw.base.external.context[ends]), axis=1)
    base_available = np.concatenate((raw.base.overlay.context_available[ends], raw.base.external.available[ends]), axis=1)
    base_missing = np.concatenate((raw.base.overlay.context_missing[ends], raw.base.external.missing[ends]), axis=1)
    if raw.extra_count:
        values = np.concatenate((base_values, raw.feature_overlay.context[ends, :raw.extra_count]), axis=1).astype(np.float64)
        available = np.concatenate((base_available, raw.feature_overlay.available[ends, :raw.extra_count]), axis=1)
        missing = np.concatenate((base_missing, raw.feature_overlay.missing[ends, :raw.extra_count]), axis=1)
    else:
        values, available, missing = base_values.astype(np.float64), base_available, base_missing
    usable = available & ~missing & np.isfinite(values)
    for position, name in enumerate(VARIANT_FEATURES[raw.variant]):
        stats = scalers["market_dynamic"][name]
        values[:, position] = np.clip(values[:, position], stats["lower"], stats["upper"])
        values[:, position] = (values[:, position] - stats["median"]) / stats["iqr"]
        values[~usable[:, position], position] = 0.0
    minute = raw.calendar[ends].hour.to_numpy() * 60 + raw.calendar[ends].minute.to_numpy()
    phase = 2 * np.pi * minute / (24 * 60)
    return np.column_stack((np.ones(len(ends)), values, usable.astype(np.float64), np.sin(phase), np.cos(phase)))


__all__ = ["FOCUS_HORIZONS", "FOCUS_POSITIONS", "MarketFeatureRebuildDataset", "RawMarketVariant", "VARIANT_FEATURES", "fit_variant_scalers", "terminal_design"]
