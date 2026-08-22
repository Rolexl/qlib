"""Qlib-backed stock dataset plus independent timestamp market store for V2."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset

from qlib.contrib.data.absolute_return_direct_v1.dataset import (
    CourageStrictV1TorchDataset,
    _merged_intervals,
    _scale,
    _stats,
    fit_train_scalers,
    scaler_sha256,
)
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import (
    DYNAMIC_FEATURES,
    SLOW_FEATURES,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
    MARKET_FEATURES_V2,
)
from qlib.data.dataset import Dataset


class CourageStrictV2DatasetError(RuntimeError):
    """Raised when the V2 overlay cannot form an exact two-layer sample."""


def decompose_raw_target_v2(
    raw: torch.Tensor,
    market: torch.Tensor,
    raw_mask: torch.Tensor,
    market_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return head-local excess targets with exact raw=market+excess parity."""
    alpha_mask = raw_mask & market_mask
    alpha = raw - market
    alpha[~alpha_mask] = 0.0
    if alpha_mask.any() and not torch.allclose(
        raw[alpha_mask], market[alpha_mask] + alpha[alpha_mask], atol=3e-8, rtol=0
    ):
        raise CourageStrictV2DatasetError("target reconstruction parity failed")
    return alpha, alpha_mask


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MarketOverlayV2:
    def __init__(self, *, root: Path, v1_provider) -> None:
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise CourageStrictV2DatasetError("market overlay manifest is absent")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("decision") != "PASS_V2_TARGET_AND_MARKET_OVERLAY":
            raise CourageStrictV2DatasetError("market overlay is not accepted")
        v1_catalog = v1_provider.root / "_courage_strict_v1_qlib_catalog.json"
        if self.manifest.get("v1_provider_catalog_sha256") != _sha256(v1_catalog):
            raise CourageStrictV2DatasetError("market overlay provider drift")
        if self.manifest.get("may_read") or self.manifest.get("june_read"):
            raise CourageStrictV2DatasetError("reserved data entered market overlay")
        records = {item["path"]: item for item in self.manifest["files"]}
        expected = {
            "calendar_ns.npy",
            "pool_count.npy",
            "signal_time.npy",
            "market_context.npy",
            "market_context_available.npy",
            "market_context_missing.npy",
            "market_context_count.npy",
            "market_target.npy",
            "market_target_valid.npy",
            "market_target_count.npy",
        }
        if set(records) != expected:
            raise CourageStrictV2DatasetError("market overlay file set drift")
        for name, record in records.items():
            path = self.root / name
            if not path.is_file() or _sha256(path) != record["sha256"]:
                raise CourageStrictV2DatasetError(f"market overlay hash drift: {name}")
        self.calendar_ns = np.load(self.root / "calendar_ns.npy", mmap_mode="r")
        provider_ns = v1_provider.calendar.to_numpy(dtype="datetime64[ns]").astype(
            np.int64
        )
        if not np.array_equal(self.calendar_ns, provider_ns):
            raise CourageStrictV2DatasetError("market overlay calendar drift")
        self.context = np.load(self.root / "market_context.npy", mmap_mode="r")
        self.context_available = np.load(
            self.root / "market_context_available.npy", mmap_mode="r"
        )
        self.context_missing = np.load(
            self.root / "market_context_missing.npy", mmap_mode="r"
        )
        self.target = np.load(self.root / "market_target.npy", mmap_mode="r")
        self.target_valid = np.load(
            self.root / "market_target_valid.npy", mmap_mode="r"
        )
        if self.context.shape != (len(provider_ns), len(MARKET_FEATURES_V2)):
            raise CourageStrictV2DatasetError("market context geometry drift")
        if self.target.shape != (len(provider_ns), len(HORIZONS_V2)):
            raise CourageStrictV2DatasetError("market target geometry drift")


def _market_item(overlay: MarketOverlayV2, *, end: int) -> dict[str, torch.Tensor]:
    start = int(end) - 1200 + 1
    if start < 0:
        raise CourageStrictV2DatasetError("market lookback underflow")
    values = np.asarray(overlay.context[start : end + 1], dtype=np.float32).copy()
    available = np.asarray(
        overlay.context_available[start : end + 1], dtype=bool
    ).copy()
    missing = np.asarray(overlay.context_missing[start : end + 1], dtype=bool).copy()
    usable = available & ~missing & np.isfinite(values)
    values[~usable] = 0.0
    target = np.asarray(overlay.target[end], dtype=np.float32).copy()
    target_mask = np.asarray(overlay.target_valid[end], dtype=bool).copy()
    target[~target_mask] = 0.0
    return {
        "market_values": torch.from_numpy(values),
        "market_available": torch.from_numpy(available),
        "market_missing": torch.from_numpy(missing),
        "market_targets": torch.from_numpy(target),
        "raw_market_targets": torch.from_numpy(target.copy()),
        "market_target_mask": torch.from_numpy(target_mask),
        "padding": torch.zeros(1200, dtype=torch.bool),
        "calendar_index": torch.tensor(end, dtype=torch.int32),
    }


class CourageStrictV2RawStockDataset(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        provider_root: Path,
        overlay_root: Path,
        start: str,
        end: str,
        cache_capacity: int = 8,
    ) -> None:
        if np.datetime64(end) > np.datetime64("2026-05-01"):
            raise CourageStrictV2DatasetError("segment crosses reserved boundary")
        self.v1 = CourageStrictV1TorchDataset(
            provider_root=provider_root,
            start=start,
            end=end,
            cache_capacity=cache_capacity,
        )
        self.overlay = MarketOverlayV2(root=overlay_root, v1_provider=self.v1.provider)
        self.start, self.end = start, end
        self.symbol_positions = self.v1.symbol_positions
        self.ends = self.v1.ends

    def __len__(self) -> int:
        return len(self.v1)

    @property
    def provider(self):
        return self.v1.provider

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        stock = self.v1[index]
        market = _market_item(self.overlay, end=int(stock["calendar_index"]))
        alpha, alpha_mask = decompose_raw_target_v2(
            stock["raw_targets"],
            market["market_targets"],
            stock["target_mask"],
            market["market_target_mask"],
        )
        return (
            stock
            | market
            | {
                "alpha_targets": alpha,
                "raw_alpha_targets": alpha.clone(),
                "alpha_target_mask": alpha_mask,
            }
        )


class CourageStrictV2RawMarketDataset(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        stock: CourageStrictV2RawStockDataset,
        include_targetless: bool = False,
    ) -> None:
        ends = np.unique(stock.ends)
        if not include_targetless:
            valid = np.asarray(stock.overlay.target_valid[ends]).any(axis=1)
            ends = ends[valid]
        self.ends = ends.astype(np.int32, copy=False)
        self.overlay = stock.overlay
        self.calendar = stock.provider.calendar
        self.provider = stock.provider
        self.start, self.end = stock.start, stock.end
        if not len(self.ends):
            raise CourageStrictV2DatasetError("market segment has no targets")

    def __len__(self) -> int:
        return len(self.ends)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        end = int(self.ends[index])
        start = end - 1200 + 1
        item = _market_item(self.overlay, end=end)
        return item | {
            "minute_index": torch.from_numpy(
                np.asarray(
                    self.provider.array(0, "minute_slot")[start : end + 1],
                    dtype=np.int64,
                ).copy()
            ),
            "session_index": torch.from_numpy(
                np.asarray(
                    self.provider.array(0, "session_id")[start : end + 1],
                    dtype=np.int64,
                ).copy()
            ),
        }


class CourageStrictV2ScaledStockDataset(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(
        self, *, raw: CourageStrictV2RawStockDataset, scalers: dict[str, Any]
    ) -> None:
        if (
            scalers.get("fit_role") != "train_only"
            or scalers.get("may_read")
            or scalers.get("june_read")
        ):
            raise CourageStrictV2DatasetError("unsafe V2 scaler")
        self.raw, self.scalers = raw, scalers

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.raw[index]
        values = item["values"].clone()
        _scale(
            values,
            item["available"] & ~item["missing"],
            [self.scalers["stock_dynamic"][name] for name in DYNAMIC_FEATURES],
        )
        slow = item["slow_values"].clone()
        _scale(
            slow.unsqueeze(0),
            item["slow_available"].unsqueeze(0),
            [self.scalers["stock_slow"][name] for name in SLOW_FEATURES],
        )
        market = item["market_values"].clone()
        _scale(
            market,
            item["market_available"] & ~item["market_missing"],
            [self.scalers["market_dynamic"][name] for name in MARKET_FEATURES_V2],
        )
        alpha = item["alpha_targets"].clone()
        for position, horizon in enumerate(HORIZONS_V2):
            if item["alpha_target_mask"][position]:
                stats = self.scalers["alpha_targets"][str(horizon)]
                alpha[position] = (alpha[position] - stats["median"]) / stats["iqr"]
            else:
                alpha[position] = 0.0
        return item | {
            "values": values,
            "slow_values": slow,
            "market_values": market,
            "alpha_targets": alpha,
        }


class CourageStrictV2ScaledMarketDataset(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(
        self, *, raw: CourageStrictV2RawMarketDataset, scalers: dict[str, Any]
    ) -> None:
        if (
            scalers.get("fit_role") != "train_only"
            or scalers.get("may_read")
            or scalers.get("june_read")
        ):
            raise CourageStrictV2DatasetError("unsafe V2 scaler")
        self.raw, self.scalers = raw, scalers

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.raw[index]
        values = item["market_values"].clone()
        _scale(
            values,
            item["market_available"] & ~item["market_missing"],
            [self.scalers["market_dynamic"][name] for name in MARKET_FEATURES_V2],
        )
        targets = item["market_targets"].clone()
        for position, horizon in enumerate(HORIZONS_V2):
            if item["market_target_mask"][position]:
                stats = self.scalers["market_targets"][str(horizon)]
                targets[position] = (targets[position] - stats["median"]) / stats["iqr"]
            else:
                targets[position] = 0.0
        return item | {"market_values": values, "market_targets": targets}


def fit_train_scalers_v2(
    stock: CourageStrictV2RawStockDataset,
) -> dict[str, Any]:
    """Fit every V2 statistic from scratch on the Train population."""
    v1_fit = fit_train_scalers(stock.v1)
    alpha_chunks: dict[int, list[np.ndarray]] = collections.defaultdict(list)
    for position in np.unique(stock.symbol_positions):
        selected = stock.symbol_positions == position
        ends = stock.ends[selected]
        arrays = stock.v1._arrays(int(position))
        for h_position, horizon in enumerate(HORIZONS_V2):
            raw = np.asarray(arrays[f"label_return_{horizon}"][ends])
            usable = (
                (arrays[f"label_valid_{horizon}"][ends] > 0.5)
                & stock.overlay.target_valid[ends, h_position]
                & np.isfinite(raw)
            )
            if usable.any():
                alpha_chunks[horizon].append(
                    raw[usable].astype(np.float64)
                    - stock.overlay.target[ends[usable], h_position].astype(np.float64)
                )
    market_ends = CourageStrictV2RawMarketDataset(stock=stock).ends
    market_dynamic_chunks = {name: [] for name in MARKET_FEATURES_V2}
    for start, stop in _merged_intervals(market_ends):
        for position, name in enumerate(MARKET_FEATURES_V2):
            values = np.asarray(stock.overlay.context[start:stop, position])
            usable = (
                stock.overlay.context_available[start:stop, position]
                & ~stock.overlay.context_missing[start:stop, position]
                & np.isfinite(values)
            )
            if usable.any():
                market_dynamic_chunks[name].append(values[usable].astype(np.float64))
    result = {
        "schema_version": "courage_strict_v2_two_layer_train_scalers_v1",
        "fit_role": "train_only",
        "train_segment": [stock.start, stock.end],
        "train_samples": len(stock),
        "v1_provider_catalog_sha256": _sha256(
            stock.provider.root / "_courage_strict_v1_qlib_catalog.json"
        ),
        "market_overlay_manifest_sha256": _sha256(stock.overlay.root / "manifest.json"),
        "may_read": False,
        "june_read": False,
        "stock_dynamic": v1_fit["dynamic"],
        "stock_slow": v1_fit["slow"],
        "market_dynamic": {
            name: _stats(np.concatenate(chunks), clip=True)
            for name, chunks in market_dynamic_chunks.items()
        },
        "market_targets": {
            str(horizon): _stats(
                stock.overlay.target[
                    market_ends[stock.overlay.target_valid[market_ends, position]],
                    position,
                ],
                clip=False,
            )
            for position, horizon in enumerate(HORIZONS_V2)
        },
        "alpha_targets": {
            str(horizon): _stats(np.concatenate(alpha_chunks[horizon]), clip=False)
            for horizon in HORIZONS_V2
        },
    }
    result["scaler_sha256"] = scaler_sha256(result)
    return result


class CourageStrictV2Dataset(Dataset):
    def __init__(
        self,
        *,
        provider_root: str | Path,
        overlay_root: str | Path,
        segments: dict[str, tuple[str, str]],
    ) -> None:
        self.provider_root = Path(provider_root)
        self.overlay_root = Path(overlay_root)
        self.segments = dict(segments)
        super().__init__()

    def prepare_stock(
        self, segment: str, *, scalers: dict[str, Any] | None = None
    ) -> TorchDataset:
        start, end = self.segments[segment]
        raw = CourageStrictV2RawStockDataset(
            provider_root=self.provider_root,
            overlay_root=self.overlay_root,
            start=start,
            end=end,
        )
        return (
            raw
            if scalers is None
            else CourageStrictV2ScaledStockDataset(raw=raw, scalers=scalers)
        )

    def prepare_market(
        self,
        segment: str,
        *,
        scalers: dict[str, Any] | None = None,
        include_targetless: bool = False,
    ) -> TorchDataset:
        stock = self.prepare_stock(segment)
        raw = CourageStrictV2RawMarketDataset(
            stock=stock, include_targetless=include_targetless
        )
        return (
            raw
            if scalers is None
            else CourageStrictV2ScaledMarketDataset(raw=raw, scalers=scalers)
        )


__all__ = [
    "CourageStrictV2Dataset",
    "CourageStrictV2DatasetError",
    "CourageStrictV2RawMarketDataset",
    "CourageStrictV2RawStockDataset",
    "CourageStrictV2ScaledMarketDataset",
    "CourageStrictV2ScaledStockDataset",
    "MarketOverlayV2",
    "decompose_raw_target_v2",
    "fit_train_scalers_v2",
]
