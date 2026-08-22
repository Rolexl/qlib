"""Map-style sequence dataset for ``cross_sectional_alpha_v1``."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import (
    ImmutableMinuteProvider,
    canonical_json,
    sha256_file,
)


class CrossSectionalDatasetError(RuntimeError):
    """Raised when the route cannot form an exact, time-safe sample."""


DYNAMIC_FEATURES = (
    "stock_ret_1",
    "stock_ret_5",
    "stock_vwap_bias_20",
    "stock_high_low_range_20",
    "stock_realized_vol_20",
    "stock_volume_ratio_20",
    "stock_amount_ratio_20",
    "pool_ret_1_mean",
    "pool_positive_breadth_1",
    "sector_ret_5_median",
    "sector_positive_breadth_1",
    "sector_amount_ratio_20_median",
)
POOL_DYNAMIC_FEATURES = frozenset(("pool_ret_1_mean", "pool_positive_breadth_1"))
SLOW_FEATURES = (
    "daily_ret_5",
    "daily_ma20_bias",
    "daily_vol_20",
    "turnover_t1",
    "market_cap_log",
)
LOOKBACK = 480
PRIMARY_HORIZON = 120


def _load_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    value = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        value.get("schema_version") != "cross_sectional_alpha_v1_config_v1"
        or value.get("experiment_id") != "cross_sectional_alpha_v1"
        or tuple(value["features"]["dynamic_order"]) != DYNAMIC_FEATURES
        or tuple(value["features"]["slow_numeric_order"]) != SLOW_FEATURES
        or value["model"]["stage_1"]["lookback"] != LOOKBACK
        or value["target"]["primary_diagnostic_horizon"] != PRIMARY_HORIZON
        or value["time_protocol"].get("april_or_later_read") is not False
    ):
        raise CrossSectionalDatasetError("cross-sectional data contract drift")
    root = Path(value["roots"]["project_root"]).resolve()
    return value, root


def label_maturity_mask(
    valid: np.ndarray,
    target_end: np.ndarray,
    available: np.ndarray,
    *,
    cutoff_index: int,
) -> np.ndarray:
    return (
        np.asarray(valid, dtype=bool)
        & np.isfinite(target_end)
        & np.isfinite(available)
        & (np.asarray(target_end) < cutoff_index)
        & (np.asarray(available) < cutoff_index)
    )


class CrossSectionalOverlay:
    def __init__(self, root: Path, *, config_sha256: str) -> None:
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise CrossSectionalDatasetError("cross-sectional overlay is absent")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            self.manifest.get("decision") != "PASS_CROSS_SECTIONAL_OVERLAY_V1"
            or self.manifest.get("config_sha256") != config_sha256
            or self.manifest.get("april_or_later_read") is not False
        ):
            raise CrossSectionalDatasetError("cross-sectional overlay identity drift")
        for item in self.manifest["files"]:
            path = self.root / item["path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise CrossSectionalDatasetError(f"overlay byte drift: {path}")
        self.pool_ret_1_mean = np.load(self.root / "pool_ret_1_mean.npy", mmap_mode="r")
        self.pool_positive_breadth_1 = np.load(self.root / "pool_positive_breadth_1.npy", mmap_mode="r")
        self.turnover_t1 = np.load(self.root / "turnover_t1_by_session.npy", mmap_mode="r")
        self.turnover_t1_available = np.load(self.root / "turnover_t1_available_by_session.npy", mmap_mode="r")
        self.session_ordinal = np.load(self.root / "calendar_session_ordinal.npy", mmap_mode="r")
        self.label_pool_median = {
            horizon: np.load(self.root / f"label_pool_median_{horizon}.npy", mmap_mode="r")
            for horizon in (60, 120, 240)
        }
        self.label_pool_count = {
            horizon: np.load(self.root / f"label_pool_count_{horizon}.npy", mmap_mode="r") for horizon in (60, 120, 240)
        }


def _reference_hash(symbol_positions: np.ndarray, ends: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(symbol_positions, dtype=np.int32).tobytes(order="C")
        + np.asarray(ends, dtype=np.int32).tobytes(order="C")
    ).hexdigest()


def _merged_intervals(ends: np.ndarray) -> list[tuple[int, int]]:
    unique = np.unique(np.asarray(ends, dtype=np.int64))
    if not len(unique):
        return []
    starts = unique - LOOKBACK + 1
    result: list[tuple[int, int]] = []
    left, right = int(starts[0]), int(unique[0] + 1)
    for start, stop in zip(starts[1:], unique[1:] + 1, strict=True):
        if int(start) <= right:
            right = max(right, int(stop))
        else:
            result.append((left, right))
            left, right = int(start), int(stop)
    result.append((left, right))
    return result


class CrossSectionalRawDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        config_path: Path,
        start: str,
        end: str,
        horizon: int = PRIMARY_HORIZON,
        cache_capacity: int = 8,
    ) -> None:
        config, root = _load_config(config_path.resolve())
        if horizon not in tuple(config["target"]["conditional_formal_horizons"]):
            raise CrossSectionalDatasetError("unsupported horizon")
        if not 0 < cache_capacity:
            raise CrossSectionalDatasetError("cache capacity must be positive")
        if start < "2025-07-01" or end > "2026-04-01" or start >= end:
            raise CrossSectionalDatasetError("segment outside authorized pre-April scope")
        self.config = config
        self.root = root
        self.provider = ImmutableMinuteProvider(
            root / config["roots"]["provider_root"],
            expected_catalog_sha256=config["identity"]["provider_catalog_sha256"],
        )
        self.overlay = CrossSectionalOverlay(
            root / config["roots"]["overlay_root"],
            config_sha256=sha256_file(config_path.resolve()),
        )
        if len(self.provider.calendar) != len(self.overlay.session_ordinal):
            raise CrossSectionalDatasetError("provider/overlay calendar drift")
        self.start, self.end, self.horizon = start, end, int(horizon)
        self.label_cutoff_index = int(self.provider.calendar.searchsorted(np.datetime64(end), side="left"))
        self.cache_capacity = int(cache_capacity)
        self._cache: collections.OrderedDict[int, dict[str, np.memmap]] = collections.OrderedDict()
        self.symbol_positions, self.ends = self._build_references()
        self.reference_sha256 = _reference_hash(self.symbol_positions, self.ends)

    def __getstate__(self) -> dict[str, Any]:
        value = dict(self.__dict__)
        value["_cache"] = collections.OrderedDict()
        return value

    def __len__(self) -> int:
        return len(self.ends)

    def _arrays(self, position: int) -> dict[str, np.memmap]:
        value = self._cache.pop(position, None)
        if value is None:
            fields = [
                "minute_slot",
                "session_id",
                "industry_id",
                "industry_known",
                "pit_member",
                "signal_legal",
                "signal_stride5",
                f"label_return_{self.horizon}",
                f"label_valid_{self.horizon}",
                f"label_target_end_index_{self.horizon}",
                f"label_available_index_{self.horizon}",
            ]
            for feature in DYNAMIC_FEATURES:
                if feature not in POOL_DYNAMIC_FEATURES:
                    fields.extend((feature, f"{feature}__available", f"{feature}__data_missing"))
            for feature in SLOW_FEATURES:
                if feature != "turnover_t1":
                    fields.extend((feature, f"{feature}__available", f"{feature}__data_missing"))
            value = {field: self.provider.array(position, field) for field in fields}
        self._cache[position] = value
        while len(self._cache) > self.cache_capacity:
            self._cache.popitem(last=False)
        return value

    def _build_references(self) -> tuple[np.ndarray, np.ndarray]:
        segment = (self.provider.calendar >= np.datetime64(self.start)) & (
            self.provider.calendar < np.datetime64(self.end)
        )
        pool_median = self.overlay.label_pool_median[self.horizon]
        symbol_parts: list[np.ndarray] = []
        end_parts: list[np.ndarray] = []
        for position in range(len(self.provider.symbols)):
            arrays = self._arrays(position)
            raw_target = arrays[f"label_return_{self.horizon}"]
            active = (
                segment
                & (arrays["pit_member"] > 0.5)
                & (arrays["signal_legal"] > 0.5)
                & (arrays["signal_stride5"] > 0.5)
                & np.isfinite(raw_target)
                & np.isfinite(pool_median)
            )
            active &= label_maturity_mask(
                arrays[f"label_valid_{self.horizon}"] > 0.5,
                arrays[f"label_target_end_index_{self.horizon}"],
                arrays[f"label_available_index_{self.horizon}"],
                cutoff_index=self.label_cutoff_index,
            )
            indices = np.flatnonzero(active)
            indices = indices[indices >= LOOKBACK - 1]
            if len(indices):
                symbol_parts.append(np.full(len(indices), position, dtype=np.int32))
                end_parts.append(indices.astype(np.int32, copy=False))
        if not end_parts:
            raise CrossSectionalDatasetError("segment has no mature cross-sectional samples")
        return np.concatenate(symbol_parts), np.concatenate(end_parts)

    def _dynamic(self, arrays: dict[str, np.memmap], start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values: list[np.ndarray] = []
        available: list[np.ndarray] = []
        missing: list[np.ndarray] = []
        for feature in DYNAMIC_FEATURES:
            if feature in POOL_DYNAMIC_FEATURES:
                raw = np.asarray(getattr(self.overlay, feature)[start:end], dtype=np.float32)
                usable = np.isfinite(raw)
                values.append(np.where(usable, raw, 0.0))
                available.append(usable)
                missing.append(~usable)
            else:
                raw = np.asarray(arrays[feature][start:end], dtype=np.float32)
                avail = np.asarray(arrays[f"{feature}__available"][start:end] > 0.5)
                miss = np.asarray(arrays[f"{feature}__data_missing"][start:end] > 0.5)
                usable = avail & ~miss & np.isfinite(raw)
                values.append(np.where(usable, raw, 0.0))
                available.append(avail)
                missing.append(miss | ~np.isfinite(raw))
        return (
            np.column_stack(values).astype(np.float32, copy=False),
            np.column_stack(available).astype(bool, copy=False),
            np.column_stack(missing).astype(bool, copy=False),
        )

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        position = int(self.symbol_positions[int(item)])
        end = int(self.ends[int(item)])
        start = end - LOOKBACK + 1
        arrays = self._arrays(position)
        values, available, missing = self._dynamic(arrays, start, end + 1)
        session_ordinal = int(self.overlay.session_ordinal[end])
        slow_values: list[float] = []
        slow_available: list[bool] = []
        for feature in SLOW_FEATURES:
            if feature == "turnover_t1":
                raw = float(self.overlay.turnover_t1[position, session_ordinal])
                usable = bool(self.overlay.turnover_t1_available[position, session_ordinal]) and np.isfinite(raw)
            else:
                raw = float(arrays[feature][end])
                usable = (
                    arrays[f"{feature}__available"][end] > 0.5
                    and arrays[f"{feature}__data_missing"][end] <= 0.5
                    and np.isfinite(raw)
                )
            slow_values.append(raw if usable else 0.0)
            slow_available.append(usable)
        absolute = float(arrays[f"label_return_{self.horizon}"][end])
        center = float(self.overlay.label_pool_median[self.horizon][end])
        relative = absolute - center
        if not np.isfinite(relative):
            raise CrossSectionalDatasetError("active relative target is non-finite")
        return {
            "values": torch.from_numpy(values.copy()),
            "available": torch.from_numpy(available.copy()),
            "missing": torch.from_numpy(missing.copy()),
            "padding": torch.zeros(LOOKBACK, dtype=torch.bool),
            "minute_index": torch.from_numpy(arrays["minute_slot"][start : end + 1].astype(np.int64).copy()),
            "session_index": torch.from_numpy(arrays["session_id"][start : end + 1].astype(np.int64).copy()),
            "slow_values": torch.tensor(slow_values, dtype=torch.float32),
            "slow_available": torch.tensor(slow_available, dtype=torch.bool),
            "industry_id": torch.tensor(int(arrays["industry_id"][end]), dtype=torch.long),
            "target": torch.tensor(relative, dtype=torch.float32),
            "raw_target": torch.tensor(absolute, dtype=torch.float32),
            "pool_center": torch.tensor(center, dtype=torch.float32),
            "symbol_position": torch.tensor(position, dtype=torch.int32),
            "calendar_index": torch.tensor(end, dtype=torch.int32),
            "turnover_t1_raw": torch.tensor(slow_values[3] if slow_available[3] else np.nan, dtype=torch.float32),
            "market_cap_log_raw": torch.tensor(slow_values[4] if slow_available[4] else np.nan, dtype=torch.float32),
        }


def _stats(values: np.ndarray, *, clip: bool) -> dict[str, Any]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise CrossSectionalDatasetError("scaler population is empty")
    quantiles = np.quantile(finite, [0.001, 0.25, 0.5, 0.75, 0.999], method="linear")
    iqr = float(quantiles[3] - quantiles[1])
    if not np.isfinite(iqr) or iqr <= 1e-10:
        raise CrossSectionalDatasetError("scaler IQR is degenerate")
    return {
        "count": int(len(finite)),
        "lower": float(quantiles[0]) if clip else None,
        "median": float(quantiles[2]),
        "iqr": iqr,
        "upper": float(quantiles[4]) if clip else None,
        "clip": bool(clip),
    }


def _feature_chunks(dataset: CrossSectionalRawDataset, feature: str) -> Iterable[np.ndarray]:
    for position in np.unique(dataset.symbol_positions):
        selected = dataset.symbol_positions == position
        intervals = _merged_intervals(dataset.ends[selected])
        arrays = dataset._arrays(int(position))
        for start, stop in intervals:
            if feature in POOL_DYNAMIC_FEATURES:
                raw = np.asarray(getattr(dataset.overlay, feature)[start:stop], dtype=np.float64)
                usable = np.isfinite(raw)
            else:
                raw = np.asarray(arrays[feature][start:stop], dtype=np.float64)
                usable = (
                    (arrays[f"{feature}__available"][start:stop] > 0.5)
                    & (arrays[f"{feature}__data_missing"][start:stop] <= 0.5)
                    & np.isfinite(raw)
                )
            if usable.any():
                yield raw[usable]


def fit_train_scalers(dataset: CrossSectionalRawDataset) -> dict[str, Any]:
    dynamic: dict[str, Any] = {}
    for feature in DYNAMIC_FEATURES:
        dynamic[feature] = _stats(np.concatenate(list(_feature_chunks(dataset, feature))), clip=True)
    slow_chunks: dict[str, list[np.ndarray]] = {feature: [] for feature in SLOW_FEATURES}
    target_chunks: list[np.ndarray] = []
    for position in np.unique(dataset.symbol_positions):
        selected = dataset.symbol_positions == position
        ends = dataset.ends[selected]
        arrays = dataset._arrays(int(position))
        session_ordinals = dataset.overlay.session_ordinal[ends]
        for feature in SLOW_FEATURES:
            if feature == "turnover_t1":
                raw = np.asarray(dataset.overlay.turnover_t1[int(position), session_ordinals], dtype=np.float64)
                usable = np.asarray(
                    dataset.overlay.turnover_t1_available[int(position), session_ordinals], dtype=bool
                ) & np.isfinite(raw)
            else:
                raw = np.asarray(arrays[feature][ends], dtype=np.float64)
                usable = (
                    (arrays[f"{feature}__available"][ends] > 0.5)
                    & (arrays[f"{feature}__data_missing"][ends] <= 0.5)
                    & np.isfinite(raw)
                )
            if usable.any():
                slow_chunks[feature].append(raw[usable])
        absolute = np.asarray(arrays[f"label_return_{dataset.horizon}"][ends], dtype=np.float64)
        center = np.asarray(dataset.overlay.label_pool_median[dataset.horizon][ends], dtype=np.float64)
        relative = absolute - center
        target_chunks.append(relative[np.isfinite(relative)])
    result = {
        "schema_version": "cross_sectional_alpha_v1_train_scalers_v1",
        "fit_role": "train_only",
        "train_segment": [dataset.start, dataset.end],
        "horizon": dataset.horizon,
        "train_samples": len(dataset),
        "train_reference_sha256": dataset.reference_sha256,
        "dynamic_order": list(DYNAMIC_FEATURES),
        "slow_order": list(SLOW_FEATURES),
        "dynamic": dynamic,
        "slow": {feature: _stats(np.concatenate(chunks), clip=True) for feature, chunks in slow_chunks.items()},
        "target": _stats(np.concatenate(target_chunks), clip=False),
    }
    result["scaler_sha256"] = hashlib.sha256(canonical_json(result)).hexdigest()
    return result


def _scale(values: torch.Tensor, available: torch.Tensor, stats: list[dict[str, Any]]) -> None:
    for index, item in enumerate(stats):
        usable = available[..., index]
        if item["clip"]:
            values[..., index].clamp_(float(item["lower"]), float(item["upper"]))
        values[..., index].sub_(float(item["median"])).div_(float(item["iqr"]))
        values[..., index].masked_fill_(~usable, 0.0)


class CrossSectionalScaledDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, raw: CrossSectionalRawDataset, scalers: dict[str, Any]) -> None:
        if (
            scalers.get("schema_version") != "cross_sectional_alpha_v1_train_scalers_v1"
            or scalers.get("fit_role") != "train_only"
            or scalers.get("horizon") != raw.horizon
            or tuple(scalers.get("dynamic_order", ())) != DYNAMIC_FEATURES
            or tuple(scalers.get("slow_order", ())) != SLOW_FEATURES
        ):
            raise CrossSectionalDatasetError("Train scaler identity drift")
        self.raw, self.scalers = raw, scalers

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.raw[index]
        values = item["values"].clone()
        _scale(
            values,
            item["available"] & ~item["missing"],
            [self.scalers["dynamic"][feature] for feature in DYNAMIC_FEATURES],
        )
        slow = item["slow_values"].clone()
        _scale(
            slow.unsqueeze(0),
            item["slow_available"].unsqueeze(0),
            [self.scalers["slow"][feature] for feature in SLOW_FEATURES],
        )
        target_stats = self.scalers["target"]
        target = (item["target"] - float(target_stats["median"])) / float(target_stats["iqr"])
        return item | {"values": values, "slow_values": slow, "target": target}


__all__ = [
    "CrossSectionalDatasetError",
    "CrossSectionalOverlay",
    "CrossSectionalRawDataset",
    "CrossSectionalScaledDataset",
    "DYNAMIC_FEATURES",
    "LOOKBACK",
    "POOL_DYNAMIC_FEATURES",
    "PRIMARY_HORIZON",
    "SLOW_FEATURES",
    "fit_train_scalers",
    "label_maturity_mask",
]
