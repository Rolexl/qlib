"""V7 dataset adapter reusing the frozen V5 feature and tensor semantics."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    DYNAMIC_FEATURES, LOOKBACK, POOL_DYNAMIC_FEATURES, SLOW_FEATURES,
    V5RawDataset, V5ScaledDataset, fit_v5_train_scalers,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.population import reference_sha256
from .materialization import DECISION, EXPERIMENT_ID
from .provider import V7HybridProvider, sha256_file


class V7DatasetError(RuntimeError):
    pass


class _SessionRepeatedArray:
    def __init__(self, daily: np.ndarray, length: int) -> None:
        self.daily = np.asarray(daily)
        self.length = int(length)

    def __getitem__(self, key: object) -> np.ndarray | np.generic:
        index = np.arange(self.length, dtype=np.int64)[key] // 240
        return self.daily[index]


class _SectorArray:
    def __init__(self, source: np.ndarray, daily_codes: np.ndarray, length: int) -> None:
        self.source = source
        self.daily_codes = np.asarray(daily_codes, dtype=np.int64)
        self.length = int(length)

    def __getitem__(self, key: object) -> np.ndarray | np.generic:
        time = np.arange(self.length, dtype=np.int64)[key]
        codes = self.daily_codes[np.asarray(time) // 240]
        return self.source[codes, time]


class V7Overlay:
    def __init__(self, root: Path, config_sha256: str) -> None:
        self.root = root.resolve(); self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("decision") != DECISION or self.manifest.get("config_sha256") != config_sha256 or self.manifest.get("april_or_later_read") is not False:
            raise V7DatasetError("V7 materialization identity drift")
        for item in self.manifest["files"]:
            path = self.root / item["path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise V7DatasetError(f"materialized file drift: {path}")
        self.references_path = self.root / "references_120m.parquet"
        self.pool_ret_1_mean = np.load(self.root / "pool_ret_1_mean.npy", mmap_mode="r")
        self.pool_positive_breadth_1 = np.load(self.root / "pool_positive_breadth_1.npy", mmap_mode="r")
        self.pool_state_count = np.load(self.root / "pool_state_count.npy", mmap_mode="r")
        self.turnover_t1 = np.load(self.root / "turnover_t1_by_session.npy", mmap_mode="r")
        self.turnover_t1_available = np.load(self.root / "turnover_t1_available_by_session.npy", mmap_mode="r")
        self.session_ordinal = np.load(self.root / "calendar_session_ordinal.npy", mmap_mode="r")
        self.industry_id_by_session = np.load(self.root / "industry_id_by_session.npy", mmap_mode="r")
        self.industry_known_by_session = np.load(self.root / "industry_known_by_session.npy", mmap_mode="r")
        self.sector = {}
        for name in ("sector_ret_5_median", "sector_positive_breadth_1", "sector_amount_ratio_20_median"):
            self.sector[name] = (
                np.load(self.root / f"{name}.npy", mmap_mode="r"),
                np.load(self.root / f"{name}__available.npy", mmap_mode="r"),
                np.load(self.root / f"{name}__data_missing.npy", mmap_mode="r"),
            )


class V7RawDataset(V5RawDataset):
    REFERENCE_COLUMNS = tuple("turnover_mean_20_percent" if name == "turnover_mean_60_percent" else name for name in V5RawDataset.REFERENCE_COLUMNS)

    def __init__(self, *, config_path: Path, start: str, end: str, cache_capacity: int = 8) -> None:
        supplied = config_path.resolve(); config = json.loads(supplied.read_text(encoding="utf-8")); root = supplied.parents[2]
        if config.get("experiment_id") != EXPERIMENT_ID or config["scope"].get("april_or_later_read") is not False or tuple(config["features"]["dynamic_order"]) != DYNAMIC_FEATURES or int(config["features"]["lookback"]) != LOOKBACK:
            raise V7DatasetError("V7 dataset contract drift")
        allowed = {tuple(value) for value in config["scope"]["periods"].values()}
        if (start, end) not in allowed or end > "2026-04-01":
            raise V7DatasetError("unregistered segment")
        audit = root / config["roots"]["audit"]
        membership = pd.read_parquet(audit / "provider_membership_daily.parquet", columns=["instrument"])
        symbols = sorted(membership["instrument"].astype(str).unique())
        self.config = config; self.root = root; self.materialization_config_path = supplied
        self.provider = V7HybridProvider(root=root, symbols=symbols, base_catalog_sha256=config["provider"]["base_catalog_sha256"], supplement_root=root / config["roots"]["supplement"])
        self.overlay = V7Overlay(root / config["roots"]["materialized"], sha256_file(supplied))
        self.start, self.end = str(start), str(end); self.cache_capacity = int(cache_capacity); self._cache = collections.OrderedDict()
        left = int(self.provider.calendar.searchsorted(np.datetime64(start), side="left")); right = int(self.provider.calendar.searchsorted(np.datetime64(end), side="left"))
        frame = pd.read_parquet(self.overlay.references_path, columns=list(self.REFERENCE_COLUMNS), filters=[("signal_offset", ">=", left), ("signal_offset", "<", right)])
        frame = frame.sort_values(["signal_offset", "symbol_position"], kind="mergesort").reset_index(drop=True)
        if frame.empty or frame.duplicated(["signal_offset", "symbol_position"]).any() or frame["target_offset"].ge(right).any():
            raise V7DatasetError("segment reference geometry drift")
        finite = frame["target_pool_relative"].notna().to_numpy()
        if not np.array_equal(finite, frame["target_observed"].to_numpy(dtype=bool)):
            raise V7DatasetError("target mask drift")
        self.references = frame; self.symbol_positions = frame["symbol_position"].to_numpy(dtype=np.int32); self.ends = frame["signal_offset"].to_numpy(dtype=np.int32); self.target_observed = frame["target_observed"].to_numpy(dtype=bool)
        self.reference_sha256 = reference_sha256(self.symbol_positions, self.ends)
        observed = np.where(self.target_observed, frame["price_return"].to_numpy(dtype=np.float32), np.float32(0))
        self.outcome_sha256 = hashlib.sha256(observed.tobytes() + self.target_observed.tobytes()).hexdigest()

    def _arrays(self, position: int) -> dict[str, np.ndarray]:
        value = self._cache.pop(int(position), None)
        if value is None:
            fields = ["minute_slot", "session_id"]
            for feature in DYNAMIC_FEATURES:
                if feature not in POOL_DYNAMIC_FEATURES and feature not in self.overlay.sector:
                    fields.extend((feature, f"{feature}__available", f"{feature}__data_missing"))
            for feature in SLOW_FEATURES:
                if feature != "turnover_t1":
                    fields.extend((feature, f"{feature}__available", f"{feature}__data_missing"))
            value = {field: self.provider.array(int(position), field) for field in fields}
            value["industry_id"] = _SessionRepeatedArray(self.overlay.industry_id_by_session[int(position)], len(self.provider.calendar))
            value["industry_known"] = _SessionRepeatedArray(self.overlay.industry_known_by_session[int(position)], len(self.provider.calendar))
            daily_codes = self.overlay.industry_id_by_session[int(position)]
            for feature, (source, source_available, source_missing) in self.overlay.sector.items():
                value[feature] = _SectorArray(source, daily_codes, len(self.provider.calendar))
                value[f"{feature}__available"] = _SectorArray(source_available, daily_codes, len(self.provider.calendar))
                value[f"{feature}__data_missing"] = _SectorArray(source_missing, daily_codes, len(self.provider.calendar))
        self._cache[int(position)] = value
        while len(self._cache) > self.cache_capacity:
            self._cache.popitem(last=False)
        return value

    def _dynamic(self, arrays: dict[str, np.memmap], start: int, stop: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values, available, missing = [], [], []
        sector_codes = np.asarray(arrays["industry_id"][start:stop], dtype=np.int64)
        time = np.arange(start, stop, dtype=np.int64)
        for feature in DYNAMIC_FEATURES:
            if feature in POOL_DYNAMIC_FEATURES:
                raw = np.asarray(getattr(self.overlay, feature)[start:stop], dtype=np.float32)
                usable = np.isfinite(raw); avail = usable; miss = ~usable
            elif feature in self.overlay.sector:
                source, source_available, source_missing = self.overlay.sector[feature]
                valid_code = (sector_codes > 0) & (sector_codes < source.shape[0])
                raw = np.zeros(stop - start, dtype=np.float32)
                avail = np.zeros(stop - start, dtype=bool); miss = np.zeros(stop - start, dtype=bool)
                raw[valid_code] = source[sector_codes[valid_code], time[valid_code]]
                avail[valid_code] = source_available[sector_codes[valid_code], time[valid_code]]
                miss[valid_code] = source_missing[sector_codes[valid_code], time[valid_code]]
                usable = avail & ~miss & np.isfinite(raw)
            else:
                raw = np.asarray(arrays[feature][start:stop], dtype=np.float32)
                avail = np.asarray(arrays[f"{feature}__available"][start:stop] > .5)
                miss = np.asarray(arrays[f"{feature}__data_missing"][start:stop] > .5)
                usable = avail & ~miss & np.isfinite(raw)
            values.append(np.where(usable, raw, 0.0)); available.append(avail); missing.append(miss | ~np.isfinite(raw))
        return np.column_stack(values).astype(np.float32, copy=False), np.column_stack(available).astype(bool, copy=False), np.column_stack(missing).astype(bool, copy=False)


def fit_v7_train_scalers(dataset: V7RawDataset) -> dict:
    value = fit_v5_train_scalers(dataset)
    value["schema_version"] = "cross_sectional_alpha_v7_train_scalers_v1"
    value["experiment_id"] = EXPERIMENT_ID
    value["fit_role"] = "fresh_v7_train_only_full_reference_features_observed_price_targets"
    value["scaler_sha256"] = hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return value


class V7ScaledDataset(V5ScaledDataset):
    def __init__(self, raw: V7RawDataset, scalers: dict) -> None:
        if scalers.get("schema_version") != "cross_sectional_alpha_v7_train_scalers_v1" or scalers.get("experiment_id") != EXPERIMENT_ID or scalers.get("prior_scaler_reused") is not False:
            raise V7DatasetError("V7 scaler identity drift")
        self.raw = raw; self.scalers = scalers


__all__ = ["V7DatasetError", "V7RawDataset", "V7ScaledDataset", "fit_v7_train_scalers"]
