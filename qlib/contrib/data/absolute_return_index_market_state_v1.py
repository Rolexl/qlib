"""PIT-safe external-index overlay for the absolute-return market gate.

The raw vendor files contain one 09:30 auction row plus 240 minute-window-end
rows.  We merge the auction into 09:31 and expose each bar only at
``trade_time + 1 minute``, matching the accepted provider calendar.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset as TorchDataset

from qlib.contrib.data.absolute_return_direct_v1.dataset import (
    _merged_intervals,
    _scale,
    _stats,
    scaler_sha256,
)
from qlib.contrib.data.absolute_return_direct_v1.source_semantics_v2 import (
    OPENING_AUCTION_POLICY_VERSION,
    merge_opening_auction_into_first_bar_v2,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
    MARKET_FEATURES_V2,
)
from qlib.contrib.data.absolute_return_market_state_v1 import (
    ORIGINS_V1,
    make_origin_dataset as make_base_origin_dataset,
)


EXPERIMENT_ID: Final[str] = "absolute_return_index_market_state_v1"
SOURCE_START: Final[str] = "2025-04-01"
SOURCE_END_EXCLUSIVE: Final[str] = "2026-04-01"
INDEX_CODES: Final[tuple[str, ...]] = (
    "000001.SH",
    "399001.SZ",
    "000300.SH",
    "000905.SH",
    "000852.SH",
)
INDEX_ALIASES: Final[dict[str, str]] = {
    "000001.SH": "sse_composite",
    "399001.SZ": "szse_component",
    "000300.SH": "csi300",
    "000905.SH": "csi500",
    "000852.SH": "csi1000",
}
INDEX_TRANSFORMS: Final[tuple[str, ...]] = (
    "ret_1",
    "ret_5",
    "ret_20",
    "realized_vol_20",
    "amount_log_ratio_20",
)
INDEX_FEATURES_V1: Final[tuple[str, ...]] = tuple(
    f"{INDEX_ALIASES[code]}_{transform}"
    for code in INDEX_CODES
    for transform in INDEX_TRANSFORMS
)
ALL_MARKET_FEATURES_V1: Final[tuple[str, ...]] = (
    *MARKET_FEATURES_V2,
    *INDEX_FEATURES_V1,
)


class AbsoluteReturnIndexMarketStateError(RuntimeError):
    """Raised when the external index contract or temporal mapping drifts."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_npy(path: Path, value: np.ndarray) -> dict[str, Any]:
    np.save(path, value, allow_pickle=False)
    return {
        "path": path.name,
        "sha256": _sha256(path),
        "shape": list(value.shape),
        "dtype": str(value.dtype),
    }


def _read_bounded(path: Path) -> pd.DataFrame:
    """Read only the pre-April research interval from a sorted Parquet file."""
    required = [
        "ts_code",
        "open",
        "high",
        "low",
        "close",
        "vol",
        "amount",
        "trade_date",
        "trade_time",
    ]
    schema = pq.ParquetFile(path).schema_arrow
    if set(required) - set(schema.names):
        raise AbsoluteReturnIndexMarketStateError(f"source schema drift: {path}")
    table = pq.read_table(
        path,
        columns=required,
        filters=[
            ("trade_date", ">=", pd.Timestamp(SOURCE_START)),
            ("trade_date", "<", pd.Timestamp(SOURCE_END_EXCLUSIVE)),
        ],
        use_threads=False,
    )
    frame = table.to_pandas(ignore_metadata=True)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
    frame["trade_time"] = pd.to_datetime(frame["trade_time"])
    if frame.empty or frame["trade_time"].max() >= pd.Timestamp(SOURCE_END_EXCLUSIVE):
        raise AbsoluteReturnIndexMarketStateError("bounded source read crossed April")
    return frame


def _audit_raw(frame: pd.DataFrame, code: str) -> dict[str, Any]:
    numeric = ["open", "high", "low", "close", "vol", "amount"]
    if set(frame["ts_code"].astype(str)) != {code}:
        raise AbsoluteReturnIndexMarketStateError(f"instrument identity drift: {code}")
    if frame["trade_time"].duplicated().any() or not frame["trade_time"].is_monotonic_increasing:
        raise AbsoluteReturnIndexMarketStateError(f"timestamp drift: {code}")
    values = frame[numeric].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise AbsoluteReturnIndexMarketStateError(f"non-finite OHLCVA: {code}")
    if (
        (frame[["open", "high", "low", "close"]] <= 0).any().any()
        or (frame[["vol", "amount"]] < 0).any().any()
        or (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any()
        or (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any()
    ):
        raise AbsoluteReturnIndexMarketStateError(f"invalid OHLCVA: {code}")
    counts = frame.groupby("trade_date", observed=True).size()
    if counts.empty or not counts.eq(241).all():
        raise AbsoluteReturnIndexMarketStateError(f"raw session cardinality drift: {code}")
    clock = frame["trade_time"].dt.strftime("%H:%M")
    per_day_0930 = clock.eq("09:30").groupby(frame["trade_date"]).sum()
    per_day_1459_zero = (
        clock.eq("14:59") & frame["vol"].eq(0) & frame["amount"].eq(0)
    ).groupby(frame["trade_date"]).sum()
    if not per_day_0930.eq(1).all() or not per_day_1459_zero.eq(1).all():
        raise AbsoluteReturnIndexMarketStateError(f"known minute semantics drift: {code}")
    return {
        "raw_rows": int(len(frame)),
        "sessions": int(len(counts)),
        "rows_per_session": 241,
        "zero_1459_rows": int(per_day_1459_zero.sum()),
        "first_timestamp": str(frame["trade_time"].min()),
        "last_timestamp": str(frame["trade_time"].max()),
    }


def _features(merged: pd.DataFrame, code: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = merged["close"].astype(np.float64)
    log_close = np.log(close)
    log_ret_1 = log_close.diff()
    amount = merged["amount"].astype(np.float64).where(merged["amount"] > 0)
    log_amount = np.log1p(amount)
    values = pd.DataFrame(
        {
            f"{INDEX_ALIASES[code]}_ret_1": np.expm1(log_close.diff(1)),
            f"{INDEX_ALIASES[code]}_ret_5": np.expm1(log_close.diff(5)),
            f"{INDEX_ALIASES[code]}_ret_20": np.expm1(log_close.diff(20)),
            f"{INDEX_ALIASES[code]}_realized_vol_20": log_ret_1.rolling(
                20, min_periods=20
            ).std(ddof=0),
            f"{INDEX_ALIASES[code]}_amount_log_ratio_20": log_amount
            # Every session has one vendor-defined zero-amount 14:59
            # placeholder.  Ignore that one observation in subsequent
            # rolling medians instead of turning the next 19 valid minutes
            # into artificial missing values.
            - log_amount.rolling(20, min_periods=19).median(),
        }
    )
    available = values.notna() & np.isfinite(values)
    values = values.fillna(0.0).astype(np.float32)
    return values, available.astype(bool)


def build_index_market_overlay(
    *,
    project_root: Path,
    source_root: Path,
    output_root: Path,
    expected_source_sha256: dict[str, str] | None = None,
) -> Path:
    """Build an immutable 25-channel index feature overlay."""
    project_root = project_root.resolve()
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    base = make_base_origin_dataset(project_root, "origin_2026_03")
    provider = base.prepare_market("train", include_targetless=True).provider
    calendar = provider.calendar
    if calendar.max() >= pd.Timestamp(SOURCE_END_EXCLUSIVE):
        raise AbsoluteReturnIndexMarketStateError("provider calendar crossed April")
    target = output_root
    if target.exists():
        manifest_path = target / "manifest.json"
        if not manifest_path.is_file():
            raise AbsoluteReturnIndexMarketStateError("overlay exists without manifest")
        return manifest_path

    source_records: list[dict[str, Any]] = []
    feature_frames: list[pd.DataFrame] = []
    availability_frames: list[pd.DataFrame] = []
    audits: dict[str, Any] = {}
    source_dates: set[pd.Timestamp] | None = None
    for code in INDEX_CODES:
        path = source_root / "index_1min" / f"{code}.parquet"
        if not path.is_file():
            raise AbsoluteReturnIndexMarketStateError(f"missing source: {code}")
        digest = _sha256(path)
        if expected_source_sha256 and expected_source_sha256.get(code) != digest:
            raise AbsoluteReturnIndexMarketStateError(f"source hash drift: {code}")
        raw = _read_bounded(path)
        audits[code] = _audit_raw(raw, code)
        dates = set(pd.DatetimeIndex(raw["trade_date"].unique()))
        if source_dates is None:
            source_dates = dates
        elif dates != source_dates:
            raise AbsoluteReturnIndexMarketStateError("index date-set mismatch")
        merged = merge_opening_auction_into_first_bar_v2(raw)
        if merged.groupby("trade_date", observed=True).size().ne(240).any():
            raise AbsoluteReturnIndexMarketStateError(f"merged axis drift: {code}")
        ready = pd.DatetimeIndex(merged["trade_time"] + pd.Timedelta(minutes=1))
        if not ready.equals(calendar):
            raise AbsoluteReturnIndexMarketStateError(f"feature-ready parity failed: {code}")
        values, available = _features(merged, code)
        values.index = calendar
        available.index = calendar
        feature_frames.append(values)
        availability_frames.append(available)
        source_records.append(
            {
                "code": code,
                "path": str(path),
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )

    context_frame = pd.concat(feature_frames, axis=1)[list(INDEX_FEATURES_V1)]
    available_frame = pd.concat(availability_frames, axis=1)[list(INDEX_FEATURES_V1)]
    context = context_frame.to_numpy(dtype=np.float32)
    available = available_frame.to_numpy(dtype=bool)
    missing = ~available
    context[missing] = 0.0
    if context.shape != (len(calendar), len(INDEX_FEATURES_V1)):
        raise AbsoluteReturnIndexMarketStateError("overlay geometry drift")
    if not np.isfinite(context).all():
        raise AbsoluteReturnIndexMarketStateError("overlay contains non-finite values")

    staging = target.parent / f".{target.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    files = [
        _write_npy(staging / "calendar_ns.npy", calendar.to_numpy(dtype="datetime64[ns]").astype(np.int64)),
        _write_npy(staging / "index_context.npy", context),
        _write_npy(staging / "index_context_available.npy", available),
        _write_npy(staging / "index_context_missing.npy", missing),
    ]
    manifest = {
        "schema_version": "absolute_return_index_market_overlay_v1",
        "experiment_id": EXPERIMENT_ID,
        "decision": "PASS_RESEARCH_INDEX_SOURCE_AND_AXIS",
        "source_role": "research_only_not_production",
        "source_root": str(source_root),
        "source_files": source_records,
        "source_start": SOURCE_START,
        "read_end_exclusive": SOURCE_END_EXCLUSIVE,
        "april_read": False,
        "may_read": False,
        "june_read": False,
        "opening_auction_policy": OPENING_AUCTION_POLICY_VERSION,
        "feature_ready_rule": "merged_minute_window_end_plus_one_minute",
        "index_codes": list(INDEX_CODES),
        "index_features": list(INDEX_FEATURES_V1),
        "calendar_rows": int(len(calendar)),
        "calendar_start": str(calendar.min()),
        "calendar_end_inclusive": str(calendar.max()),
        "raw_audit": audits,
        "feature_coverage": {
            name: float(available[:, position].mean())
            for position, name in enumerate(INDEX_FEATURES_V1)
        },
        "files": files,
        "training_executed": False,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if target.exists():
        raise AbsoluteReturnIndexMarketStateError("overlay appeared during build")
    os.replace(staging, target)
    return target / "manifest.json"


class IndexMarketOverlayV1:
    def __init__(self, root: Path, provider) -> None:
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise AbsoluteReturnIndexMarketStateError("index overlay manifest absent")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("decision") != "PASS_RESEARCH_INDEX_SOURCE_AND_AXIS":
            raise AbsoluteReturnIndexMarketStateError("index overlay not accepted")
        if any(self.manifest.get(key) for key in ("april_read", "may_read", "june_read")):
            raise AbsoluteReturnIndexMarketStateError("reserved data entered overlay")
        records = {item["path"]: item for item in self.manifest["files"]}
        expected = {
            "calendar_ns.npy",
            "index_context.npy",
            "index_context_available.npy",
            "index_context_missing.npy",
        }
        if set(records) != expected:
            raise AbsoluteReturnIndexMarketStateError("overlay file-set drift")
        for name, record in records.items():
            if _sha256(self.root / name) != record["sha256"]:
                raise AbsoluteReturnIndexMarketStateError(f"overlay hash drift: {name}")
        calendar_ns = np.load(self.root / "calendar_ns.npy", mmap_mode="r")
        provider_ns = provider.calendar.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        if not np.array_equal(calendar_ns, provider_ns):
            raise AbsoluteReturnIndexMarketStateError("overlay calendar drift")
        self.context = np.load(self.root / "index_context.npy", mmap_mode="r")
        self.available = np.load(self.root / "index_context_available.npy", mmap_mode="r")
        self.missing = np.load(self.root / "index_context_missing.npy", mmap_mode="r")
        if self.context.shape != (len(provider_ns), len(INDEX_FEATURES_V1)):
            raise AbsoluteReturnIndexMarketStateError("overlay shape drift")


class RawIndexMarketDatasetV1(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(self, *, base, overlay_root: Path) -> None:
        self.base = base
        self.external = IndexMarketOverlayV1(overlay_root, base.provider)
        self.ends = base.ends
        self.provider = base.provider
        self.calendar = base.calendar
        self.overlay = base.overlay
        self.start, self.end = base.start, base.end

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.base[index]
        end = int(item["calendar_index"])
        start = end - 1200 + 1
        external_values = np.asarray(self.external.context[start : end + 1], dtype=np.float32).copy()
        external_available = np.asarray(self.external.available[start : end + 1], dtype=bool).copy()
        external_missing = np.asarray(self.external.missing[start : end + 1], dtype=bool).copy()
        return item | {
            "market_values": torch.cat((item["market_values"], torch.from_numpy(external_values)), dim=1),
            "market_available": torch.cat((item["market_available"], torch.from_numpy(external_available)), dim=1),
            "market_missing": torch.cat((item["market_missing"], torch.from_numpy(external_missing)), dim=1),
        }


class ScaledIndexMarketDatasetV1(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(self, *, raw: RawIndexMarketDatasetV1, scalers: dict[str, Any]) -> None:
        if scalers.get("fit_role") != "train_only" or any(
            scalers.get(key) for key in ("april_read", "may_read", "june_read")
        ):
            raise AbsoluteReturnIndexMarketStateError("unsafe scaler")
        self.raw, self.scalers = raw, scalers

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.raw[index]
        values = item["market_values"].clone()
        _scale(
            values,
            item["market_available"] & ~item["market_missing"],
            [self.scalers["market_dynamic"][name] for name in ALL_MARKET_FEATURES_V1],
        )
        targets = item["market_targets"].clone()
        for position, horizon in enumerate(HORIZONS_V2):
            if item["market_target_mask"][position]:
                stats = self.scalers["market_targets"][str(horizon)]
                targets[position] = (targets[position] - stats["median"]) / stats["iqr"]
            else:
                targets[position] = 0.0
        return item | {"market_values": values, "market_targets": targets}


class IndexMarketStateDatasetV1:
    def __init__(self, *, project_root: Path, origin: str) -> None:
        if origin not in ORIGINS_V1:
            raise AbsoluteReturnIndexMarketStateError(f"unknown origin: {origin}")
        self.base = make_base_origin_dataset(project_root, origin)
        self.overlay_root = project_root / "data" / EXPERIMENT_ID / "index_overlay"

    def prepare_market(self, segment: str, *, scalers: dict[str, Any] | None = None):
        raw = RawIndexMarketDatasetV1(
            base=self.base.prepare_market(segment), overlay_root=self.overlay_root
        )
        return raw if scalers is None else ScaledIndexMarketDatasetV1(raw=raw, scalers=scalers)


def make_origin_dataset(project_root: Path, origin: str) -> IndexMarketStateDatasetV1:
    return IndexMarketStateDatasetV1(project_root=project_root, origin=origin)


def fit_index_market_scalers_v1(raw: RawIndexMarketDatasetV1) -> dict[str, Any]:
    chunks = {name: [] for name in ALL_MARKET_FEATURES_V1}
    combined_values = np.concatenate((raw.overlay.context, raw.external.context), axis=1)
    combined_available = np.concatenate(
        (raw.overlay.context_available, raw.external.available), axis=1
    )
    combined_missing = np.concatenate((raw.overlay.context_missing, raw.external.missing), axis=1)
    for start, stop in _merged_intervals(raw.ends):
        for position, name in enumerate(ALL_MARKET_FEATURES_V1):
            values = np.asarray(combined_values[start:stop, position])
            usable = (
                combined_available[start:stop, position]
                & ~combined_missing[start:stop, position]
                & np.isfinite(values)
            )
            if usable.any():
                chunks[name].append(values[usable].astype(np.float64))
    target_stats: dict[str, dict[str, Any]] = {}
    means: dict[str, float] = {}
    medians: dict[str, float] = {}
    for position, horizon in enumerate(HORIZONS_V2):
        usable = raw.overlay.target_valid[raw.ends, position]
        values = np.asarray(raw.overlay.target[raw.ends[usable], position], dtype=np.float64)
        target_stats[str(horizon)] = _stats(values, clip=False)
        means[str(horizon)] = float(values.mean())
        medians[str(horizon)] = float(np.median(values))
    result = {
        "schema_version": "absolute_return_index_market_scalers_v1",
        "fit_role": "train_only",
        "train_segment": [raw.start, raw.end],
        "train_market_samples": len(raw),
        "market_feature_order": list(ALL_MARKET_FEATURES_V1),
        "horizons": list(HORIZONS_V2),
        "index_overlay_manifest_sha256": _sha256(raw.external.root / "manifest.json"),
        "market_dynamic": {
            name: _stats(np.concatenate(parts), clip=True) for name, parts in chunks.items()
        },
        "market_targets": target_stats,
        "market_target_mean": means,
        "market_target_median": medians,
        "april_read": False,
        "may_read": False,
        "june_read": False,
    }
    result["scaler_sha256"] = scaler_sha256(result)
    return result


def terminal_design_v1(
    raw: RawIndexMarketDatasetV1, scalers: dict[str, Any]
) -> np.ndarray:
    """Low-capacity causal comparator using the terminal market state."""
    ends = raw.ends
    values = np.concatenate(
        (raw.overlay.context[ends], raw.external.context[ends]), axis=1
    ).astype(np.float64, copy=True)
    available = np.concatenate(
        (raw.overlay.context_available[ends], raw.external.available[ends]), axis=1
    )
    missing = np.concatenate(
        (raw.overlay.context_missing[ends], raw.external.missing[ends]), axis=1
    )
    usable = available & ~missing & np.isfinite(values)
    for position, name in enumerate(ALL_MARKET_FEATURES_V1):
        stats = scalers["market_dynamic"][name]
        values[:, position] = np.clip(
            values[:, position], float(stats["lower"]), float(stats["upper"])
        )
        values[:, position] = (
            values[:, position] - float(stats["median"])
        ) / float(stats["iqr"])
        values[~usable[:, position], position] = 0.0
    calendar = raw.calendar[ends]
    minutes = calendar.hour.to_numpy() * 60 + calendar.minute.to_numpy()
    phase = 2.0 * np.pi * minutes / (24.0 * 60.0)
    design = np.column_stack(
        (
            np.ones(len(ends), dtype=np.float64),
            values,
            usable.astype(np.float64),
            np.sin(phase),
            np.cos(phase),
        )
    )
    if not np.isfinite(design).all():
        raise AbsoluteReturnIndexMarketStateError("non-finite Ridge design")
    return design


@dataclass(frozen=True)
class RidgeIndexMarketBaselineV1:
    coefficients: np.ndarray
    alpha: float

    @classmethod
    def fit(
        cls,
        raw: RawIndexMarketDatasetV1,
        scalers: dict[str, Any],
        *,
        alpha: float = 1.0,
    ) -> "RidgeIndexMarketBaselineV1":
        x = terminal_design_v1(raw, scalers)
        coefficients = np.zeros((x.shape[1], len(HORIZONS_V2)), dtype=np.float64)
        penalty = np.eye(x.shape[1], dtype=np.float64) * float(alpha)
        penalty[0, 0] = 0.0
        for position, horizon in enumerate(HORIZONS_V2):
            usable = np.asarray(raw.overlay.target_valid[raw.ends, position], dtype=bool)
            y = np.asarray(raw.overlay.target[raw.ends, position], dtype=np.float64)
            if usable.sum() <= x.shape[1]:
                raise AbsoluteReturnIndexMarketStateError(
                    f"insufficient Ridge rows: {horizon}"
                )
            coefficients[:, position] = np.linalg.solve(
                x[usable].T @ x[usable] + penalty, x[usable].T @ y[usable]
            )
        return cls(coefficients=coefficients, alpha=float(alpha))

    def predict(
        self, raw: RawIndexMarketDatasetV1, scalers: dict[str, Any]
    ) -> np.ndarray:
        return terminal_design_v1(raw, scalers) @ self.coefficients

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": "absolute_return_index_market_ridge_v1",
            "alpha": self.alpha,
            "coefficients": self.coefficients.tolist(),
            "feature_count": len(ALL_MARKET_FEATURES_V1),
            "uses_valid_fit_or_tuning": False,
        }


def baseline_predictions_v1(
    train: RawIndexMarketDatasetV1,
    valid: RawIndexMarketDatasetV1,
    scalers: dict[str, Any],
) -> tuple[dict[str, np.ndarray], RidgeIndexMarketBaselineV1]:
    rows = len(valid)
    mean = np.asarray(
        [scalers["market_target_mean"][str(h)] for h in HORIZONS_V2],
        dtype=np.float64,
    )
    median = np.asarray(
        [scalers["market_target_median"][str(h)] for h in HORIZONS_V2],
        dtype=np.float64,
    )
    ridge = RidgeIndexMarketBaselineV1.fit(train, scalers)
    return (
        {
            "zero": np.zeros((rows, len(HORIZONS_V2)), dtype=np.float64),
            "train_mean": np.broadcast_to(mean, (rows, len(mean))).copy(),
            "train_median": np.broadcast_to(median, (rows, len(median))).copy(),
            "ridge_terminal": ridge.predict(valid, scalers),
        },
        ridge,
    )


__all__ = [
    "ALL_MARKET_FEATURES_V1",
    "EXPERIMENT_ID",
    "INDEX_CODES",
    "INDEX_FEATURES_V1",
    "IndexMarketStateDatasetV1",
    "RawIndexMarketDatasetV1",
    "RidgeIndexMarketBaselineV1",
    "ScaledIndexMarketDatasetV1",
    "AbsoluteReturnIndexMarketStateError",
    "build_index_market_overlay",
    "baseline_predictions_v1",
    "fit_index_market_scalers_v1",
    "make_origin_dataset",
    "terminal_design_v1",
]
