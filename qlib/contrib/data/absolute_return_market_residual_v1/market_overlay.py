"""Build the immutable timestamp-level market overlay for Courage Strict V2."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import warnings
from pathlib import Path
from typing import Any, Final

import numpy as np

from qlib.contrib.data.absolute_return_direct_v1.dataset import _Provider

HORIZONS_V2: Final[tuple[int, ...]] = (5, 15, 30, 60, 120, 240, 480)
MARKET_FEATURES_V2: Final[tuple[str, ...]] = (
    "market_ret_1_ew",
    "market_ret_5_ew",
    "market_ret_20_ew",
    "market_realized_vol_20_median",
    "market_positive_breadth_1",
    "market_amount_ratio_20_median",
)
_MAY_BOUNDARY: Final[np.datetime64] = np.datetime64("2026-05-01T00:00:00")


class CourageStrictV2OverlayError(RuntimeError):
    """Raised when the V2 market/target overlay is not PIT-safe."""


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


def _coverage_threshold(pool_count: np.ndarray) -> np.ndarray:
    return np.maximum(30, np.ceil(pool_count.astype(np.float64) * 0.5)).astype(np.int32)


def _pit_feature_usable(
    member: np.ndarray,
    available: np.ndarray,
    missing: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Select only same-row PIT members with an available finite feature."""
    return member & available & ~missing & np.isfinite(values)


def _benchmark_usable(
    signal_member: np.ndarray, label_valid: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Select horizon-valid V1 targets from the frozen signal population."""
    return signal_member & label_valid & np.isfinite(values)


def _percentiles(values: np.ndarray) -> dict[str, float | int]:
    finite = np.asarray(values)[np.isfinite(values)]
    if not len(finite):
        return {"min": 0, "median": 0.0, "p95": 0.0, "max": 0}
    return {
        "min": int(finite.min()),
        "median": float(np.median(finite)),
        "p95": float(np.quantile(finite, 0.95)),
        "max": int(finite.max()),
    }


def build_market_overlay(
    *,
    provider_root: Path,
    output_root: Path,
    role: str,
) -> Path:
    """Build one V2 overlay without modifying or copying V1 stock bins."""
    provider = _Provider(provider_root)
    calendar = provider.calendar.to_numpy(dtype="datetime64[ns]")
    if len(calendar) == 0 or calendar.max() >= _MAY_BOUNDARY:
        raise CourageStrictV2OverlayError("provider reaches reserved May/June boundary")
    if role not in {"train_march", "april_replay"}:
        raise CourageStrictV2OverlayError("invalid overlay role")
    catalog_path = provider.root / "_courage_strict_v1_qlib_catalog.json"
    catalog_sha = _sha256(catalog_path)
    target = output_root.resolve()
    if target.exists():
        manifest_path = target / "manifest.json"
        if not manifest_path.is_file():
            raise CourageStrictV2OverlayError(
                "immutable overlay exists without manifest"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("decision") != "PASS_V2_TARGET_AND_MARKET_OVERLAY"
            or manifest.get("v1_provider_catalog_sha256") != catalog_sha
        ):
            raise CourageStrictV2OverlayError("existing overlay identity drift")
        return manifest_path

    rows = len(calendar)
    horizons = len(HORIZONS_V2)
    market_sum = np.zeros((rows, horizons), dtype=np.float64)
    market_count = np.zeros((rows, horizons), dtype=np.int32)
    pool_count = np.zeros(rows, dtype=np.int32)
    mean_sum = np.zeros((rows, 3), dtype=np.float64)
    mean_count = np.zeros((rows, 3), dtype=np.int32)
    breadth_positive = np.zeros(rows, dtype=np.int32)
    breadth_count = np.zeros(rows, dtype=np.int32)
    median_vol = np.full((len(provider.symbols), rows), np.nan, dtype=np.float32)
    median_amount = np.full_like(median_vol, np.nan)

    for position in range(len(provider.symbols)):
        member = provider.array(position, "pit_member") > 0.5
        legal = provider.array(position, "signal_legal") > 0.5
        stride = provider.array(position, "signal_stride5") > 0.5
        signal = member & legal & stride
        pool_count += signal.astype(np.int32)
        for feature_position, feature in enumerate(
            ("stock_ret_1", "stock_ret_5", "stock_ret_20")
        ):
            values = np.asarray(provider.array(position, feature), dtype=np.float32)
            usable = _pit_feature_usable(
                member,
                provider.array(position, f"{feature}__available") > 0.5,
                provider.array(position, f"{feature}__data_missing") > 0.5,
                values,
            )
            mean_sum[usable, feature_position] += values[usable]
            mean_count[usable, feature_position] += 1
            if feature == "stock_ret_1":
                breadth_positive[usable] += (values[usable] > 0).astype(np.int32)
                breadth_count[usable] += 1
        for feature, destination in (
            ("stock_realized_vol_20", median_vol),
            ("stock_amount_ratio_20", median_amount),
        ):
            values = np.asarray(provider.array(position, feature), dtype=np.float32)
            usable = _pit_feature_usable(
                member,
                provider.array(position, f"{feature}__available") > 0.5,
                provider.array(position, f"{feature}__data_missing") > 0.5,
                values,
            )
            destination[position, usable] = values[usable]
        for h_position, horizon in enumerate(HORIZONS_V2):
            values = np.asarray(
                provider.array(position, f"label_return_{horizon}"), dtype=np.float32
            )
            valid = _benchmark_usable(
                signal,
                provider.array(position, f"label_valid_{horizon}") > 0.5,
                values,
            )
            market_sum[valid, h_position] += values[valid]
            market_count[valid, h_position] += 1

    context = np.zeros((rows, len(MARKET_FEATURES_V2)), dtype=np.float32)
    context_count = np.zeros_like(context, dtype=np.int32)
    context[:, :3] = np.divide(
        mean_sum,
        mean_count,
        out=np.zeros_like(mean_sum),
        where=mean_count > 0,
    ).astype(np.float32)
    context_count[:, :3] = mean_count
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        context[:, 3] = np.nanmedian(median_vol, axis=0)
        context[:, 5] = np.nanmedian(median_amount, axis=0)
    context_count[:, 3] = np.isfinite(median_vol).sum(axis=0, dtype=np.int32)
    context_count[:, 5] = np.isfinite(median_amount).sum(axis=0, dtype=np.int32)
    context[:, 4] = np.divide(
        breadth_positive,
        breadth_count,
        out=np.zeros(rows, dtype=np.float64),
        where=breadth_count > 0,
    ).astype(np.float32)
    context_count[:, 4] = breadth_count
    threshold = _coverage_threshold(pool_count)
    context_available = context_count >= threshold[:, None]
    context_available &= np.isfinite(context)
    context_missing = (pool_count[:, None] > 0) & ~context_available
    context[~context_available] = 0.0

    benchmark_threshold = _coverage_threshold(pool_count)
    market_valid = market_count >= benchmark_threshold[:, None]
    market_target = np.divide(
        market_sum,
        market_count,
        out=np.zeros_like(market_sum),
        where=market_count > 0,
    ).astype(np.float32)
    market_target[~market_valid] = 0.0
    signal_time = pool_count > 0

    parity_max = np.zeros(horizons, dtype=np.float64)
    alpha_sum = np.zeros(horizons, dtype=np.float64)
    alpha_count = np.zeros(horizons, dtype=np.int64)
    for position in range(len(provider.symbols)):
        signal = (
            (provider.array(position, "pit_member") > 0.5)
            & (provider.array(position, "signal_legal") > 0.5)
            & (provider.array(position, "signal_stride5") > 0.5)
        )
        for h_position, horizon in enumerate(HORIZONS_V2):
            raw = np.asarray(
                provider.array(position, f"label_return_{horizon}"), dtype=np.float32
            )
            valid = _benchmark_usable(
                signal & market_valid[:, h_position],
                provider.array(position, f"label_valid_{horizon}") > 0.5,
                raw,
            )
            alpha = raw[valid] - market_target[valid, h_position]
            reconstructed = market_target[valid, h_position] + alpha
            if len(alpha):
                parity_max[h_position] = max(
                    parity_max[h_position],
                    float(np.max(np.abs(raw[valid] - reconstructed))),
                )
                alpha_sum[h_position] += alpha.astype(np.float64).sum()
                alpha_count[h_position] += len(alpha)

    staging = target.parent / f".{target.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    records = []
    for name, value in (
        ("calendar_ns.npy", calendar.astype("datetime64[ns]").astype(np.int64)),
        ("pool_count.npy", pool_count),
        ("signal_time.npy", signal_time),
        ("market_context.npy", context),
        ("market_context_available.npy", context_available),
        ("market_context_missing.npy", context_missing),
        ("market_context_count.npy", context_count),
        ("market_target.npy", market_target),
        ("market_target_valid.npy", market_valid),
        ("market_target_count.npy", market_count),
    ):
        records.append(_write_npy(staging / name, value))
    signal_rows = signal_time.nonzero()[0]
    by_horizon = {}
    for position, horizon in enumerate(HORIZONS_V2):
        valid_counts = market_count[signal_rows, position]
        by_horizon[str(horizon)] = {
            "unique_valid_timestamps": int(market_valid[:, position].sum()),
            "benchmark_missing_rate_on_signal_grid": float(
                1.0 - market_valid[signal_rows, position].mean()
            ),
            "constituent_count": _percentiles(valid_counts),
            "alpha_rows": int(alpha_count[position]),
            "alpha_cross_section_global_mean": float(
                alpha_sum[position] / max(alpha_count[position], 1)
            ),
            "reconstruction_max_abs_error": float(parity_max[position]),
        }
    manifest = {
        "schema_version": "courage_strict_v2_two_layer_market_overlay_v1",
        "decision": "PASS_V2_TARGET_AND_MARKET_OVERLAY",
        "role": role,
        "v1_provider_root": str(provider.root),
        "v1_provider_catalog_sha256": catalog_sha,
        "v1_provider_file_set_sha256": provider.catalog["file_set_sha256"],
        "calendar_start": str(calendar.min()),
        "calendar_end_inclusive": str(calendar.max()),
        "read_end_exclusive": "2026-05-01",
        "may_read": False,
        "june_read": False,
        "training_executed": False,
        "benchmark": {
            "universe": "V1 PIT 5%-15% turnover membership at signal time",
            "stock_signal_sampling_changes_benchmark_universe": False,
            "formula": "equal_weight_mean_of_V1_raw_return_over_horizon_valid_constituents",
            "minimum_constituents": 30,
            "minimum_valid_fraction_of_signal_pool": 0.5,
            "leave_one_out": False,
        },
        "market_features": list(MARKET_FEATURES_V2),
        "horizons": list(HORIZONS_V2),
        "coverage": {
            "calendar_rows": rows,
            "instruments": len(provider.symbols),
            "signal_timestamps": int(signal_time.sum()),
            "pool_count": _percentiles(pool_count[signal_time]),
            "by_horizon": by_horizon,
        },
        "files": records,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    if target.exists():
        raise CourageStrictV2OverlayError("immutable overlay appeared during build")
    os.replace(staging, target)
    return target / "manifest.json"


__all__ = [
    "HORIZONS_V2",
    "MARKET_FEATURES_V2",
    "CourageStrictV2OverlayError",
    "_benchmark_usable",
    "_pit_feature_usable",
    "build_market_overlay",
]
