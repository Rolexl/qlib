"""Rolling-origin market-state datasets and Train-only baselines.

This module deliberately reuses the accepted market target and six causal
market inputs from ``absolute_return_market_residual_v1``.  It does not read
stock targets into the market model, and it never reaches April or later.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qlib.contrib.data.absolute_return_direct_v1.dataset import (
    _merged_intervals,
    _stats,
    scaler_sha256,
)
from qlib.contrib.data.absolute_return_market_residual_v1.dataset import (
    CourageStrictV2Dataset,
    CourageStrictV2RawMarketDataset,
)
from qlib.contrib.data.absolute_return_market_residual_v1.market_overlay import (
    HORIZONS_V2,
    MARKET_FEATURES_V2,
)


ORIGINS_V1: dict[str, dict[str, tuple[str, str]]] = {
    "origin_2026_01": {
        "train": ("2025-07-01", "2026-01-05"),
        "valid": ("2026-01-05", "2026-02-02"),
    },
    "origin_2026_02": {
        "train": ("2025-07-01", "2026-02-02"),
        "valid": ("2026-02-02", "2026-03-02"),
    },
    "origin_2026_03": {
        "train": ("2025-07-01", "2026-03-02"),
        "valid": ("2026-03-02", "2026-04-01"),
    },
}


class AbsoluteReturnMarketStateDataError(RuntimeError):
    """Raised when the bounded rolling-origin market contract drifts."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_origin_dataset(root: Path, origin: str) -> CourageStrictV2Dataset:
    if origin not in ORIGINS_V1:
        raise AbsoluteReturnMarketStateDataError(f"unknown origin: {origin}")
    segments = ORIGINS_V1[origin]
    if segments["valid"][1] > "2026-04-01":
        raise AbsoluteReturnMarketStateDataError("market-state study crossed April")
    return CourageStrictV2Dataset(
        provider_root=root / "data/absolute_return_direct_v1/qlib_provider",
        overlay_root=root
        / "data/absolute_return_market_residual_v1/train_march_market_overlay",
        segments=segments,
    )


def fit_market_scalers_v1(raw: CourageStrictV2RawMarketDataset) -> dict[str, Any]:
    """Fit robust dynamic/target statistics only from an origin's Train span."""
    dynamic_chunks: dict[str, list[np.ndarray]] = {
        name: [] for name in MARKET_FEATURES_V2
    }
    for start, stop in _merged_intervals(raw.ends):
        for position, name in enumerate(MARKET_FEATURES_V2):
            values = np.asarray(raw.overlay.context[start:stop, position])
            usable = (
                raw.overlay.context_available[start:stop, position]
                & ~raw.overlay.context_missing[start:stop, position]
                & np.isfinite(values)
            )
            if usable.any():
                dynamic_chunks[name].append(values[usable].astype(np.float64))
    target_stats: dict[str, dict[str, Any]] = {}
    target_means: dict[str, float] = {}
    target_medians: dict[str, float] = {}
    for position, horizon in enumerate(HORIZONS_V2):
        usable = raw.overlay.target_valid[raw.ends, position]
        values = np.asarray(raw.overlay.target[raw.ends[usable], position], dtype=np.float64)
        if not len(values):
            raise AbsoluteReturnMarketStateDataError(f"empty Train target: {horizon}")
        target_stats[str(horizon)] = _stats(values, clip=False)
        target_means[str(horizon)] = float(values.mean())
        target_medians[str(horizon)] = float(np.median(values))
    result: dict[str, Any] = {
        "schema_version": "absolute_return_market_state_scalers_v1",
        "fit_role": "train_only",
        "train_segment": [raw.start, raw.end],
        "train_market_samples": len(raw),
        "market_feature_order": list(MARKET_FEATURES_V2),
        "horizons": list(HORIZONS_V2),
        "provider_catalog_sha256": _sha256(
            raw.provider.root / "_courage_strict_v1_qlib_catalog.json"
        ),
        "market_overlay_manifest_sha256": _sha256(raw.overlay.root / "manifest.json"),
        "market_dynamic": {
            name: _stats(np.concatenate(chunks), clip=True)
            for name, chunks in dynamic_chunks.items()
        },
        "market_targets": target_stats,
        "market_target_mean": target_means,
        "market_target_median": target_medians,
        "may_read": False,
        "june_read": False,
    }
    result["scaler_sha256"] = scaler_sha256(result)
    return result


def terminal_design(raw: CourageStrictV2RawMarketDataset, scalers: dict[str, Any]) -> np.ndarray:
    """Causal low-capacity baseline design at each signal timestamp."""
    ends = raw.ends
    values = np.asarray(raw.overlay.context[ends], dtype=np.float64).copy()
    available = (
        raw.overlay.context_available[ends]
        & ~raw.overlay.context_missing[ends]
        & np.isfinite(values)
    )
    for position, name in enumerate(MARKET_FEATURES_V2):
        stats = scalers["market_dynamic"][name]
        values[:, position] = np.clip(
            values[:, position], float(stats["lower"]), float(stats["upper"])
        )
        values[:, position] = (
            values[:, position] - float(stats["median"])
        ) / float(stats["iqr"])
        values[~available[:, position], position] = 0.0
    calendar = raw.calendar[ends]
    minutes = calendar.hour.to_numpy() * 60 + calendar.minute.to_numpy()
    phase = 2.0 * np.pi * minutes / (24.0 * 60.0)
    design = np.column_stack(
        (
            np.ones(len(ends), dtype=np.float64),
            values,
            available.astype(np.float64),
            np.sin(phase),
            np.cos(phase),
        )
    )
    if not np.isfinite(design).all():
        raise AbsoluteReturnMarketStateDataError("non-finite Ridge design")
    return design


@dataclass(frozen=True)
class RidgeMarketBaselineV1:
    coefficients: np.ndarray
    alpha: float

    @classmethod
    def fit(
        cls,
        raw: CourageStrictV2RawMarketDataset,
        scalers: dict[str, Any],
        *,
        alpha: float = 1.0,
    ) -> "RidgeMarketBaselineV1":
        x = terminal_design(raw, scalers)
        coefficients = np.zeros((x.shape[1], len(HORIZONS_V2)), dtype=np.float64)
        penalty = np.eye(x.shape[1], dtype=np.float64) * float(alpha)
        penalty[0, 0] = 0.0
        for position, horizon in enumerate(HORIZONS_V2):
            usable = np.asarray(raw.overlay.target_valid[raw.ends, position], dtype=bool)
            y = np.asarray(raw.overlay.target[raw.ends, position], dtype=np.float64)
            if usable.sum() <= x.shape[1]:
                raise AbsoluteReturnMarketStateDataError(
                    f"insufficient Ridge rows: {horizon}"
                )
            xx, yy = x[usable], y[usable]
            coefficients[:, position] = np.linalg.solve(
                xx.T @ xx + penalty, xx.T @ yy
            )
        return cls(coefficients=coefficients, alpha=float(alpha))

    def predict(
        self, raw: CourageStrictV2RawMarketDataset, scalers: dict[str, Any]
    ) -> np.ndarray:
        return terminal_design(raw, scalers) @ self.coefficients

    def to_json(self) -> dict[str, Any]:
        return {
            "schema_version": "absolute_return_market_state_ridge_v1",
            "alpha": self.alpha,
            "coefficients": self.coefficients.tolist(),
            "uses_valid_fit_or_tuning": False,
        }


def baseline_predictions_v1(
    train: CourageStrictV2RawMarketDataset,
    valid: CourageStrictV2RawMarketDataset,
    scalers: dict[str, Any],
) -> tuple[dict[str, np.ndarray], RidgeMarketBaselineV1]:
    rows = len(valid)
    mean = np.asarray(
        [scalers["market_target_mean"][str(h)] for h in HORIZONS_V2],
        dtype=np.float64,
    )
    median = np.asarray(
        [scalers["market_target_median"][str(h)] for h in HORIZONS_V2],
        dtype=np.float64,
    )
    ridge = RidgeMarketBaselineV1.fit(train, scalers)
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
    "AbsoluteReturnMarketStateDataError",
    "ORIGINS_V1",
    "RidgeMarketBaselineV1",
    "baseline_predictions_v1",
    "fit_market_scalers_v1",
    "make_origin_dataset",
    "terminal_design",
]
