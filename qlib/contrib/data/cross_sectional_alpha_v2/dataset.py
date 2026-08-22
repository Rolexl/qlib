"""V2 wrapper over the immutable V1 feature/label population."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    CrossSectionalRawDataset,
    CrossSectionalScaledDataset,
    fit_train_scalers,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


class CrossSectionalV2DataError(RuntimeError):
    pass


class IndustryCenterOverlay:
    def __init__(self, root: Path, *, v2_config_sha256: str) -> None:
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise CrossSectionalV2DataError("V2 industry-center overlay absent")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            self.manifest.get("decision") != "PASS_V2_INDUSTRY_CENTER_OVERLAY"
            or self.manifest.get("v2_config_sha256") != v2_config_sha256
            or self.manifest.get("april_or_later_read") is not False
        ):
            raise CrossSectionalV2DataError("V2 overlay identity drift")
        for item in self.manifest["files"]:
            path = self.root / item["path"]
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise CrossSectionalV2DataError(f"V2 overlay byte drift: {path}")
        self.center = np.load(self.root / "industry_label_median_120.npy", mmap_mode="r")
        self.count = np.load(self.root / "industry_label_count_120.npy", mmap_mode="r")


class HierarchicalRawDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, *, config_path: Path, start: str, end: str) -> None:
        self.config_path = config_path.resolve()
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        if (
            self.config.get("schema_version") != "cross_sectional_alpha_v2_config_v3"
            or self.config.get("experiment_id") != "cross_sectional_alpha_v2"
            or self.config["time_protocol"]["april_or_later_read"] is not False
        ):
            raise CrossSectionalV2DataError("V2 config drift")
        root = Path(self.config["roots"]["project_root"])
        v1_path = root / self.config["immutable_v1_inputs"]["v1_config"]
        if sha256_file(v1_path) != self.config["immutable_v1_inputs"]["v1_config_sha256"]:
            raise CrossSectionalV2DataError("V1 config identity drift")
        self.base = CrossSectionalRawDataset(config_path=v1_path, start=start, end=end, horizon=120)
        self.overlay = IndustryCenterOverlay(
            root / self.config["roots"]["v2_overlay_root"],
            v2_config_sha256=sha256_file(self.config_path),
        )
        if self.overlay.center.shape[0] != len(self.base.provider.calendar):
            raise CrossSectionalV2DataError("V2 overlay calendar drift")
        # V2 preserves the exact V1 PIT population. Sparse or unknown industries
        # fall back to a zero industry component rather than filtering stocks.
        self.indices = np.arange(len(self.base), dtype=np.int64)
        self.symbol_positions = self.base.symbol_positions[self.indices]
        self.ends = self.base.ends[self.indices]
        self.reference_sha256 = hashlib.sha256(
            self.symbol_positions.astype(np.int32).tobytes() + self.ends.astype(np.int32).tobytes()
        ).hexdigest()
        self.start, self.end = start, end

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        value = self.base[int(self.indices[int(item)])]
        calendar = int(value["calendar_index"])
        industry = int(value["industry_id"])
        pool = float(value["pool_center"])
        minimum = int(self.config["population"]["minimum_industry_members_for_active_component"])
        active = (
            0 < industry < self.overlay.center.shape[1]
            and int(self.overlay.count[calendar, industry]) >= minimum
            and np.isfinite(self.overlay.center[calendar, industry])
        )
        center = float(self.overlay.center[calendar, industry]) if active else pool
        raw = float(value["raw_target"])
        industry_component = center - pool
        stock_residual = raw - center
        final = industry_component + stock_residual
        if not np.isfinite(final) or abs(final - float(value["target"])) > 2e-8:
            raise CrossSectionalV2DataError("hierarchical component sum drift")
        return value | {
            "target": torch.tensor(final, dtype=torch.float32),
            "industry_component_target": torch.tensor(industry_component, dtype=torch.float32),
            "stock_residual_target": torch.tensor(stock_residual, dtype=torch.float32),
            "industry_center": torch.tensor(center, dtype=torch.float32),
            "industry_component_active": torch.tensor(active, dtype=torch.bool),
        }


class HierarchicalScaledDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, raw: HierarchicalRawDataset, scalers: dict[str, Any]) -> None:
        if (
            scalers.get("schema_version") != "cross_sectional_alpha_v2_train_scalers_v1"
            or scalers.get("fit_role") != "v2_train_only"
            or scalers.get("train_reference_sha256") != raw.reference_sha256
            and raw.start == "2025-07-01"
        ):
            raise CrossSectionalV2DataError("V2 scaler identity drift")
        self.raw, self.scalers = raw, scalers
        self.scaled_base = CrossSectionalScaledDataset(raw.base, scalers["feature_and_pool"])

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        base_index = int(self.raw.indices[int(item)])
        value = self.raw[int(item)]
        scaled = self.scaled_base[base_index]
        targets = self.scalers["hierarchical_targets"]
        common = float(targets["common_iqr"])
        industry = (value["industry_component_target"] - float(targets["industry_center"])) / common
        residual = (value["stock_residual_target"] - float(targets["residual_center"])) / common
        final = industry + residual
        pool = (value["target"] - float(targets["pool_center"])) / common
        if not torch.isclose(final, pool, rtol=0, atol=2e-6):
            raise CrossSectionalV2DataError("standardized component sum drift")
        return (
            scaled
            | value
            | {
                "values": scaled["values"],
                "slow_values": scaled["slow_values"],
                "target": pool,
                "industry_component_target": industry,
                "stock_residual_target": residual,
            }
        )


def fit_v2_train_scalers(
    raw: HierarchicalRawDataset, *, exact_population_base_scalers: dict[str, Any] | None = None
) -> dict[str, Any]:
    # Fit the unchanged feature transforms on the exact V2 Train population.
    if exact_population_base_scalers is not None:
        if exact_population_base_scalers.get(
            "train_reference_sha256"
        ) != raw.reference_sha256 or exact_population_base_scalers.get("train_samples") != len(raw):
            raise CrossSectionalV2DataError("base scaler population is not exact V2 Train")
        base_scalers = exact_population_base_scalers
    else:
        filtered = CrossSectionalRawDataset(
            config_path=Path(raw.base.config["roots"]["project_root"])
            / "examples/cross_sectional_alpha_v1/config.json",
            start=raw.start,
            end=raw.end,
            horizon=120,
        )
        filtered.symbol_positions = raw.symbol_positions.copy()
        filtered.ends = raw.ends.copy()
        filtered.reference_sha256 = raw.reference_sha256
        base_scalers = fit_train_scalers(filtered)
    industry_parts, residual_parts = [], []
    positions = raw.symbol_positions
    boundaries = np.r_[0, np.flatnonzero(np.diff(positions)) + 1, len(positions)]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        position = int(positions[left])
        ends = raw.ends[left:right]
        arrays = raw.base._arrays(position)
        pool = np.asarray(raw.base.overlay.label_pool_median[120][ends], dtype=np.float64)
        ids = np.asarray(arrays["industry_id"][ends], dtype=np.int64)
        center = pool.copy()
        legal = (ids > 0) & (ids < raw.overlay.center.shape[1])
        if legal.any():
            count = raw.overlay.count[ends[legal], ids[legal]]
            candidate = raw.overlay.center[ends[legal], ids[legal]]
            active = (
                count >= int(raw.config["population"]["minimum_industry_members_for_active_component"])
            ) & np.isfinite(candidate)
            legal_positions = np.flatnonzero(legal)
            center[legal_positions[active]] = candidate[active]
        absolute = np.asarray(arrays["label_return_120"][ends], dtype=np.float64)
        industry_parts.append(center - pool)
        residual_parts.append(absolute - center)
    industry = np.concatenate(industry_parts)
    residual = np.concatenate(residual_parts)
    industry_center = float(np.median(industry))
    pool_center = float(base_scalers["target"]["median"])
    common_iqr = float(base_scalers["target"]["iqr"])
    result = {
        "schema_version": "cross_sectional_alpha_v2_train_scalers_v1",
        "fit_role": "v2_train_only",
        "train_segment": [raw.start, raw.end],
        "train_rows": len(raw),
        "train_reference_sha256": raw.reference_sha256,
        "feature_and_pool": base_scalers,
        "feature_scaler_provenance": "exact_population_deterministic_v1_scaler"
        if exact_population_base_scalers is not None
        else "v2_recomputed",
        "hierarchical_targets": {
            "pool_center": pool_center,
            "industry_center": industry_center,
            "residual_center": pool_center - industry_center,
            "common_iqr": common_iqr,
            "industry_median_observed": industry_center,
            "stock_residual_median_observed": float(np.median(residual)),
            "component_sum_center_exact": True,
        },
    }
    result["scaler_sha256"] = hashlib.sha256(canonical_json(result)).hexdigest()
    return result


__all__ = [
    "CrossSectionalV2DataError",
    "HierarchicalRawDataset",
    "HierarchicalScaledDataset",
    "IndustryCenterOverlay",
    "fit_v2_train_scalers",
]
