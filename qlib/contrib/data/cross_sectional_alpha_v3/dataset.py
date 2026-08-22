"""V3 dataset: exact V2 population plus eight causal dynamic channels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    DYNAMIC_FEATURES as BASE_DYNAMIC_FEATURES,
    LOOKBACK,
    _merged_intervals,
    _stats,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v2.dataset import (
    HierarchicalRawDataset,
    HierarchicalScaledDataset,
)
from qlib.contrib.data.cross_sectional_alpha_v3.feature_reconstruction import RECONSTRUCTED_FEATURES


class CrossSectionalV3DataError(RuntimeError):
    pass


DYNAMIC_FEATURES = (*BASE_DYNAMIC_FEATURES, *RECONSTRUCTED_FEATURES)


class FeatureSequenceOverlay:
    def __init__(self, root: Path, *, config_sha256: str) -> None:
        self.root = root.resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise CrossSectionalV3DataError("V3 feature sequence overlay absent")
        self.manifest = json.loads(manifest_path.read_text())
        if (
            self.manifest.get("decision") != "PASS_V3_FEATURE_SEQUENCE_MATERIALIZATION"
            or self.manifest.get("config_sha256") != config_sha256
            or self.manifest.get("april_or_later_read") is not False
            or tuple(self.manifest.get("feature_order", ())) != RECONSTRUCTED_FEATURES
            or self.manifest.get("future_label_field_read_for_feature_construction") is not False
        ):
            raise CrossSectionalV3DataError("V3 feature overlay identity drift")
        item = self.manifest["files"][0]
        path = self.root / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
            raise CrossSectionalV3DataError("V3 feature overlay byte drift")
        self.features = np.load(path, mmap_mode="r")
        if tuple(self.features.shape) != tuple(item["shape"]) or self.features.dtype != np.float32:
            raise CrossSectionalV3DataError("V3 feature overlay geometry drift")


class V3RawDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, *, config_path: Path, start: str, end: str) -> None:
        self.config_path = config_path.resolve()
        self.config = json.loads(self.config_path.read_text())
        if (
            self.config.get("schema_version") != "cross_sectional_alpha_v3_config_v1"
            or self.config.get("experiment_id") != "cross_sectional_alpha_v3"
            or self.config["time_protocol"]["april_or_later_read"] is not False
            or tuple(self.config["features"]["new_dynamic_order"]) != RECONSTRUCTED_FEATURES
        ):
            raise CrossSectionalV3DataError("V3 config drift")
        root = Path(self.config["roots"]["project_root"])
        v2_path = root / self.config["immutable_v2_inputs"]["v2_config"]
        if sha256_file(v2_path) != self.config["immutable_v2_inputs"]["v2_config_sha256"]:
            raise CrossSectionalV3DataError("V2 config identity drift")
        self.base = HierarchicalRawDataset(config_path=v2_path, start=start, end=end)
        self.overlay = FeatureSequenceOverlay(
            root / self.config["roots"]["feature_overlay_root"],
            config_sha256=sha256_file(self.config_path),
        )
        if self.overlay.features.shape[:2] != (
            len(self.base.base.provider.symbols),
            len(self.base.base.provider.calendar),
        ):
            raise CrossSectionalV3DataError("V3 feature/provider geometry drift")
        self.symbol_positions = self.base.symbol_positions
        self.ends = self.base.ends
        self.reference_sha256 = self.base.reference_sha256
        # Expose the immutable V1 provider at the same level as the formal
        # V2 dataset.  Evaluation/training utilities only need read-only
        # calendar/catalog metadata and must not unwrap implementation layers.
        self.provider = self.base.base.provider
        self.base.provider = self.provider
        self.start, self.end = start, end

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        value = self.base[int(item)]
        position = int(value["symbol_position"])
        end = int(value["calendar_index"])
        start = end - LOOKBACK + 1
        raw = np.asarray(self.overlay.features[position, start : end + 1], dtype=np.float32)
        available = np.isfinite(raw)
        extra = np.where(available, raw, 0.0).astype(np.float32, copy=False)
        values = torch.cat((value["values"], torch.from_numpy(extra.copy())), dim=1)
        available_tensor = torch.cat((value["available"], torch.from_numpy(available.copy())), dim=1)
        missing = torch.cat((value["missing"], torch.from_numpy((~available).copy())), dim=1)
        if values.shape != (LOOKBACK, len(DYNAMIC_FEATURES)):
            raise CrossSectionalV3DataError("V3 sequence shape drift")
        return value | {"values": values, "available": available_tensor, "missing": missing}


def fit_v3_train_scalers(raw: V3RawDataset, *, v2_scalers: dict[str, Any]) -> dict[str, Any]:
    if (
        v2_scalers.get("schema_version") != "cross_sectional_alpha_v2_train_scalers_v1"
        or v2_scalers.get("train_reference_sha256") != raw.reference_sha256
    ):
        raise CrossSectionalV3DataError("V2 scaler reuse population drift")
    chunks: dict[str, list[np.ndarray]] = {feature: [] for feature in RECONSTRUCTED_FEATURES}
    for position in np.unique(raw.symbol_positions):
        selected = raw.symbol_positions == position
        intervals = _merged_intervals(raw.ends[selected])
        for left, right in intervals:
            values = np.asarray(raw.overlay.features[int(position), left:right], dtype=np.float64)
            for index, feature in enumerate(RECONSTRUCTED_FEATURES):
                usable = np.isfinite(values[:, index])
                if usable.any():
                    chunks[feature].append(values[usable, index])
    new_stats = {feature: _stats(np.concatenate(chunks[feature]), clip=True) for feature in RECONSTRUCTED_FEATURES}
    result = {
        "schema_version": "cross_sectional_alpha_v3_train_scalers_v1",
        "fit_role": "v3_train_only",
        "train_segment": [raw.start, raw.end],
        "train_rows": len(raw),
        "train_reference_sha256": raw.reference_sha256,
        "base_v2_scalers": v2_scalers,
        "base_v2_scaler_sha256": hashlib.sha256(canonical_json(v2_scalers)).hexdigest(),
        "new_dynamic_order": list(RECONSTRUCTED_FEATURES),
        "new_dynamic": new_stats,
    }
    result["scaler_sha256"] = hashlib.sha256(canonical_json(result)).hexdigest()
    return result


class V3ScaledDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, raw: V3RawDataset, scalers: dict[str, Any]) -> None:
        if (
            scalers.get("schema_version") != "cross_sectional_alpha_v3_train_scalers_v1"
            or tuple(scalers.get("new_dynamic_order", ())) != RECONSTRUCTED_FEATURES
            or raw.start == "2025-07-01"
            and scalers.get("train_reference_sha256") != raw.reference_sha256
        ):
            raise CrossSectionalV3DataError("V3 scaler identity drift")
        self.raw, self.scalers = raw, scalers
        self.scaled_base = HierarchicalScaledDataset(raw.base, scalers["base_v2_scalers"])

    def __len__(self) -> int:
        return len(self.raw)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        raw_value = self.raw[int(item)]
        base_value = self.scaled_base[int(item)]
        extra = raw_value["values"][:, len(BASE_DYNAMIC_FEATURES) :].clone()
        extra_available = raw_value["available"][:, len(BASE_DYNAMIC_FEATURES) :]
        for index, feature in enumerate(RECONSTRUCTED_FEATURES):
            stats = self.scalers["new_dynamic"][feature]
            extra[:, index].clamp_(float(stats["lower"]), float(stats["upper"]))
            extra[:, index].sub_(float(stats["median"])).div_(float(stats["iqr"]))
            extra[:, index].masked_fill_(~extra_available[:, index], 0.0)
        return (
            raw_value
            | base_value
            | {
                "values": torch.cat((base_value["values"], extra), dim=1),
                "available": raw_value["available"],
                "missing": raw_value["missing"],
            }
        )


__all__ = [
    "DYNAMIC_FEATURES",
    "FeatureSequenceOverlay",
    "V3RawDataset",
    "V3ScaledDataset",
    "fit_v3_train_scalers",
]
