"""Independent stock-residual dataset with rich, simple market conditioning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset

from qlib.contrib.data.absolute_return_direct_v1.dataset import _scale, scaler_sha256
from qlib.contrib.data.absolute_return_direct_v1.minute_absolute_return_c4_features_v1 import DYNAMIC_FEATURES, SLOW_FEATURES
from qlib.contrib.data.absolute_return_index_market_state_v1 import IndexMarketOverlayV1
from qlib.contrib.data.absolute_return_market_feature_rebuild_dataset_v1 import FeatureOverlay, VARIANT_FEATURES
from qlib.contrib.data.absolute_return_market_residual_v1.dataset import CourageStrictV2Dataset, fit_train_scalers_v2


EXPERIMENT_ID: Final[str] = "absolute_return_residual_feature_rebuild_v1"
FOCUS_HORIZONS: Final[tuple[int, int]] = (240, 480)
FOCUS_POSITIONS: Final[tuple[int, int]] = (5, 6)
SEGMENTS: Final[dict[str, tuple[str, str]]] = {
    "train": ("2025-07-01", "2025-11-03"),
    "valid_select": ("2025-11-03", "2025-12-01"),
    "calibration": ("2025-12-01", "2026-01-05"),
    "evaluation": ("2026-01-05", "2026-02-02"),
}
MARKET_FEATURES: Final[tuple[str, ...]] = VARIANT_FEATURES["enhanced54"]


class ResidualFeatureDataError(RuntimeError):
    pass


class RawResidualDataset(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(self, *, base, index_overlay: IndexMarketOverlayV1, feature_overlay: FeatureOverlay) -> None:
        self.base, self.index_overlay, self.feature_overlay = base, index_overlay, feature_overlay
        self.provider, self.ends, self.symbol_positions = base.provider, base.ends, base.symbol_positions
        self.overlay, self.start, self.end = base.overlay, base.start, base.end

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index: int):
        item = self.base[index]
        end = int(item["calendar_index"]); start = end - 1199
        index_values = np.asarray(self.index_overlay.context[start:end + 1], np.float32).copy()
        index_available = np.asarray(self.index_overlay.available[start:end + 1], bool).copy()
        index_missing = np.asarray(self.index_overlay.missing[start:end + 1], bool).copy()
        extra_values = np.asarray(self.feature_overlay.context[start:end + 1], np.float32).copy()
        extra_available = np.asarray(self.feature_overlay.available[start:end + 1], bool).copy()
        extra_missing = np.asarray(self.feature_overlay.missing[start:end + 1], bool).copy()
        return item | {
            "market_values": torch.cat((item["market_values"], torch.from_numpy(index_values), torch.from_numpy(extra_values)), dim=1),
            "market_available": torch.cat((item["market_available"], torch.from_numpy(index_available), torch.from_numpy(extra_available)), dim=1),
            "market_missing": torch.cat((item["market_missing"], torch.from_numpy(index_missing), torch.from_numpy(extra_missing)), dim=1),
        }


class ScaledResidualDataset(TorchDataset[dict[str, torch.Tensor]]):
    def __init__(self, *, raw: RawResidualDataset, scalers: dict[str, Any]) -> None:
        self.raw, self.scalers = raw, scalers

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, index: int):
        item = self.raw[index]
        values = item["values"].clone()
        _scale(values, item["available"] & ~item["missing"], [self.scalers["stock_dynamic"][name] for name in DYNAMIC_FEATURES])
        slow = item["slow_values"].clone()
        _scale(slow.unsqueeze(0), item["slow_available"].unsqueeze(0), [self.scalers["stock_slow"][name] for name in SLOW_FEATURES])
        market = item["market_values"].clone()
        _scale(market, item["market_available"] & ~item["market_missing"], [self.scalers["market_dynamic"][name] for name in MARKET_FEATURES])
        alpha = item["alpha_targets"].clone()
        for source, horizon in zip(FOCUS_POSITIONS, FOCUS_HORIZONS, strict=True):
            if item["alpha_target_mask"][source]:
                stats = self.scalers["alpha_targets"][str(horizon)]
                alpha[source] = (alpha[source] - stats["median"]) / stats["iqr"]
            else:
                alpha[source] = 0.0
        return item | {"values": values, "slow_values": slow, "market_values": market, "alpha_targets": alpha}


class ResidualFeatureDataset:
    def __init__(self, *, project_root: Path) -> None:
        self.root = project_root.resolve()
        self.base = CourageStrictV2Dataset(
            provider_root=self.root / "data/absolute_return_direct_v1/qlib_provider",
            overlay_root=self.root / "data/absolute_return_market_residual_v1/train_march_market_overlay",
            segments=SEGMENTS,
        )

    def prepare(self, segment: str, *, scalers: dict[str, Any] | None = None):
        base = self.base.prepare_stock(segment)
        raw = RawResidualDataset(
            base=base,
            index_overlay=IndexMarketOverlayV1(self.root / "data/absolute_return_index_market_state_v1/index_overlay", base.provider),
            feature_overlay=FeatureOverlay(self.root / "data/absolute_return_market_feature_rebuild_v1/market_overlay", base.provider),
        )
        return raw if scalers is None else ScaledResidualDataset(raw=raw, scalers=scalers)


def fit_residual_scalers(dataset: ResidualFeatureDataset) -> dict[str, Any]:
    raw = dataset.prepare("train")
    base = fit_train_scalers_v2(raw.base)
    # Reuse independently fitted, same-Train market statistics from the paired enhanced54 run.
    market_scalers_path = dataset.root / "artifacts/absolute_return_market_feature_rebuild_v1/enhanced54/train_scalers.json"
    market = json.loads(market_scalers_path.read_text(encoding="utf-8"))
    if market.get("variant") != "enhanced54" or market.get("train_segment") != ["2025-07-01", "2025-11-03"]:
        raise ResidualFeatureDataError("enhanced market scaler identity drift")
    result = {
        "schema_version": "absolute_return_residual_feature_scalers_v1",
        "fit_role": "train_only",
        "train_segment": ["2025-07-01", "2025-11-03"],
        "train_samples": len(raw),
        "stock_dynamic": base["stock_dynamic"],
        "stock_slow": base["stock_slow"],
        "market_dynamic": market["market_dynamic"],
        "alpha_targets": {str(h): base["alpha_targets"][str(h)] for h in FOCUS_HORIZONS},
        "market_feature_order": list(MARKET_FEATURES),
        "source_scaler_sha256": {"base_v2": base["scaler_sha256"], "enhanced54": market["scaler_sha256"]},
        "april_2026_or_later_read": False,
    }
    result["scaler_sha256"] = scaler_sha256(result)
    return result


__all__ = ["EXPERIMENT_ID", "FOCUS_HORIZONS", "FOCUS_POSITIONS", "MARKET_FEATURES", "ResidualFeatureDataset", "fit_residual_scalers"]
