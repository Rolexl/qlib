"""Fit route-owned Train scalers and audit all authorized data segments."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import (
    CrossSectionalRawDataset,
    DYNAMIC_FEATURES,
    fit_train_scalers,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "examples/cross_sectional_alpha_v1/config.json"


class CrossSectionalPreparationError(RuntimeError):
    pass


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def _segment_specs(config: dict[str, Any]) -> dict[str, tuple[str, str]]:
    time = config["time_protocol"]
    return {
        "train": tuple(time["train"]),
        "select_valid": tuple(time["select_valid"]),
        "february": tuple(time["temporal_transfer"]["february"]),
        "march": tuple(time["temporal_transfer"]["march"]),
    }


def _target_vector(dataset: CrossSectionalRawDataset) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for position in np.unique(dataset.symbol_positions):
        selected = dataset.symbol_positions == position
        ends = dataset.ends[selected]
        arrays = dataset._arrays(int(position))
        absolute = np.asarray(arrays[f"label_return_{dataset.horizon}"][ends], dtype=np.float64)
        center = np.asarray(dataset.overlay.label_pool_median[dataset.horizon][ends], dtype=np.float64)
        chunks.append(absolute - center)
    result = np.concatenate(chunks)
    if len(result) != len(dataset) or not np.isfinite(result).all():
        raise CrossSectionalPreparationError("relative target vector drift")
    return result


def _group_medians(ends: np.ndarray, values: np.ndarray) -> np.ndarray:
    order = np.argsort(ends, kind="stable")
    sorted_ends = ends[order]
    sorted_values = values[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_ends)) + 1, len(sorted_ends)]
    return np.asarray(
        [np.median(sorted_values[left:right]) for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)],
        dtype=np.float64,
    )


def _sample_missingness(dataset: CrossSectionalRawDataset, count: int = 2048) -> dict[str, Any]:
    indices = np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=np.int64)
    missing = np.zeros((len(indices), len(DYNAMIC_FEATURES)), dtype=np.float64)
    position_missing = np.zeros((len(dataset[0]["values"]), len(DYNAMIC_FEATURES)), dtype=np.float64)
    for row, index in enumerate(indices):
        item = dataset[int(index)]
        unusable = (~item["available"] | item["missing"]).numpy()
        missing[row] = unusable.mean(axis=0)
        position_missing += unusable
    position_missing /= len(indices)
    return {
        "sample_rows": int(len(indices)),
        "per_feature_missing_rate": {
            feature: float(missing[:, idx].mean())
            for idx, feature in enumerate(DYNAMIC_FEATURES)
        },
        "lookback_position": {
            "shape": list(position_missing.shape),
            "maximum_missing_rate": float(position_missing.max()),
            "oldest_position_mean": float(position_missing[0].mean()),
            "terminal_position_mean": float(position_missing[-1].mean()),
            "sha256": hashlib.sha256(position_missing.astype("<f4").tobytes(order="C")).hexdigest(),
        },
    }


def _audit(dataset: CrossSectionalRawDataset) -> dict[str, Any]:
    values = _target_vector(dataset)
    counts = np.unique(dataset.ends, return_counts=True)[1]
    medians = _group_medians(dataset.ends, values)
    q = np.quantile(values, [0.01, 0.25, 0.5, 0.75, 0.99])
    return {
        "segment": [dataset.start, dataset.end],
        "samples": len(dataset),
        "reference_sha256": dataset.reference_sha256,
        "signal_timestamps": int(len(counts)),
        "cross_section_size": {
            "minimum": int(counts.min()),
            "median": float(np.median(counts)),
            "maximum": int(counts.max()),
        },
        "relative_target": {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "p01": float(q[0]),
            "p25": float(q[1]),
            "median": float(q[2]),
            "p75": float(q[3]),
            "p99": float(q[4]),
            "up_rate": float((values > 0).mean()),
            "per_signal_median_max_abs": float(np.abs(medians).max()),
            "per_signal_median_mean_abs": float(np.abs(medians).mean()),
        },
        "missingness_audit": _sample_missingness(dataset),
    }


def run() -> Path:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output = ROOT / config["roots"]["artifact_root"] / "preparation"
    scaler_path = output / "train_scalers.json"
    report_path = output / "dataset_audit.json"
    manifest_path = output / "manifest.json"
    config_sha = sha256_file(CONFIG_PATH)
    overlay_manifest = ROOT / config["roots"]["overlay_root"] / "manifest.json"
    overlay_sha = sha256_file(overlay_manifest)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_sha256") != config_sha or manifest.get("overlay_manifest_sha256") != overlay_sha:
            raise CrossSectionalPreparationError("existing preparation identity drift")
        for path, key in ((scaler_path, "train_scalers_sha256"), (report_path, "dataset_audit_sha256")):
            if not path.is_file() or sha256_file(path) != manifest[key]:
                raise CrossSectionalPreparationError("existing preparation byte drift")
        return manifest_path
    datasets = {
        name: CrossSectionalRawDataset(
            config_path=CONFIG_PATH, start=start, end=end, horizon=120, cache_capacity=8
        )
        for name, (start, end) in _segment_specs(config).items()
    }
    scalers = fit_train_scalers(datasets["train"])
    _atomic_json(scaler_path, scalers)
    report = {
        "schema_version": "cross_sectional_alpha_v1_dataset_audit_v1",
        "decision": "PASS_CROSS_SECTIONAL_STAGE1_DATASET_AUDIT",
        "config_sha256": config_sha,
        "overlay_manifest_sha256": overlay_sha,
        "horizon": 120,
        "segments": {name: _audit(dataset) for name, dataset in datasets.items()},
        "off_pool_history_remains_lookback_eligible": True,
        "april_or_later_read": False,
    }
    _atomic_json(report_path, report)
    manifest = {
        "schema_version": "cross_sectional_alpha_v1_preparation_manifest_v1",
        "decision": "PASS_CROSS_SECTIONAL_STAGE1_PREPARATION",
        "config_sha256": config_sha,
        "overlay_manifest_sha256": overlay_sha,
        "train_scalers_sha256": sha256_file(scaler_path),
        "dataset_audit_sha256": sha256_file(report_path),
        "april_or_later_read": False,
        "training_executed": False,
    }
    _atomic_json(manifest_path, manifest)
    return manifest_path


if __name__ == "__main__":
    print(run())
