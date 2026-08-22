#!/usr/bin/env python3
"""Fit V3 Train-only scalers and audit exact V2 population/feature coverage."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from qlib.contrib.data.cross_sectional_alpha_v1.dataset import LOOKBACK, _merged_intervals
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v3.dataset import (
    RECONSTRUCTED_FEATURES,
    V3RawDataset,
    V3ScaledDataset,
    fit_v3_train_scalers,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v3/config.json"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def coverage(raw: V3RawDataset) -> dict[str, object]:
    endpoint_valid = np.zeros(len(RECONSTRUCTED_FEATURES), dtype=np.int64)
    endpoint_total = 0
    lookback_valid = np.zeros(len(RECONSTRUCTED_FEATURES), dtype=np.int64)
    lookback_total = 0
    for position in np.unique(raw.symbol_positions):
        selected = raw.symbol_positions == position
        ends = raw.ends[selected].astype(np.int64)
        endpoint = np.asarray(raw.overlay.features[int(position), ends], dtype=np.float32)
        endpoint_valid += np.isfinite(endpoint).sum(axis=0)
        endpoint_total += len(endpoint)
        for left, right in _merged_intervals(ends):
            values = np.asarray(raw.overlay.features[int(position), left:right], dtype=np.float32)
            lookback_valid += np.isfinite(values).sum(axis=0)
            lookback_total += len(values)
    return {
        "sample_endpoint_rows": endpoint_total,
        "unique_lookback_positions": lookback_total,
        "features": {
            feature: {
                "endpoint_usable_fraction": float(endpoint_valid[index] / endpoint_total),
                "unique_lookback_usable_fraction": float(lookback_valid[index] / lookback_total),
            }
            for index, feature in enumerate(RECONSTRUCTED_FEATURES)
        },
    }


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    segments = {
        "train": tuple(config["time_protocol"]["train"]),
        "select_valid": tuple(config["time_protocol"]["select_valid"]),
    }
    segments |= {
        name: tuple(value)
        for name, value in config["time_protocol"]["temporal_transfer"].items()
    }
    output = ROOT / config["roots"]["artifact_root"] / "preparation"
    output.mkdir(parents=True, exist_ok=True)

    v2_config_path = ROOT / config["immutable_v2_inputs"]["v2_config"]
    v2_config = json.loads(v2_config_path.read_text(encoding="utf-8"))
    v2_run = ROOT / v2_config["roots"]["artifact_root"]
    v2_prep_path = v2_run / "preparation/manifest.json"
    v2_scaler_path = v2_run / "preparation/train_scalers.json"
    v2_prep = json.loads(v2_prep_path.read_text(encoding="utf-8"))
    if (
        sha256_file(v2_config_path) != config["immutable_v2_inputs"]["v2_config_sha256"]
        or v2_prep.get("decision") != "PASS_V2_PREPARATION"
        or v2_prep.get("config_sha256") != sha256_file(v2_config_path)
        or v2_prep.get("scalers_sha256") != sha256_file(v2_scaler_path)
    ):
        raise RuntimeError("immutable V2 preparation identity drift")
    v2_scalers = json.loads(v2_scaler_path.read_text(encoding="utf-8"))

    datasets = {
        name: V3RawDataset(config_path=CONFIG, start=bounds[0], end=bounds[1])
        for name, bounds in segments.items()
    }
    scaler_path = output / "train_scalers.json"
    if scaler_path.is_file():
        scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
        if scalers.get("train_reference_sha256") != datasets["train"].reference_sha256:
            raise RuntimeError("partial V3 scaler identity drift")
    else:
        scalers = fit_v3_train_scalers(datasets["train"], v2_scalers=v2_scalers)
        atomic_json(scaler_path, scalers)

    audits: dict[str, object] = {}
    expected = v2_prep["samples"]
    exact_population = True
    for name, dataset in datasets.items():
        same = (
            len(dataset) == int(expected[name]["rows"])
            and dataset.reference_sha256 == expected[name]["reference_sha256"]
        )
        exact_population &= same
        audits[name] = {
            "rows": len(dataset),
            "reference_sha256": dataset.reference_sha256,
            "exact_v2_population": same,
            "coverage": coverage(dataset),
        }

    scaled = V3ScaledDataset(datasets["train"], scalers)
    rng = np.random.default_rng(int(config["training"]["seed"]))
    checks = rng.choice(len(scaled), size=256, replace=False)
    finite = True
    shape_ok = True
    target_identity_error = 0.0
    for index in checks:
        item = scaled[int(index)]
        finite &= bool(np.isfinite(item["values"].numpy()).all())
        shape_ok &= tuple(item["values"].shape) == (LOOKBACK, 20)
        target_identity_error = max(
            target_identity_error,
            abs(
                float(item["industry_component_target"] + item["stock_residual_target"])
                - float(item["target"])
            ),
        )
    passed = exact_population and finite and shape_ok and target_identity_error <= 2e-6
    manifest = {
        "schema_version": "cross_sectional_alpha_v3_preparation_manifest_v1",
        "decision": "PASS_V3_PREPARATION" if passed else "FAIL_V3_PREPARATION",
        "config_sha256": sha256_file(CONFIG),
        "feature_overlay_manifest_sha256": sha256_file(
            ROOT / config["roots"]["feature_overlay_root"] / "manifest.json"
        ),
        "v2_preparation_manifest_sha256": sha256_file(v2_prep_path),
        "v2_scalers_sha256": sha256_file(v2_scaler_path),
        "scalers_sha256": sha256_file(scaler_path),
        "samples": audits,
        "sampled_scaled_interface": {
            "samples": len(checks),
            "finite_values": finite,
            "shape_480_by_20": shape_ok,
            "maximum_standardized_component_sum_error": target_identity_error,
        },
        "feature_identity": "exact_v2_dynamic12_plus_eight_causal_OHLCVA_channels_slow5_industry",
        "future_label_field_read_for_new_features": False,
        "april_or_later_read": False,
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
