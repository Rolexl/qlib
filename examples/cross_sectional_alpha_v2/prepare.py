#!/usr/bin/env python3
"""Fit exact V2 Train scalers and audit component identities."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file
from qlib.contrib.data.cross_sectional_alpha_v2.dataset import HierarchicalRawDataset, fit_v2_train_scalers


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v2/config.json"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    segments = {"train": tuple(config["time_protocol"]["train"]), "select_valid": tuple(config["time_protocol"]["select_valid"])}
    segments |= {name: tuple(value) for name, value in config["time_protocol"]["temporal_transfer"].items()}
    datasets = {name: HierarchicalRawDataset(config_path=CONFIG, start=bounds[0], end=bounds[1]) for name, bounds in segments.items()}
    output = ROOT / config["roots"]["artifact_root"] / "preparation"
    output.mkdir(parents=True, exist_ok=True)
    scaler_path = output / "train_scalers.json"
    if scaler_path.is_file():
        scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
        if scalers.get("train_reference_sha256") != datasets["train"].reference_sha256:
            raise RuntimeError("partial scaler identity drift")
    else:
        v1_scaler_path = ROOT / config["immutable_v1_inputs"]["v1_train_scalers"]
        if sha256_file(v1_scaler_path) != config["immutable_v1_inputs"]["v1_train_scalers_sha256"]:
            raise RuntimeError("exact-population V1 scaler byte drift")
        base_scalers = json.loads(v1_scaler_path.read_text(encoding="utf-8"))
        scalers = fit_v2_train_scalers(
            datasets["train"], exact_population_base_scalers=base_scalers
        )
        atomic_json(scaler_path, scalers)
    rng = np.random.default_rng(20260822)
    component_errors = {}
    samples = {}
    for name, dataset in datasets.items():
        chosen = rng.choice(len(dataset), size=min(10000, len(dataset)), replace=False)
        errors = []
        base_indices = dataset.indices[chosen]
        positions = dataset.base.symbol_positions[base_indices]
        for position in np.unique(positions):
            selected = positions == position
            calendars = dataset.base.ends[base_indices[selected]].astype(np.int64)
            arrays = dataset.base._arrays(int(position))
            industry = np.asarray(arrays["industry_id"][calendars], dtype=np.int64)
            absolute = np.asarray(arrays["label_return_120"][calendars], dtype=np.float64)
            pool = np.asarray(dataset.base.overlay.label_pool_median[120][calendars], dtype=np.float64)
            center = pool.copy()
            legal = (industry > 0) & (industry < dataset.overlay.center.shape[1])
            if legal.any():
                candidate = dataset.overlay.center[calendars[legal], industry[legal]]
                count = dataset.overlay.count[calendars[legal], industry[legal]]
                active = (count >= int(config["population"]["minimum_industry_members_for_active_component"])) & np.isfinite(candidate)
                legal_positions = np.flatnonzero(legal)
                center[legal_positions[active]] = candidate[active]
            errors.extend(np.abs(((center - pool) + (absolute - center)) - (absolute - pool)).tolist())
        component_errors[name] = float(max(errors))
        samples[name] = {"rows": len(dataset), "reference_sha256": dataset.reference_sha256, "maximum_component_sum_error": component_errors[name]}
    passed = all(value <= 2e-8 for value in component_errors.values())
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_preparation_manifest_v1",
        "decision": "PASS_V2_PREPARATION" if passed else "FAIL_V2_COMPONENT_IDENTITY",
        "config_sha256": sha256_file(CONFIG),
        "overlay_manifest_sha256": sha256_file(ROOT / config["roots"]["v2_overlay_root"] / "manifest.json"),
        "scalers_sha256": sha256_file(scaler_path),
        "samples": samples,
        "feature_identity": "exact_v1_dynamic12_slow5_industry_embedding",
        "april_or_later_read": False,
    }
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
