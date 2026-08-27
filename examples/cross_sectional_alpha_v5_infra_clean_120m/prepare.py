#!/usr/bin/env python3
"""Fit fresh V5 feature/target scalers from the full Train reference only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.dataset import (
    V5RawDataset,
    fit_v5_train_scalers,
)
from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean_120m.provider import (
    canonical_json,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = (
    ROOT
    / "examples/cross_sectional_alpha_v5_infra_clean_120m/materialization_config.json"
)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.partial-{uuid.uuid4().hex}"
    temporary.write_bytes(canonical_json(value))
    os.replace(temporary, path)


def verified_existing(
    *,
    output: Path,
    config: dict[str, object],
) -> dict[str, object] | None:
    """Accept an existing preparation without rescanning Train features."""

    manifest_path = output / "manifest.json"
    scaler_path = output / "train_scalers.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    materialized_root = ROOT / str(config["roots"]["materialized_root"])
    expected = {
        "decision": "PASS_V5_FRESH_TRAIN_ONLY_SCALERS",
        "materialization_config_sha256": sha256_file(CONFIG),
        "preparation_runner_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_loader_sha256": sha256_file(
            ROOT
            / "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/dataset.py"
        ),
        "materialization_manifest_sha256": sha256_file(
            materialized_root / "manifest.json"
        ),
        "prior_scaler_reused": False,
        "model_training_executed": False,
        "april_or_later_read": False,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise RuntimeError("existing V5 preparation identity drift")
    files = manifest.get("files")
    if not isinstance(files, list) or files != [
        {
            "path": "train_scalers.json",
            "bytes": scaler_path.stat().st_size if scaler_path.is_file() else -1,
            "sha256": sha256_file(scaler_path) if scaler_path.is_file() else "",
        }
    ]:
        raise RuntimeError("existing V5 preparation file identity drift")
    if manifest.get("file_set_sha256") != hashlib.sha256(
        canonical_json(files)
    ).hexdigest():
        raise RuntimeError("existing V5 preparation file-set digest drift")
    if manifest.get("train_scalers_sha256") != files[0]["sha256"]:
        raise RuntimeError("existing V5 Train scaler byte drift")
    observed_names = {path.name for path in output.iterdir() if path.is_file()}
    if observed_names != {"manifest.json", "train_scalers.json"}:
        raise RuntimeError("existing V5 preparation membership drift")
    scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
    embedded = scalers.pop("scaler_sha256", None)
    if (
        scalers.get("schema_version")
        != "cross_sectional_alpha_v5_train_scalers_v1"
        or scalers.get("experiment_id")
        != "cross_sectional_alpha_v5_infra_clean_120m"
        or scalers.get("train_segment") != ["2025-07-01", "2026-01-05"]
        or scalers.get("prior_scaler_reused") is not False
        or scalers.get("april_or_later_read") is not False
        or scalers.get("materialization_config_sha256") != sha256_file(CONFIG)
        or scalers.get("materialization_manifest_sha256")
        != expected["materialization_manifest_sha256"]
        or scalers.get("dataset_loader_sha256")
        != expected["dataset_loader_sha256"]
        or embedded != hashlib.sha256(canonical_json(scalers)).hexdigest()
    ):
        raise RuntimeError("existing V5 Train scaler semantic drift")
    return manifest


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config["authority"].get("scaler_fit") is not True:
        raise RuntimeError("fresh V5 Train-only scaler-fit authority absent")
    output = ROOT / config["roots"]["preparation_root"]
    scaler_path = output / "train_scalers.json"
    manifest_path = output / "manifest.json"
    existing = verified_existing(output=output, config=config)
    if existing is not None:
        manifest = existing
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if output.exists():
        raise RuntimeError("unaccepted V5 preparation root already exists")
    start, end = config["scope"]["periods"]["train"]
    raw = V5RawDataset(config_path=CONFIG, start=start, end=end)
    scalers = fit_v5_train_scalers(raw)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        staging_scaler = staging / scaler_path.name
        atomic_json(staging_scaler, scalers)
        files = [
            {
                "path": staging_scaler.name,
                "bytes": staging_scaler.stat().st_size,
                "sha256": sha256_file(staging_scaler),
            }
        ]
        manifest = {
            "schema_version": "cross_sectional_alpha_v5_preparation_manifest_v1",
            "experiment_id": "cross_sectional_alpha_v5_infra_clean_120m",
            "decision": "PASS_V5_FRESH_TRAIN_ONLY_SCALERS",
            "materialization_config_sha256": sha256_file(CONFIG),
            "preparation_runner_sha256": sha256_file(Path(__file__).resolve()),
            "dataset_loader_sha256": sha256_file(
                ROOT
                / "qlib/contrib/data/cross_sectional_alpha_v5_infra_clean_120m/dataset.py"
            ),
            "materialization_manifest_sha256": sha256_file(
                ROOT / config["roots"]["materialized_root"] / "manifest.json"
            ),
            "train_reference_sha256": raw.reference_sha256,
            "train_outcome_sha256": raw.outcome_sha256,
            "train_population_rows": len(raw),
            "train_observed_target_rows": int(raw.target_observed.sum()),
            "train_scalers_path": staging_scaler.name,
            "train_scalers_sha256": sha256_file(staging_scaler),
            "files": files,
            "file_set_sha256": hashlib.sha256(canonical_json(files)).hexdigest(),
            "prior_scaler_reused": False,
            "model_training_executed": False,
            "april_or_later_read": False,
        }
        atomic_json(staging / manifest_path.name, manifest)
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
