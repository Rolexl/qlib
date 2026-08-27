#!/usr/bin/env python3
import json
from pathlib import Path
from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.dataset import V7RawDataset, fit_v7_train_scalers

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("materialization_config.json")

if __name__ == "__main__":
    data = V7RawDataset(config_path=CONFIG, start="2025-07-01", end="2026-01-05", cache_capacity=8)
    scalers = fit_v7_train_scalers(data)
    out = ROOT / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/preparation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_scalers.json").write_text(json.dumps(scalers, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {"schema_version": "cross_sectional_alpha_v7_preparation_manifest_v1", "decision": "PASS_V7_FRESH_TRAIN_ONLY_SCALERS", "rows": len(data), "observed_rows": int(data.target_observed.sum()), "reference_sha256": data.reference_sha256, "outcome_sha256": data.outcome_sha256, "scalers_sha256": __import__("hashlib").sha256((out / "train_scalers.json").read_bytes()).hexdigest(), "april_or_later_read": False, "model_training_executed": False}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
