#!/usr/bin/env python3
"""Fail-closed artifact and population verification for stage 1."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/stage1_120m"
DOC = ROOT / "docs/cross_sectional_alpha_v1"
BASE = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/baselines"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def main() -> None:
    manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["decision"] != "FAIL_STAGE1_STOP_BEFORE_SHARED_MULTI_HORIZON"
        or manifest["april_or_later_read"] is not False
        or manifest["strategy_backtest_trading_refit_push_executed"] is not False
    ):
        raise RuntimeError("terminal boundary drift")
    mandatory = [
        RUN / "training_contract.json", RUN / "best.pt", RUN / "latest.pt",
        RUN / "loss_curve.json", RUN / "continuation_gate.csv",
        DOC / "TRAIN_VALID_LOSS_CURVE.png", DOC / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        DOC / "BEST_CHECKPOINT_GROUPED_METRICS.csv", DOC / "STAGE1_120M_REPORT.md",
    ]
    if any(not path.is_file() or path.stat().st_size == 0 for path in mandatory):
        raise RuntimeError("mandatory artifact missing")
    best = torch.load(RUN / "best.pt", map_location="cpu", weights_only=False)
    latest = torch.load(RUN / "latest.pt", map_location="cpu", weights_only=False)
    if best["global_step"] != manifest["best_step"] or latest["global_step"] != 9898:
        raise RuntimeError("checkpoint step drift")
    population = {}
    for segment in ("select_valid", "february", "march"):
        model = pd.read_parquet(RUN / f"{segment}_predictions.parquet")
        baseline = pd.read_parquet(BASE / f"{segment}_predictions.parquet")
        keys = ["calendar_index", "symbol_position"]
        model.sort_values(keys, inplace=True, ignore_index=True)
        baseline.sort_values(keys, inplace=True, ignore_index=True)
        if not model[keys].equals(baseline[keys]):
            raise RuntimeError(f"{segment} population drift")
        left = model["target"].to_numpy(dtype=np.float64)
        right = baseline["target"].to_numpy(dtype=np.float64)
        maximum_target_error = float(np.max(np.abs(left - right)))
        if maximum_target_error > 2e-8:
            raise RuntimeError(f"{segment} target drift")
        population[segment] = {
            "rows": len(model),
            "population_exact_to_baseline": True,
            "maximum_target_absolute_error_vs_baseline": maximum_target_error,
            "target_tolerance": 2e-8,
            "prediction_sha256": sha256_file(RUN / f"{segment}_predictions.parquet"),
        }
    result = {
        "schema_version": "cross_sectional_alpha_v1_stage1_verification_v1",
        "decision": "PASS_STAGE1_ARTIFACT_AND_BOUNDARY_VERIFICATION",
        "terminal_training_decision": manifest["decision"],
        "best_step": best["global_step"],
        "latest_recovery_step": latest["global_step"],
        "population": population,
        "mandatory_artifacts": [
            {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
            for path in mandatory
        ],
        "shared_multi_horizon_artifacts_present": (RUN.parent / "stage2_60_120_240").exists(),
        "april_or_later_read": False,
    }
    if result["shared_multi_horizon_artifacts_present"]:
        raise RuntimeError("stage 2 must remain absent after terminal failure")
    atomic_json(RUN / "verification_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
