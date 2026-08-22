#!/usr/bin/env python3
"""Fail-closed artifact, population, identity and boundary verification for V2."""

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
CONFIG = ROOT / "examples/cross_sectional_alpha_v2/config.json"
CONFIG_VALUE = json.loads(CONFIG.read_text(encoding="utf-8"))
RUN_ROOT = ROOT / CONFIG_VALUE["roots"]["artifact_root"]
RUN = RUN_ROOT / "training_120m"
DOC = ROOT / CONFIG_VALUE["roots"]["documentation_root"]
V1_BASE = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/baselines"


def atomic_json(path: Path, value: object) -> None:
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def main() -> None:
    manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    expected_decision = "FAIL_V2_120M_STOP_NO_MULTI_HORIZON_NO_APRIL"
    if (
        manifest["decision"] != expected_decision
        or manifest["april_or_later_read"] is not False
        or manifest["multi_horizon_refit_strategy_backtest_trading_push_executed"] is not False
    ):
        raise RuntimeError("terminal boundary drift")

    mandatory = [
        CONFIG,
        RUN_ROOT / "preparation/manifest.json",
        RUN_ROOT / "sanity/manifest.json",
        RUN_ROOT / "runtime_profile/manifest.json",
        RUN_ROOT / "baselines/manifest.json",
        RUN / "training_contract.json",
        RUN / "best.pt",
        RUN / "latest.pt",
        RUN / "loss_curve.json",
        RUN / "continuation_gate.csv",
        RUN / "BEST_CHECKPOINT_GROUPED_METRICS.csv",
        RUN / "TRAIN_VALID_LOSS_CURVE.png",
        RUN / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        DOC / "BEST_CHECKPOINT_GROUPED_METRICS.csv",
        DOC / "TRAIN_VALID_LOSS_CURVE.png",
        DOC / "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        DOC / "TRAINING_REPORT.md",
        DOC / "NEXT_EXPERIMENT_RECOMMENDATION.md",
        DOC / "RUN_V2_VALID_PAIRWISE_REJECTION.md",
        DOC / "RUN_V3_EXECUTION_INCIDENTS.md",
    ]
    for segment in ("train", "select_valid", "february", "march"):
        mandatory.extend([
            RUN / f"{segment}_predictions.parquet",
            RUN / f"{segment}_signal_metrics.csv",
            RUN / f"{segment}_daily_metrics.csv",
            RUN / f"{segment}_residual_signal_metrics.csv",
            RUN / f"{segment}_residual_daily_metrics.csv",
        ])
    if any(not path.is_file() or path.stat().st_size == 0 for path in mandatory):
        raise RuntimeError("mandatory artifact missing")

    contract_sha = sha256_file(RUN / "training_contract.json")
    best = torch.load(RUN / "best.pt", map_location="cpu", weights_only=False)
    latest = torch.load(RUN / "latest.pt", map_location="cpu", weights_only=False)
    if best["global_step"] != manifest["best_step"] or latest["global_step"] != 9898:
        raise RuntimeError("checkpoint step drift")
    if best["training_contract_sha256"] != contract_sha or latest["training_contract_sha256"] != contract_sha:
        raise RuntimeError("checkpoint contract drift")
    if sha256_file(RUN / "best.pt") != manifest["best_checkpoint_sha256"]:
        raise RuntimeError("best checkpoint hash drift")
    if sha256_file(RUN / "latest.pt") != manifest["latest_checkpoint_sha256"]:
        raise RuntimeError("latest checkpoint hash drift")
    if sha256_file(RUN / "loss_curve.json") != manifest["loss_curve_sha256"]:
        raise RuntimeError("loss curve hash drift")

    for filename in (
        "TRAIN_VALID_LOSS_CURVE.png",
        "PER_HEAD_TRAIN_VALID_LOSS_CURVES.png",
        "BEST_CHECKPOINT_GROUPED_METRICS.csv",
    ):
        if sha256_file(RUN / filename) != sha256_file(DOC / filename):
            raise RuntimeError(f"documentation copy drift: {filename}")

    population = {}
    for segment in ("select_valid", "february", "march"):
        model = pd.read_parquet(RUN / f"{segment}_predictions.parquet")
        baseline = pd.read_parquet(V1_BASE / f"{segment}_predictions.parquet")
        keys = ["calendar_index", "symbol_position"]
        model.sort_values(keys, inplace=True, ignore_index=True)
        baseline.sort_values(keys, inplace=True, ignore_index=True)
        if not model[keys].equals(baseline[keys]):
            raise RuntimeError(f"{segment} population drift")
        maximum_target_error = float(np.max(np.abs(
            model["target"].to_numpy(dtype=np.float64)
            - baseline["target"].to_numpy(dtype=np.float64)
        )))
        maximum_raw_target_error = float(np.max(np.abs(
            model["raw_target"].to_numpy(dtype=np.float64)
            - baseline["raw_target"].to_numpy(dtype=np.float64)
        )))
        maximum_component_error = float(np.max(np.abs(
            model["industry_target"].to_numpy(dtype=np.float64)
            + model["residual_target"].to_numpy(dtype=np.float64)
            - model["target"].to_numpy(dtype=np.float64)
        )))
        maximum_prediction_component_error = float(np.max(np.abs(
            model["industry_prediction"].to_numpy(dtype=np.float64)
            + model["residual_prediction"].to_numpy(dtype=np.float64)
            - model["prediction"].to_numpy(dtype=np.float64)
        )))
        if maximum_target_error > 2e-8 or maximum_raw_target_error > 2e-8:
            raise RuntimeError(f"{segment} target drift")
        # Three independently stored float32 columns can accumulate slightly more
        # than one 2e-8 rounding unit at the largest observed targets.
        if maximum_component_error > 3e-8 or maximum_prediction_component_error > 3e-8:
            raise RuntimeError(f"{segment} component identity drift")
        population[segment] = {
            "rows": len(model),
            "population_exact_to_v1_baseline": True,
            "maximum_target_absolute_error_vs_v1": maximum_target_error,
            "maximum_raw_target_absolute_error_vs_v1": maximum_raw_target_error,
            "maximum_target_component_sum_error": maximum_component_error,
            "maximum_prediction_component_sum_error": maximum_prediction_component_error,
            "prediction_sha256": sha256_file(RUN / f"{segment}_predictions.parquet"),
        }

    gate = pd.read_csv(RUN / "continuation_gate.csv")
    recomputed_pass = bool(
        (gate["rank_ic_block_lower"] > 0).all()
        and (gate["top10_minus_middle"] > 0).all()
        and (gate["top20_minus_middle"] > 0).all()
        and (gate["within_industry_block_lower"] > 0).all()
        and (gate["increment"] > 0).sum() >= 2
        and gate["increment"].mean() >= 0.002
    )
    if recomputed_pass:
        raise RuntimeError("terminal decision contradicts recomputed gate")
    forbidden = [
        RUN_ROOT / "multi_horizon",
        RUN_ROOT / "april",
        RUN_ROOT / "refit",
        RUN_ROOT / "strategy",
        RUN_ROOT / "backtest",
        RUN_ROOT / "trading",
    ]
    if any(path.exists() for path in forbidden):
        raise RuntimeError("forbidden downstream artifact present")

    result = {
        "schema_version": "cross_sectional_alpha_v2_training_verification_v1",
        "decision": "PASS_V2_ARTIFACT_POPULATION_AND_BOUNDARY_VERIFICATION",
        "terminal_training_decision": expected_decision,
        "best_step": int(best["global_step"]),
        "latest_recovery_step": int(latest["global_step"]),
        "population": population,
        "gate_recomputed_pass": recomputed_pass,
        "mandatory_artifacts": [
            {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
            for path in mandatory
        ],
        "interrupted_run_preserved": (RUN_ROOT / "training_120m_interrupted_step3500").is_dir(),
        "april_or_later_read": False,
        "multi_horizon_refit_strategy_backtest_trading_push_executed": False,
    }
    atomic_json(RUN / "verification_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
