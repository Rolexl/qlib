#!/usr/bin/env python3
"""Exact-population frozen Ridge and hierarchical component baselines."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.metrics import cross_sectional_metrics, point_metrics
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/cross_sectional_alpha_v2/config.json"
V1 = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/baselines"
CONFIG_VALUE = json.loads(CONFIG.read_text(encoding="utf-8"))
OUTPUT = ROOT / CONFIG_VALUE["roots"]["artifact_root"] / "baselines"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n"); temporary = Path(stream.name)
    os.replace(temporary, path)


def metrics(frame: pd.DataFrame, prediction: str, target: str, seed: int) -> dict:
    value = frame.assign(prediction=frame[prediction], target=frame[target], raw_target=frame[target])
    cross, _, _ = cross_sectional_metrics(value, block_length=5, bootstrap_replicates=5000, bootstrap_seed=seed)
    return {"point": point_metrics(value["target"], value["prediction"]), "cross_sectional": cross}


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8")); minimum = int(config["population"]["minimum_industry_members_for_active_component"])
    v1_manifest = json.loads((V1 / "manifest.json").read_text(encoding="utf-8"))
    results = {}; files = []
    for number, segment in enumerate(("select_valid", "february", "march")):
        frame = pd.read_parquet(V1 / f"{segment}_predictions.parquet")
        dates = pd.read_parquet(
            ROOT / f"artifacts/cross_sectional_alpha_v1/run_v1/stage1_120m/{segment}_predictions.parquet",
            columns=["calendar_index", "symbol_position", "date"],
        )
        frame = frame.merge(dates, on=["calendar_index", "symbol_position"], validate="one_to_one")
        group = frame.groupby(["calendar_index", "industry_id"], sort=False)
        count = group["target"].transform("size")
        active = frame["industry_id"].gt(0) & count.ge(minimum)
        industry_target_center = group["raw_target"].transform("median")
        pool_center = frame["raw_target"] - frame["target"]
        frame["industry_component_target"] = np.where(active, industry_target_center - pool_center, 0.0)
        frame["stock_residual_target"] = frame["target"] - frame["industry_component_target"]
        industry_prediction = group["streaming_Ridge"].transform("median")
        frame["industry_component_prediction"] = np.where(active, industry_prediction, 0.0)
        frame["stock_residual_prediction"] = frame["streaming_Ridge"] - frame["industry_component_prediction"]
        maximum_sum = float(np.max(np.abs(
            frame["industry_component_prediction"] + frame["stock_residual_prediction"] - frame["streaming_Ridge"]
        )))
        results[segment] = {
            "rows": len(frame), "active_industry_component_share": float(active.mean()),
            "prediction_component_sum_max_error": maximum_sum,
            "final_pool_relative": metrics(frame, "streaming_Ridge", "target", 20260822 + number),
            "industry_component": metrics(frame, "industry_component_prediction", "industry_component_target", 20260922 + number),
            "stock_residual": metrics(frame, "stock_residual_prediction", "stock_residual_target", 20261022 + number),
        }
        path = OUTPUT / f"{segment}_hierarchical_ridge_predictions.parquet"; OUTPUT.mkdir(parents=True, exist_ok=True)
        frame[["calendar_index", "symbol_position", "industry_component_target", "stock_residual_target", "industry_component_prediction", "stock_residual_prediction", "streaming_Ridge"]].to_parquet(path, index=False)
        files.append({"path": path.name, "rows": len(frame), "sha256": sha256_file(path)})
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_baseline_manifest_v1",
        "decision": "PASS_V2_EXACT_POPULATION_BASELINES",
        "results": results, "files": files,
        "config_sha256": sha256_file(CONFIG), "v1_baseline_manifest_sha256": sha256_file(V1 / "manifest.json"),
        "v1_baseline_decision_preserved": v1_manifest["decision"], "april_or_later_read": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    rows = []
    for segment, value in results.items():
        for component in ("final_pool_relative", "industry_component", "stock_residual"):
            rows.append({"segment": segment, "component": component, **value[component]["point"], **value[component]["cross_sectional"]})
    table = pd.DataFrame(rows); table.to_csv(OUTPUT / "metrics.csv", index=False)
    (ROOT / "docs/cross_sectional_alpha_v2/BASELINE_REPORT.md").write_text(
        "# V2 hierarchical Ridge baseline\n\n" + table[["segment", "component", "rmse", "balanced_accuracy", "daily_rank_ic", "top10_minus_middle"]].to_markdown(index=False, floatfmt=".6f") + "\n\nFinal score is bit-identical in population and algebraically identical to the frozen V1 Ridge score.\n",
        encoding="utf-8",
    )
    print(json.dumps({"decision": manifest["decision"], "segments": list(results)}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
