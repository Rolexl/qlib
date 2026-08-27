#!/usr/bin/env python3
"""Frozen same-population target-percentile Ridge comparator for V8A."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import (
    BootstrapSpec,
    cross_sectional_metrics,
)
from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.dataset import (
    V7RawDataset,
)
from qlib.contrib.model.cross_sectional_alpha_v5_baseline import (
    baseline_prediction_frame,
    select_ridge_alpha,
)
from qlib.contrib.model.cross_sectional_alpha_v8_rank_target import (
    fit_streaming_rank_ridge,
    predict_streaming_rank_ridge,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("training_config.json")
MATERIALIZATION = (
    ROOT
    / "examples/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/materialization_config.json"
)
OUT = (
    ROOT
    / "artifacts/cross_sectional_alpha_v8a_rank_target_120m/run_v1/comparators/rank_ridge"
)
PERIODS = {
    "train": ("2025-07-01", "2026-01-05"),
    "select_valid": ("2026-01-05", "2026-02-02"),
    "february": ("2026-02-02", "2026-03-02"),
    "march": ("2026-03-02", "2026-04-01"),
}
SELECTOR = {
    "primary_field": "valid_top20_minus_middle",
    "rank_ic_constraint_field": "valid_daily_rank_ic",
    "minimum_rank_ic": 0.0,
    "constraint_operator": "gt",
    "top10_tiebreak_field": "valid_top10_minus_middle",
    "step_field": "supervised_update_step",
    "fallback_when_no_checkpoint_satisfies_rank_ic": False,
}
FALLBACK = {
    "enabled": True,
    "primary_field": "valid_top20_minus_middle",
    "top10_tiebreak_field": "valid_top10_minus_middle",
    "final_tiebreak": "smaller_alpha",
    "role": "baseline_identity_only_not_candidate_or_upstream_performance_gate",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    ridge_config = config["evaluation"]["rank_ridge"]
    if ridge_config != {
        "target": "complete_signal_target_percentile",
        "feature_design": "V7_same_population_endpoint_dynamic12_slow5_availability_industry",
        "alpha_grid": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
        "selection_period": "select_valid_January_only",
        "selector": "same_Top20_primary_positive_RankIC_constraint_Top10_tiebreak",
        "future_period_tuning": False,
    }:
        raise RuntimeError("V8A Rank-Ridge contract drift")
    manifest_path = OUT / "manifest.json"
    if manifest_path.is_file():
        print(manifest_path.read_text(encoding="utf-8"))
        return
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("fresh Rank-Ridge output is non-empty")

    scalers_path = (
        ROOT
        / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/preparation/train_scalers.json"
    )
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
    data = {
        name: V7RawDataset(
            config_path=MATERIALIZATION,
            start=start,
            end=end,
            cache_capacity=1,
        )
        for name, (start, end) in PERIODS.items()
    }
    vocabulary = int(
        data["train"].provider.catalog["coverage"]["industry_vocabulary"]
    )
    alphas = tuple(float(value) for value in ridge_config["alpha_grid"])
    fit = fit_streaming_rank_ridge(
        data["train"],
        scalers,
        industry_vocab_size=vocabulary,
        alphas=alphas,
        chunk_rows=32768,
    )
    scores = {
        name: predict_streaming_rank_ridge(
            value,
            scalers,
            fit,
            industry_vocab_size=vocabulary,
            chunk_rows=32768,
        )
        for name, value in data.items()
    }
    bootstrap = BootstrapSpec(**config["evaluation"]["bootstrap"])
    rows: list[dict[str, object]] = []
    for index, alpha in enumerate(alphas):
        frame = baseline_prediction_frame(
            data["select_valid"],
            scores["select_valid"][:, index],
            score_name="streaming_rank_target_Ridge",
        )
        metric, _, _ = cross_sectional_metrics(frame, bootstrap=bootstrap)
        rows.append(
            {
                "global_step": index + 1,
                "supervised_update_step": index + 1,
                "alpha": alpha,
                "valid_daily_rank_ic": metric["daily_rank_ic"],
                "valid_top10_minus_middle": metric["top10_minus_middle"],
                "valid_top20_minus_middle": metric["top20_minus_middle"],
                "selectable": True,
            }
        )
    selected, key, fallback = select_ridge_alpha(rows, SELECTOR, FALLBACK)
    selected_index = alphas.index(float(selected["alpha"]))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "january_alpha_selection.csv", index=False)
    results: dict[str, object] = {}
    for number, name in enumerate(("select_valid", "february", "march")):
        frame = baseline_prediction_frame(
            data[name],
            scores[name][:, selected_index],
            score_name="streaming_rank_target_Ridge",
        )
        metric, signal, daily = cross_sectional_metrics(
            frame,
            bootstrap=BootstrapSpec(
                **{**bootstrap.__dict__, "seed": bootstrap.seed + number}
            ),
        )
        frame.to_parquet(
            OUT / f"{name}_predictions.parquet",
            index=False,
            compression="zstd",
        )
        signal.to_csv(OUT / f"{name}_signal_metrics.csv", index=False)
        daily.to_csv(OUT / f"{name}_daily_metrics.csv", index=False)
        results[name] = metric
    files = [
        {
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(OUT.iterdir())
        if path.is_file() and path.name != "manifest.json"
    ]
    manifest = {
        "schema_version": "cross_sectional_alpha_v8a_rank_ridge_manifest_v1",
        "experiment_id": "cross_sectional_alpha_v8a_rank_target_120m",
        "decision": "PASS_V8A_EXACT_FULL_PIT_RANK_TARGET_RIDGE_BASELINE",
        "target_identity": ridge_config["target"],
        "objective_identity": fit.objective_identity,
        "feature_design": ridge_config["feature_design"],
        "observed_train_rows": fit.observed_train_rows,
        "alpha_grid": list(alphas),
        "selected_alpha": float(selected["alpha"]),
        "selection_key": list(key),
        "fallback": fallback,
        "results": results,
        "inputs": {
            "config_sha256": sha256_file(CONFIG),
            "materialization_config_sha256": sha256_file(MATERIALIZATION),
            "train_scalers_sha256": sha256_file(scalers_path),
        },
        "files": files,
        "april_or_later_read": False,
        "model_training_executed": False,
        "future_period_tuning_executed": False,
    }
    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
