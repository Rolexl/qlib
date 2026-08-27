#!/usr/bin/env python3
"""Same-population Ridge comparator for V7; January-only alpha selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v5_infra_clean.evaluation import BootstrapSpec, cross_sectional_metrics
from qlib.contrib.data.cross_sectional_alpha_v7_pit20_5_10_mid80_120m.dataset import V7RawDataset
from qlib.contrib.model.cross_sectional_alpha_v5_baseline import baseline_prediction_frame, fit_streaming_ridge, predict_ridge_and_diagnostics, select_ridge_alpha

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("materialization_config.json")
OUT = ROOT / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/comparators/ridge"
PERIODS = {"train": ("2025-07-01", "2026-01-05"), "select_valid": ("2026-01-05", "2026-02-02"), "february": ("2026-02-02", "2026-03-02"), "march": ("2026-03-02", "2026-04-01")}
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SELECTOR = {"primary_field": "valid_top20_minus_middle", "rank_ic_constraint_field": "valid_daily_rank_ic", "minimum_rank_ic": 0.0, "constraint_operator": "gt", "top10_tiebreak_field": "valid_top10_minus_middle", "step_field": "supervised_update_step", "fallback_when_no_checkpoint_satisfies_rank_ic": False}
FALLBACK = {"enabled": True, "primary_field": "valid_top20_minus_middle", "top10_tiebreak_field": "valid_top10_minus_middle", "final_tiebreak": "smaller_alpha", "role": "baseline_identity_only_not_candidate_or_upstream_performance_gate"}


def main() -> None:
    scalers_path = ROOT / "artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/preparation/train_scalers.json"
    scalers = json.loads(scalers_path.read_text(encoding="utf-8"))
    data = {name: V7RawDataset(config_path=CONFIG, start=start, end=end, cache_capacity=1) for name, (start, end) in PERIODS.items()}
    vocabulary = int(data["train"].provider.catalog["coverage"]["industry_vocabulary"])
    fit = fit_streaming_ridge(data["train"], scalers, industry_vocab_size=vocabulary, alphas=ALPHAS, chunk_rows=32768)
    scores = {name: predict_ridge_and_diagnostics(value, scalers, fit, industry_vocab_size=vocabulary, chunk_rows=32768)[0] for name, value in data.items()}
    bootstrap = BootstrapSpec(block_length=5, replicates=5000, seed=20260822, lower_quantile=.05, interval_lower_quantile=.025, interval_upper_quantile=.975)
    rows = []
    for index, alpha in enumerate(ALPHAS):
        frame = baseline_prediction_frame(data["select_valid"], scores["select_valid"][:, index], score_name="streaming_Ridge")
        metric, _, _ = cross_sectional_metrics(frame, bootstrap=bootstrap)
        rows.append({"global_step": index + 1, "supervised_update_step": index + 1, "alpha": alpha, "valid_daily_rank_ic": metric["daily_rank_ic"], "valid_top10_minus_middle": metric["top10_minus_middle"], "valid_top20_minus_middle": metric["top20_minus_middle"], "selectable": True})
    selected, key, fallback = select_ridge_alpha(rows, SELECTOR, FALLBACK); selected_index = ALPHAS.index(float(selected["alpha"]))
    OUT.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(OUT / "january_alpha_selection.csv", index=False)
    results = {}
    for number, name in enumerate(("select_valid", "february", "march")):
        frame = baseline_prediction_frame(data[name], scores[name][:, selected_index], score_name="streaming_Ridge")
        metric, signal, daily = cross_sectional_metrics(frame, bootstrap=BootstrapSpec(**{**bootstrap.__dict__, "seed": bootstrap.seed + number}))
        frame.to_parquet(OUT / f"{name}_predictions.parquet", index=False, compression="zstd"); signal.to_csv(OUT / f"{name}_signal_metrics.csv", index=False); daily.to_csv(OUT / f"{name}_daily_metrics.csv", index=False)
        results[name] = metric
    files = [{"path": path.name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(OUT.iterdir()) if path.is_file() and path.name != "manifest.json"]
    manifest = {"schema_version": "cross_sectional_alpha_v7_ridge_manifest_v1", "experiment_id": "cross_sectional_alpha_v7_pit20_5_10_mid80_120m", "decision": "PASS_V7_EXACT_FULL_PIT_RIDGE_BASELINE", "alpha_grid": list(ALPHAS), "selected_alpha": float(selected["alpha"]), "selection_key": list(key), "fallback": fallback, "results": results, "files": files, "april_or_later_read": False, "model_training_executed": False}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"); print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
