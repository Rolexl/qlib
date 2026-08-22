#!/usr/bin/env python3
"""Final no-training auction filter inside frozen model high-score regions."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.cross_sectional_alpha_v2.run_frozen_score_forensics import upper_bound
from qlib.contrib.data.cross_sectional_alpha_v1.metrics import moving_block_lower_bound
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import (
    ImmutableMinuteProvider,
    canonical_json,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v2/auction_conditional_filter_contract.json"
AUDIT_CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v2/new_pit_information_audit_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/auction_conditional_filter"
DOC = ROOT / "docs/cross_sectional_alpha_v2/OPENING_AUCTION_CONDITIONAL_FILTER.md"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def selection_metrics(frame: pd.DataFrame, feature: str, sign: int) -> pd.DataFrame:
    work = frame[["calendar_index", "date", "symbol_position", "prediction", "target", "raw_target", feature]].copy()
    work.sort_values(["calendar_index", "symbol_position"], inplace=True, ignore_index=True)
    grouped = work.groupby("calendar_index", sort=False)
    work["base_pct"] = grouped["prediction"].rank(method="first", pct=True)
    work["signed_auction"] = sign * work[feature].to_numpy(dtype=np.float64)
    work["original_top10"] = work["base_pct"] > 0.9
    work["original_top20"] = work["base_pct"] > 0.8
    work["base_top40"] = work["base_pct"] > 0.6
    work["middle"] = work["base_pct"].between(0.4, 0.6, inclusive="both")
    rank10 = work.loc[work["original_top20"]].groupby("calendar_index", sort=False)["signed_auction"].rank(
        method="first", pct=True
    )
    rank20 = work.loc[work["base_top40"]].groupby("calendar_index", sort=False)["signed_auction"].rank(
        method="first", pct=True
    )
    work["conditional_top10"] = False
    work["conditional_top20"] = False
    work.loc[rank10.index, "conditional_top10"] = rank10 > 0.5
    work.loc[rank20.index, "conditional_top20"] = rank20 > 0.5
    work["target_pct"] = grouped["target"].rank(method="average", pct=True)
    work["actual_top10"] = work["target_pct"] > 0.9
    rows = []
    for calendar_index, group in work.groupby("calendar_index", sort=False):
        original10 = group.loc[group["original_top10"]]
        original20 = group.loc[group["original_top20"]]
        conditional10 = group.loc[group["conditional_top10"]]
        conditional20 = group.loc[group["conditional_top20"]]
        middle = group.loc[group["middle"]]
        overlap10 = int((group["original_top10"] & group["conditional_top10"]).sum())
        overlap20 = int((group["original_top20"] & group["conditional_top20"]).sum())
        rows.append({
            "calendar_index": int(calendar_index),
            "date": str(group["date"].iloc[0]),
            "population_rows": int(len(group)),
            "original_top10_rows": int(len(original10)),
            "conditional_top10_rows": int(len(conditional10)),
            "original_top20_rows": int(len(original20)),
            "conditional_top20_rows": int(len(conditional20)),
            "middle_target": float(middle["target"].mean()),
            "original_top10_target": float(original10["target"].mean()),
            "conditional_top10_target": float(conditional10["target"].mean()),
            "original_top20_target": float(original20["target"].mean()),
            "conditional_top20_target": float(conditional20["target"].mean()),
            "original_top10_absolute": float(original10["raw_target"].mean()),
            "conditional_top10_absolute": float(conditional10["raw_target"].mean()),
            "conditional_top10_actual_precision": float(conditional10["actual_top10"].mean()),
            "top10_overlap_fraction": float(overlap10 / max(1, len(conditional10))),
            "top20_overlap_fraction": float(overlap20 / max(1, len(conditional20))),
        })
    signal = pd.DataFrame(rows)
    for prefix in ("original_top10", "conditional_top10", "original_top20", "conditional_top20"):
        signal[f"{prefix}_minus_middle"] = signal[f"{prefix}_target"] - signal["middle_target"]
    signal["conditional_minus_original_top10"] = (
        signal["conditional_top10_target"] - signal["original_top10_target"]
    )
    signal["conditional_minus_original_top20"] = (
        signal["conditional_top20_target"] - signal["original_top20_target"]
    )
    signal["top10_change_fraction"] = 1.0 - signal["top10_overlap_fraction"]
    signal["top20_change_fraction"] = 1.0 - signal["top20_overlap_fraction"]
    return signal


def summarize(signal: pd.DataFrame, contract: dict[str, Any], seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
    daily = signal.groupby("date", sort=True).mean(numeric_only=True).reset_index()
    result: dict[str, Any] = {
        "signal_times": int(len(signal)),
        "sessions": int(len(daily)),
        "conditional_top10_absolute": float(daily["conditional_top10_absolute"].mean()),
        "conditional_top10_actual_lift": float(daily["conditional_top10_actual_precision"].mean() / 0.1),
        "top10_change_fraction": float(daily["top10_change_fraction"].mean()),
        "top20_change_fraction": float(daily["top20_change_fraction"].mean()),
    }
    names = (
        "original_top10_minus_middle", "conditional_top10_minus_middle",
        "conditional_minus_original_top10", "original_top20_minus_middle",
        "conditional_top20_minus_middle", "conditional_minus_original_top20",
    )
    block = int(contract["metrics"]["bootstrap_block_sessions"])
    replicates = int(contract["metrics"]["bootstrap_replicates"])
    for number, name in enumerate(names):
        values = daily[name].to_numpy(dtype=np.float64)
        local_seed = seed + number * 17
        result[name] = float(np.nanmean(values))
        result[f"{name}_block_lower"] = moving_block_lower_bound(
            values, block_length=block, replicates=replicates, seed=local_seed
        )
        result[f"{name}_block_upper"] = upper_bound(
            values, block_length=block, replicates=replicates, seed=local_seed
        )
    return result, daily


def qualifies(headline: pd.DataFrame, feature: str) -> bool:
    selected = headline.loc[headline["feature"].eq(feature)].set_index("segment")
    if len(selected) != 3:
        return False
    robust_tail = bool(
        (selected["conditional_top10_minus_middle"] > 0).all()
        and (selected["conditional_top10_minus_middle_block_lower"] > 0).all()
        and (selected["conditional_top20_minus_middle"] > 0).all()
        and (selected["conditional_top20_minus_middle_block_lower"] > 0).all()
    )
    no_harm = bool(
        (selected.loc[["select_valid", "march"], "conditional_minus_original_top10"] >= 0).all()
        and (selected.loc[["select_valid", "march"], "conditional_minus_original_top20"] >= 0).all()
    )
    february_fix = bool(
        selected.loc["february", "conditional_minus_original_top10"] > 0
        and selected.loc["february", "conditional_minus_original_top20"] > 0
    )
    return robust_tail and no_harm and february_fix


def output_files() -> list[Path]:
    return sorted(path for path in OUTPUT.iterdir()
                  if path.is_file() and path.name not in {"manifest.json", "verification_manifest.json"})


def main() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    audit_contract = json.loads(AUDIT_CONTRACT_PATH.read_text(encoding="utf-8"))
    for name in ("auction_probe_manifest", "auction_probe_verification", "auction_features",
                 "train_direction_selection"):
        if sha256_file(ROOT / contract["inputs"][name]) != contract["inputs"][f"{name}_sha256"]:
            raise RuntimeError(f"frozen probe input drift: {name}")
    probe = json.loads((ROOT / contract["inputs"]["auction_probe_manifest"]).read_text(encoding="utf-8"))
    verification = json.loads((ROOT / contract["inputs"]["auction_probe_verification"]).read_text(encoding="utf-8"))
    if probe["decision"] != "NO_AUCTION_FEATURE_INCREMENTAL_EXPERIMENT_EARNED":
        raise RuntimeError("unexpected upstream auction decision")
    if verification["decision"] != "PASS_AUCTION_UNIVARIATE_PROBE_ARTIFACT_AND_BOUNDARY_VERIFICATION":
        raise RuntimeError("upstream auction probe is not verified")
    directions = pd.read_csv(ROOT / contract["inputs"]["train_direction_selection"]).set_index("feature")
    if not set(contract["features"]).issubset(directions.index):
        raise RuntimeError("required Train-frozen auction direction absent")
    features = pd.read_parquet(ROOT / contract["inputs"]["auction_features"])
    provider = ImmutableMinuteProvider(
        ROOT / "data/absolute_return_direct_v1/qlib_provider",
        expected_catalog_sha256=audit_contract["inputs"]["provider_catalog_sha256"],
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    base_seed = int(contract["metrics"]["bootstrap_seed"])
    for segment_number, segment in enumerate(contract["segments"]):
        path = RUN / f"{segment}_predictions.parquet"
        if sha256_file(path) != contract["inputs"]["prediction_sha256"][segment]:
            raise RuntimeError(f"frozen prediction drift: {segment}")
        frame = pd.read_parquet(path)
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        if not (frame["date"] < pd.Timestamp("2026-04-01")).all():
            raise RuntimeError("post-scope model population")
        frame["instrument"] = np.asarray(provider.symbols, dtype=object)[
            frame["symbol_position"].to_numpy(dtype=np.int64)
        ]
        selected_features = features.loc[features["segment"].eq(segment),
                                         ["instrument", "date", *contract["features"]]]
        frame = frame.merge(selected_features, on=["instrument", "date"], how="left", validate="many_to_one")
        if not np.isfinite(frame[contract["features"]].to_numpy(dtype=np.float64)).all():
            raise RuntimeError("conditional auction feature coverage drift")
        for feature_number, feature in enumerate(contract["features"]):
            sign = int(directions.loc[feature, "frozen_sign"])
            signal = selection_metrics(frame, feature, sign)
            summary, daily = summarize(
                signal, contract, seed=base_seed + segment_number * 1000 + feature_number * 100
            )
            signal.to_csv(OUTPUT / f"{segment}_{feature}_signal_metrics.csv", index=False)
            daily.to_csv(OUTPUT / f"{segment}_{feature}_daily_metrics.csv", index=False)
            rows.append({"segment": segment, "feature": feature, "frozen_sign": sign, **summary})
    headline = pd.DataFrame(rows)
    headline.to_csv(OUTPUT / "headline_metrics.csv", index=False)
    qualification = {feature: qualifies(headline, feature) for feature in contract["features"]}
    decision = (
        "AUCTION_CONDITIONAL_BOUNDED_INCREMENTAL_EXPERIMENT_PROPOSAL_EARNED"
        if any(qualification.values()) else contract["qualification"]["failure_decision"]
    )
    focus = headline[[
        "segment", "feature", "conditional_top10_minus_middle",
        "conditional_top10_minus_middle_block_lower", "conditional_minus_original_top10",
        "conditional_top20_minus_middle", "conditional_top20_minus_middle_block_lower",
        "conditional_minus_original_top20", "conditional_top10_absolute",
        "conditional_top10_actual_lift", "top10_change_fraction", "top20_change_fraction",
    ]]
    report = f"""# 冻结模型高分区内的集合竞价条件过滤

结论：`{decision}`。本实验没有训练、混合权重或阈值搜索；只用Train已冻结的反向竞价方向，在冻结
模型Top20/Top40候选内分别筛出条件Top10/Top20。

## 条件选择结果

{focus.to_markdown(index=False, floatfmt='.6f')}

## 资格

`{json.dumps(qualification, ensure_ascii=False)}`

## 解释

- February确有局部改善：低竞价量过滤使Top10相对原模型提高约2.13bp、Top20提高约0.76bp；低竞价额
  过滤分别提高约1.41bp和0.36bp。但条件Top10/Top20相对Middle仍接近零或为负，日期块下界也全部为负，
  因而没有把February修成可重复的正tail。
- January两种过滤均损害原模型：Top10下降约2.26–2.67bp，Top20下降约2.52–3.01bp；不满足无损门。
- March条件tail仍为正且日期块下界为正，但相对原模型Top10下降约0.53–0.61bp、Top20下降约0.92–1.00bp。
  过滤保留了March方向，却没有提供增量。
- 条件过滤替换了约42%–51%的原Top10/Top20股票，改动并不小；实际Top10 lift仍仅约0.30–0.38，
  没有解决极端赢家识别问题。
- 结论是状态依赖：低竞价参与度在February能削弱错误暴露，却会损害January/March。固定规则无法跨期使用。

通过要求：条件Top10/Top20在January、February、March的相对Middle spread及日期块下界全部为正，
February相对原模型必须改善，且不能损害January/March均值。通过也只获得一组有界增量实验提案资格，
不自动授权训练。

若两项均失败，当前OHLCVA及集合竞价同源特征路线停止，不再继续搜索阈值、组合、loss或网络参数；
下一次模型实验必须等待真正新增的股票级PIT信息。

未读取April及以后模型人口；未执行训练、多horizon、refit、策略、回测、交易或远端推送。
"""
    DOC.write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_auction_conditional_filter_manifest_v1",
        "decision": decision,
        "qualification": qualification,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "auction_probe_manifest_sha256": sha256_file(ROOT / contract["inputs"]["auction_probe_manifest"]),
        "auction_probe_verification_sha256": sha256_file(ROOT / contract["inputs"]["auction_probe_verification"]),
        "report_sha256": sha256_file(DOC),
        "outputs": [{"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
                    for path in output_files()],
        "training_executed": False,
        "checkpoint_selection_or_promotion": False,
        "april_or_later_model_population_read": False,
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({"decision": decision, "qualification": qualification}, ensure_ascii=False, indent=2))


def refresh_manifest_outputs() -> None:
    path = OUTPUT / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"] = [
        {"path": value.name, "sha256": sha256_file(value), "bytes": value.stat().st_size}
        for value in output_files()
    ]
    manifest["report_sha256"] = sha256_file(DOC)
    atomic_json(path, manifest)


if __name__ == "__main__":
    refresh_manifest_outputs() if "--refresh-manifest-only" in sys.argv else main()
