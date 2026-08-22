#!/usr/bin/env python3
"""Build and probe eight causal OHLCVA representations without training."""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.cross_sectional_alpha_v2.run_auction_conditional_filter import (
    selection_metrics,
    summarize,
)
from examples.cross_sectional_alpha_v2.run_frozen_score_forensics import evaluate
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import (
    ImmutableMinuteProvider,
    canonical_json,
    sha256_file,
)
from qlib.contrib.data.cross_sectional_alpha_v3.feature_reconstruction import (
    RECONSTRUCTED_FEATURES,
    compute_stock_path_features,
    same_minute_t1_abnormal_amount,
)


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v3/feature_reconstruction_probe_contract.json"
V2_RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v3/feature_reconstruction_probe_v1"
DOC = ROOT / "docs/cross_sectional_alpha_v3/FEATURE_RECONSTRUCTION_PROBE_REPORT.md"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def verify_inputs(contract: dict[str, Any]) -> tuple[dict[str, Any], ImmutableMinuteProvider]:
    for name in ("v2_config", "v2_training_manifest", "v2_verification_manifest"):
        path = ROOT / contract["inputs"][name]
        if sha256_file(path) != contract["inputs"][f"{name}_sha256"]:
            raise RuntimeError(f"frozen input hash drift: {name}")
    training = json.loads((ROOT / contract["inputs"]["v2_training_manifest"]).read_text())
    verification = json.loads((ROOT / contract["inputs"]["v2_verification_manifest"]).read_text())
    if training.get("decision") != "FAIL_V2_120M_STOP_NO_MULTI_HORIZON_NO_APRIL":
        raise RuntimeError("V2 terminal identity drift")
    if verification.get("decision") != "PASS_V2_ARTIFACT_POPULATION_AND_BOUNDARY_VERIFICATION":
        raise RuntimeError("V2 verification identity drift")
    v2 = json.loads((ROOT / contract["inputs"]["v2_config"]).read_text())
    v1_path = ROOT / v2["immutable_v1_inputs"]["v1_config"]
    if sha256_file(v1_path) != v2["immutable_v1_inputs"]["v1_config_sha256"]:
        raise RuntimeError("V1 data contract drift")
    v1 = json.loads(v1_path.read_text())
    provider = ImmutableMinuteProvider(
        ROOT / v1["roots"]["provider_root"],
        expected_catalog_sha256=v1["identity"]["provider_catalog_sha256"],
    )
    return v1, provider


def prediction_frame(segment: str, contract: dict[str, Any]) -> pd.DataFrame:
    path = V2_RUN / f"{segment}_predictions.parquet"
    if sha256_file(path) != contract["inputs"]["prediction_sha256"][segment]:
        raise RuntimeError(f"frozen prediction drift: {segment}")
    frame = pd.read_parquet(path)
    frame.sort_values(["calendar_index", "symbol_position"], inplace=True, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    if not (pd.to_datetime(frame["date"]) < pd.Timestamp("2026-04-01")).all():
        raise RuntimeError("post-March model population is forbidden")
    if frame.duplicated(["calendar_index", "symbol_position"]).any():
        raise RuntimeError("prediction population identity is duplicated")
    return frame


def _ret60(close: np.ndarray, bar_usable: np.ndarray, ret20_usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    result = np.full(len(close), np.nan, dtype=np.float64)
    usable = np.zeros(len(close), dtype=bool)
    result[60:] = close[60:] / close[:-60] - 1.0
    # Three 20-minute availability anchors prevent a corporate-action reset or
    # quarantine inside the 60-minute interval from being silently crossed.
    usable[60:] = (
        bar_usable[60:]
        & bar_usable[:-60]
        & ret20_usable[60:]
        & ret20_usable[40:-20]
        & ret20_usable[20:-40]
        & np.isfinite(result[60:])
    )
    return result, usable


def build_endpoint_features(
    frame: pd.DataFrame,
    provider: ImmutableMinuteProvider,
    *,
    sessions: int,
    slots: int,
    history_sessions: int,
    industry_minimum: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = len(frame)
    base_names = (
        "stock_return_20", "stock_return_60", "amount_20",
        "same_minute_t1_abnormal_amount", "signed_trend_consistency_20",
        "upside_downside_realized_vol_log_ratio_20", "price_impact_proxy_20",
        "jump_concentration_20",
    )
    values = {name: np.full(rows, np.nan, dtype=np.float32) for name in base_names}
    symbol_groups = frame.groupby("symbol_position", sort=False).indices
    for sequence, (position_value, row_indices) in enumerate(symbol_groups.items(), start=1):
        position = int(position_value)
        row_indices = np.asarray(row_indices, dtype=np.int64)
        ends = frame.loc[row_indices, "calendar_index"].to_numpy(dtype=np.int64)
        close = np.asarray(provider.array(position, "close"), dtype=np.float64)
        amount = np.asarray(provider.array(position, "amount"), dtype=np.float64)
        bar_usable = (
            (provider.array(position, "bar_available") > 0.5)
            & (provider.array(position, "bar_data_missing") <= 0.5)
            & np.isfinite(close) & (close > 0) & np.isfinite(amount) & (amount > 0)
        )
        ret1 = np.asarray(provider.array(position, "stock_ret_1"), dtype=np.float64)
        ret1_usable = (
            (provider.array(position, "stock_ret_1__available") > 0.5)
            & (provider.array(position, "stock_ret_1__data_missing") <= 0.5)
            & np.isfinite(ret1)
        )
        ret20 = np.asarray(provider.array(position, "stock_ret_20"), dtype=np.float64)
        ret20_usable = (
            (provider.array(position, "stock_ret_20__available") > 0.5)
            & (provider.array(position, "stock_ret_20__data_missing") <= 0.5)
            & np.isfinite(ret20)
        )
        amount_ratio = np.asarray(provider.array(position, "stock_amount_ratio_20"), dtype=np.float64)
        amount_ratio_usable = (
            (provider.array(position, "stock_amount_ratio_20__available") > 0.5)
            & (provider.array(position, "stock_amount_ratio_20__data_missing") <= 0.5)
            & np.isfinite(amount_ratio) & (amount_ratio > 0)
        )
        stock = compute_stock_path_features(
            close=close,
            amount=amount,
            bar_usable=bar_usable,
            ret1=ret1,
            ret1_usable=ret1_usable,
            stock_ret20=ret20,
            stock_ret20_usable=ret20_usable,
            amount_ratio20=amount_ratio,
            amount_ratio20_usable=amount_ratio_usable,
        )
        abnormal, abnormal_usable = same_minute_t1_abnormal_amount(
            amount=amount,
            bar_usable=bar_usable,
            sessions=sessions,
            slots_per_session=slots,
            history_sessions=history_sessions,
        )
        return60, return60_usable = _ret60(close, bar_usable, ret20_usable)
        selected = {
            "stock_return_20": stock["stock_return_20"],
            "stock_return_60": (return60, return60_usable),
            "amount_20": stock["amount_20"],
            "same_minute_t1_abnormal_amount": (abnormal, abnormal_usable),
            "signed_trend_consistency_20": stock["signed_trend_consistency_20"],
            "upside_downside_realized_vol_log_ratio_20": stock[
                "upside_downside_realized_vol_log_ratio_20"
            ],
            "price_impact_proxy_20": stock["price_impact_proxy_20"],
            "jump_concentration_20": stock["jump_concentration_20"],
        }
        for name, (raw, usable) in selected.items():
            picked = np.asarray(raw[ends], dtype=np.float64)
            valid = np.asarray(usable[ends], dtype=bool) & np.isfinite(picked)
            values[name][row_indices] = np.where(valid, picked, np.nan).astype(np.float32)
        if sequence % 250 == 0:
            print(json.dumps({"feature_symbols_done": sequence, "feature_symbols_total": len(symbol_groups)}), flush=True)

    work = frame[["calendar_index", "industry_id"]].copy()
    for name, value in values.items():
        work[name] = value
    grouped = work.groupby("calendar_index", sort=False)
    pool_ret20 = grouped["stock_return_20"].transform("median")
    industry_group = work.groupby(["calendar_index", "industry_id"], sort=False)
    industry_count = industry_group["stock_return_20"].transform("count")
    industry_ret20 = industry_group["stock_return_20"].transform("median")
    active_industry = (work["industry_id"] > 0) & (industry_count >= industry_minimum)
    center20 = industry_ret20.where(active_industry, pool_ret20)
    work["stock_minus_industry_return_20"] = work["stock_return_20"] - center20
    pool_ret60 = grouped["stock_return_60"].transform("median")
    work["stock_minus_pool_return_60"] = work["stock_return_60"] - pool_ret60
    pool_amount_rank = grouped["amount_20"].rank(method="average", pct=True)
    industry_amount_count = industry_group["amount_20"].transform("count")
    industry_amount_rank = industry_group["amount_20"].rank(method="average", pct=True)
    amount_industry_active = (work["industry_id"] > 0) & (industry_amount_count >= industry_minimum)
    work["amount_20_industry_percentile"] = industry_amount_rank.where(
        amount_industry_active, pool_amount_rank
    )

    output = frame[["calendar_index", "symbol_position", "date"]].copy()
    coverage_rows = []
    for feature in RECONSTRUCTED_FEATURES:
        output[feature] = work[feature].to_numpy(dtype=np.float32)
        output[f"{feature}__available"] = np.isfinite(output[feature]).to_numpy()
        coverage_rows.append({
            "feature": feature,
            "rows": rows,
            "available_rows": int(output[f"{feature}__available"].sum()),
            "coverage": float(output[f"{feature}__available"].mean()),
        })
    return output, pd.DataFrame(coverage_rows)


def filled_rank(frame: pd.DataFrame, feature: str) -> np.ndarray:
    raw = frame[feature]
    median = raw.groupby(frame["calendar_index"], sort=False).transform("median")
    filled = raw.fillna(median).fillna(0.0)
    return filled.groupby(frame["calendar_index"], sort=False).rank(
        method="average", pct=True
    ).to_numpy(dtype=np.float64)


def daily_rank_ic(frame: pd.DataFrame, score: np.ndarray) -> float:
    work = pd.DataFrame({
        "calendar_index": frame["calendar_index"].to_numpy(dtype=np.int64),
        "date": frame["date"].to_numpy(),
        "score": np.asarray(score, dtype=np.float64),
        "target": frame["target"].to_numpy(dtype=np.float64),
    })
    grouped = work.groupby("calendar_index", sort=False)
    left = grouped["score"].rank(method="average", pct=True)
    right = grouped["target"].rank(method="average", pct=True)
    dl = left - left.groupby(work["calendar_index"], sort=False).transform("mean")
    dr = right - right.groupby(work["calendar_index"], sort=False).transform("mean")
    sums = pd.DataFrame({
        "calendar_index": work["calendar_index"], "date": work["date"],
        "product": dl * dr, "left2": np.square(dl), "right2": np.square(dr),
    }).groupby(["calendar_index", "date"], sort=False).sum(numeric_only=True).reset_index()
    denominator = np.sqrt(sums["left2"] * sums["right2"])
    sums["rank_ic"] = sums["product"] / denominator.replace(0, np.nan)
    return float(sums.groupby("date", sort=True)["rank_ic"].mean().mean())


def partial_rank_residual(frame: pd.DataFrame, signed_feature_rank: np.ndarray) -> np.ndarray:
    work = pd.DataFrame({
        "calendar_index": frame["calendar_index"].to_numpy(dtype=np.int64),
        "feature": np.asarray(signed_feature_rank, dtype=np.float64),
        "base": frame.groupby("calendar_index", sort=False)["prediction"].rank(
            method="average", pct=True
        ).to_numpy(dtype=np.float64),
    })
    grouped = work.groupby("calendar_index", sort=False)
    feature = work["feature"] - grouped["feature"].transform("mean")
    base = work["base"] - grouped["base"].transform("mean")
    product = feature * base
    base2 = np.square(base)
    beta = product.groupby(work["calendar_index"], sort=False).transform("sum") / base2.groupby(
        work["calendar_index"], sort=False
    ).transform("sum").replace(0, np.nan)
    residual = feature - beta.fillna(0.0) * base
    return residual.to_numpy(dtype=np.float64)


def candidate_scores(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    directions: dict[str, int],
    families: dict[str, list[str]],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    ranks = {feature: filled_rank(features, feature) for feature in RECONSTRUCTED_FEATURES}
    result = {feature: directions[feature] * ranks[feature] for feature in RECONSTRUCTED_FEATURES}
    coverage = {
        feature: float(features[f"{feature}__available"].mean()) for feature in RECONSTRUCTED_FEATURES
    }
    for family, members in families.items():
        result[family] = np.mean(
            np.column_stack([directions[feature] * ranks[feature] for feature in members]), axis=1
        )
        coverage[family] = min(coverage[feature] for feature in members)
    return result, coverage


def qualify(
    family: str,
    coverage: pd.DataFrame,
    partial: pd.DataFrame,
    conditional: pd.DataFrame,
    contract: dict[str, Any],
) -> bool:
    transfer = set(contract["primary_transfer_segments"])
    cov = coverage.loc[coverage["candidate"].eq(family) & coverage["segment"].isin(transfer)]
    part = partial.loc[partial["candidate"].eq(family) & partial["segment"].isin(transfer)].set_index("segment")
    cond = conditional.loc[
        conditional["candidate"].eq(family) & conditional["segment"].isin(transfer)
    ].set_index("segment")
    if len(cov) != 3 or len(part) != 3 or len(cond) != 3:
        return False
    return bool(
        (cov["coverage"] >= float(contract["causality"]["minimum_feature_coverage_each_segment"])).all()
        and (part["rank_ic"] > 0).all()
        and (part["rank_ic_block_lower"] > 0).all()
        and (cond["conditional_top10_minus_middle"] > 0).all()
        and (cond["conditional_top10_minus_middle_block_lower"] > 0).all()
        and (cond["conditional_top20_minus_middle"] > 0).all()
        and (cond["conditional_top20_minus_middle_block_lower"] > 0).all()
        and cond.loc["february", "conditional_minus_original_top10"] > 0
        and cond.loc["february", "conditional_minus_original_top10_block_lower"] > 0
        and cond.loc["february", "conditional_minus_original_top20"] > 0
        and cond.loc["february", "conditional_minus_original_top20_block_lower"] > 0
        and (cond.loc[["select_valid", "march"], "conditional_minus_original_top10"] >= 0).all()
        and (cond.loc[["select_valid", "march"], "conditional_minus_original_top20"] >= 0).all()
    )


def output_files() -> list[Path]:
    return sorted(
        path for path in OUTPUT.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "verification_manifest.json"}
    )


def main() -> None:
    contract = json.loads(CONTRACT_PATH.read_text())
    _, provider = verify_inputs(contract)
    counts = provider.calendar.normalize().value_counts(sort=False)
    slots = int(contract["causality"]["same_minute_slots_per_session"])
    if not len(counts) or not (counts.to_numpy() == slots).all():
        raise RuntimeError("official calendar is not a complete 240-slot session rectangle")
    sessions = len(counts)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    DOC.parent.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    feature_frames: dict[str, pd.DataFrame] = {}
    coverage_parts = []
    for segment in contract["segments"]:
        print(json.dumps({"building_segment": segment}), flush=True)
        frame = prediction_frame(segment, contract)
        feature, coverage = build_endpoint_features(
            frame, provider, sessions=sessions, slots=slots,
            history_sessions=int(contract["causality"]["history_sessions"]),
            industry_minimum=int(contract["causality"]["industry_minimum_members"]),
        )
        if not np.array_equal(
            feature[["calendar_index", "symbol_position"]].to_numpy(),
            frame[["calendar_index", "symbol_position"]].to_numpy(),
        ):
            raise RuntimeError(f"feature/prediction population drift: {segment}")
        feature.to_parquet(OUTPUT / f"{segment}_features.parquet", index=False, compression="zstd")
        coverage.insert(0, "segment", segment)
        coverage_parts.append(coverage)
        frames[segment], feature_frames[segment] = frame, feature

    directions_rows = []
    train_scores = {}
    for feature in RECONSTRUCTED_FEATURES:
        rank = filled_rank(feature_frames["train"], feature)
        raw_ic = daily_rank_ic(frames["train"], rank)
        sign = 1 if raw_ic >= 0 else -1
        directions_rows.append({
            "feature": feature,
            "train_raw_daily_rank_ic": raw_ic,
            "frozen_sign": sign,
            "frozen_direction": "positive" if sign > 0 else "negative",
        })
        train_scores[feature] = sign * rank
    directions = pd.DataFrame(directions_rows)
    directions.to_csv(OUTPUT / "train_direction_selection.csv", index=False)
    direction_map = dict(zip(directions["feature"], directions["frozen_sign"].astype(int), strict=True))
    families = {name: list(members) for name, members in contract["feature_families"].items()}

    coverage_rows, standalone_rows, partial_rows, conditional_rows = [], [], [], []
    base_seed = int(contract["metrics"]["bootstrap_seed"])
    evaluation_contract = {"bootstrap": {
        "block_length_sessions": int(contract["metrics"]["bootstrap_block_sessions"]),
        "replicates": int(contract["metrics"]["bootstrap_replicates"]),
        "seed": base_seed,
    }}
    candidate_names = [*RECONSTRUCTED_FEATURES, *families]
    for segment_number, segment in enumerate(contract["segments"]):
        print(json.dumps({"probing_segment": segment}), flush=True)
        frame, feature = frames[segment], feature_frames[segment]
        scores, candidate_coverage = candidate_scores(frame, feature, direction_map, families)
        for candidate_number, candidate in enumerate(candidate_names):
            coverage_rows.append({
                "segment": segment, "candidate": candidate,
                "candidate_type": "family" if candidate in families else "feature",
                "coverage": candidate_coverage[candidate],
            })
            seed = base_seed + segment_number * 10000 + candidate_number * 100
            standalone, standalone_signal, standalone_daily = evaluate(
                frame, scores[candidate], seed=seed, contract=evaluation_contract
            )
            partial_score = partial_rank_residual(frame, scores[candidate])
            partial, partial_signal, partial_daily = evaluate(
                frame, partial_score, seed=seed + 31, contract=evaluation_contract
            )
            conditional_frame = frame.assign(_candidate_partial=partial_score)
            conditional_signal = selection_metrics(conditional_frame, "_candidate_partial", 1)
            conditional, conditional_daily = summarize(
                conditional_signal,
                {
                    "metrics": {
                        "bootstrap_block_sessions": int(contract["metrics"]["bootstrap_block_sessions"]),
                        "bootstrap_replicates": int(contract["metrics"]["bootstrap_replicates"]),
                    }
                },
                seed=seed + 61,
            )
            standalone_rows.append({
                "segment": segment, "candidate": candidate,
                "rank_ic": standalone["daily_rank_ic"],
                "rank_ic_block_lower": standalone["daily_rank_ic_block_lower_95"],
                "top10_minus_middle": standalone["top10_minus_middle"],
                "top10_block_lower": standalone["top10_minus_middle_block_lower_95"],
                "top20_minus_middle": standalone["top20_minus_middle"],
                "top20_block_lower": standalone["top20_minus_middle_block_lower_95"],
                "actual_top10_lift": standalone["top10_lift"],
            })
            partial_rows.append({
                "segment": segment, "candidate": candidate,
                "rank_ic": partial["daily_rank_ic"],
                "rank_ic_block_lower": partial["daily_rank_ic_block_lower_95"],
                "top10_minus_middle": partial["top10_minus_middle"],
                "top10_block_lower": partial["top10_minus_middle_block_lower_95"],
                "top20_minus_middle": partial["top20_minus_middle"],
                "top20_block_lower": partial["top20_minus_middle_block_lower_95"],
                "actual_top10_lift": partial["top10_lift"],
            })
            conditional_rows.append({"segment": segment, "candidate": candidate, **conditional})
            if candidate in families:
                standalone_daily.to_csv(OUTPUT / f"{segment}_{candidate}_standalone_daily.csv", index=False)
                partial_daily.to_csv(OUTPUT / f"{segment}_{candidate}_partial_daily.csv", index=False)
                conditional_daily.to_csv(OUTPUT / f"{segment}_{candidate}_conditional_daily.csv", index=False)
        del scores
        gc.collect()

    coverage = pd.DataFrame(coverage_rows)
    standalone = pd.DataFrame(standalone_rows)
    partial = pd.DataFrame(partial_rows)
    conditional = pd.DataFrame(conditional_rows)
    pd.concat(coverage_parts, ignore_index=True).to_csv(OUTPUT / "raw_feature_coverage.csv", index=False)
    coverage.to_csv(OUTPUT / "candidate_coverage.csv", index=False)
    standalone.to_csv(OUTPUT / "standalone_metrics.csv", index=False)
    partial.to_csv(OUTPUT / "partial_metrics.csv", index=False)
    conditional.to_csv(OUTPUT / "conditional_tail_metrics.csv", index=False)

    qualification = {
        family: qualify(family, coverage, partial, conditional, contract) for family in families
    }
    passing = [family for family, passed in qualification.items() if passed]
    selected_family = None
    if passing:
        transfer = set(contract["primary_transfer_segments"])
        lower = conditional.loc[
            conditional["segment"].isin(transfer) & conditional["candidate"].isin(passing)
        ].groupby("candidate")["conditional_top20_minus_middle_block_lower"].min()
        selected_family = sorted(passing, key=lambda name: (-float(lower[name]), name))[0]
        decision = "PASS_FEATURE_RECONSTRUCTION_PROBE_V3_SINGLE_FAMILY_TRAINING_EARNED"
    else:
        decision = contract["qualification"]["failure_decision"]

    transfer_partial = partial.loc[
        partial["segment"].isin(contract["primary_transfer_segments"])
        & partial["candidate"].isin(families)
    ][["segment", "candidate", "rank_ic", "rank_ic_block_lower"]]
    transfer_conditional = conditional.loc[
        conditional["segment"].isin(contract["primary_transfer_segments"])
        & conditional["candidate"].isin(families)
    ][[
        "segment", "candidate", "conditional_top10_minus_middle",
        "conditional_top10_minus_middle_block_lower", "conditional_minus_original_top10",
        "conditional_top20_minus_middle", "conditional_top20_minus_middle_block_lower",
        "conditional_minus_original_top20", "conditional_top10_actual_lift",
    ]]
    report = f"""# 横截面 Alpha 最后一轮 OHLCVA Feature Reconstruction Probe

结论：`{decision}`。本实验只使用冻结 V2 预测与 2026-04-01 以前的既有 PIT 数据，没有训练、选择
checkpoint、搜索阈值/权重或读取 April 及以后人口。

## 八项特征的 Train 方向冻结

{directions.to_markdown(index=False, floatfmt='.6f')}

## 三个特征族的 V2 条件增量

下表 Rank IC 是将特征族分数在每个 signal time 内对冻结 V2 score rank 残差化后的结果。

{transfer_partial.to_markdown(index=False, floatfmt='.6f')}

高分区条件选择固定为：V2 Top20 内重排 Top10，V2 Top40 内重排 Top20。

{transfer_conditional.to_markdown(index=False, floatfmt='.6f')}

## 门禁

`{json.dumps(qualification, ensure_ascii=False)}`

选中特征族：`{selected_family}`。

通过要求包括：三段条件 Rank IC 及日期块下界为正；三段条件 Top10/Top20 spread 及下界为正；
February 相对冻结 V2 的 Top10/Top20 增量及下界为正；January/March 均值不得受损；每段覆盖率至少98%。

如果没有特征族通过，则按预注册规则正式停止同源 OHLCVA feature engineering，等待真正新增的股票级
PIT 信息（优先逐笔成交、订单流和 Level-2），不训练 V3。
"""
    DOC.write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v3_feature_reconstruction_probe_manifest_v1",
        "decision": decision,
        "qualification": qualification,
        "selected_family": selected_family,
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "v2_training_manifest_sha256": sha256_file(ROOT / contract["inputs"]["v2_training_manifest"]),
        "v2_verification_manifest_sha256": sha256_file(ROOT / contract["inputs"]["v2_verification_manifest"]),
        "prediction_sha256": contract["inputs"]["prediction_sha256"],
        "report_sha256": sha256_file(DOC),
        "implementation_sha256": {
            "runner": sha256_file(Path(__file__).resolve()),
            "kernels": sha256_file(
                ROOT / "qlib/contrib/data/cross_sectional_alpha_v3/feature_reconstruction.py"
            ),
        },
        "outputs": [
            {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in output_files()
        ],
        "training_executed": False,
        "checkpoint_selected_or_promoted": False,
        "april_or_later_model_population_read": False,
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({
        "decision": decision, "qualification": qualification,
        "selected_family": selected_family,
    }, ensure_ascii=False, indent=2))


def refresh_manifest() -> None:
    path = OUTPUT / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["contract_sha256"] = sha256_file(CONTRACT_PATH)
    manifest["report_sha256"] = sha256_file(DOC)
    manifest["implementation_sha256"] = {
        "runner": sha256_file(Path(__file__).resolve()),
        "kernels": sha256_file(
            ROOT / "qlib/contrib/data/cross_sectional_alpha_v3/feature_reconstruction.py"
        ),
    }
    manifest["outputs"] = [
        {"path": value.name, "sha256": sha256_file(value), "bytes": value.stat().st_size}
        for value in output_files()
    ]
    atomic_json(path, manifest)


if __name__ == "__main__":
    refresh_manifest() if "--refresh-manifest-only" in sys.argv else main()
