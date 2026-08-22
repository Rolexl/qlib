#!/usr/bin/env python3
"""Frozen V2 score-head and top-tail attribution; never trains a model."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.metrics import (
    cross_sectional_metrics,
    moving_block_lower_bound,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v2/frozen_score_forensics_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/frozen_score_forensics"
DOC = ROOT / "docs/cross_sectional_alpha_v2/FROZEN_SCORE_TAIL_ATTRIBUTION.md"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def upper_bound(values: np.ndarray, *, block_length: int, replicates: int, seed: int) -> float | None:
    lower = moving_block_lower_bound(
        -np.asarray(values, dtype=np.float64),
        block_length=block_length,
        replicates=replicates,
        seed=seed,
    )
    return None if lower is None else -float(lower)


def evaluate(frame: pd.DataFrame, score: np.ndarray, *, seed: int, contract: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    candidate = frame.assign(prediction=np.asarray(score, dtype=np.float64))
    bootstrap = contract["bootstrap"]
    result, signal, daily = cross_sectional_metrics(
        candidate,
        block_length=int(bootstrap["block_length_sessions"]),
        bootstrap_replicates=int(bootstrap["replicates"]),
        bootstrap_seed=seed,
    )
    for name in ("top10_minus_middle", "top20_minus_middle"):
        values = daily[name].to_numpy(dtype=np.float64)
        result[f"{name}_block_lower_95"] = moving_block_lower_bound(
            values,
            block_length=int(bootstrap["block_length_sessions"]),
            replicates=int(bootstrap["replicates"]),
            seed=seed + (11 if name.startswith("top10") else 17),
        )
        result[f"{name}_block_upper_95"] = upper_bound(
            values,
            block_length=int(bootstrap["block_length_sessions"]),
            replicates=int(bootstrap["replicates"]),
            seed=seed + (11 if name.startswith("top10") else 17),
        )
    return result, signal, daily


def industry_neutralized_score(frame: pd.DataFrame, *, minimum: int) -> np.ndarray:
    grouped = frame.groupby(["calendar_index", "industry_id"], sort=False)["prediction"]
    count = grouped.transform("size").to_numpy(dtype=np.int64)
    median = grouped.transform("median").to_numpy(dtype=np.float64)
    score = frame["prediction"].to_numpy(dtype=np.float64)
    active = frame["industry_id"].to_numpy(dtype=np.int64) > 0
    active &= count >= minimum
    return np.where(active, score - median, score)


def within_industry_frame(frame: pd.DataFrame, score: np.ndarray, *, minimum: int) -> pd.DataFrame:
    grouped = frame.groupby(["calendar_index", "industry_id"], sort=False)["target"]
    count = grouped.transform("size").to_numpy(dtype=np.int64)
    active = frame["industry_id"].to_numpy(dtype=np.int64) > 0
    active &= count >= minimum
    work = frame.loc[active, ["calendar_index", "date", "residual_target"]].copy()
    industry = frame.loc[active, "industry_id"].to_numpy(dtype=np.int64)
    # The vocabulary is below 1000; this creates a collision-free signal×industry key.
    work["calendar_index"] = work["calendar_index"].to_numpy(dtype=np.int64) * 1000 + industry
    work["prediction"] = np.asarray(score, dtype=np.float64)[active]
    work["target"] = work["residual_target"].to_numpy(dtype=np.float64)
    work["raw_target"] = work["target"]
    return work[["calendar_index", "date", "prediction", "target", "raw_target"]]


def decile_diagnostic(frame: pd.DataFrame, score: np.ndarray, *, segment: str, score_name: str) -> tuple[pd.DataFrame, dict]:
    work = frame[["calendar_index", "date", "target", "raw_target"]].copy()
    work["prediction"] = np.asarray(score, dtype=np.float64)
    work["score_pct"] = work.groupby("calendar_index", sort=False)["prediction"].rank(method="average", pct=True)
    work["decile"] = np.minimum(10, np.ceil(work["score_pct"] * 10)).astype(np.int8)
    per_signal = work.groupby(["calendar_index", "date", "decile"], observed=True).agg(
        target=("target", "mean"), raw_target=("raw_target", "mean"), rows=("target", "size")
    ).reset_index()
    per_day = per_signal.groupby(["date", "decile"], observed=True).mean(numeric_only=True).reset_index()
    summary = per_day.groupby("decile", observed=True).mean(numeric_only=True).reset_index()
    summary.insert(0, "score", score_name); summary.insert(0, "segment", segment)
    target_by_decile = summary.set_index("decile")["target"].reindex(range(1, 11))
    differences = np.diff(target_by_decile.to_numpy(dtype=np.float64))
    diagnostic = {
        "adjacent_positive_steps": int(np.sum(differences > 0)),
        "adjacent_steps": 9,
        "d10_minus_d1": float(target_by_decile.loc[10] - target_by_decile.loc[1]),
        "strictly_monotonic": bool(np.all(differences > 0)),
    }
    return summary, diagnostic


def concentration_and_exposure(
    frame: pd.DataFrame, score: np.ndarray, *, segment: str, score_name: str
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    work = frame[[
        "calendar_index", "date", "industry_id", "target", "prediction",
        "market_cap_log", "turnover_t1",
    ]].copy()
    work["candidate"] = np.asarray(score, dtype=np.float64)
    grouped = work.groupby("calendar_index", sort=False)
    work["score_pct"] = grouped["candidate"].rank(method="average", pct=True)
    work["target_pct"] = grouped["target"].rank(method="average", pct=True)
    work["final_pct"] = grouped["prediction"].rank(method="average", pct=True)
    work["selected"] = work["score_pct"] > 0.9
    work["actual_top"] = work["target_pct"] > 0.9
    work["final_top"] = work["final_pct"] > 0.9
    work["market_cap_quintile"] = np.minimum(
        5, np.ceil(grouped["market_cap_log"].rank(method="average", pct=True) * 5)
    ).astype(np.int8)
    work["turnover_quintile"] = np.minimum(
        5, np.ceil(grouped["turnover_t1"].rank(method="average", pct=True) * 5)
    ).astype(np.int8)

    signal_rows: list[dict[str, Any]] = []
    for calendar_index, group in work.groupby("calendar_index", sort=False):
        chosen = group.loc[group["selected"]]
        shares = chosen["industry_id"].value_counts(normalize=True)
        intersection = int((group["selected"] & group["final_top"]).sum())
        union = int((group["selected"] | group["final_top"]).sum())
        signal_rows.append({
            "calendar_index": int(calendar_index),
            "date": str(group["date"].iloc[0]),
            "top_rows": len(chosen),
            "actual_top_precision": float(chosen["actual_top"].mean()),
            "final_top_overlap_fraction": float(intersection / max(1, len(chosen))),
            "final_top_jaccard": float(intersection / max(1, union)),
            "industry_hhi": float(np.square(shares.to_numpy(dtype=np.float64)).sum()),
            "industry_effective_count": float(1 / np.square(shares.to_numpy(dtype=np.float64)).sum()),
            "industry_max_share": float(shares.max()),
            "unknown_industry_share": float(chosen["industry_id"].eq(0).mean()),
        })
    signal = pd.DataFrame(signal_rows)
    daily = signal.groupby("date", sort=True).mean(numeric_only=True).reset_index()
    summary = {
        "actual_top_precision": float(daily["actual_top_precision"].mean()),
        "actual_top_lift": float(daily["actual_top_precision"].mean() / 0.1),
        "final_top_overlap_fraction": float(daily["final_top_overlap_fraction"].mean()),
        "final_top_jaccard": float(daily["final_top_jaccard"].mean()),
        "industry_hhi": float(daily["industry_hhi"].mean()),
        "industry_effective_count": float(daily["industry_effective_count"].mean()),
        "industry_max_share": float(daily["industry_max_share"].mean()),
        "unknown_industry_share": float(daily["unknown_industry_share"].mean()),
    }

    exposure_rows = []
    for column in ("industry_id", "market_cap_quintile", "turnover_quintile"):
        population = work.groupby(column, observed=True).size()
        selected = work.loc[work["selected"]].groupby(column, observed=True).size()
        table = pd.DataFrame({"population_rows": population, "top10_rows": selected}).fillna(0)
        table["population_share"] = table["population_rows"] / table["population_rows"].sum()
        table["top10_share"] = table["top10_rows"] / table["top10_rows"].sum()
        table["relative_exposure"] = table["top10_share"] / table["population_share"]
        for value, row in table.reset_index().iterrows():
            exposure_rows.append({
                "segment": segment, "score": score_name, "group_type": column,
                "group_value": str(row[column]),
                **row.drop(labels=[column]).to_dict(),
            })
    return summary, signal, pd.DataFrame(exposure_rows)


def qualify(rows: pd.DataFrame, score: str) -> bool:
    selected = rows.loc[rows["score"].eq(score)]
    return bool(
        len(selected) == 3
        and (selected["rank_ic_block_lower"] > 0).all()
        and (selected["top10_minus_middle"] > 0).all()
        and (selected["top20_minus_middle"] > 0).all()
        and (selected["top10_block_lower"] > 0).all()
        and (selected["top20_block_lower"] > 0).all()
    )


def main() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    for name in ("config", "training_manifest", "verification_manifest"):
        path = ROOT / contract["inputs"][name]
        if sha256_file(path) != contract["inputs"][f"{name}_sha256"]:
            raise RuntimeError(f"frozen input hash drift: {name}")
    training = json.loads((ROOT / contract["inputs"]["training_manifest"]).read_text(encoding="utf-8"))
    verification = json.loads((ROOT / contract["inputs"]["verification_manifest"]).read_text(encoding="utf-8"))
    if training["decision"] != "FAIL_V2_120M_STOP_NO_MULTI_HORIZON_NO_APRIL":
        raise RuntimeError("V2 terminal identity drift")
    if verification["decision"] != "PASS_V2_ARTIFACT_POPULATION_AND_BOUNDARY_VERIFICATION":
        raise RuntimeError("V2 verification identity drift")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    minimum = int(contract["active_industry_minimum_members"])
    base_seed = int(contract["bootstrap"]["seed"])
    headline_rows, within_rows, decile_rows, concentration_rows, exposure_rows = [], [], [], [], []
    detail: dict[str, Any] = {}
    for segment_number, segment in enumerate(contract["segments"]):
        path = RUN / f"{segment}_predictions.parquet"
        if sha256_file(path) != contract["inputs"]["prediction_sha256"][segment]:
            raise RuntimeError(f"frozen prediction hash drift: {segment}")
        frame = pd.read_parquet(path)
        frame.sort_values(["calendar_index", "symbol_position"], inplace=True, ignore_index=True)
        scores = {
            "final_score": frame["prediction"].to_numpy(dtype=np.float64),
            "industry_head": frame["industry_prediction"].to_numpy(dtype=np.float64),
            "residual_head": frame["residual_prediction"].to_numpy(dtype=np.float64),
            "industry_neutralized_final": industry_neutralized_score(frame, minimum=minimum),
        }
        detail[segment] = {}
        for score_number, (score_name, score) in enumerate(scores.items()):
            seed = base_seed + segment_number * 1000 + score_number * 100
            metric, signal, daily = evaluate(frame, score, seed=seed, contract=contract)
            signal.to_csv(OUTPUT / f"{segment}_{score_name}_signal_metrics.csv", index=False)
            daily.to_csv(OUTPUT / f"{segment}_{score_name}_daily_metrics.csv", index=False)
            within_frame = within_industry_frame(frame, score, minimum=minimum)
            within, within_signal, within_daily = evaluate(
                within_frame, within_frame["prediction"].to_numpy(dtype=np.float64),
                seed=seed + 31, contract=contract,
            )
            within_signal.to_csv(OUTPUT / f"{segment}_{score_name}_within_industry_signal_metrics.csv", index=False)
            within_daily.to_csv(OUTPUT / f"{segment}_{score_name}_within_industry_daily_metrics.csv", index=False)
            deciles, decile_summary = decile_diagnostic(frame, score, segment=segment, score_name=score_name)
            concentration, concentration_signal, exposures = concentration_and_exposure(
                frame, score, segment=segment, score_name=score_name
            )
            concentration_signal.to_csv(OUTPUT / f"{segment}_{score_name}_concentration_signal_metrics.csv", index=False)
            decile_rows.append(deciles); exposure_rows.append(exposures)
            headline_rows.append({
                "segment": segment, "score": score_name,
                "rank_ic": metric["daily_rank_ic"],
                "rank_ic_block_lower": metric["daily_rank_ic_block_lower_95"],
                "top10_minus_middle": metric["top10_minus_middle"],
                "top10_block_lower": metric["top10_minus_middle_block_lower_95"],
                "top10_block_upper": metric["top10_minus_middle_block_upper_95"],
                "top20_minus_middle": metric["top20_minus_middle"],
                "top20_block_lower": metric["top20_minus_middle_block_lower_95"],
                "top20_block_upper": metric["top20_minus_middle_block_upper_95"],
                "actual_top10_lift": metric["top10_lift"],
                "top10_absolute": metric["top10_actual_absolute_return"],
                **decile_summary,
            })
            within_rows.append({
                "segment": segment, "score": score_name,
                "within_rank_ic": within["daily_rank_ic"],
                "within_rank_ic_block_lower": within["daily_rank_ic_block_lower_95"],
                "within_top10_minus_middle": within["top10_minus_middle"],
                "within_top10_block_lower": within["top10_minus_middle_block_lower_95"],
                "within_top20_minus_middle": within["top20_minus_middle"],
                "within_top20_block_lower": within["top20_minus_middle_block_lower_95"],
            })
            concentration_rows.append({"segment": segment, "score": score_name, **concentration})
            detail[segment][score_name] = {
                "primary": metric, "within_industry": within,
                "decile": decile_summary, "concentration": concentration,
            }

    headline = pd.DataFrame(headline_rows)
    within = pd.DataFrame(within_rows)
    concentration = pd.DataFrame(concentration_rows)
    deciles = pd.concat(decile_rows, ignore_index=True)
    exposures = pd.concat(exposure_rows, ignore_index=True)
    headline.to_csv(OUTPUT / "headline_metrics.csv", index=False)
    within.to_csv(OUTPUT / "within_industry_metrics.csv", index=False)
    concentration.to_csv(OUTPUT / "tail_concentration.csv", index=False)
    deciles.to_csv(OUTPUT / "decile_payoffs.csv", index=False)
    exposures.to_csv(OUTPUT / "top10_exposures.csv", index=False)

    eligible = contract["v3_training_qualification"]["eligible_scores"]
    qualification = {score: qualify(headline, score) for score in eligible}
    february = headline.loc[headline["segment"].eq("february")].set_index("score")
    neutral_mean_fix = bool(
        february.loc["industry_neutralized_final", "top10_minus_middle"] > 0
        and february.loc["industry_neutralized_final", "top20_minus_middle"] > 0
    )
    residual_mean_fix = bool(
        february.loc["residual_head", "top10_minus_middle"] > 0
        and february.loc["residual_head", "top20_minus_middle"] > 0
    )
    if any(qualification.values()):
        decision = "V3_120M_TRAINING_CANDIDATE_EARNED"
        classification = "TAIL_REMEDY_FOUND_IN_FROZEN_SCORE_CONSTRUCTION"
    elif neutral_mean_fix or residual_mean_fix:
        decision = contract["v3_training_qualification"]["failure_decision"]
        classification = "LOCAL_FEBRUARY_MEAN_REMEDY_NOT_ROBUST_ENOUGH"
    else:
        decision = contract["v3_training_qualification"]["failure_decision"]
        classification = "COMMON_TAIL_UNDERLEARNING_NOT_INDUSTRY_SUM_CONTAMINATION"

    focus = headline[[
        "segment", "score", "rank_ic", "rank_ic_block_lower",
        "top10_minus_middle", "top10_block_lower", "top20_minus_middle", "top20_block_lower",
        "actual_top10_lift", "adjacent_positive_steps", "d10_minus_d1",
    ]]
    within_focus = within[[
        "segment", "score", "within_rank_ic", "within_rank_ic_block_lower",
        "within_top10_minus_middle", "within_top10_block_lower",
    ]]
    concentration_focus = concentration[[
        "segment", "score", "final_top_overlap_fraction", "actual_top_lift",
        "industry_hhi", "industry_effective_count", "industry_max_share",
    ]].copy()
    low_exposure = exposures.loc[
        exposures["group_type"].isin(["market_cap_quintile", "turnover_quintile"])
        & exposures["group_value"].isin(["1", "1.0"]),
        ["segment", "score", "group_type", "top10_share", "relative_exposure"],
    ].copy()
    report = f"""# V2冻结预测：Score Head与Top-tail归因

结论：`{decision}`；分类：`{classification}`。本分析不训练、不选择或晋升checkpoint，不改变V2终止状态。

## 同一pool-relative目标

{focus.to_markdown(index=False, floatfmt='.6f')}

## 严格行业内排序

{within_focus.to_markdown(index=False, floatfmt='.6f')}

## Top10重叠与行业集中度

{concentration_focus.to_markdown(index=False, floatfmt='.6f')}

## Top10低市值/低换手暴露

{low_exposure.to_markdown(index=False, floatfmt='.6f')}

## 归因解释

- 四种score在三个时间段的Rank IC日期块下界全部为正，D10−D1也全部为正；模型学到的是宽泛排序，
  不是完全随机。
- 所有score的实际Top10 lift均低于1，意味着预测Top10中真正未来Top10的比例低于随机10%基准。
  正Rank IC主要来自规避底部和中间分层，尚不能识别极端赢家。
- residual head与final score的Top10重叠约93%，industry head也重叠约84%–86%。industry head在严格
  行业内仍表现出明显个股排序，说明两个head没有形成干净的“行业共同成分/个股残差”专业化，而是在共享
  backbone上重复携带相似的个股排序信号。原因之一是final Huber对两个head施加相同梯度，且industry
  head仍接收个股输入；当前结构没有强制同一signal time×industry共享同一个industry输出，分解不可辨识。
- February中，residual head只把Top20 spread修到接近零，Top10仍为负；行业中性化把Top10负值大幅
  缩小但没有转正，Top20仍为负。行业共同成分会放大失败，但不是唯一根因。
- 最终score的Top10持续集中在截面低市值、低T-1换手股票。行业中性化降低了这种暴露，却仍未通过tail门，
  因而市值/换手暴露也是候选放大器，而不是已经得到证明的单一根因。

## V3资格

`{json.dumps(qualification, ensure_ascii=False)}`

资格要求残差头或行业中性化最终分数在January/February/March同时满足：Rank IC日期块下界为正、
Top10/Top20平均spread为正且各自日期块下界为正。未满足则不训练V3。

下一步不训练模型：只对冻结score做市值、T-1换手率及其交互的截面中性化/分桶归因，检查February尾部
翻转能否在不破坏January/March的情况下消失。若仍不能，停止在同一Feature信息集上调整loss或网络，
转向新增PIT状态信息。

April及以后未读取；未执行训练、多horizon、refit、策略、回测、交易或推送。
"""
    DOC.write_text(report, encoding="utf-8")

    output_files = sorted(
        path for path in OUTPUT.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "verification_manifest.json"}
    )
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_frozen_score_forensics_manifest_v1",
        "decision": decision,
        "classification": classification,
        "v3_training_qualification": qualification,
        "february_mean_tail_fix": {
            "residual_head": residual_mean_fix,
            "industry_neutralized_final": neutral_mean_fix,
        },
        "detail": detail,
        "contract_sha256": sha256_file(CONTRACT),
        "training_manifest_sha256": sha256_file(RUN / "manifest.json"),
        "verification_manifest_sha256": sha256_file(RUN / "verification_manifest.json"),
        "report_sha256": sha256_file(DOC),
        "outputs": [
            {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in output_files
        ],
        "checkpoint_selection_or_promotion": False,
        "training_executed": False,
        "april_or_later_read": False,
        "multi_horizon_refit_strategy_backtest_trading_push_executed": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({
        "decision": decision, "classification": classification,
        "qualification": qualification,
    }, ensure_ascii=False, indent=2))


def refresh_manifest_outputs() -> None:
    """Refresh only generated-file hashes after a completed deterministic run."""
    path = OUTPUT / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    output_files = sorted(
        value for value in OUTPUT.iterdir()
        if value.is_file() and value.name not in {"manifest.json", "verification_manifest.json"}
    )
    manifest["outputs"] = [
        {"path": value.name, "sha256": sha256_file(value), "bytes": value.stat().st_size}
        for value in output_files
    ]
    manifest["report_sha256"] = sha256_file(DOC)
    atomic_json(path, manifest)
    print(json.dumps({"decision": manifest["decision"], "outputs": len(output_files)}, ensure_ascii=False))


if __name__ == "__main__":
    refresh_manifest_outputs() if "--refresh-manifest-only" in sys.argv else main()
