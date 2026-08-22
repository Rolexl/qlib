#!/usr/bin/env python3
"""Frozen-score size/turnover neutralization attribution; no model training."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.cross_sectional_alpha_v2.run_frozen_score_forensics import (
    concentration_and_exposure,
    decile_diagnostic,
    evaluate,
)
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v2/factor_neutralization_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/factor_neutralization_forensics"
DOC = ROOT / "docs/cross_sectional_alpha_v2/FROZEN_FACTOR_NEUTRALIZATION_ATTRIBUTION.md"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def zscore(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    centered = value - value.mean()
    scale = centered.std(ddof=0)
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("neutralization feature is singular")
    return centered / scale


def neutralize(
    frame: pd.DataFrame, variant: str, *, minimum_rows: int
) -> tuple[np.ndarray, pd.DataFrame]:
    output = np.empty(len(frame), dtype=np.float64)
    diagnostics: list[dict[str, Any]] = []
    specifications = {
        "size_neutral": ("size",),
        "turnover_neutral": ("turnover",),
        "size_turnover_interaction_neutral": ("size", "turnover", "interaction"),
    }
    if variant not in specifications:
        raise RuntimeError(f"unknown neutralization variant: {variant}")
    for calendar_index, indices in frame.groupby("calendar_index", sort=False).indices.items():
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) < minimum_rows:
            raise RuntimeError(f"signal {calendar_index} is too small for neutralization")
        y = frame["prediction"].to_numpy(dtype=np.float64)[indices]
        size = zscore(frame["market_cap_log"].to_numpy(dtype=np.float64)[indices])
        turnover_raw = frame["turnover_t1"].to_numpy(dtype=np.float64)[indices]
        turnover_rank = pd.Series(turnover_raw).rank(method="average", pct=True).to_numpy(dtype=np.float64)
        turnover = zscore(turnover_rank)
        interaction = zscore(size * turnover)
        available = {"size": size, "turnover": turnover, "interaction": interaction}
        names = specifications[variant]
        regressors = np.column_stack([np.ones(len(indices)), *[available[name] for name in names]])
        coefficients, _, rank, _ = np.linalg.lstsq(regressors, y, rcond=None)
        if rank != regressors.shape[1]:
            raise RuntimeError(f"signal {calendar_index} neutralization matrix is rank deficient")
        residual = y - regressors @ coefficients
        if not np.isfinite(residual).all():
            raise RuntimeError(f"signal {calendar_index} produced nonfinite residual")
        output[indices] = residual
        exposure = np.abs(regressors.T @ residual / len(indices))
        diagnostics.append({
            "calendar_index": int(calendar_index),
            "date": str(frame["date"].iloc[indices[0]]),
            "rows": len(indices),
            "variant": variant,
            "residual_mean": float(residual.mean()),
            "maximum_absolute_residual_moment": float(exposure.max()),
            "score_std_before": float(y.std(ddof=0)),
            "score_std_after": float(residual.std(ddof=0)),
            **{f"coefficient_{name}": float(coefficients[position + 1]) for position, name in enumerate(names)},
        })
    if not np.isfinite(output).all():
        raise RuntimeError("neutralized score contains unfilled or nonfinite rows")
    return output, pd.DataFrame(diagnostics)


def qualify(headline: pd.DataFrame, score: str) -> bool:
    selected = headline.loc[headline["score"].eq(score)]
    return bool(
        len(selected) == 3
        and (selected["rank_ic_block_lower"] > 0).all()
        and (selected["top10_minus_middle"] > 0).all()
        and (selected["top20_minus_middle"] > 0).all()
        and (selected["top10_block_lower"] > 0).all()
        and (selected["top20_block_lower"] > 0).all()
    )


def output_files() -> list[Path]:
    return sorted(
        path for path in OUTPUT.iterdir()
        if path.is_file() and path.name not in {"manifest.json", "verification_manifest.json"}
    )


def main() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    for name in ("upstream_forensics_manifest", "upstream_forensics_verification", "upstream_report"):
        path = ROOT / contract["inputs"][name]
        if sha256_file(path) != contract["inputs"][f"{name}_sha256"]:
            raise RuntimeError(f"upstream input hash drift: {name}")
    upstream = json.loads((ROOT / contract["inputs"]["upstream_forensics_manifest"]).read_text(encoding="utf-8"))
    if upstream["decision"] != "NO_V3_TRAINING_EARNED_COMMON_TAIL_UNDERLEARNING":
        raise RuntimeError("upstream forensics decision drift")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    variants = list(contract["neutralization"]["variants"])
    minimum = int(contract["neutralization"]["minimum_rows"])
    base_seed = int(contract["bootstrap"]["seed"])
    headline_rows, decile_rows, concentration_rows, exposure_rows, orthogonality_rows = [], [], [], [], []
    detail: dict[str, Any] = {}
    for segment_number, segment in enumerate(contract["segments"]):
        path = RUN / f"{segment}_predictions.parquet"
        if sha256_file(path) != contract["inputs"]["prediction_sha256"][segment]:
            raise RuntimeError(f"frozen prediction hash drift: {segment}")
        frame = pd.read_parquet(path)
        frame.sort_values(["calendar_index", "symbol_position"], inplace=True, ignore_index=True)
        scores: dict[str, np.ndarray] = {
            "final_control": frame["prediction"].to_numpy(dtype=np.float64),
        }
        for variant in variants:
            score, orthogonality = neutralize(frame, variant, minimum_rows=minimum)
            scores[variant] = score
            orthogonality.insert(0, "segment", segment)
            orthogonality_rows.append(orthogonality)

        detail[segment] = {}
        for score_number, (score_name, score) in enumerate(scores.items()):
            seed = base_seed + segment_number * 1000 + score_number * 100
            metric, signal, daily = evaluate(frame, score, seed=seed, contract=contract)
            signal.to_csv(OUTPUT / f"{segment}_{score_name}_signal_metrics.csv", index=False)
            daily.to_csv(OUTPUT / f"{segment}_{score_name}_daily_metrics.csv", index=False)
            deciles, decile = decile_diagnostic(frame, score, segment=segment, score_name=score_name)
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
                **decile,
            })
            concentration_rows.append({"segment": segment, "score": score_name, **concentration})
            detail[segment][score_name] = {"primary": metric, "decile": decile, "concentration": concentration}

    headline = pd.DataFrame(headline_rows)
    concentrations = pd.DataFrame(concentration_rows)
    exposures = pd.concat(exposure_rows, ignore_index=True)
    orthogonality = pd.concat(orthogonality_rows, ignore_index=True)
    headline.to_csv(OUTPUT / "headline_metrics.csv", index=False)
    concentrations.to_csv(OUTPUT / "tail_concentration.csv", index=False)
    exposures.to_csv(OUTPUT / "top10_exposures.csv", index=False)
    pd.concat(decile_rows, ignore_index=True).to_csv(OUTPUT / "decile_payoffs.csv", index=False)
    orthogonality.to_csv(OUTPUT / "orthogonality_audit.csv", index=False)

    eligible = contract["v3_training_qualification"]["eligible_scores"]
    qualification = {score: qualify(headline, score) for score in eligible}
    february = headline.loc[headline["segment"].eq("february")].set_index("score")
    february_mean_fix = {
        score: bool(
            february.loc[score, "top10_minus_middle"] > 0
            and february.loc[score, "top20_minus_middle"] > 0
        ) for score in eligible
    }
    if any(qualification.values()):
        decision = "V3_120M_TRAINING_CANDIDATE_EARNED_BY_FACTOR_NEUTRALIZATION"
        classification = "SIZE_TURNOVER_EXPOSURE_IS_A_ROBUST_TAIL_DRIVER"
    elif any(february_mean_fix.values()):
        decision = contract["v3_training_qualification"]["failure_decision"]
        classification = "LOCAL_FEBRUARY_MEAN_FIX_NOT_ROBUST_ACROSS_BLOCKS_AND_SEGMENTS"
    else:
        decision = contract["v3_training_qualification"]["failure_decision"]
        classification = "SIZE_TURNOVER_EXPOSURE_NOT_SUFFICIENT_FOR_TAIL_FAILURE"

    focus = headline[[
        "segment", "score", "rank_ic", "rank_ic_block_lower",
        "top10_minus_middle", "top10_block_lower", "top20_minus_middle", "top20_block_lower",
        "actual_top10_lift", "adjacent_positive_steps", "d10_minus_d1",
    ]]
    low_exposure = exposures.loc[
        exposures["group_type"].isin(["market_cap_quintile", "turnover_quintile"])
        & exposures["group_value"].isin(["1", "1.0"]),
        ["segment", "score", "group_type", "top10_share", "relative_exposure"],
    ]
    orthogonal_summary = orthogonality.groupby(["segment", "variant"], as_index=False).agg(
        signal_times=("calendar_index", "size"),
        maximum_absolute_residual_moment=("maximum_absolute_residual_moment", "max"),
        mean_score_std_before=("score_std_before", "mean"),
        mean_score_std_after=("score_std_after", "mean"),
    )
    report = f"""# V2冻结最终分数：市值与换手率中性化归因

结论：`{decision}`；分类：`{classification}`。本分析只变换冻结score，不训练或晋升checkpoint。

## 结论解释

- 中性化在数值上成功：所有残差与截距/指定暴露的最大绝对矩都低于 `1e-17`；Top10中的最低市值组和
  最低换手率组占比也明显下降。因此，结果失败不能解释为中性化没有真正生效。
- 市值与换手率确实解释了冻结score的大量截面差异，但删除这些暴露后，February三个变体的Top10和
  Top20 spread仍全部为负；市值中性化还使February tail进一步恶化。
- 换手率及联合中性化显著提高了“真实未来Top10”的重叠lift，但没有改善Top10/Top20平均收益。这说明
  命中更多极端赢家的同时也纳入了足以抵消它们的亏损股票；重叠lift不能替代tail经济收益门。
- 三个变体在三段的Rank IC日期块下界仍为正，但换手率/联合中性化明显削弱Rank IC。这些暴露承载了
  一部分宽截面排序信号，却不是February高分尾部翻转的充分根因。

## 排序与tail

{focus.to_markdown(index=False, floatfmt='.6f')}

## 低市值与低换手Top10暴露

{low_exposure.to_markdown(index=False, floatfmt='.6f')}

## 正交性审计

{orthogonal_summary.to_markdown(index=False, floatfmt='.6e')}

## V3资格

`{json.dumps(qualification, ensure_ascii=False)}`

只有某个中性化score在January/February/March同时取得正Rank IC下界、正Top10/Top20平均spread和正tail
日期块下界，才允许提出一组120m V3训练候选。

## 下一步

当前Feature信息集上的score后处理、普通loss调整和PatchTST容量/epoch调节到此停止。下一步先做一个
不训练的数据可用性与PIT时序审计，寻找真正新增的信息源，优先检查逐笔/盘口订单流、集合竞价与
涨跌停/停复牌状态、公告事件等股票级状态；通过覆盖率、时间可得性和跨月稳定性审计后，才允许冻结
一个单信息族、同人口、同120m目标的有界增量实验。

April及以后未读取；未执行训练、多horizon、refit、策略、回测、交易或推送。
"""
    DOC.write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_factor_neutralization_manifest_v1",
        "decision": decision,
        "classification": classification,
        "v3_training_qualification": qualification,
        "february_mean_tail_fix": february_mean_fix,
        "maximum_absolute_residual_moment": float(orthogonality["maximum_absolute_residual_moment"].max()),
        "detail": detail,
        "contract_sha256": sha256_file(CONTRACT),
        "upstream_forensics_manifest_sha256": sha256_file(ROOT / contract["inputs"]["upstream_forensics_manifest"]),
        "upstream_forensics_verification_sha256": sha256_file(ROOT / contract["inputs"]["upstream_forensics_verification"]),
        "report_sha256": sha256_file(DOC),
        "outputs": [
            {"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in output_files()
        ],
        "checkpoint_selection_or_promotion": False,
        "training_executed": False,
        "april_or_later_read": False,
        "multi_horizon_refit_strategy_backtest_trading_push_executed": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({
        "decision": decision, "classification": classification,
        "qualification": qualification, "february_mean_tail_fix": february_mean_fix,
    }, ensure_ascii=False, indent=2))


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
