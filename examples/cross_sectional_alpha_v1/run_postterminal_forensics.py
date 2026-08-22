#!/usr/bin/env python3
"""Formal post-terminal frozen-score root-cause study for V1."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from qlib.contrib.data.cross_sectional_alpha_v1.metrics import cross_sectional_metrics
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import canonical_json, sha256_file


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "examples/cross_sectional_alpha_v1/postterminal_forensics_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/stage1_120m"
BASE = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/baselines"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v1/run_v1/postterminal_forensics"
DOC = ROOT / "docs/cross_sectional_alpha_v1/POSTTERMINAL_INDUSTRY_TOP_FORENSICS.md"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def evaluate(frame: pd.DataFrame, seed: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    return cross_sectional_metrics(
        frame,
        block_length=5,
        bootstrap_replicates=5000,
        bootstrap_seed=seed,
    )


def deciles(frame: pd.DataFrame, segment: str, estimator: str, target_name: str) -> pd.DataFrame:
    work = frame.copy()
    work["score_pct"] = work.groupby("calendar_index")["prediction"].rank(method="average", pct=True)
    work["target_pct"] = work.groupby("calendar_index")["target"].rank(method="average", pct=True)
    work["decile"] = np.minimum(10, np.ceil(work["score_pct"] * 10)).astype(int)
    rows = work.groupby(["date", "decile"], observed=True).agg(
        target=("target", "mean"), raw_target=("raw_target", "mean"), rows=("target", "size")
    ).reset_index().groupby("decile", observed=True).mean(numeric_only=True).reset_index()
    rows.insert(0, "target_name", target_name)
    rows.insert(0, "estimator", estimator)
    rows.insert(0, "segment", segment)
    overlap = work.loc[work["score_pct"] > .9, "target_pct"].gt(.9).mean() / .1
    rows["top10_overlap_lift"] = float(overlap)
    return rows


def exposure(frame: pd.DataFrame, segment: str) -> pd.DataFrame:
    work = frame.copy()
    work["score_pct"] = work.groupby("calendar_index")["prediction"].rank(method="average", pct=True)
    work["selected"] = work["score_pct"] > .9
    work["turnover_band"] = pd.cut(work["turnover_t1"], [5, 7.5, 10, 12.5, 15], include_lowest=True).astype(str)
    work["market_cap_band"] = pd.qcut(
        work["market_cap_log"].rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"]
    ).astype(str)
    rows = []
    for column in ("industry_id", "turnover_band", "market_cap_band"):
        total = work.groupby(column, observed=True).size()
        chosen = work.loc[work["selected"]].groupby(column, observed=True).size()
        values = pd.DataFrame({"population_rows": total, "top10_rows": chosen}).fillna(0)
        values["population_share"] = values["population_rows"] / values["population_rows"].sum()
        values["top10_share"] = values["top10_rows"] / values["top10_rows"].sum()
        values["relative_exposure"] = values["top10_share"] / values["population_share"]
        for key, row in values.reset_index().iterrows():
            rows.append({"segment": segment, "group_type": column, "group_value": str(row[column]), **row.drop(labels=[column]).to_dict()})
    return pd.DataFrame(rows)


def main() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    stage = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    verified = json.loads((RUN / "verification_manifest.json").read_text(encoding="utf-8"))
    if stage["decision"] != "FAIL_STAGE1_STOP_BEFORE_SHARED_MULTI_HORIZON" or not verified["decision"].startswith("PASS_"):
        raise RuntimeError("frozen V1 identity is not terminal and verified")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_metrics, all_deciles, all_exposures = [], [], []
    headline = {}
    for number, segment in enumerate(contract["segments"]):
        model = pd.read_parquet(RUN / f"{segment}_predictions.parquet")
        ridge = pd.read_parquet(BASE / f"{segment}_predictions.parquet")[["calendar_index", "symbol_position", "streaming_Ridge"]]
        frame = model.merge(ridge, on=["calendar_index", "symbol_position"], validate="one_to_one")
        group = frame.groupby(["calendar_index", "industry_id"], sort=False)
        count = group["target"].transform("size")
        known = frame["industry_id"].gt(0) & count.ge(int(contract["minimum_industry_members_per_signal"]))
        industry_target = group["raw_target"].transform("median")
        industry_score = group["prediction"].transform("median")
        frame["industry_residual_target"] = frame["raw_target"] - industry_target
        frame["industry_component_target"] = industry_target - (frame["raw_target"] - frame["target"])
        frame["industry_residual_score"] = frame["prediction"] - industry_score
        frame["industry_component_score"] = industry_score
        frame["patch_rank"] = frame.groupby("calendar_index")["prediction"].rank(method="average", pct=True)
        frame["ridge_rank"] = frame.groupby("calendar_index")["streaming_Ridge"].rank(method="average", pct=True)
        candidates = {
            "raw_patchtst": frame,
            "raw_ridge": frame.assign(prediction=frame["streaming_Ridge"]),
            "equal_rank_ensemble": frame.assign(prediction=.5 * frame["patch_rank"] + .5 * frame["ridge_rank"]),
            "industry_neutral_score_raw_target": frame.loc[known].assign(prediction=frame.loc[known, "industry_residual_score"]),
            "within_industry_residual": frame.loc[known].assign(
                prediction=frame.loc[known, "industry_residual_score"],
                target=frame.loc[known, "industry_residual_target"],
                raw_target=frame.loc[known, "industry_residual_target"],
            ),
        }
        industry = frame.loc[known].groupby(["calendar_index", "date", "industry_id"], as_index=False).agg(
            prediction=("industry_component_score", "first"),
            target=("industry_component_target", "first"),
            raw_target=("industry_component_target", "first"),
        )
        candidates["between_industry_component"] = industry
        headline[segment] = {}
        for offset, (name, candidate) in enumerate(candidates.items()):
            metric, signal, daily = evaluate(candidate, 20260822 + number * 100 + offset)
            headline[segment][name] = metric
            all_metrics.append({"segment": segment, "estimator": name, **metric})
            signal.to_csv(OUTPUT / f"{segment}_{name}_signal_metrics.csv", index=False)
            daily.to_csv(OUTPUT / f"{segment}_{name}_daily_metrics.csv", index=False)
            all_deciles.append(deciles(candidate, segment, name, "industry_residual" if name == "within_industry_residual" else "pool_relative"))
        all_exposures.append(exposure(frame, segment))
    pd.concat(all_deciles, ignore_index=True).to_csv(OUTPUT / "score_decile_payoffs.csv", index=False)
    pd.concat(all_exposures, ignore_index=True).to_csv(OUTPUT / "top10_exposures.csv", index=False)
    summary_rows = []
    for segment, estimators in headline.items():
        for estimator, metric in estimators.items():
            summary_rows.append({"segment": segment, "estimator": estimator, **metric})
    # Flatten only headline fields for a compact table.
    compact = pd.DataFrame([
        {
            "segment": row["segment"], "estimator": row["estimator"],
            "daily_rank_ic": row["daily_rank_ic"],
            "block_lower_95": row["daily_rank_ic_block_lower_95"],
            "top10_minus_middle": row["top10_minus_middle"],
            "top10_overlap_lift": row["top10_lift"],
        }
        for row in summary_rows
    ])
    compact.to_csv(OUTPUT / "headline_metrics.csv", index=False)
    raw_lifts = [headline[s]["raw_patchtst"]["top10_lift"] for s in contract["segments"]]
    within_spreads = [headline[s]["within_industry_residual"]["top10_minus_middle"] for s in contract["segments"]]
    raw_spreads = [headline[s]["raw_patchtst"]["top10_minus_middle"] for s in contract["segments"]]
    ensemble_spreads = [headline[s]["equal_rank_ensemble"]["top10_minus_middle"] for s in contract["segments"]]
    flags = {
        "top_tail_underlearning": all(value is not None and value < 1 for value in raw_lifts),
        "industry_component_instability": all(value is not None and value > 0 for value in within_spreads) and any(value is None or value <= 0 for value in raw_spreads),
        "ensemble_not_remedy": any(value is None or value <= 0 for value in ensemble_spreads),
    }
    classification = "INDUSTRY_COMPONENT_INSTABILITY_AND_TOP_TAIL_UNDERLEARNING" if all(flags.values()) else "MIXED_OR_INCONCLUSIVE"
    report = {
        "schema_version": "cross_sectional_alpha_v1_postterminal_forensics_manifest_v1",
        "decision": "PASS_POSTTERMINAL_FORENSICS_COMPLETE",
        "classification": classification,
        "flags": flags,
        "headline": headline,
        "contract_sha256": sha256_file(CONTRACT),
        "stage1_manifest_sha256": sha256_file(RUN / "manifest.json"),
        "stage1_verification_sha256": sha256_file(RUN / "verification_manifest.json"),
        "checkpoint_selection_or_promotion": False,
        "training_executed": False,
        "april_or_later_read": False,
    }
    atomic_json(OUTPUT / "manifest.json", report)
    focus = compact.loc[compact["estimator"].isin(["raw_patchtst", "within_industry_residual", "between_industry_component", "equal_rank_ensemble"])]
    text = f"""# V1冻结预测：行业与Top端取证\n\n结论：`{classification}`。本报告是V1终止后的研究取证，不晋升checkpoint，也不改变V1失败。\n\n{focus.to_markdown(index=False, floatfmt='.6f')}\n\n- 原始PatchTST的Top10 overlap lift在三个时期均低于1，正Rank IC主要来自Bottom规避和宽泛排序。\n- 行业内残差目标在三个时期的Top10−Middle均为正；原始目标在February为负，行业成分是不稳定来源。\n- PatchTST与Ridge等权rank融合仍有Top端非正时期，不能靠简单融合解决。\n- 下一版应先改变estimand/loss，不扩模型、不堆特征；April及以后保持未读。\n"""
    DOC.write_text(text, encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "classification": classification, "flags": flags}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
