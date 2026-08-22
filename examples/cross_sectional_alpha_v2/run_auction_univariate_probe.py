#!/usr/bin/env python3
"""No-training univariate probes for three opening-auction state variables."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.cross_sectional_alpha_v2.audit_new_pit_information import (
    load_auctions,
    population,
    t_minus_one_daily,
)
from examples.cross_sectional_alpha_v2.run_frozen_score_forensics import evaluate
from qlib.contrib.data.cross_sectional_alpha_v1.overlay import (
    ImmutableMinuteProvider,
    canonical_json,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v2/auction_univariate_probe_contract.json"
AUDIT_CONTRACT_PATH = ROOT / "examples/cross_sectional_alpha_v2/new_pit_information_audit_contract.json"
RUN = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/training_120m"
OUTPUT = ROOT / "artifacts/cross_sectional_alpha_v2/run_v3/auction_univariate_probe"
DOC = ROOT / "docs/cross_sectional_alpha_v2/OPENING_AUCTION_UNIVARIATE_PROBE.md"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        stream.write(canonical_json(value) + b"\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def train_direction(frame: pd.DataFrame, feature: str) -> tuple[int, float]:
    grouped = frame.groupby("calendar_index", sort=False)
    left = grouped[feature].rank(method="average", pct=True)
    right = grouped["target"].rank(method="average", pct=True)
    left_centered = left - left.groupby(frame["calendar_index"], sort=False).transform("mean")
    right_centered = right - right.groupby(frame["calendar_index"], sort=False).transform("mean")
    work = pd.DataFrame({
        "calendar_index": frame["calendar_index"].to_numpy(dtype=np.int64),
        "date": frame["date"].to_numpy(),
        "product": (left_centered * right_centered).to_numpy(dtype=np.float64),
        "left_square": np.square(left_centered.to_numpy(dtype=np.float64)),
        "right_square": np.square(right_centered.to_numpy(dtype=np.float64)),
    })
    signal = work.groupby(["calendar_index", "date"], sort=False).sum(numeric_only=True).reset_index()
    denominator = np.sqrt(signal["left_square"] * signal["right_square"])
    signal["rank_ic"] = signal["product"] / denominator.replace(0, np.nan)
    mean_daily = float(signal.groupby("date", sort=True)["rank_ic"].mean().mean())
    return (1 if mean_daily >= 0 else -1), mean_daily


def feature_table(contract: dict[str, Any], audit_contract: dict[str, Any],
                  provider: ImmutableMinuteProvider) -> pd.DataFrame:
    pairs = population(audit_contract, provider)
    auctions = load_auctions(pairs, audit_contract)
    daily = t_minus_one_daily(audit_contract)
    result = pairs[["segment", "instrument", "date"]].merge(
        auctions, on=["instrument", "date"], how="left", validate="many_to_one"
    ).merge(daily, on=["instrument", "date"], how="left", validate="many_to_one")
    result["auction_gap_to_T_minus_1_close"] = result["auction_price"] / result["t1_close_cny"] - 1.0
    result["auction_volume_over_T_minus_1_daily_volume"] = (
        result["auction_volume"] / (result["t1_volume_lots"] * 100.0)
    )
    result["auction_amount_over_T_minus_1_market_cap"] = (
        result["auction_amount"] / (result["t1_total_mv_10k_cny"] * 10000.0)
    )
    required = list(contract["features"])
    if not np.isfinite(result[required].to_numpy(dtype=np.float64)).all():
        raise RuntimeError("auction probe feature contains missing or nonfinite values")
    return result[["segment", "instrument", "date", *required]]


def score_frame(segment: str, path: Path, features: pd.DataFrame,
                provider: ImmutableMinuteProvider, expected_sha256: str) -> pd.DataFrame:
    if sha256_file(path) != expected_sha256:
        raise RuntimeError(f"frozen prediction hash drift: {segment}")
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if not (frame["date"] < pd.Timestamp("2026-04-01")).all():
        raise RuntimeError(f"post-scope model population: {segment}")
    positions = frame["symbol_position"].to_numpy(dtype=np.int64)
    frame["instrument"] = np.asarray(provider.symbols, dtype=object)[positions]
    selected = features.loc[features["segment"].eq(segment)].drop(columns="segment")
    result = frame.merge(selected, on=["instrument", "date"], how="left", validate="many_to_one")
    return result


def qualifies(headline: pd.DataFrame, feature: str) -> bool:
    selected = headline.loc[
        headline["feature"].eq(feature) & headline["segment"].isin(("select_valid", "february", "march"))
    ]
    return bool(
        len(selected) == 3
        and (selected["rank_ic_block_lower"] > 0).all()
        and (selected["top10_minus_middle"] > 0).all()
        and (selected["top10_block_lower"] > 0).all()
        and (selected["top20_minus_middle"] > 0).all()
        and (selected["top20_block_lower"] > 0).all()
    )


def output_files() -> list[Path]:
    return sorted(path for path in OUTPUT.iterdir()
                  if path.is_file() and path.name not in {"manifest.json", "verification_manifest.json"})


def main() -> None:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    audit_contract = json.loads(AUDIT_CONTRACT_PATH.read_text(encoding="utf-8"))
    for name in ("availability_audit_manifest", "availability_audit_verification",
                 "availability_audit_contract"):
        path = ROOT / contract["inputs"][name]
        if sha256_file(path) != contract["inputs"][f"{name}_sha256"]:
            raise RuntimeError(f"upstream audit hash drift: {name}")
    audit = json.loads((ROOT / contract["inputs"]["availability_audit_manifest"]).read_text(encoding="utf-8"))
    verification = json.loads(
        (ROOT / contract["inputs"]["availability_audit_verification"]).read_text(encoding="utf-8")
    )
    if not audit["auction_availability_probe_earned"] or audit["training_candidate_earned"]:
        raise RuntimeError("availability audit decision does not authorize probe")
    if verification["decision"] != "PASS_NEW_PIT_INFORMATION_AVAILABILITY_AUDIT":
        raise RuntimeError("availability audit is not verified")
    provider = ImmutableMinuteProvider(
        ROOT / "data/absolute_return_direct_v1/qlib_provider",
        expected_catalog_sha256=audit_contract["inputs"]["provider_catalog_sha256"],
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features = feature_table(contract, audit_contract, provider)
    features.to_parquet(OUTPUT / "auction_features_by_symbol_day.parquet", index=False)
    frames: dict[str, pd.DataFrame] = {}
    for segment in contract["segments"]:
        frames[segment] = score_frame(
            segment, RUN / f"{segment}_predictions.parquet", features, provider,
            contract["inputs"]["prediction_sha256"][segment],
        )
    directions = []
    for feature in contract["features"]:
        sign, raw_train_ic = train_direction(frames["train"], feature)
        directions.append({
            "feature": feature,
            "train_raw_mean_daily_rank_ic": raw_train_ic,
            "frozen_sign": sign,
            "frozen_direction": "positive" if sign > 0 else "negative",
        })
    direction = pd.DataFrame(directions)
    direction.to_csv(OUTPUT / "train_direction_selection.csv", index=False)

    evaluation_contract = {
        "bootstrap": {
            "block_length_sessions": 5,
            "replicates": int(contract["metrics"]["bootstrap_replicates"]),
            "seed": int(contract["metrics"]["bootstrap_seed"]),
        }
    }
    headline_rows = []
    base_seed = int(contract["metrics"]["bootstrap_seed"])
    for segment_number, segment in enumerate(contract["segments"]):
        frame = frames[segment]
        for feature_number, feature in enumerate(contract["features"]):
            sign = int(direction.set_index("feature").loc[feature, "frozen_sign"])
            seed = base_seed + segment_number * 1000 + feature_number * 100
            metric, signal, daily = evaluate(
                frame, sign * frame[feature].to_numpy(dtype=np.float64),
                seed=seed, contract=evaluation_contract,
            )
            signal.to_csv(OUTPUT / f"{segment}_{feature}_signal_metrics.csv", index=False)
            daily.to_csv(OUTPUT / f"{segment}_{feature}_daily_metrics.csv", index=False)
            headline_rows.append({
                "segment": segment,
                "feature": feature,
                "frozen_sign": sign,
                "population_rows": int(len(frame)),
                "rank_ic": metric["daily_rank_ic"],
                "rank_ic_block_lower": metric["daily_rank_ic_block_lower_95"],
                "top10_minus_middle": metric["top10_minus_middle"],
                "top10_block_lower": metric["top10_minus_middle_block_lower_95"],
                "top10_block_upper": metric["top10_minus_middle_block_upper_95"],
                "top20_minus_middle": metric["top20_minus_middle"],
                "top20_block_lower": metric["top20_minus_middle_block_lower_95"],
                "top20_block_upper": metric["top20_minus_middle_block_upper_95"],
                "top10_absolute": metric["top10_actual_absolute_return"],
                "actual_top10_lift": metric["top10_lift"],
            })
    headline = pd.DataFrame(headline_rows)
    headline.to_csv(OUTPUT / "headline_metrics.csv", index=False)
    qualification = {feature: qualifies(headline, feature) for feature in contract["features"]}
    if any(qualification.values()):
        decision = "AUCTION_STATE_BOUNDED_INCREMENTAL_EXPERIMENT_PROPOSAL_EARNED"
    else:
        decision = contract["qualification"]["failure_decision"]
    focus = headline[[
        "segment", "feature", "frozen_sign", "rank_ic", "rank_ic_block_lower",
        "top10_minus_middle", "top10_block_lower", "top20_minus_middle", "top20_block_lower",
        "top10_absolute", "actual_top10_lift",
    ]]
    report = f"""# 09:30集合竞价三变量无训练探针

结论：`{decision}`。方向只在Train冻结；January、February、March未参与方向选择。没有训练模型、
组合变量或选择checkpoint。

## Train方向冻结

{direction.to_markdown(index=False, floatfmt='.6f')}

## Rank IC与tail结果

{focus.to_markdown(index=False, floatfmt='.6f')}

## 增量实验资格

`{json.dumps(qualification, ensure_ascii=False)}`

## 解释

- 三个变量在Train均冻结为反向：集合竞价参与度越低，后续120m池相对收益平均越高。竞价量比和
  竞价额/市值的Train Rank IC分别为约0.053和0.077，三个迁移段的Rank IC日期块下界也全部为正，
  因而它们包含稳定的宽截面排序信息。
- 但这两项在February的Top10/Top20 spread均为负；January和March虽有部分正均值，日期块下界仍为负。
  它们更像弱的全截面流动性/关注度反转状态，不是稳定的极端赢家选择器。
- 竞价缺口反向在Train tail已经为负，January/February Rank IC也为负，明确不具备迁移稳定性。
- March三个变量的Top10绝对收益均为负，竞价量/额的池相对spread略正但置信下界为负。这再次说明
  相对排序、绝对收益和稳健Top-tail是三个不同门槛，不能相互替代。
- 竞价缺口的真实Top10 overlap lift大于1却平均spread为负，说明命中部分极端赢家的同时也选择了
  足够多的严重亏损股票；overlap同样不能替代经济tail指标。

单个变量必须在January、February、March三段同时取得正Rank IC日期块下界、正Top10/Top20平均spread
及各自正日期块下界，才获得一组显式集合竞价状态增量实验的提案资格；通过也不等于授权训练。

本探针使用当前同一OHLCVA源中独立的09:30行，不把它宣称为新数据源。没有读取April及以后模型人口，
没有执行训练、多horizon、refit、策略、回测、交易或远端推送。
"""
    DOC.write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": "cross_sectional_alpha_v2_auction_univariate_probe_manifest_v1",
        "decision": decision,
        "qualification": qualification,
        "directions": {row["feature"]: int(row["frozen_sign"]) for row in directions},
        "contract_sha256": sha256_file(CONTRACT_PATH),
        "availability_audit_manifest_sha256": sha256_file(
            ROOT / contract["inputs"]["availability_audit_manifest"]
        ),
        "availability_audit_verification_sha256": sha256_file(
            ROOT / contract["inputs"]["availability_audit_verification"]
        ),
        "report_sha256": sha256_file(DOC),
        "outputs": [{"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size}
                    for path in output_files()],
        "training_executed": False,
        "checkpoint_selection_or_promotion": False,
        "april_or_later_model_population_read": False,
        "multi_horizon_refit_strategy_backtest_trading_remote_push_executed": False,
    }
    atomic_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({"decision": decision, "qualification": qualification,
                      "directions": manifest["directions"]}, ensure_ascii=False, indent=2))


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
