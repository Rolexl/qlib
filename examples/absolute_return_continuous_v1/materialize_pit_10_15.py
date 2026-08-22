"""Materialize the accepted 10%-15% PIT candidate as a frozen subset.

This operation does not train a model and does not read April 2026 or later.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG = Path(__file__).with_name("pit_10_15_contract_v1.json")
OUTPUT = ROOT / "artifacts/absolute_return_continuous_v1/pit_10_15_v1"
DOC = ROOT / "docs/absolute_return_continuous_v1/PIT_10_15_DECISION_20260821.md"


class PitCandidateError(RuntimeError):
    """Raised when the frozen source or accepted candidate drifts."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def validate_contract(contract: dict[str, Any]) -> None:
    if contract.get("decision") != "ACCEPT_10_15_AS_ONLY_NEXT_PIT_CANDIDATE":
        raise PitCandidateError("candidate decision drift")
    semantics = contract.get("unchanged_membership_semantics", {})
    if semantics != {
        "scope": "SSE_SZSE_mainboard_only",
        "information_cutoff": "strict_T_minus_1_complete_session",
        "turnover_rolling_sessions": 60,
        "minimum_valid_observations": 50,
        "aggregation": "arithmetic_mean",
        "refresh": "daily",
    }:
        raise PitCandidateError("membership semantics drift")
    candidate = contract.get("candidate_pool", {})
    if candidate.get("turnover_mean_60_percent") != [10.0, 15.0]:
        raise PitCandidateError("candidate interval drift")
    if candidate.get("inclusive") != "both":
        raise PitCandidateError("candidate boundary drift")
    for field in (
        "hysteresis",
        "market_cap_hard_filter",
        "industry_hard_filter",
        "volatility_hard_filter",
        "amount_hard_filter",
    ):
        if candidate.get(field) is not None:
            raise PitCandidateError(f"unauthorized candidate filter: {field}")
    authority = contract.get("authority", {})
    if authority.get("candidate_membership_materialization_authorized") is not True:
        raise PitCandidateError("materialization is not authorized")
    if any(
        value
        for key, value in authority.items()
        if key != "candidate_membership_materialization_authorized"
    ):
        raise PitCandidateError("downstream authority drift")


def stability(candidate: pd.DataFrame) -> dict[str, Any]:
    daily = candidate.groupby("signal_date", sort=True).instrument.agg(
        members="size", instruments="nunique"
    )
    if not daily.members.eq(daily.instruments).all():
        raise PitCandidateError("duplicate instrument-date rows")
    dates = list(daily.index)
    sets = {
        date: set(candidate.loc[candidate.signal_date.eq(date), "instrument"])
        for date in dates
    }
    jaccards: list[float] = []
    churn: list[float] = []
    for previous_date, current_date in zip(dates[:-1], dates[1:], strict=True):
        previous, current = sets[previous_date], sets[current_date]
        union = previous | current
        jaccards.append(len(previous & current) / len(union))
        churn.append(len(previous ^ current) / len(union))
    return {
        "member_days": len(candidate),
        "union_instruments": int(candidate.instrument.nunique()),
        "trading_days": len(daily),
        "daily_members": {
            "mean": float(daily.members.mean()),
            "min": int(daily.members.min()),
            "max": int(daily.members.max()),
        },
        "jaccard_1_mean": float(np.mean(jaccards)),
        "daily_churn_mean": float(np.mean(churn)),
    }


def render(summary: dict[str, Any], contract_hash: str) -> str:
    members = summary["daily_members"]
    return f"""# `[10%,15%]` PIT 候选池决策

## 决策

下一版唯一候选池固定为严格 T-1 的60日平均换手率 `[10%,15%]`，双边包含。现有 `[5%,15%]` 历史池保持不变，只作为基准。

本决策取代此前审计报告中将 `[10%,12.5%]` 作为首选候选的建议；审计事实和历史结果不变。选择较宽的 `[10%,15%]` 是因为它在预测指标接近的情况下，日均股票数、成员稳定性和横截面覆盖更好。

## 已物化范围

- 沪深主板、严格 T-1、60个交易日算术平均、至少50个有效观测、每日更新。
- `{summary["trading_days"]}` 个交易日，`{summary["member_days"]:,}` 个成员日，并集 `{summary["union_instruments"]:,}` 只股票。
- 每日股票数均值/最小/最大：`{members["mean"]:.1f}` / `{members["min"]}` / `{members["max"]}`。
- 1日 Jaccard 均值：`{summary["jaccard_1_mean"]:.2%}`；单日 churn 均值：`{summary["daily_churn_mean"]:.2%}`。

## 冻结项

- 不启用迟滞；不加入成交额、市值、行业或波动率硬过滤。
- 不搜索其他换手率阈值。
- 一至三月证据已经用于生成该候选，不能再充当独立确认集。
- 后续对照必须保持特征、模型、Loss和训练政策一致，并报告全部7个 horizon。

## 当前边界

本次只物化 PIT 成员表。新的独立比较时间块尚未冻结，因此不授权模型训练、4月及以后读取、checkpoint选择、refit、策略、回测、交易或远端推送。

机器合同 SHA-256：`{contract_hash}`。
"""


def main() -> None:
    if OUTPUT.exists():
        raise PitCandidateError(f"candidate output already exists: {OUTPUT}")
    contract = json.loads(CONFIG.read_text(encoding="utf-8"))
    validate_contract(contract)
    source = ROOT / contract["source"]["membership"]
    if sha256(source) != contract["source"]["membership_sha256"]:
        raise PitCandidateError("source membership hash drift")
    manifest = ROOT / contract["source"]["membership_manifest"]
    if sha256(manifest) != contract["source"]["membership_manifest_sha256"]:
        raise PitCandidateError("source membership manifest hash drift")
    audit = ROOT / contract["source"]["audit_summary"]
    if sha256(audit) != contract["source"]["audit_summary_sha256"]:
        raise PitCandidateError("source audit hash drift")

    membership = pd.read_parquet(source)
    candidate = membership.loc[
        membership.turnover_mean_60_percent.between(10.0, 15.0, inclusive="both")
    ].copy()
    if (
        len(candidate) != 47_159
        or candidate.instrument.nunique() != 1_069
        or candidate.signal_date.min() != pd.Timestamp("2025-07-01")
        or candidate.signal_date.max() != pd.Timestamp("2026-03-30")
        or not candidate.strict_T_minus_1.all()
    ):
        raise PitCandidateError("candidate population drift")
    summary = stability(candidate)

    OUTPUT.mkdir(parents=True)
    membership_output = OUTPUT / "membership.parquet"
    candidate.to_parquet(membership_output, index=False, compression="zstd")
    contract_hash = sha256(CONFIG)
    report = render(summary, contract_hash)
    report_output = OUTPUT / "PIT_10_15_DECISION.md"
    report_output.write_text(report, encoding="utf-8")
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(report, encoding="utf-8")
    artifact_summary = {
        "schema_version": "courage_strict_pit_10_15_materialization_v1",
        "decision": contract["decision"],
        "contract_sha256": contract_hash,
        "source_membership_sha256": contract["source"]["membership_sha256"],
        "population": summary,
        "membership_sha256": sha256(membership_output),
        "report_sha256": sha256(report_output),
        "boundaries": {
            "april_or_later_read": False,
            "training_executed": False,
            "checkpoint_selection_executed": False,
            "refit_executed": False,
            "strategy_or_backtest_executed": False,
            "trading_executed": False,
            "remote_push_executed": False,
        },
    }
    atomic_json(OUTPUT / "_manifest.json", artifact_summary)


if __name__ == "__main__":
    main()
