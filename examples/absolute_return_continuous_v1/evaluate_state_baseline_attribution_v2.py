"""Add an oracle common-return upper bound to the causal state-baseline test."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from examples.absolute_return_continuous_v1.evaluate_baseline_closure_v1 import (
    metric_row,
)
from examples.absolute_return_continuous_v1.evaluate_state_baseline_hypothesis_v1 import (
    EVALUATION_SPLITS,
    _bootstrap_mean_ci,
)
from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = (
    ROOT
    / "examples/absolute_return_continuous_v1/state_baseline_attribution_contract_v2.json"
)


class StateAttributionError(RuntimeError):
    """Raised when an oracle-attribution input or boundary drifts."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _resolve(contract: dict[str, Any], key: str) -> Path:
    return ROOT / contract[key]


def validate_contract() -> dict[str, Any]:
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if (
        contract.get("schema_version")
        != "courage_strict_continuous_state_baseline_attribution_contract_v2"
        or contract["scope"].get("read_before_exclusive") != "2026-04-01"
        or contract["scope"].get("oracle_is_diagnostic_only") is not True
    ):
        raise StateAttributionError("oracle attribution contract drift")
    for key, hash_key in (
        ("v1_manifest", "v1_manifest_sha256"),
        ("v1_metrics", "v1_metrics_sha256"),
        ("v1_decision", "v1_decision_sha256"),
        ("v1_causal_baselines", "v1_causal_baselines_sha256"),
        ("january_predictions", "january_predictions_sha256"),
        ("february_predictions", "february_predictions_sha256"),
        ("march_predictions", "march_predictions_sha256"),
        ("evaluator", "evaluator_sha256"),
    ):
        path = _resolve(contract, key)
        if not path.is_file() or sha256_file(path) != contract[hash_key]:
            raise StateAttributionError(f"frozen attribution input drift: {key}")
    forbidden = set(contract["authority"]) - {"read_existing_pre_april_predictions"}
    if contract["authority"].get(
        "read_existing_pre_april_predictions"
    ) is not True or any(contract["authority"][key] is not False for key in forbidden):
        raise StateAttributionError("oracle attribution authority drift")
    return contract


def _oracle_predictions(
    target: np.ndarray, raw: np.ndarray, calendar_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique, inverse = np.unique(calendar_index, return_inverse=True)
    count = np.bincount(inverse)
    target_market = np.bincount(inverse, weights=target) / count
    raw_market = np.bincount(inverse, weights=raw) / count
    alpha = raw - raw_market[inverse]
    oracle = alpha + target_market[inverse]
    common = pd.DataFrame(
        {
            "calendar_index": unique,
            "target_market": target_market,
            "raw_market": raw_market,
        }
    )
    return alpha, oracle, common


def _classification(
    oracle_summary: dict[str, dict[str, float | int | bool]],
    causal_decision: dict[str, Any],
) -> str:
    oracle_supported = all(
        bool(item["pass_oracle_attribution_gate"]) for item in oracle_summary.values()
    )
    causal_supported = (
        causal_decision["decision"] == "SUPPORT_STATE_BASELINE_HYPOTHESIS"
    )
    if oracle_supported and causal_supported:
        return "SUPPORT_CAUSAL_STATE_BASELINE_HYPOTHESIS"
    if oracle_supported:
        return "COMMON_BASELINE_ERROR_PRESENT_CAUSAL_STATE_ESTIMATOR_FAIL"
    return "COMMON_BASELINE_NOT_PRIMARY"


def run() -> Path:
    started = time.time()
    contract = validate_contract()
    output = ROOT / contract["outputs"]["artifact_root"]
    report_path = ROOT / contract["outputs"]["documentation"]
    if output.exists():
        raise StateAttributionError(f"output already exists: {output}")
    output.mkdir(parents=True)
    causal_decision = json.loads(
        _resolve(contract, "v1_decision").read_text(encoding="utf-8")
    )
    paths = {
        split: _resolve(contract, f"{split}_predictions") for split in EVALUATION_SPLITS
    }
    metric_records: list[dict[str, Any]] = []
    common_records: list[dict[str, Any]] = []
    bootstrap_records: list[dict[str, Any]] = []
    for split in EVALUATION_SPLITS:
        frame = pd.read_parquet(paths[split]).sort_values("row_index", kind="stable")
        for head, horizon in enumerate(HORIZONS_V1):
            active = frame[f"valid_{horizon}"].to_numpy(dtype=bool)
            target = frame.loc[active, f"target_{horizon}"].to_numpy(dtype=np.float64)
            raw = frame.loc[active, f"prediction_{horizon}"].to_numpy(dtype=np.float64)
            calendar_index = frame.loc[active, "calendar_index"].to_numpy(
                dtype=np.int64
            )
            alpha, oracle, common = _oracle_predictions(target, raw, calendar_index)
            for estimator, prediction in (
                ("model_raw", raw),
                ("alpha_zero_market", alpha),
                ("alpha_oracle_market", oracle),
            ):
                metric_records.append(
                    {
                        "split": split,
                        "horizon": int(horizon),
                        "estimator": estimator,
                        **metric_row(target, prediction),
                    }
                )
            common["split"] = split
            common["horizon"] = int(horizon)
            common["common_error"] = common["raw_market"] - common["target_market"]
            common_records.extend(common.to_dict("records"))
            dates = pd.to_datetime(
                frame.loc[active, "timestamp"]
                if "timestamp" in frame.columns
                else frame.loc[active, "calendar_index"]
            )
            if "timestamp" not in frame.columns:
                # Prediction files deliberately store calendar identity, not timestamps.
                # Day groups are reconstructed from the frozen V1 causal-baseline output.
                causal = pd.read_csv(_resolve(contract, "v1_causal_baselines"))
                mapping = (
                    causal.loc[
                        causal["split"].eq(split) & causal["horizon"].eq(horizon),
                        ["calendar_index", "date"],
                    ]
                    .drop_duplicates("calendar_index")
                    .set_index("calendar_index")["date"]
                )
                dates = pd.to_datetime(mapping.loc[calendar_index].to_numpy())
            daily = pd.DataFrame(
                {
                    "date": dates.strftime("%Y-%m-%d"),
                    "target": target,
                    "raw": raw,
                    "oracle": oracle,
                }
            )
            skills = []
            for _, group in daily.groupby("date", sort=True):
                raw_rmse = float(np.sqrt(np.square(group.raw - group.target).mean()))
                oracle_rmse = float(
                    np.sqrt(np.square(group.oracle - group.target).mean())
                )
                skills.append(1.0 - oracle_rmse / raw_rmse)
            mean, low, high = _bootstrap_mean_ci(
                np.asarray(skills),
                block=3,
                draws=int(contract["bootstrap"]["draws"]),
                seed=20260822 + head + EVALUATION_SPLITS.index(split) * 100,
            )
            bootstrap_records.append(
                {
                    "split": split,
                    "horizon": int(horizon),
                    "daily_oracle_skill_vs_raw_mean": mean,
                    "block_bootstrap_ci_low": low,
                    "block_bootstrap_ci_high": high,
                }
            )
    metrics = pd.DataFrame(metric_records)
    common = pd.DataFrame(common_records)
    bootstrap = pd.DataFrame(bootstrap_records)
    oracle_summary: dict[str, dict[str, float | int | bool]] = {}
    for split in EVALUATION_SPLITS:
        selected = metrics.loc[metrics["split"].eq(split)].pivot(
            index="horizon", columns="estimator", values="rmse"
        )
        skill = 1.0 - selected["alpha_oracle_market"] / selected["model_raw"]
        oracle_summary[split] = {
            "equal_head_oracle_rmse_skill_vs_raw": float(skill.mean()),
            "positive_horizons_vs_raw": int((skill > 0).sum()),
            "pass_oracle_attribution_gate": bool(
                float(skill.mean()) > 0 and int((skill > 0).sum()) >= 4
            ),
        }
    classification = _classification(oracle_summary, causal_decision)
    decision = {
        "decision": classification,
        "oracle_is_diagnostic_only": True,
        "causal_state_retraining_authorized": False,
        "oracle_periods": oracle_summary,
        "causal_v1_decision": causal_decision["decision"],
    }
    metrics.to_csv(output / "oracle_candidate_metrics.csv", index=False)
    common.to_csv(output / "common_component_by_timestamp.csv", index=False)
    bootstrap.to_csv(output / "oracle_day_block_bootstrap.csv", index=False)
    atomic_json(output / "decision.json", decision)
    lines = [
        "# Courage Strict Continuous V1 市场共同收益归因上限",
        "",
        "## 结论",
        "",
        f"- 机器判定：`{classification}`。",
        f"- 六状态因果估计器判定仍为：`{causal_decision['decision']}`。",
        "- Oracle把每个时点真实横截面平均未来收益加回模型横截面残差；它使用未来Label，只能做归因上限，不能用于训练、选模或部署。",
        "",
        "| Period | Oracle skill vs raw | Positive horizons | Gate |",
        "|:--|---:|---:|:--|",
    ]
    for split, item in oracle_summary.items():
        lines.append(
            f"| {split} | {item['equal_head_oracle_rmse_skill_vs_raw']:+.3%} | "
            f"{item['positive_horizons_vs_raw']}/7 | "
            f"{'PASS' if item['pass_oracle_attribution_gate'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## 解释",
        "",
        "- Oracle通过而因果六状态失败：共同市场收益误差确实存在，但现有状态变量和20日历史均值无法提前预测它；不能据此训练当前六状态标准化模型。",
        "- Oracle也失败：共同市场基准不是主要瓶颈，应转向个股残差本身或新增信息源。",
        "- 只有因果状态门通过，才有理由另行设计状态标准化训练合同；本实验固定不授权训练。",
        "",
        "未读取2026-04-01及以后数据；未执行训练、refit、策略、回测、交易或远端推送。",
        "",
    ]
    report = "\n".join(lines)
    (output / "STATE_BASELINE_ATTRIBUTION_V2.md").write_text(report, encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    outputs = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "_manifest.json"
    }
    atomic_json(
        output / "_manifest.json",
        {
            "schema_version": "courage_strict_continuous_state_baseline_attribution_manifest_v2",
            "decision": classification,
            "contract_sha256": sha256_file(CONTRACT_PATH),
            "runtime_seconds": time.time() - started,
            "oracle_is_diagnostic_only": True,
            "patchtst_retrained": False,
            "checkpoint_reselected_or_promoted": False,
            "april_or_later_read": False,
            "outputs": outputs,
        },
    )
    return report_path


if __name__ == "__main__":
    print(run())
