"""Verify D0 contracts and freeze the V2 overlay-provider identity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _overlay(root: Path, name: str) -> tuple[Path, dict[str, Any]]:
    path = root / f"data/absolute_return_market_residual_v1/{name}/manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("decision") != "PASS_V2_TARGET_AND_MARKET_OVERLAY":
        raise RuntimeError(f"overlay is not PASS: {name}")
    if value.get("may_read") or value.get("june_read"):
        raise RuntimeError(f"reserved boundary violated: {name}")
    for item in value["coverage"]["by_horizon"].values():
        if item["reconstruction_max_abs_error"] > 3e-8:
            raise RuntimeError("target reconstruction parity failed")
        if abs(item["alpha_cross_section_global_mean"]) > 1e-8:
            raise RuntimeError("market target is not cross-sectional mean")
    return path, value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    train_path, train = _overlay(root, "train_march_market_overlay")
    april_path, april = _overlay(root, "april_market_overlay")
    critical = {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in (
            root
            / "examples/absolute_return_direct_v1/configs/absolute_return_c1_implementation_decisions_v1.json",
            root
            / "qlib/contrib/data/absolute_return_direct_v1/minute_absolute_return_c3_labels_v1.py",
            root / "qlib/contrib/data/absolute_return_direct_v1/dataset.py",
            root / "qlib/contrib/model/patchtst_absolute_return_direct_v1.py",
            root / "qlib/contrib/model/absolute_return_direct_v1.py",
            root
            / "data/absolute_return_direct_v1/qlib_provider/_courage_strict_v1_qlib_catalog.json",
            root
            / "data/absolute_return_direct_v1/april_replay_provider/_courage_strict_v1_qlib_catalog.json",
            root / "artifacts/absolute_return_direct_v1/training/best.pt",
            root / "artifacts/absolute_return_direct_v1/training/train_scalers.json",
            root / "artifacts/absolute_return_direct_v1/training/valid_predictions.parquet",
            root
            / "artifacts/absolute_return_direct_v1/april_development_replay/april_predictions.parquet",
        )
    }
    provider = {
        "schema_version": "courage_strict_v2_two_layer_overlay_provider_v1",
        "decision": "PASS_V2_D1_INDEPENDENT_OVERLAY_PROVIDER",
        "namespace": "absolute_return_market_residual_v1",
        "stock_bins": {
            "semantics": "immutable V1 Qlib stock bins, read-only",
            "train_march_catalog_sha256": train["v1_provider_catalog_sha256"],
            "april_catalog_sha256": april["v1_provider_catalog_sha256"],
        },
        "timestamp_market_stores": {
            "train_march_manifest_sha256": _sha256(train_path),
            "april_manifest_sha256": _sha256(april_path),
            "market_target_is_not_copied_per_stock": True,
        },
        "target_semantics": {
            "raw": "V1 label_return_h from immutable stock bin",
            "market": "timestamp-level equal-weight benchmark from overlay",
            "excess": "raw - market, joined at Dataset read time",
            "reconstruction": "raw == market + excess",
        },
        "v1_critical_hash_snapshot": critical,
        "training_executed": False,
        "scaler_fit_executed": False,
        "checkpoint_selection_executed": False,
        "may_read": False,
        "june_read": False,
    }
    provider_path = root / "data/absolute_return_market_residual_v1/provider_manifest.json"
    _write_json(provider_path, provider)

    def rows(value: dict[str, Any]) -> list[str]:
        output = []
        for horizon, item in value["coverage"]["by_horizon"].items():
            output.append(
                f"| {horizon} | {item['unique_valid_timestamps']:,} | "
                f"{item['alpha_rows']:,} | "
                f"{item['reconstruction_max_abs_error']:.3g} | "
                f"{item['alpha_cross_section_global_mean']:.3g} |"
            )
        return output

    lines = [
        "# Courage Strict V2 Two-Layer — Target and Market Contract",
        "",
        "决策：`PASS_V2_D0_TARGET_AND_MARKET_CONTRACT`。本阶段未训练、未拟合 scaler、未选择 checkpoint。",
        "",
        "## V1 Label 审计",
        "",
        "- signal：V1 PIT membership、合法 signal grid 与 1-in-5 采样时刻；membership 每日刷新，使用 T-1 已知事实。",
        "- entry：signal 时刻或之后第一个完整 1 分钟 VWAP 窗口。",
        "- exit：entry 之后 H 个官方交易分钟的完整 1 分钟 VWAP 窗口；官方轴跨午休与交易日。",
        "- raw return：`exit_vwap1 / entry_vwap1 - 1`，不含成本，不解释为可成交净收益。",
        "- entry/exit 停牌、锁死、无有效 VWAP、未成熟或跨公司行动时，仅对应 horizon mask=false。",
        "- V2 raw target 直接读取冻结 V1 Label bin；没有重定义成交价格或合法性。",
        "",
        "## Market / Excess 合同",
        "",
        "- `R_m(t,h)`：同一 signal timestamp、同一 horizon 下，V1 5%–15% PIT pool 中合法 raw target 的等权均值。",
        "- benchmark minimum：至少 30 只，且不少于该时刻合法 signal pool 的 50%。",
        "- `A_i(t,h) = R_i(t,h) - R_m(t,h)`；market target 独立按 timestamp 存储，不复制进每股票 bin。",
        "- 同一 timestamp/horizon 的 market target 唯一；leave-one-out=false。",
        "- 减去同一 market 常数不改变真实横截面排序；V2 验证的是学习稳定性，不是标签 Rank 的机械变化。",
        "",
        "## Market input",
        "",
        (
            "`market_ret_1_ew / market_ret_5_ew / market_ret_20_ew / "
            "market_realized_vol_20_median / market_positive_breadth_1 / "
            "market_amount_ratio_20_median`。"
        ),
        "",
        "所有输入只聚合 feature timestamp 当时 PIT member 且 feature available 的股票；覆盖少于 30 只或 50% 时 fail-closed。",
        "",
        "## Train + March 审计",
        "",
        "| H | unique benchmark timestamps | alpha rows | max parity error | alpha mean |",
        "|---:|---:|---:|---:|---:|",
        *rows(train),
        "",
        "## April Development 审计",
        "",
        "| H | unique benchmark timestamps | alpha rows | max parity error | alpha mean |",
        "|---:|---:|---:|---:|---:|",
        *rows(april),
        "",
        "## 边界与隔离",
        "",
        f"- Train/March V1 catalog SHA：`{train['v1_provider_catalog_sha256']}`。",
        f"- April V1 catalog SHA：`{april['v1_provider_catalog_sha256']}`。",
        f"- V2 overlay provider manifest：`{provider_path.relative_to(root)}`。",
        "- 所有 source/provider calendar 均严格 `< 2026-05-01`；May 未读取，June 未读取。",
        "- V1 critical artifacts 已记录 SHA 快照；D2/D3/D4 结束后必须逐项复核不变。",
        "",
    ]
    doc = root / "docs/absolute_return_market_residual_v1/TARGET_AND_MARKET_CONTRACT.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("\n".join(lines), encoding="utf-8")
    print(provider_path)
    print(doc)


if __name__ == "__main__":
    main()
