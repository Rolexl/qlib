"""Freeze V1/V2 March-April comparison and verify all no-read/isolation gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    v1_march_diagnostics = json.loads(
        (
            root / "artifacts/absolute_return_direct_v1/march_valid_frozen_diagnostics.json"
        ).read_text()
    )["horizons"]
    v1_april_diagnostics = json.loads(
        (
            root
            / "artifacts/absolute_return_direct_v1/april_development_replay/april_frozen_diagnostics.json"
        ).read_text()
    )["horizons"]
    v2_march_all = json.loads(
        (root / "artifacts/absolute_return_market_residual_v1/march/metrics.json").read_text()
    )
    v2_april_all = json.loads(
        (root / "artifacts/absolute_return_market_residual_v1/april/metrics.json").read_text()
    )
    for value in (v2_march_all, v2_april_all):
        if value.get("may_read") or value.get("june_read"):
            raise RuntimeError("reserved data boundary violated")
    provider = json.loads(
        (root / "data/absolute_return_market_residual_v1/provider_manifest.json").read_text()
    )
    drift = []
    for relative, expected in provider["v1_critical_hash_snapshot"].items():
        observed = _sha256(root / relative)
        if observed != expected:
            drift.append({"path": relative, "expected": expected, "observed": observed})
    if drift:
        raise RuntimeError(f"V1 critical artifact drift: {drift}")
    v2_march = v2_march_all["stock"]
    v2_april = v2_april_all["stock"]
    v2_april_market = v2_april_all["market"]
    core = (120, 240, 480)
    lines = [
        "# Courage Strict V2 Two-Layer — V1/V2 March-April Comparison",
        "",
        f"最终 replay outcome：`{v2_april_all['outcome']}`。",
        "",
        "## March → April 核心结果",
        "",
        "| H | V1 March daily Rank IC | V1 April daily Rank IC | V2 March daily Excess Rank IC | V2 April daily Excess Rank IC | V1 April D10-D1 | V2 April Excess D10-D1 | V2 April Market Pearson |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for horizon in core:
        key = str(horizon)
        v1m = v1_march_diagnostics[key]["daily_rank_ic"]["mean"]
        v1a = v1_april_diagnostics[key]["daily_rank_ic"]["mean"]
        v2m = v2_march[key]["cross_sectional"]["daily_rank_ic_mean"]
        v2a = v2_april[key]["cross_sectional"]["daily_rank_ic_mean"]
        v1_spread = v1_april_diagnostics[key]["deciles"]["D10_minus_D1"]
        v2_spread = v2_april[key]["cross_sectional"]["alpha_d10_minus_d1"]
        market_pearson = v2_april_market[key]["pearson"]
        lines.append(
            f"| {horizon} | {v1m:.6f} | {v1a:.6f} | {v2m:.6f} | {v2a:.6f} | "
            f"{v1_spread:.8f} | {v2_spread:.8f} | {market_pearson:.6f} |"
        )
    market_positive = [v2_april_market[str(h)]["pearson"] > 0 for h in core]
    march_alpha_positive = [
        v2_march[str(h)]["cross_sectional"]["daily_rank_ic_mean"] > 0
        and v2_march[str(h)]["cross_sectional"]["alpha_d10_minus_d1"] > 0
        for h in core
    ]
    april_alpha_positive = [
        v2_april[str(h)]["cross_sectional"]["daily_rank_ic_mean"] > 0
        and v2_april[str(h)]["cross_sectional"]["alpha_d10_minus_d1"] > 0
        for h in core
    ]
    v1_flips = sum(
        v1_march_diagnostics[str(h)]["daily_rank_ic"]["mean"] > 0
        and v1_april_diagnostics[str(h)]["daily_rank_ic"]["mean"] < 0
        for h in core
    )
    v2_flips = sum(
        v2_march[str(h)]["cross_sectional"]["daily_rank_ic_mean"] > 0
        and v2_april[str(h)]["cross_sectional"]["daily_rank_ic_mean"] < 0
        for h in core
    )
    market_pearsons = ", ".join(
        f"{v2_april_market[str(h)]['pearson']:.6f}" for h in core
    )
    if all(market_positive) and not all(april_alpha_positive):
        mixture_answer = (
            "April 的共同市场分量仍可预测，但 excess 排序没有全面保持；这支持“pooled 正相关可由 common component 提供”的解释，"
            "却不足以把 V1 的横截面反转完全归因于任务混合。"
        )
    elif all(market_positive) and all(april_alpha_positive):
        mixture_answer = "April 的 market 与 excess 两层均保持正能力，结果支持 V1 将共同方向和选股分量混在一个 raw head 中是主要不稳定来源。"
    else:
        mixture_answer = "Market Head 在 April 未形成三个核心 horizon 一致的正证据，因此不能用 common component 解释 V1 的 pooled/cross-sectional 分歧。"
    lines += [
        "",
        "## 五个研究问题",
        "",
        (
            "1. **V1 信息中有多少属于 market/common component？** 本实验不能从 V1 单一 raw head 唯一识别一个因果百分比；可识别的证据是 V2 April Market Head 在核心 horizon 的独立 timestamp-level 表现。"
            f"三个 Pearson 依次为 {market_pearsons}。"
        ),
        (
            "2. **March 是否仍有 stock-level alpha？** "
            f"核心 horizon 同时满足 daily excess Rank IC>0 且 D10-D1>0 的数量为 {sum(march_alpha_positive)}/3。"
        ),
        (
            "3. **Excess alpha 是否泛化到 April？** "
            f"核心 horizon 同时满足两项正向条件的数量为 {sum(april_alpha_positive)}/3；预注册终局为 `{v2_april_all['outcome']}`。"
        ),
        f"4. **positive pooled + negative cross-section 是否由混合导致？** {mixture_answer}",
        (
            "5. **March 正 → April 负是否减少？** "
            f"V1 核心 daily Rank IC 翻负 {v1_flips}/3，V2 excess 翻负 {v2_flips}/3。"
        ),
        "",
        "横截面减去同一 market return 不改变真实标签排序；改善或退化来自 V2 学到的 score，而非指标换名。",
        "April 冻结 V1 合法 Label 人口仅覆盖每日 24 个上午采样时刻；V1/V2 使用完全相同人口，结论不能外推到下午。",
        "V1 critical artifact SHA 全部复核不变；May 未读取，June 未读取。",
        "",
    ]
    report = "\n".join(lines)
    path = root / "docs/absolute_return_market_residual_v1/V1_V2_COMPARISON.md"
    path.write_text(report, encoding="utf-8")
    terminal = {
        "schema_version": "courage_strict_v2_two_layer_terminal_v1",
        "decision": v2_april_all["outcome"],
        "d0": "PASS_V2_D0_TARGET_AND_MARKET_CONTRACT",
        "d1": "PASS_V2_D1_INDEPENDENT_OVERLAY_PROVIDER",
        "d2": "PASS_V2_D2_FORMAL_TRAINING",
        "d3": "PASS_V2_D3_MARCH_DIAGNOSTICS",
        "d4": v2_april_all["outcome"],
        "v1_critical_artifacts_unchanged": True,
        "may_read": False,
        "june_read": False,
    }
    artifact = root / "artifacts/absolute_return_market_residual_v1/terminal_manifest.json"
    artifact.write_text(
        json.dumps(terminal, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(path)
    print(artifact)


if __name__ == "__main__":
    main()
