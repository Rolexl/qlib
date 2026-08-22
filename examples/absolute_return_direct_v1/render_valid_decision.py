"""Render the frozen March Valid decision from immutable diagnostics JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qlib.contrib.model.patchtst_absolute_return_direct_v1 import HORIZONS_V1

LABELS = {
    5: "FAIL",
    15: "WEAK",
    30: "WEAK+",
    60: "PROMISING",
    120: "PASS candidate",
    240: "PASS candidate (stability caveat)",
    480: "ranking PASS candidate",
}


def _table(rows: list[list[str]], header: list[str]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _f(value: float | None, digits: int = 6) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    diagnostics = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    if diagnostics.get("role") != "valid":
        raise RuntimeError("only frozen March Valid diagnostics may form this decision")
    lines = [
        "# Courage Strict V1 March Valid 冻结决策",
        "",
        "日期：2026-08-19（Asia/Shanghai）  ",
        "状态：`FROZEN_BEFORE_APRIL_DEVELOPMENT_REPLAY`",
        "",
        "## Frozen facts",
        "",
        "- Train：`[2025-07-01, 2026-03-02)`；Valid：`[2026-03-02, 2026-04-01)`。",
        "- Recorder：`448d548c5c0641cd95ff7000cd8c6292`；selected checkpoint：epoch 1。",
        "- Valid 七头等权标准化 Huber：`0.6272580533`。",
        "- architecture、12+5 特征、PIT、Label、train-only scaler、Huber loss、optimizer、scheduler、sampling/grid、batch、horizon weighting、seed 与 checkpoint rule 全部冻结。",
        "- May 未读取且继续 reserved；June 未读取且继续 sealed。",
        "- Bias 的定义严格为 `mean(prediction - target)`；不做 recalibration。",
        "",
        "## 原始 Valid 指标",
        "",
    ]
    rows: list[list[str]] = []
    for h in HORIZONS_V1:
        item = metrics["by_horizon"][str(h)]
        direction = item["direction"]
        rows.append(
            [
                str(h),
                str(item["rows"]),
                _f(item["rmse"], 8),
                _f(item["mae"], 8),
                _f(item["bias"], 8),
                _f(item["pearson"]),
                _f(item["rank_ic_mean"]),
                _f(item["top_bottom_spread_mean"], 8),
                _f(direction["accuracy"], 4),
                _f(direction["majority_accuracy"], 4),
                _f(direction["balanced_accuracy"], 4),
                _f(direction["mcc"]),
            ]
        )
    lines += _table(
        rows,
        [
            "H",
            "Rows",
            "RMSE",
            "MAE",
            "Bias",
            "Pearson",
            "Rank IC",
            "Top-Bottom",
            "ACC",
            "Majority",
            "BAcc",
            "MCC",
        ],
    )
    lines += [
        "",
        "ACC 是诊断项而非 checkpoint gate；March Valid 已参与 checkpoint 选择，因此这些是冻结 Development 证据，不是独立最终考试。",
        "",
        "## Daily stability 与 decile",
        "",
    ]
    rows = []
    for h in HORIZONS_V1:
        item = diagnostics["horizons"][str(h)]
        ic = item["daily_rank_ic"]
        spread = item["daily_top_bottom"]
        deciles = item["deciles"]
        rows.append(
            [
                str(h),
                _f(ic["mean"]),
                _f(ic["median"]),
                _f(ic["std_ddof1"]),
                _f(ic["icir"]),
                _f(ic["positive_ratio"], 3),
                _f(spread["mean"], 8),
                _f(spread["positive_ratio"], 3),
                _f(deciles["D10_minus_D1"], 8),
                _f(deciles["monotonicity_spearman"], 3),
                LABELS[h],
            ]
        )
    lines += _table(
        rows,
        [
            "H",
            "daily RankIC mean",
            "median",
            "std",
            "ICIR",
            "positive day",
            "daily D10-D1",
            "positive day",
            "global D10-D1",
            "decile mono",
            "March label",
        ],
    )
    for h in HORIZONS_V1:
        item = diagnostics["horizons"][str(h)]
        lines += ["", f"### H={h}", ""]
        distribution = item["prediction_distribution"]
        target = item["target_distribution"]
        lines += [
            f"Prediction mean/std/p01/p50/p99 = `{distribution['mean']:.8f}` / `{distribution['std']:.8f}` / `{distribution['p01']:.8f}` / `{distribution['p50']:.8f}` / `{distribution['p99']:.8f}`。  ",
            f"Target mean/std/p01/p50/p99 = `{target['mean']:.8f}` / `{target['std']:.8f}` / `{target['p01']:.8f}` / `{target['p50']:.8f}` / `{target['p99']:.8f}`。  ",
            f"Bias `mean(pred-target)` = `{item['bias_prediction_minus_target']:.8f}`。",
            "",
        ]
        deciles = item["deciles"]
        lines += _table(
            [
                [
                    f"D{i}",
                    f"{deciles['mean_return'][f'D{i}']:.8f}",
                    f"{deciles['median_return'][f'D{i}']:.8f}",
                ]
                for i in range(1, 11)
            ],
            [
                "Decile (low→high prediction)",
                "mean target return",
                "median target return",
            ],
        )
        lines += ["", "Weekly blocks:", ""]
        lines += _table(
            [
                [
                    row["block"],
                    str(row["rows"]),
                    _f(row["pearson_ic"]),
                    _f(row["rank_ic"]),
                    _f(row["top_bottom_spread"], 8),
                ]
                for row in item["weekly"]
            ],
            ["Week", "Rows", "Pearson", "Rank IC", "D10-D1"],
        )
        lines += ["", "Half-month blocks:", ""]
        lines += _table(
            [
                [
                    row["block"],
                    str(row["rows"]),
                    _f(row["pearson_ic"]),
                    _f(row["rank_ic"]),
                    _f(row["top_bottom_spread"], 8),
                ]
                for row in item["halves"]
            ],
            ["Half", "Rows", "Pearson", "Rank IC", "D10-D1"],
        )
    lines += [
        "",
        "## Frozen interpretation",
        "",
        "- 5m：`FAIL`。整体 D10-D1 为负、decile monotonicity 为负，说明全局 Rank IC 的正值没有转化成可用 top-side 排序。",
        "- 15m / 30m：`WEAK` / `WEAK+`。日度 Rank IC 多为正，但 D10-D1 的稳定性仍弱。",
        "- 60m：`PROMISING`，但仍有周度翻负，不能称为已通过。",
        "- 120m：`PASS candidate`。decile 单调性最强，daily Rank IC 正日占比 81%，但 D10-D1 仅 57% 正日。",
        "- 240m：`PASS candidate (stability caveat)`。平均 daily Rank IC 最高，但中旬有负周、末尾短周贡献较大。",
        "- 480m：`ranking PASS candidate`。D10-D1 与正日比例最强，但只 20 个完整 maturity 日期；它支持“排序强于绝对方向/幅度校准”的候选解释，而非交易结论。",
        "",
        "因此 March 呈现短 horizon 弱、中长 horizon 较强的结构，但核心候选都可能受市场状态集中影响，必须由 April replay 检验。",
        "",
        "## April Development replay 预注册规则",
        "",
        "April 只能使用 frozen epoch 1 checkpoint 与 frozen Train scaler，禁止训练、fit scaler、checkpoint selection、改 loss/特征/架构。数据范围严格为 `[2026-04-01, 2026-05-01)`；May/June 不读取、不生成、不探测。",
        "",
        "核心 horizon 为 120/240/480。每个均用与 March 相同的 RMSE、MAE、bias、Pearson、Rank IC、ACC、Majority、BAcc、MCC、D10-D1、日/周 IC、decile 与预测分布诊断。判定规则：",
        "",
        "- `REPLAY_PASS`：三个核心 horizon 总体维持正向 Rank IC 与 D10-D1，且正向结果并非由极少数日期、股票或行业贡献。",
        "- `REPLAY_MIXED`：部分核心 horizon 保持正向，但稳定性下降或 decile/Top-Bottom 结构不完整。",
        "- `REPLAY_FAIL`：核心中长 horizon 大面积 Rank IC 或 D10-D1 翻负，或 March 的主要结构无法复现。",
        "",
        "April 的数值绝不用于回头改变 V1；其唯一用途是检验 March 结构的跨月可复现性。",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
