"""Aggregate the three paired market variants into one terminal report."""

import json
from pathlib import Path
import pandas as pd

from qlib.contrib.model.absolute_return_market_state_v1 import _atomic_json, _sha256


ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/absolute_return_market_feature_rebuild_v1"
DOC = ROOT / "docs/absolute_return_market_feature_rebuild_v1"
VARIANTS = ("control31", "etf46", "enhanced54")


def pct(value): return f"{100 * value:+.3f}%"


if __name__ == "__main__":
    rows=[]; evaluations={}
    for variant in VARIANTS:
        evaluation=json.loads((ART/variant/"evaluation.json").read_text()); evaluations[variant]=evaluation
        for horizon,item in evaluation["by_horizon"].items():
            raw=item["raw_return_model"]; cal=item["calibrated_return_model"]; prob=item["probability_head"]
            rows.append({"variant":variant,"channels":{"control31":31,"etf46":46,"enhanced54":54}[variant],"horizon":int(horizon),"best_step":json.loads((ART/variant/"manifest.json").read_text())["best_step"],"raw_rmse_skill":item["raw_rmse_skill_vs_best_no_information"],"raw_pearson":raw["pearson"],"raw_bacc":raw["balanced_acc"],"raw_auc":raw["auc"],"calibrated_rmse_skill":item["calibrated_rmse_skill_vs_best_no_information"],"probability_bacc":prob["balanced_acc"],"probability_auc":prob["auc"],"bootstrap_ci_low":item["daily_bootstrap_calibrated_vs_best_no_information"]["ci95_low"]})
    frame=pd.DataFrame(rows); ART.mkdir(parents=True,exist_ok=True); frame.to_csv(ART/"comparison.csv",index=False)
    decision="FAIL_MARKET_FEATURE_REBUILD_GATE"
    summary={"schema_version":"absolute_return_market_feature_rebuild_summary_v1","decision":decision,"variants":VARIANTS,"comparison":rows,"interpretation":"ETF-only did not improve the paired control; ETF+industry improved 240m raw ordering but failed 480m RMSE and cross-period calibration.","stock_residual_branch_allowed_independently":True,"absolute_recombination_allowed":False,"april_2026_or_later_read":False}
    _atomic_json(ART/"summary.json",summary)
    DOC.mkdir(parents=True,exist_ok=True)
    display=frame.copy()
    for col in ("raw_rmse_skill","raw_pearson","raw_bacc","raw_auc","calibrated_rmse_skill","probability_bacc","probability_auc"): display[col]=display[col].map(lambda x:f"{x:.4f}")
    report=f"""# Absolute Return — Market Feature Rebuild V1

结论：`{decision}`。

这是同一 target、同一时间切分、同一 seed、同一 PatchTST 容量和同一优化器下的配对实验。`control31` 保留原 31 项市场输入；`etf46` 增加 510050/510300/510500 的 15 项简单分钟原语；`enhanced54` 再增加 8 项按有效行业去重后的行业状态中位数/IQR。

## January结果

{display.to_markdown(index=False)}

增强输入只在 240m raw 层面出现小幅改善：Pearson `0.1694`、BAcc `55.18%`、RMSE skill `+0.246%`。但 480m raw RMSE skill 为 `-4.726%`；December 拟合的校准斜率在两头都退化为 0，calibrated skill 为 `-2.771%/-3.978%`。ETF-only 两头 raw skill 均为负。

因此“市场模型失败”的准确含义仍是：输入里存在局部排序/状态信息，但没有形成跨状态稳定的未来共同收益连续值映射。市场支路不准进入绝对收益重组；个股残差支路可作为独立诊断继续。

## 固定参数

- Train `2025-07-01—2025-11-03`；Valid-select `2025-11-03—2025-12-01`；Calibration `2025-12-01—2026-01-05`；Evaluation `2026-01-05—2026-02-02`。
- 240/480m；1200m lookback；patch 30/stride 15；d_model 32；1 layer；2 heads；FFN 64；dropout 0.1。
- 8 GPU BF16；global batch 512；AdamW lr `3e-4`、weight decay `1e-2`；steps `5/10/15/30/60/120`。
- Loss：equal-head standardized Huber + `0.1 × BCE`；checkpoint 只按固定 Valid-select return Huber。

## 产物

- Machine comparison: `artifacts/absolute_return_market_feature_rebuild_v1/comparison.csv`
- Overlay manifest SHA-256: `{_sha256(ROOT/'data/absolute_return_market_feature_rebuild_v1/market_overlay/manifest.json')}`
- Contract SHA-256: `{_sha256(ROOT/'examples/absolute_return_market_feature_rebuild_v1/contract_v1.json')}`

未读取 2026-04-01 及以后数据；未执行 refit、策略、回测、交易或远端推送。
"""
    (DOC/"MARKET_FEATURE_REBUILD_REPORT.md").write_text(report,encoding="utf-8")
    _atomic_json(ART/"terminal_manifest.json",{"schema_version":"absolute_return_market_feature_rebuild_terminal_manifest_v1","decision":decision,"summary_sha256":_sha256(ART/"summary.json"),"comparison_sha256":_sha256(ART/"comparison.csv"),"report_sha256":_sha256(DOC/"MARKET_FEATURE_REBUILD_REPORT.md"),"variant_manifests":{v:_sha256(ART/v/"manifest.json") for v in VARIANTS},"absolute_recombination_allowed":False,"april_2026_or_later_read":False})
    print(decision)
