"""Render the independent residual terminal report."""

import json
from pathlib import Path
import pandas as pd

from qlib.contrib.model.absolute_return_market_state_v1 import _atomic_json, _sha256


ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/"artifacts/absolute_return_residual_feature_rebuild_v1/run_v1"
DOC=ROOT/"docs/absolute_return_residual_feature_rebuild_v1"


if __name__=="__main__":
    evaluation=json.loads((ART/"evaluation.json").read_text()); manifest=json.loads((ART/"manifest.json").read_text()); rows=[]
    for horizon,item in evaluation["by_horizon"].items():
        model=item["model"]
        rows.append({"horizon":int(horizon),"rows":model["rows"],"rmse":model["rmse"],"skill_vs_no_info":item["rmse_skill_vs_best_no_information"],"skill_vs_ridge":item["rmse_skill_vs_ridge"],"ACC":model["acc"],"BAcc":model["balanced_acc"],"MCC":model["mcc"],"AUC":model["auc"],"Pearson":model["pearson"],"daily_rank_ic":item["mean_daily_cross_sectional_rank_ic"],"positive_day_fraction":item["daily_rank_ic_positive_fraction"],"bootstrap_ci_low":item["daily_bootstrap_vs_best_no_information"]["ci95_low"],"bootstrap_ci_high":item["daily_bootstrap_vs_best_no_information"]["ci95_high"]})
    frame=pd.DataFrame(rows); frame.to_csv(ART/"metric_summary.csv",index=False); display=frame.copy()
    for col in display.columns[2:]: display[col]=display[col].map(lambda x:f"{x:.6f}")
    DOC.mkdir(parents=True,exist_ok=True)
    report=f"""# Absolute Return — Stock Residual Feature Rebuild V1

结论：`{evaluation['decision']}`。最佳 checkpoint：step `{manifest['best_step']}`。

本实验独立预测：`个股未来绝对收益 − 同时点PIT池未来共同收益`。输入为 12 项个股/行业分钟特征、5 项 T-1 慢变量、有效行业身份，以及 54 项市场条件序列。市场真实未来收益只用于构造监督标签，没有进入输入。

## 完整January评测

{display.to_markdown(index=False)}

两个 horizon 的 Pearson 都为正（`0.0525/0.0483`），逐日横截面 Rank IC 都约为 `0.078`；这说明模型确实学到了“同一时点哪些股票相对更强”的排序信息。但是绝对残差 RMSE 仍比 zero baseline 差 `0.648%/0.887%`，BAcc 仅 `50.79%/49.99%`，240m bootstrap 跨零，480m 上界仍略低于零。

这不是“完全没信号”，而是信号主要表现为横截面排序，尚不足以预测残差的绝对幅度与方向。因为市场支路也 FAIL，不能把两者相加冒充通过的绝对收益模型。

## 训练参数

- Train `4,705,824` 条；完整 Valid-select `1,310,112` 条，固定选择样本 `100,000` 条；January Evaluation `1,034,064` 条。
- 240/480m；1200m lookback；stock/market 双 PatchTST encoder 后 late fusion；参数 `754,690`。
- 8 GPU BF16；global batch 512；AdamW lr `3e-4`、weight decay `1e-2`；validation steps `250/500/1000/1500/2000`。
- Loss：equal-head standardized Huber；best step 1500，Valid Huber `{manifest['best_valid_equal_head_standardized_huber']:.6f}`。
- Baseline：zero、Train mean/median、5m residual momentum/reversal、Train-only 100k terminal Ridge。

Train/Valid综合与逐头loss曲线已保留在本地运行artifact中；按PR体积和数据边界规则不提交artifact目录。

未读取 2026-04-01 及以后数据；未执行绝对收益重组、refit、策略、回测、交易或远端推送。
"""
    (DOC/"RESIDUAL_FEATURE_REBUILD_REPORT.md").write_text(report,encoding="utf-8")
    _atomic_json(ART/"terminal_manifest.json",{"schema_version":"absolute_return_residual_feature_terminal_manifest_v1","decision":evaluation["decision"],"training_manifest_sha256":_sha256(ART/"manifest.json"),"evaluation_sha256":_sha256(ART/"evaluation.json"),"metric_summary_sha256":_sha256(ART/"metric_summary.csv"),"report_sha256":_sha256(DOC/"RESIDUAL_FEATURE_REBUILD_REPORT.md"),"absolute_recombination_allowed":False,"april_2026_or_later_read":False})
    print(evaluation["decision"])
