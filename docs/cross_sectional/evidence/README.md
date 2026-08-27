# 横截面 Rank 原始诊断证据

本目录提交 V5、V7、V8A—V8D 及 V8 统一评测的轻量原始诊断，用于让代码审阅者从报告结论追溯到逐 step、逐日、逐 signal、分组和 sanity 数据。

## 范围

| 目录 | 内容 |
|---|---|
| `v5/` | infrastructure-clean 训练曲线、训练/验证指标、Ridge、population audit、诊断闭环、sanity 与基础设施 manifest |
| `v7/` | PIT20 5%—10% candidate-mid80 的 population audit、训练曲线、Ridge、逐日/逐 signal 指标和配对 bootstrap |
| `v8a/`—`v8d/` | 四种冻结 Objective 的训练日志、逐 step loss、逐日/逐 signal 指标、tail 指标和配对 bootstrap |
| `v8_objective_study/` | 跨 Objective 标准评测、baseline、RMSE skill、Rank/方向指标、分组指标、bootstrap 和 selector audit |

这些文件从正式运行目录按字节复制，没有重算、改写或事后补值。各实验 `manifest.json`、`verification_manifest.json` 和报告中的 SHA 身份仍是权威 provenance。

## 明确排除

- V9 及其 Ridge gate、Feature/sequence 和任何后续结果；
- 原始行情数据、生成的 Qlib bin 和 population outcome；
- checkpoint、optimizer state 与 resume 权重；
- 逐股票冻结 prediction Parquet；
- 重复且体积较大的 within-industry cell 明细；
- April 及以后任何数据或结果。

排除项不影响复核已发布的训练曲线、baseline、每日稳定性、分组诊断、sanity 或 V8 标准评测。需要逐股票重放时，应使用本地受治理 artifact，并核对相应 manifest，不能从 Git 中推断或重建 prediction。

## 推荐阅读顺序

1. `v5/sanity/manifest.json`
2. `v5/training_120m/loss_curve.json`
3. `v5/diagnostic_closure/`
4. `v7/population_audit/` 与 `v7/training_120m/`
5. `v8a/`—`v8d/` 的 `loss_curve.json` 和 `manifest.json`
6. `v8_objective_study/standard_rank_evaluation_v1/evaluation_summary.json`
7. `v8_objective_study/standard_rank_evaluation_v1/return_baseline_metrics.csv`
8. `v8_objective_study/standard_rank_evaluation_v1/daily_metrics.csv` 与 `grouped_metrics.csv`
