# Rank 实验文档与推理数据标准

状态：`ACTIVE_FOR_ALL_V5_PLUS_FORMAL_RANK_RUNS`。

本标准统一每个正式横截面 Rank 实验的阅读入口和冻结推理数据，不移动、不复制大型 parquet，也不追溯改变历史
checkpoint、预测或 verdict。

## 每个实验必须具备的文档

| 文件 | 作用 |
|---|---|
| `README.md` | 唯一入口：身份、状态、阅读顺序和 artifact 根目录 |
| `EXPERIMENT_CONTRACT.md` | 数据、PIT、Feature、Label、模型、Loss、时间边界和选择规则 |
| `TRAINING_REPORT.md` | 实际训练参数、best step、曲线、resume 和正式训练结论 |
| `EVALUATION_REPORT.md` | January/February/March 冻结指标、基线比较和 verdict |
| `INFERENCE_DATA.md` | canonical prediction、字段语义、行数、使用约束和派生指标 |
| `TRAIN_VALID_LOSS_CURVE.png` | step 级综合 Train/固定 Valid 原始曲线 |
| `PER_HEAD_TRAIN_VALID_LOSS_CURVES.png` | 各 loss component 的 Train/Valid 原始曲线 |

补充审计、sanity、population 或设计建议可以另建文件，但不能替代以上入口。

## Canonical 推理数据

每个训练实验的 artifact 根目录为：

```text
artifacts/<experiment_id>/run_v1/training_120m/
```

权威冻结预测只有以下三份：

| segment | 文件 | 语义 |
|---|---|---|
| January checkpoint selection | `select_valid_predictions.parquet` | 完整 January signal-time PIT 人口 |
| February Development transfer | `february_predictions.parquet` | 冻结 checkpoint，无再训练 |
| March Development transfer | `march_predictions.parquet` | 冻结 checkpoint，无再训练 |

`best_select_valid_predictions.parquet` 仅是历史兼容副本，不是第四个 segment，也不作为审计入口。推理表必须先保留
完整 signal-time PIT 人口和 score 身份，再由 `price_outcome_observed` 决定哪些行可参与 realized metric；不得先删
outcome-unobservable 股票后重新计算 TopK。

## 必须保留的机器结果

- `manifest.json`：实验身份、best step、checkpoint 和 verdict；
- `loss_curve.json`：每个 validation step 的 Train/完整固定 Valid 记录；
- 三段 `*_global_daily_metrics.csv`；
- 三段 `*_global_signal_metrics.csv`；
- 三段 `*_outcome_score_decile_signal_metrics.csv`；
- 上述三份 canonical prediction parquet；
- 两张训练曲线。

同人口 Ridge、paired bootstrap、point forecast、分组暴露等按实验合同保留为扩展结果。checkpoint、完整 predictions
和原始数据不得提交到 Git；文档与机器索引只引用其 governed local path。

## Prediction 字段合同

所有实验共同保留：

- 身份：`calendar_index`、`symbol_position`、`date`、`industry_id`；
- 主 score：`prediction`；
- Label：`target`、`raw_target`、`residual_target`；
- 人口与可观测性：`signal_population_member`、`price_outcome_observed`、`execution_state`；
- 诊断条件：`minute_slot`、`turnover_t1`、`market_cap_log`。

V5/V7 的 `prediction` 是最终收益 score，并额外保留 `industry_prediction` 与 `residual_prediction`。V8A--D 的
`prediction` 是最终 Rank score，并额外保留 `rank_prediction`、`return_prediction`、
`return_prediction_scaled` 和 `target_percentile`。不同语义的列不得混作同一数值收益预测。

## 时间与评估纪律

- January 只负责选择 checkpoint；
- February/March 是已经多次用于研究决策的 Development transfer，不再称为 untouched test；
- April 及以后保持未读；
- 所有 Rank 指标遵循 [统一 Rank 评测标准](../CROSS_SECTIONAL_RANK_EVALUATION_STANDARD.md)；
- 后续实验交付前必须通过机器 surface verifier。

