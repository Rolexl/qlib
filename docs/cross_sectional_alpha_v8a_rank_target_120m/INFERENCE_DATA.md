# V8A 推理数据

Canonical 根目录：`artifacts/cross_sectional_alpha_v8a_rank_target_120m/run_v1/training_120m/`。

| segment | 文件 | 完整 PIT 行数 |
|---|---|---:|
| January selection | `select_valid_predictions.parquet` | 610,896 |
| February Development | `february_predictions.parquet` | 524,352 |
| March Development | `march_predictions.parquet` | 658,152 |

`prediction`/`rank_prediction` 是 Rank score；`return_prediction` 与 `return_prediction_scaled` 是辅助 return head，
不能把 Rank score 当成收益数值。统一评测派生数据位于
`artifacts/cross_sectional_alpha_v8_objective_study/standard_rank_evaluation_v1/`。

