# V8D 推理数据

Canonical 根目录：`artifacts/cross_sectional_alpha_v8d_lambdarank_120m/run_v1/training_120m/`。

| segment | 文件 | 完整 PIT 行数 |
|---|---|---:|
| January selection | `select_valid_predictions.parquet` | 610,896 |
| February Development | `february_predictions.parquet` | 524,352 |
| March Development | `march_predictions.parquet` | 658,152 |

`prediction`/`rank_prediction` 是 Rank score；return head 是辅助诊断。统一派生指标位于 V8 objective study artifact。

