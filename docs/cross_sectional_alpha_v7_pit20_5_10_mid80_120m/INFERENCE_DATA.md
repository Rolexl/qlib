# V7 推理数据

Canonical 根目录：`artifacts/cross_sectional_alpha_v7_pit20_5_10_mid80_120m/run_v1/training_120m/`。

| segment | 文件 | 完整 PIT 行数 |
|---|---|---:|
| January selection | `select_valid_predictions.parquet` | 610,896 |
| February Development | `february_predictions.parquet` | 524,352 |
| March Development | `march_predictions.parquet` | 658,152 |

主 score 为 `prediction = industry_prediction + residual_prediction`。人口身份来自每日 PIT20 5--10 candidate-mid80；
TopK 身份必须先在完整人口冻结，再用 `price_outcome_observed` 计算 realized metric。

逐日、逐 signal、decile 和点预测摘要使用统一命名；同人口 Ridge 位于 `run_v1/comparators/ridge/`。
`best_select_valid_predictions.parquet` 只是兼容副本。

