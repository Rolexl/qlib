# V5 推理数据

Canonical 根目录：`artifacts/cross_sectional_alpha_v5_infra_clean_120m/run_v1/training_120m/`。

| segment | 文件 | 完整 PIT 行数 |
|---|---|---:|
| January selection | `select_valid_predictions.parquet` | 1,007,304 |
| February Development | `february_predictions.parquet` | 707,328 |
| March Development | `march_predictions.parquet` | 1,226,880 |

主 score 为 `prediction = industry_prediction + residual_prediction`。`target` 是 120m pool-relative VWAP1 outcome；
只有 `price_outcome_observed=true` 的行参与 realized metric，但所有行先参与完整 PIT score 排名。

对应逐日、逐 signal 和 decile 文件分别为 `{segment}_global_daily_metrics.csv`、
`{segment}_global_signal_metrics.csv` 和 `{segment}_outcome_score_decile_signal_metrics.csv`。
`best_select_valid_predictions.parquet` 只是兼容副本，不是独立推理时段。

