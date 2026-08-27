# V5 统一评测入口

正式 verdict 不变：`FAIL_V5_INFRA_CLEAN_STOP_NO_MULTI_HORIZON_NO_APRIL`。

- 正式训练与 January/February/March Rank/tail 结果：[TRAINING_REPORT.md](TRAINING_REPORT.md)
- RMSE、方向、逐日、分组、漂移及 bootstrap 敏感性：[DIAGNOSTIC_CLOSURE.md](DIAGNOSTIC_CLOSURE.md)
- 人口与 future-conditioning 审计：[OUTCOME_POPULATION_AUDIT.md](OUTCOME_POPULATION_AUDIT.md)

V5 的三层结论是：raw point forecast `FAIL`、宽截面排序 `REAL_BUT_WEAK`、Top-tail selection `FAIL`。该文件只统一
入口，不重新计算指标或改变冻结结论。

