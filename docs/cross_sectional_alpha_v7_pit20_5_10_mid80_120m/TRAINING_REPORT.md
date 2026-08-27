# Cross-sectional Alpha V7 PIT20 5–10 mid80 120m

结论：`FAIL_V7_PIT_HYPOTHESIS_STOP_NO_SWEEP_NO_APRIL`；best step `1000`。

唯一主动设计变化是每日 V7 PIT membership；所有 pool-dependent Feature、Label、行业分解、pair percentile 与 Train scaler 均按新池重算。

## 冻结结果

| segment      |   Rank IC |   Top10-Middle |   Top20-Middle |   RMSE skill vs Ridge |   pred std / target std |   Top10 winner lift |   Top20 winner lift |
|:-------------|----------:|---------------:|---------------:|----------------------:|------------------------:|--------------------:|--------------------:|
| select_valid |  0.046347 |       0.000060 |       0.000007 |             -0.003026 |                0.015143 |            0.567618 |            0.762145 |
| february     |  0.025140 |      -0.000686 |      -0.000526 |             -0.001854 |                0.019036 |            0.502899 |            0.738100 |
| march        |  0.034489 |       0.000588 |       0.000456 |             -0.000928 |                0.015364 |            0.505516 |            0.747319 |

V7 与 Ridge 是同人口模型增量比较；V7 与 V5 只能解释为不同 universe 的整套系统比较。April 及以后未读取；未执行多 horizon、refit、策略、回测、交易或远端推送。

![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)

![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
