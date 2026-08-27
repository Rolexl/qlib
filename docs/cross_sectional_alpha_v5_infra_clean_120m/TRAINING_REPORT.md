# Cross-sectional Alpha V5 infrastructure-clean 120m

结论：`FAIL_V5_INFRA_CLEAN_STOP_NO_MULTI_HORIZON_NO_APRIL`；best supervised update step `2000`。

V5使用完整signal-time PIT人口打分，point/pair loss仅在可观测price outcome上计算；checkpoint仅由完整January的Top20−Middle主指标选择。

## 冻结checkpoint结果

| segment      |   daily_rank_ic |   rank_ic_block_lower_95 |   top10_minus_middle |   top20_minus_middle |   top20_coverage |
|:-------------|----------------:|-------------------------:|---------------------:|---------------------:|-----------------:|
| select_valid |        0.060708 |                 0.029090 |             0.000414 |             0.000311 |         0.936159 |
| february     |        0.045459 |                 0.044003 |            -0.001588 |            -0.001140 |         0.923881 |
| march        |        0.069399 |                 0.030741 |             0.000622 |             0.000537 |         0.929814 |

April及以后未读取；未执行multi-horizon、refit、策略、回测、交易或远端推送。

![Train/Valid](TRAIN_VALID_LOSS_CURVE.png)

![Components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
