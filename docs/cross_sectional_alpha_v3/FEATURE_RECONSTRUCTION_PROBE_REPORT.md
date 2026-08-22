# 横截面 Alpha 最后一轮 OHLCVA Feature Reconstruction Probe

结论：`STOP_OHLCVA_FEATURE_ENGINEERING_WAIT_FOR_GENUINELY_NEW_STOCK_LEVEL_PIT_INFORMATION`。本实验只使用冻结 V2 预测与 2026-04-01 以前的既有 PIT 数据，没有训练、选择
checkpoint、搜索阈值/权重或读取 April 及以后人口。

## 八项特征的 Train 方向冻结

| feature                                   |   train_raw_daily_rank_ic |   frozen_sign | frozen_direction   |
|:------------------------------------------|--------------------------:|--------------:|:-------------------|
| stock_minus_industry_return_20            |                 -0.021385 |            -1 | negative           |
| stock_minus_pool_return_60                |                 -0.026964 |            -1 | negative           |
| amount_20_industry_percentile             |                 -0.065524 |            -1 | negative           |
| same_minute_t1_abnormal_amount            |                 -0.043314 |            -1 | negative           |
| signed_trend_consistency_20               |                 -0.012236 |            -1 | negative           |
| upside_downside_realized_vol_log_ratio_20 |                 -0.019970 |            -1 | negative           |
| price_impact_proxy_20                     |                 -0.029851 |            -1 | negative           |
| jump_concentration_20                     |                 -0.026068 |            -1 | negative           |

## 三个特征族的 V2 条件增量

下表 Rank IC 是将特征族分数在每个 signal time 内对冻结 V2 score rank 残差化后的结果。

| segment      | candidate                |   rank_ic |   rank_ic_block_lower |
|:-------------|:-------------------------|----------:|----------------------:|
| select_valid | relative_position_family |  0.042303 |              0.035362 |
| select_valid | path_shape_family        |  0.025107 |              0.016734 |
| select_valid | anomaly_impact_family    |  0.015753 |              0.010036 |
| february     | relative_position_family |  0.040894 |              0.021949 |
| february     | path_shape_family        |  0.031906 |              0.016398 |
| february     | anomaly_impact_family    |  0.029804 |              0.024054 |
| march        | relative_position_family |  0.025519 |              0.008665 |
| march        | path_shape_family        |  0.013353 |             -0.001394 |
| march        | anomaly_impact_family    |  0.006024 |             -0.001402 |

高分区条件选择固定为：V2 Top20 内重排 Top10，V2 Top40 内重排 Top20。

| segment      | candidate                |   conditional_top10_minus_middle |   conditional_top10_minus_middle_block_lower |   conditional_minus_original_top10 |   conditional_top20_minus_middle |   conditional_top20_minus_middle_block_lower |   conditional_minus_original_top20 |   conditional_top10_actual_lift |
|:-------------|:-------------------------|---------------------------------:|---------------------------------------------:|-----------------------------------:|---------------------------------:|---------------------------------------------:|-----------------------------------:|--------------------------------:|
| select_valid | relative_position_family |                         0.000424 |                                    -0.000248 |                          -0.000010 |                         0.000282 |                                    -0.000194 |                          -0.000045 |                        0.373790 |
| select_valid | path_shape_family        |                         0.000374 |                                    -0.000277 |                          -0.000060 |                         0.000201 |                                    -0.000188 |                          -0.000127 |                        0.381202 |
| select_valid | anomaly_impact_family    |                         0.000357 |                                    -0.000260 |                          -0.000077 |                         0.000183 |                                    -0.000264 |                          -0.000144 |                        0.384841 |
| february     | relative_position_family |                         0.000140 |                                    -0.000659 |                           0.000358 |                         0.000170 |                                    -0.000461 |                           0.000242 |                        0.343352 |
| february     | path_shape_family        |                         0.000024 |                                    -0.000736 |                           0.000242 |                         0.000093 |                                    -0.000518 |                           0.000165 |                        0.339752 |
| february     | anomaly_impact_family    |                         0.000005 |                                    -0.000728 |                           0.000223 |                         0.000075 |                                    -0.000522 |                           0.000147 |                        0.315128 |
| march        | relative_position_family |                         0.000972 |                                     0.000203 |                           0.000056 |                         0.000839 |                                     0.000199 |                          -0.000036 |                        0.318462 |
| march        | path_shape_family        |                         0.000929 |                                     0.000180 |                           0.000012 |                         0.000754 |                                     0.000139 |                          -0.000120 |                        0.331055 |
| march        | anomaly_impact_family    |                         0.000783 |                                     0.000082 |                          -0.000134 |                         0.000622 |                                     0.000050 |                          -0.000253 |                        0.313118 |

## 结果解释

- **相对位置族是唯一仍有明确增量的信息族。** 单独使用时，January/February/March Rank IC分别为
  `0.0562/0.0522/0.0419`；对V2分数残差化后仍为`0.0423/0.0409/0.0255`，三段Rank IC日期块下界均为正。
- 它确实修复了February的平均尾部：条件Top10/Top20相对原V2分别改善`+3.58/+2.42bp`，改善本身的
  日期块下界为`+1.62/+0.85bp`。但修复后的Top10/Top20相对Middle只有`+1.40/+1.70bp`，其日期块
  下界仍为`-6.59/-4.61bp`，所以仍不能称为稳定正tail。
- January的相对位置条件筛选较原V2轻微下降`-0.10/-0.45bp`；March的Top20也下降`-0.36bp`。
  这违反了跨期无损门，说明它更像已有V2之外的宽截面反转信息，而不是稳定极端赢家识别器。
- 路径形状族和异常/冲击族在March的条件Rank IC下界分别为`-0.00139/-0.00140`，直接失去跨期资格。
- winner capture仍弱：三个条件族的Top10实际赢家lift约`0.31–0.38`，没有接近1。
- 严格原始覆盖也暴露出表示代价：20m个股减行业收益覆盖约`99%`，60m相对收益约`97%–98%`，
  同分钟T-1异常成交额约`94%–95%`，其余完整20分钟路径特征约`79%–89%`。探针使用同signal中位
  rank填充维持冻结人口，但任一特征族的最小原始覆盖均未达到预注册`98%`门槛。

因此，本轮证明“重新组织OHLCVA”还能增加宽截面排序信息，也能改善February的平均值；但它没有同时
提供稳定tail、跨期无损和足够覆盖，不能据此花费GPU训练V3。

## 门禁

`{"relative_position_family": false, "path_shape_family": false, "anomaly_impact_family": false}`

选中特征族：`None`。

通过要求包括：三段条件 Rank IC 及日期块下界为正；三段条件 Top10/Top20 spread 及下界为正；
February 相对冻结 V2 的 Top10/Top20 增量及下界为正；January/March 均值不得受损；每段覆盖率至少98%。

如果没有特征族通过，则按预注册规则正式停止同源 OHLCVA feature engineering，等待真正新增的股票级
PIT 信息（优先逐笔成交、订单流和 Level-2），不训练 V3。
