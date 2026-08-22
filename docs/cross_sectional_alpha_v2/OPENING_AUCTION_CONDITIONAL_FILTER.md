# 冻结模型高分区内的集合竞价条件过滤

结论：`STOP_CURRENT_OHLCVA_AUCTION_CONDITIONAL_ROUTE_NO_V3`。本实验没有训练、混合权重或阈值搜索；只用Train已冻结的反向竞价方向，在冻结
模型Top20/Top40候选内分别筛出条件Top10/Top20。

## 条件选择结果

| segment      | feature                                    |   conditional_top10_minus_middle |   conditional_top10_minus_middle_block_lower |   conditional_minus_original_top10 |   conditional_top20_minus_middle |   conditional_top20_minus_middle_block_lower |   conditional_minus_original_top20 |   conditional_top10_absolute |   conditional_top10_actual_lift |   top10_change_fraction |   top20_change_fraction |
|:-------------|:-------------------------------------------|---------------------------------:|---------------------------------------------:|-----------------------------------:|---------------------------------:|---------------------------------------------:|-----------------------------------:|-----------------------------:|--------------------------------:|------------------------:|------------------------:|
| select_valid | auction_volume_over_T_minus_1_daily_volume |                         0.000208 |                                    -0.000462 |                          -0.000226 |                         0.000026 |                                    -0.000462 |                          -0.000301 |                     0.001568 |                        0.379027 |                0.508749 |                0.486078 |
| select_valid | auction_amount_over_T_minus_1_market_cap   |                         0.000167 |                                    -0.000538 |                          -0.000267 |                         0.000075 |                                    -0.000441 |                          -0.000252 |                     0.001528 |                        0.360734 |                0.452627 |                0.420460 |
| february     | auction_volume_over_T_minus_1_daily_volume |                        -0.000005 |                                    -0.000749 |                           0.000213 |                         0.000004 |                                    -0.000557 |                           0.000076 |                     0.001171 |                        0.339709 |                0.477202 |                0.479856 |
| february     | auction_amount_over_T_minus_1_market_cap   |                        -0.000077 |                                    -0.000885 |                           0.000141 |                        -0.000036 |                                    -0.000630 |                           0.000036 |                     0.001099 |                        0.298496 |                0.444070 |                0.425136 |
| march        | auction_volume_over_T_minus_1_daily_volume |                         0.000856 |                                     0.000146 |                          -0.000061 |                         0.000783 |                                     0.000224 |                          -0.000092 |                    -0.001485 |                        0.337419 |                0.494172 |                0.486218 |
| march        | auction_amount_over_T_minus_1_market_cap   |                         0.000863 |                                     0.000125 |                          -0.000053 |                         0.000775 |                                     0.000140 |                          -0.000100 |                    -0.001477 |                        0.319956 |                0.445566 |                0.430508 |

## 资格

`{"auction_volume_over_T_minus_1_daily_volume": false, "auction_amount_over_T_minus_1_market_cap": false}`

## 解释

- February确有局部改善：低竞价量过滤使Top10相对原模型提高约2.13bp、Top20提高约0.76bp；低竞价额
  过滤分别提高约1.41bp和0.36bp。但条件Top10/Top20相对Middle仍接近零或为负，日期块下界也全部为负，
  因而没有把February修成可重复的正tail。
- January两种过滤均损害原模型：Top10下降约2.26–2.67bp，Top20下降约2.52–3.01bp；不满足无损门。
- March条件tail仍为正且日期块下界为正，但相对原模型Top10下降约0.53–0.61bp、Top20下降约0.92–1.00bp。
  过滤保留了March方向，却没有提供增量。
- 条件过滤替换了约42%–51%的原Top10/Top20股票，改动并不小；实际Top10 lift仍仅约0.30–0.38，
  没有解决极端赢家识别问题。
- 结论是状态依赖：低竞价参与度在February能削弱错误暴露，却会损害January/March。固定规则无法跨期使用。

通过要求：条件Top10/Top20在January、February、March的相对Middle spread及日期块下界全部为正，
February相对原模型必须改善，且不能损害January/March均值。通过也只获得一组有界增量实验提案资格，
不自动授权训练。

若两项均失败，当前OHLCVA及集合竞价同源特征路线停止，不再继续搜索阈值、组合、loss或网络参数；
下一次模型实验必须等待真正新增的股票级PIT信息。

未读取April及以后模型人口；未执行训练、多horizon、refit、策略、回测、交易或远端推送。
