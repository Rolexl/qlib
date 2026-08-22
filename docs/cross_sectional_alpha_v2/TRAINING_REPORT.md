# Cross-sectional Alpha V2 — 120m训练报告

结论：`FAIL_V2_120M_STOP_NO_MULTI_HORIZON_NO_APRIL`。最佳checkpoint step `7750`。

V2不是“完全没有排序能力”：三个Development时间块的Rank IC及行业残差Rank IC置信下界均为正。
终止原因是February尾部排序翻转，Top10−Middle和Top20−Middle同时为负，违反预注册稳定性门。

## 门禁

| segment      |   model_rank_ic |   ridge_rank_ic |   increment |   rank_ic_block_lower |   top10_minus_middle |   top20_minus_middle |   within_industry_rank_ic |   within_industry_block_lower |   top10_absolute |
|:-------------|----------------:|----------------:|------------:|----------------------:|---------------------:|---------------------:|--------------------------:|------------------------------:|-----------------:|
| select_valid |        0.087235 |        0.077750 |    0.009485 |              0.063451 |             0.000433 |             0.000327 |                  0.078233 |                      0.060588 |         0.001794 |
| february     |        0.068239 |        0.082638 |   -0.014399 |              0.039923 |            -0.000217 |            -0.000073 |                  0.063877 |                      0.041156 |         0.000959 |
| march        |        0.093104 |        0.058353 |    0.034751 |              0.056691 |             0.000915 |             0.000875 |                  0.065493 |                      0.041089 |        -0.001426 |

## 点预测与排序

| segment      |     rmse |   accuracy |   balanced_accuracy |      auc |      mcc |   rank_daily_rank_ic |   rank_top10_minus_middle |   rank_top20_minus_middle |   rank_top10_actual_absolute_return |
|:-------------|---------:|-----------:|--------------------:|---------:|---------:|---------------------:|--------------------------:|--------------------------:|------------------------------------:|
| train        | 0.016423 |   0.535571 |            0.535609 | 0.550873 | 0.072277 |             0.108412 |                  0.000382 |                  0.000415 |                            0.000748 |
| select_valid | 0.019319 |   0.530343 |            0.530314 | 0.542345 | 0.061052 |             0.087235 |                  0.000433 |                  0.000327 |                            0.001794 |
| february     | 0.016371 |   0.524677 |            0.524688 | 0.533631 | 0.049427 |             0.068239 |                 -0.000217 |                 -0.000073 |                            0.000959 |
| march        | 0.017890 |   0.535561 |            0.535549 | 0.550027 | 0.071204 |             0.093104 |                  0.000915 |                  0.000875 |                           -0.001426 |

## 门禁逐项判定

- 三段Rank IC日期块95%置信下界均大于0：PASS。
- 三段行业残差Rank IC日期块95%置信下界均大于0：PASS。
- 至少两段超过同人口Ridge：PASS（January、March）。
- 三段相对Ridge的平均Rank IC增量为`+0.009945`，高于`+0.002`：PASS。
- 三段Top10−Middle均为正：FAIL（February `-0.000217`）。
- 三段Top20−Middle均为正：FAIL（February `-0.000073`）。

ACC/AUC只作为诊断：Development三段ACC为`52.47%–53.56%`，AUC为`53.36%–55.00%`；它们不是本横截面
路线的选择门。March虽有正相对spread，但Top10绝对收益为负，再次说明横截面排序分数不能解释为绝对收益预测。

## 解释

行业分解与Pairwise loss让整体排序保持显著正相关，却没有解决最顶端样本的跨月稳定性。Valid Pairwise从随机
`log(2)=0.6931`只降至约`0.687`，说明学到的顺序边际较弱；继续加epoch、调PatchTST宽度或直接扩展多horizon
没有证据支持。

下一步只建议先对冻结预测做score-head/tail归因，不训练：比较最终分数、行业头、个股残差头和行业中性化
分数在January/February/March的decile单调性、Top10误选和行业集中度。只有其中一种构造稳定修复February
尾部后，才预注册一组同人口、同seed的120m V3；否则应转向新增状态信息或进一步条件化PIT池。

April及以后未读取；未执行多horizon、refit、策略、回测、交易或推送。

![loss](TRAIN_VALID_LOSS_CURVE.png)

![components](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
