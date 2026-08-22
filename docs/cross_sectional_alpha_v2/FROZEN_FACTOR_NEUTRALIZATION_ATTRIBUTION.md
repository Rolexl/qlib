# V2冻结最终分数：市值与换手率中性化归因

结论：`NO_V3_TRAINING_EXPOSURE_NEUTRALIZATION_NOT_SUFFICIENT`；分类：`SIZE_TURNOVER_EXPOSURE_NOT_SUFFICIENT_FOR_TAIL_FAILURE`。本分析只变换冻结score，不训练或晋升checkpoint。

## 结论解释

- 中性化在数值上成功：所有残差与截距/指定暴露的最大绝对矩都低于 `1e-17`；Top10中的最低市值组和
  最低换手率组占比也明显下降。因此，结果失败不能解释为中性化没有真正生效。
- 市值与换手率确实解释了冻结score的大量截面差异，但删除这些暴露后，February三个变体的Top10和
  Top20 spread仍全部为负；市值中性化还使February tail进一步恶化。
- 换手率及联合中性化显著提高了“真实未来Top10”的重叠lift，但没有改善Top10/Top20平均收益。这说明
  命中更多极端赢家的同时也纳入了足以抵消它们的亏损股票；重叠lift不能替代tail经济收益门。
- 三个变体在三段的Rank IC日期块下界仍为正，但换手率/联合中性化明显削弱Rank IC。这些暴露承载了
  一部分宽截面排序信号，却不是February高分尾部翻转的充分根因。

## 排序与tail

| segment      | score                             |   rank_ic |   rank_ic_block_lower |   top10_minus_middle |   top10_block_lower |   top20_minus_middle |   top20_block_lower |   actual_top10_lift |   adjacent_positive_steps |   d10_minus_d1 |
|:-------------|:----------------------------------|----------:|----------------------:|---------------------:|--------------------:|---------------------:|--------------------:|--------------------:|--------------------------:|---------------:|
| select_valid | final_control                     |  0.087235 |              0.063746 |             0.000433 |           -0.000398 |             0.000327 |           -0.000322 |            0.354976 |                         7 |       0.002917 |
| select_valid | size_neutral                      |  0.081320 |              0.059371 |             0.000374 |           -0.000317 |             0.000368 |           -0.000227 |            0.520654 |                         9 |       0.002954 |
| select_valid | turnover_neutral                  |  0.054905 |              0.046698 |             0.000356 |            0.000058 |             0.000484 |            0.000277 |            0.689595 |                         6 |       0.002294 |
| select_valid | size_turnover_interaction_neutral |  0.049929 |              0.040606 |             0.000016 |           -0.000568 |            -0.000127 |           -0.000620 |            0.873274 |                         7 |       0.002596 |
| february     | final_control                     |  0.068239 |              0.040701 |            -0.000217 |           -0.001117 |            -0.000073 |           -0.000805 |            0.288091 |                         6 |       0.002234 |
| february     | size_neutral                      |  0.073686 |              0.045582 |            -0.000567 |           -0.001509 |            -0.000398 |           -0.001203 |            0.354561 |                         5 |       0.002503 |
| february     | turnover_neutral                  |  0.025349 |              0.012417 |            -0.000258 |           -0.000970 |            -0.000464 |           -0.000968 |            0.606816 |                         5 |       0.001546 |
| february     | size_turnover_interaction_neutral |  0.032022 |              0.022960 |            -0.000487 |           -0.000886 |            -0.000466 |           -0.000827 |            0.771492 |                         3 |       0.001609 |
| march        | final_control                     |  0.093104 |              0.056635 |             0.000915 |            0.000102 |             0.000875 |            0.000133 |            0.275216 |                         8 |       0.004095 |
| march        | size_neutral                      |  0.074949 |              0.044118 |            -0.000008 |           -0.000584 |             0.000009 |           -0.000473 |            0.338505 |                         5 |       0.003444 |
| march        | turnover_neutral                  |  0.045787 |              0.024806 |             0.000616 |           -0.000034 |             0.000424 |           -0.000074 |            0.793502 |                         7 |       0.003758 |
| march        | size_turnover_interaction_neutral |  0.031284 |              0.017816 |            -0.000301 |           -0.000686 |            -0.000270 |           -0.000553 |            0.893039 |                         5 |       0.003033 |

## 低市值与低换手Top10暴露

| segment      | score                             | group_type          |   top10_share |   relative_exposure |
|:-------------|:----------------------------------|:--------------------|--------------:|--------------------:|
| select_valid | final_control                     | market_cap_quintile |      0.499602 |            2.502979 |
| select_valid | final_control                     | turnover_quintile   |      0.670004 |            3.356661 |
| select_valid | size_neutral                      | market_cap_quintile |      0.148237 |            0.742660 |
| select_valid | size_neutral                      | turnover_quintile   |      0.633780 |            3.175181 |
| select_valid | turnover_neutral                  | market_cap_quintile |      0.364968 |            1.828469 |
| select_valid | turnover_neutral                  | turnover_quintile   |      0.001111 |            0.005565 |
| select_valid | size_turnover_interaction_neutral | market_cap_quintile |      0.145384 |            0.728365 |
| select_valid | size_turnover_interaction_neutral | turnover_quintile   |      0.002407 |            0.012058 |
| february     | final_control                     | market_cap_quintile |      0.450917 |            2.258752 |
| february     | final_control                     | turnover_quintile   |      0.578396 |            2.897256 |
| february     | size_neutral                      | market_cap_quintile |      0.152750 |            0.765159 |
| february     | size_neutral                      | turnover_quintile   |      0.672463 |            3.368448 |
| february     | turnover_neutral                  | market_cap_quintile |      0.509274 |            2.551073 |
| february     | turnover_neutral                  | turnover_quintile   |      0.000695 |            0.003481 |
| february     | size_turnover_interaction_neutral | market_cap_quintile |      0.246583 |            1.235194 |
| february     | size_turnover_interaction_neutral | turnover_quintile   |      0.004309 |            0.021583 |
| march        | final_control                     | market_cap_quintile |      0.427086 |            2.139162 |
| march        | final_control                     | turnover_quintile   |      0.658639 |            3.299041 |
| march        | size_neutral                      | market_cap_quintile |      0.127632 |            0.639278 |
| march        | size_neutral                      | turnover_quintile   |      0.703664 |            3.524565 |
| march        | turnover_neutral                  | market_cap_quintile |      0.440863 |            2.208169 |
| march        | turnover_neutral                  | turnover_quintile   |      0.001030 |            0.005160 |
| march        | size_turnover_interaction_neutral | market_cap_quintile |      0.192069 |            0.962025 |
| march        | size_turnover_interaction_neutral | turnover_quintile   |      0.002113 |            0.010584 |

## 正交性审计

| segment      | variant                           |   signal_times |   maximum_absolute_residual_moment |   mean_score_std_before |   mean_score_std_after |
|:-------------|:----------------------------------|---------------:|-----------------------------------:|------------------------:|-----------------------:|
| february     | size_neutral                      |            611 |                       9.308576e-19 |            1.411255e-03 |           1.348481e-03 |
| february     | size_turnover_interaction_neutral |            611 |                       5.605444e-18 |            1.411255e-03 |           9.504854e-04 |
| february     | turnover_neutral                  |            611 |                       1.294015e-18 |            1.411255e-03 |           1.018216e-03 |
| march        | size_neutral                      |            987 |                       1.098609e-18 |            1.519437e-03 |           1.452572e-03 |
| march        | size_turnover_interaction_neutral |            987 |                       5.560645e-18 |            1.519437e-03 |           9.753516e-04 |
| march        | turnover_neutral                  |            987 |                       1.541423e-18 |            1.519437e-03 |           1.033594e-03 |
| select_valid | size_neutral                      |            917 |                       1.219451e-18 |            1.603017e-03 |           1.519614e-03 |
| select_valid | size_turnover_interaction_neutral |            917 |                       5.546886e-18 |            1.603017e-03 |           1.095578e-03 |
| select_valid | turnover_neutral                  |            917 |                       1.303614e-18 |            1.603017e-03 |           1.158224e-03 |

## V3资格

`{"size_neutral": false, "turnover_neutral": false, "size_turnover_interaction_neutral": false}`

只有某个中性化score在January/February/March同时取得正Rank IC下界、正Top10/Top20平均spread和正tail
日期块下界，才允许提出一组120m V3训练候选。

## 下一步

当前Feature信息集上的score后处理、普通loss调整和PatchTST容量/epoch调节到此停止。下一步先做一个
不训练的数据可用性与PIT时序审计，寻找真正新增的信息源，优先检查逐笔/盘口订单流、集合竞价与
涨跌停/停复牌状态、公告事件等股票级状态；通过覆盖率、时间可得性和跨月稳定性审计后，才允许冻结
一个单信息族、同人口、同120m目标的有界增量实验。

April及以后未读取；未执行训练、多horizon、refit、策略、回测、交易或推送。
