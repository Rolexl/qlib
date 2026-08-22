# V2冻结预测：Score Head与Top-tail归因

结论：`NO_V3_TRAINING_EARNED_COMMON_TAIL_UNDERLEARNING`；分类：`COMMON_TAIL_UNDERLEARNING_NOT_INDUSTRY_SUM_CONTAMINATION`。本分析不训练、不选择或晋升checkpoint，不改变V2终止状态。

## 同一pool-relative目标

| segment      | score                      |   rank_ic |   rank_ic_block_lower |   top10_minus_middle |   top10_block_lower |   top20_minus_middle |   top20_block_lower |   actual_top10_lift |   adjacent_positive_steps |   d10_minus_d1 |
|:-------------|:---------------------------|----------:|----------------------:|---------------------:|--------------------:|---------------------:|--------------------:|--------------------:|--------------------------:|---------------:|
| select_valid | final_score                |  0.087235 |              0.063746 |             0.000433 |           -0.000398 |             0.000327 |           -0.000322 |            0.354976 |                         7 |       0.002917 |
| select_valid | industry_head              |  0.083626 |              0.059525 |             0.000401 |           -0.000411 |             0.000230 |           -0.000307 |            0.358454 |                         7 |       0.002384 |
| select_valid | residual_head              |  0.087261 |              0.064685 |             0.000514 |           -0.000410 |             0.000407 |           -0.000289 |            0.367327 |                         8 |       0.002921 |
| select_valid | industry_neutralized_final |  0.076504 |              0.059899 |            -0.000001 |           -0.000521 |            -0.000027 |           -0.000510 |            0.464974 |                         7 |       0.002933 |
| february     | final_score                |  0.068239 |              0.040701 |            -0.000217 |           -0.001117 |            -0.000073 |           -0.000805 |            0.288091 |                         6 |       0.002234 |
| february     | industry_head              |  0.067715 |              0.040347 |            -0.000527 |           -0.001398 |            -0.000205 |           -0.000993 |            0.298642 |                         4 |       0.001901 |
| february     | residual_head              |  0.067933 |              0.040910 |            -0.000120 |           -0.001029 |             0.000019 |           -0.000717 |            0.293238 |                         5 |       0.002192 |
| february     | industry_neutralized_final |  0.063297 |              0.039925 |            -0.000021 |           -0.000422 |            -0.000080 |           -0.000613 |            0.427757 |                         6 |       0.002204 |
| march        | final_score                |  0.093104 |              0.056635 |             0.000915 |            0.000102 |             0.000875 |            0.000133 |            0.275216 |                         8 |       0.004095 |
| march        | industry_head              |  0.093475 |              0.059334 |             0.001118 |            0.000279 |             0.000922 |            0.000200 |            0.304731 |                         8 |       0.004206 |
| march        | residual_head              |  0.091968 |              0.056522 |             0.000832 |            0.000068 |             0.000810 |            0.000074 |            0.269685 |                         8 |       0.004028 |
| march        | industry_neutralized_final |  0.063662 |              0.039849 |             0.000315 |           -0.000234 |             0.000316 |           -0.000098 |            0.502784 |                         6 |       0.003040 |

## 严格行业内排序

| segment      | score                      |   within_rank_ic |   within_rank_ic_block_lower |   within_top10_minus_middle |   within_top10_block_lower |
|:-------------|:---------------------------|-----------------:|-----------------------------:|----------------------------:|---------------------------:|
| select_valid | final_score                |         0.080245 |                     0.061471 |                    0.000304 |                  -0.000354 |
| select_valid | industry_head              |         0.077756 |                     0.059915 |                    0.000286 |                  -0.000341 |
| select_valid | residual_head              |         0.079737 |                     0.060973 |                    0.000271 |                  -0.000396 |
| select_valid | industry_neutralized_final |         0.080245 |                     0.061639 |                    0.000304 |                  -0.000366 |
| february     | final_score                |         0.075097 |                     0.053046 |                    0.000250 |                  -0.000232 |
| february     | industry_head              |         0.073783 |                     0.050370 |                    0.000181 |                  -0.000357 |
| february     | residual_head              |         0.073468 |                     0.051465 |                    0.000303 |                  -0.000148 |
| february     | industry_neutralized_final |         0.075097 |                     0.053782 |                    0.000250 |                  -0.000238 |
| march        | final_score                |         0.067069 |                     0.039779 |                    0.000521 |                  -0.000141 |
| march        | industry_head              |         0.068959 |                     0.043825 |                    0.000698 |                   0.000072 |
| march        | residual_head              |         0.066141 |                     0.038434 |                    0.000502 |                  -0.000174 |
| march        | industry_neutralized_final |         0.067069 |                     0.041927 |                    0.000521 |                  -0.000135 |

## Top10重叠与行业集中度

| segment      | score                      |   final_top_overlap_fraction |   actual_top_lift |   industry_hhi |   industry_effective_count |   industry_max_share |
|:-------------|:---------------------------|-----------------------------:|------------------:|---------------:|---------------------------:|---------------------:|
| select_valid | final_score                |                     1.000000 |          0.354976 |       0.029895 |                  34.395309 |             0.071055 |
| select_valid | industry_head              |                     0.843048 |          0.358454 |       0.029165 |                  35.367969 |             0.070528 |
| select_valid | residual_head              |                     0.927569 |          0.367327 |       0.030176 |                  34.088439 |             0.072352 |
| select_valid | industry_neutralized_final |                     0.496054 |          0.464974 |       0.040515 |                  26.035451 |             0.105584 |
| february     | final_score                |                     1.000000 |          0.288091 |       0.034908 |                  29.690588 |             0.096184 |
| february     | industry_head              |                     0.844770 |          0.298642 |       0.034208 |                  30.224683 |             0.092663 |
| february     | residual_head              |                     0.930450 |          0.293238 |       0.035505 |                  29.294771 |             0.098289 |
| february     | industry_neutralized_final |                     0.458627 |          0.427757 |       0.037453 |                  28.764056 |             0.117929 |
| march        | final_score                |                     1.000000 |          0.275216 |       0.038865 |                  26.487444 |             0.112877 |
| march        | industry_head              |                     0.856221 |          0.304731 |       0.037613 |                  27.263444 |             0.110552 |
| march        | residual_head              |                     0.935823 |          0.269685 |       0.038872 |                  26.567996 |             0.112048 |
| march        | industry_neutralized_final |                     0.364092 |          0.502784 |       0.040095 |                  26.712629 |             0.120583 |

## Top10低市值/低换手暴露

| segment      | score                      | group_type          |   top10_share |   relative_exposure |
|:-------------|:---------------------------|:--------------------|--------------:|--------------------:|
| select_valid | final_score                | market_cap_quintile |      0.499602 |            2.502979 |
| select_valid | final_score                | turnover_quintile   |      0.670004 |            3.356661 |
| select_valid | industry_head              | market_cap_quintile |      0.557929 |            2.795190 |
| select_valid | industry_head              | turnover_quintile   |      0.719919 |            3.606735 |
| select_valid | residual_head              | market_cap_quintile |      0.466465 |            2.336965 |
| select_valid | residual_head              | turnover_quintile   |      0.634122 |            3.176896 |
| select_valid | industry_neutralized_final | market_cap_quintile |      0.373881 |            1.873122 |
| select_valid | industry_neutralized_final | turnover_quintile   |      0.509780 |            2.553955 |
| february     | final_score                | market_cap_quintile |      0.450917 |            2.258752 |
| february     | final_score                | turnover_quintile   |      0.578396 |            2.897256 |
| february     | industry_head              | market_cap_quintile |      0.531231 |            2.661060 |
| february     | industry_head              | turnover_quintile   |      0.581629 |            2.913451 |
| february     | residual_head              | market_cap_quintile |      0.415303 |            2.080352 |
| february     | residual_head              | turnover_quintile   |      0.568442 |            2.847395 |
| february     | industry_neutralized_final | market_cap_quintile |      0.335537 |            1.680783 |
| february     | industry_neutralized_final | turnover_quintile   |      0.494934 |            2.479186 |
| march        | final_score                | market_cap_quintile |      0.427086 |            2.139162 |
| march        | final_score                | turnover_quintile   |      0.658639 |            3.299041 |
| march        | industry_head              | market_cap_quintile |      0.512096 |            2.564955 |
| march        | industry_head              | turnover_quintile   |      0.632545 |            3.168338 |
| march        | residual_head              | market_cap_quintile |      0.390172 |            1.954268 |
| march        | residual_head              | turnover_quintile   |      0.661040 |            3.311065 |
| march        | industry_neutralized_final | market_cap_quintile |      0.280406 |            1.404479 |
| march        | industry_neutralized_final | turnover_quintile   |      0.431890 |            2.163284 |

## 归因解释

- 四种score在三个时间段的Rank IC日期块下界全部为正，D10−D1也全部为正；模型学到的是宽泛排序，
  不是完全随机。
- 所有score的实际Top10 lift均低于1，意味着预测Top10中真正未来Top10的比例低于随机10%基准。
  正Rank IC主要来自规避底部和中间分层，尚不能识别极端赢家。
- residual head与final score的Top10重叠约93%，industry head也重叠约84%–86%。industry head在严格
  行业内仍表现出明显个股排序，说明两个head没有形成干净的“行业共同成分/个股残差”专业化，而是在共享
  backbone上重复携带相似的个股排序信号。原因之一是final Huber对两个head施加相同梯度，且industry
  head仍接收个股输入；当前结构没有强制同一signal time×industry共享同一个industry输出，分解不可辨识。
- February中，residual head只把Top20 spread修到接近零，Top10仍为负；行业中性化把Top10负值大幅
  缩小但没有转正，Top20仍为负。行业共同成分会放大失败，但不是唯一根因。
- 最终score的Top10持续集中在截面低市值、低T-1换手股票。行业中性化降低了这种暴露，却仍未通过tail门，
  因而市值/换手暴露也是候选放大器，而不是已经得到证明的单一根因。

## V3资格

`{"residual_head": false, "industry_neutralized_final": false}`

资格要求残差头或行业中性化最终分数在January/February/March同时满足：Rank IC日期块下界为正、
Top10/Top20平均spread为正且各自日期块下界为正。未满足则不训练V3。

下一步不训练模型：只对冻结score做市值、T-1换手率及其交互的截面中性化/分桶归因，检查February尾部
翻转能否在不破坏January/March的情况下消失。若仍不能，停止在同一Feature信息集上调整loss或网络，
转向新增PIT状态信息。

April及以后未读取；未执行训练、多horizon、refit、策略、回测、交易或推送。
