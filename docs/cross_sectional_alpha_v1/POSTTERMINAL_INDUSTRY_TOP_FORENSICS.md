# V1冻结预测：行业与Top端取证

结论：`INDUSTRY_COMPONENT_INSTABILITY_AND_TOP_TAIL_UNDERLEARNING`。本报告是V1终止后的研究取证，不晋升checkpoint，也不改变V1失败。

| segment      | estimator                  |   daily_rank_ic |   block_lower_95 |   top10_minus_middle |   top10_overlap_lift |
|:-------------|:---------------------------|----------------:|-----------------:|---------------------:|---------------------:|
| select_valid | raw_patchtst               |        0.086742 |         0.062895 |             0.000489 |             0.374022 |
| select_valid | equal_rank_ensemble        |        0.088180 |         0.063823 |             0.000316 |             0.373592 |
| select_valid | within_industry_residual   |        0.069174 |         0.048026 |             0.000091 |             0.523899 |
| select_valid | between_industry_component |        0.091122 |         0.048307 |             0.001372 |             1.097792 |
| february     | raw_patchtst               |        0.069352 |         0.041486 |            -0.000187 |             0.292314 |
| february     | equal_rank_ensemble        |        0.081604 |         0.052006 |            -0.000010 |             0.336465 |
| february     | within_industry_residual   |        0.066867 |         0.035141 |             0.000198 |             0.537756 |
| february     | between_industry_component |        0.038973 |        -0.008024 |            -0.000694 |             1.014730 |
| march        | raw_patchtst               |        0.088871 |         0.052089 |             0.001001 |             0.298639 |
| march        | equal_rank_ensemble        |        0.078798 |         0.045967 |             0.000337 |             0.299185 |
| march        | within_industry_residual   |        0.071120 |         0.039711 |             0.001009 |             0.727532 |
| march        | between_industry_component |        0.138575 |         0.077391 |             0.001704 |             1.329618 |

- 原始PatchTST的Top10 overlap lift在三个时期均低于1，正Rank IC主要来自Bottom规避和宽泛排序。
- 行业内残差目标在三个时期的Top10−Middle均为正；原始目标在February为负，行业成分是不稳定来源。
- PatchTST与Ridge等权rank融合仍有Top端非正时期，不能靠简单融合解决。
- 下一版应先改变estimand/loss，不扩模型、不堆特征；April及以后保持未读。
