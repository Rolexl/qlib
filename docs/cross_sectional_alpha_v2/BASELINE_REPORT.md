# V2 hierarchical Ridge baseline

| segment      | component           |     rmse |   balanced_accuracy |   daily_rank_ic |   top10_minus_middle |
|:-------------|:--------------------|---------:|--------------------:|----------------:|---------------------:|
| select_valid | final_pool_relative | 0.019211 |            0.519141 |        0.077750 |             0.000467 |
| select_valid | industry_component  | 0.007866 |            0.626849 |        0.059098 |             0.002003 |
| select_valid | stock_residual      | 0.017520 |            0.522627 |        0.064011 |             0.000399 |
| february     | final_pool_relative | 0.016305 |            0.515383 |        0.082638 |             0.000481 |
| february     | industry_component  | 0.006665 |            0.624437 |        0.065053 |             0.001430 |
| february     | stock_residual      | 0.014817 |            0.524716 |        0.067410 |            -0.000006 |
| march        | final_pool_relative | 0.017900 |            0.516861 |        0.058353 |            -0.000833 |
| march        | industry_component  | 0.007825 |            0.604818 |        0.030084 |            -0.000930 |
| march        | stock_residual      | 0.016185 |            0.522475 |        0.064031 |             0.000440 |

Final score is bit-identical in population and algebraically identical to the frozen V1 Ridge score.
