# 09:30集合竞价三变量无训练探针

结论：`NO_AUCTION_FEATURE_INCREMENTAL_EXPERIMENT_EARNED`。方向只在Train冻结；January、February、March未参与方向选择。没有训练模型、
组合变量或选择checkpoint。

## Train方向冻结

| feature                                    |   train_raw_mean_daily_rank_ic |   frozen_sign | frozen_direction   |
|:-------------------------------------------|-------------------------------:|--------------:|:-------------------|
| auction_gap_to_T_minus_1_close             |                      -0.003538 |            -1 | negative           |
| auction_volume_over_T_minus_1_daily_volume |                      -0.053038 |            -1 | negative           |
| auction_amount_over_T_minus_1_market_cap   |                      -0.077305 |            -1 | negative           |

## Rank IC与tail结果

| segment      | feature                                    |   frozen_sign |   rank_ic |   rank_ic_block_lower |   top10_minus_middle |   top10_block_lower |   top20_minus_middle |   top20_block_lower |   top10_absolute |   actual_top10_lift |
|:-------------|:-------------------------------------------|--------------:|----------:|----------------------:|---------------------:|--------------------:|---------------------:|--------------------:|-----------------:|--------------------:|
| train        | auction_gap_to_T_minus_1_close             |            -1 |  0.003538 |             -0.003561 |            -0.001378 |           -0.001821 |            -0.000811 |           -0.001070 |        -0.001101 |            1.509897 |
| train        | auction_volume_over_T_minus_1_daily_volume |            -1 |  0.053038 |              0.045855 |             0.000337 |            0.000168 |             0.000265 |            0.000122 |         0.000544 |            0.801049 |
| train        | auction_amount_over_T_minus_1_market_cap   |            -1 |  0.077305 |              0.069071 |             0.000283 |            0.000069 |             0.000306 |            0.000140 |         0.000581 |            0.669980 |
| select_valid | auction_gap_to_T_minus_1_close             |            -1 | -0.005400 |             -0.027207 |            -0.001194 |           -0.003082 |            -0.000892 |           -0.002086 |         0.000163 |            1.489246 |
| select_valid | auction_volume_over_T_minus_1_daily_volume |            -1 |  0.034771 |              0.020021 |             0.000185 |           -0.000296 |             0.000248 |           -0.000204 |         0.001266 |            0.716810 |
| select_valid | auction_amount_over_T_minus_1_market_cap   |            -1 |  0.053479 |              0.030902 |             0.000286 |           -0.000411 |             0.000084 |           -0.000405 |         0.001502 |            0.645979 |
| february     | auction_gap_to_T_minus_1_close             |            -1 | -0.008557 |             -0.017701 |            -0.000535 |           -0.001526 |            -0.000502 |           -0.001282 |         0.000492 |            1.486661 |
| february     | auction_volume_over_T_minus_1_daily_volume |            -1 |  0.035620 |              0.024646 |            -0.000185 |           -0.000690 |            -0.000118 |           -0.000499 |         0.001065 |            0.750705 |
| february     | auction_amount_over_T_minus_1_market_cap   |            -1 |  0.050974 |              0.030401 |            -0.000321 |           -0.001282 |            -0.000308 |           -0.000980 |         0.000979 |            0.626851 |
| march        | auction_gap_to_T_minus_1_close             |            -1 |  0.022099 |             -0.005491 |            -0.000761 |           -0.002526 |            -0.000520 |           -0.001621 |        -0.002817 |            1.738111 |
| march        | auction_volume_over_T_minus_1_daily_volume |            -1 |  0.034777 |              0.019057 |             0.000307 |           -0.000135 |             0.000146 |           -0.000285 |        -0.001947 |            0.803958 |
| march        | auction_amount_over_T_minus_1_market_cap   |            -1 |  0.062112 |              0.039485 |             0.000246 |           -0.000360 |             0.000230 |           -0.000413 |        -0.001885 |            0.600135 |

## 增量实验资格

`{"auction_gap_to_T_minus_1_close": false, "auction_volume_over_T_minus_1_daily_volume": false, "auction_amount_over_T_minus_1_market_cap": false}`

## 解释

- 三个变量在Train均冻结为反向：集合竞价参与度越低，后续120m池相对收益平均越高。竞价量比和
  竞价额/市值的Train Rank IC分别为约0.053和0.077，三个迁移段的Rank IC日期块下界也全部为正，
  因而它们包含稳定的宽截面排序信息。
- 但这两项在February的Top10/Top20 spread均为负；January和March虽有部分正均值，日期块下界仍为负。
  它们更像弱的全截面流动性/关注度反转状态，不是稳定的极端赢家选择器。
- 竞价缺口反向在Train tail已经为负，January/February Rank IC也为负，明确不具备迁移稳定性。
- March三个变量的Top10绝对收益均为负，竞价量/额的池相对spread略正但置信下界为负。这再次说明
  相对排序、绝对收益和稳健Top-tail是三个不同门槛，不能相互替代。
- 竞价缺口的真实Top10 overlap lift大于1却平均spread为负，说明命中部分极端赢家的同时也选择了
  足够多的严重亏损股票；overlap同样不能替代经济tail指标。

单个变量必须在January、February、March三段同时取得正Rank IC日期块下界、正Top10/Top20平均spread
及各自正日期块下界，才获得一组显式集合竞价状态增量实验的提案资格；通过也不等于授权训练。

本探针使用当前同一OHLCVA源中独立的09:30行，不把它宣称为新数据源。没有读取April及以后模型人口，
没有执行训练、多horizon、refit、策略、回测、交易或远端推送。
