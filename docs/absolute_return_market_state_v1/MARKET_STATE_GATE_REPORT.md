# Absolute Return Market State V1

## 结论

最终判定：`FAIL_MARKET_COMMON_RETURN_GATE`。

该实验只回答同一PIT池的未来共同收益能否由signal-time可见的六项市场聚合序列稳定预测。它没有训练个股模型，没有改变绝对收益Label，也没有读取April、May或June。

| Origin | Skill vs best no-info | Skill vs Ridge | Positive vs no-info | Positive vs Ridge | Core Pearson positive | Gate |
|:--|--:|--:|--:|--:|:--:|:--|
| origin_2026_01 | -0.224% | +0.383% | 2/7 | 6/7 | False | FAIL |

日级bootstrap附加门（每个已执行origin至少4/7 horizon同时胜过最佳无信息基线与Ridge）为：`FAIL`。

执行完整度：`1/3` origins。首个FAIL后按合同停止：`origin_2026_01`。

## 逐horizon结果

| Origin | H | RMSE | Skill vs no-info | Skill vs Ridge | ACC | BAcc | MCC | AUC | Pearson |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| origin_2026_01 | 5 | 0.00156349 | -0.088% | +0.071% | 54.348% | 48.795% | -0.03463 | 48.687% | -0.02762 |
| origin_2026_01 | 15 | 0.00273746 | +0.014% | +0.378% | 56.196% | 51.692% | +0.04325 | 51.659% | +0.05691 |
| origin_2026_01 | 30 | 0.00388791 | -0.215% | +0.512% | 60.652% | 50.000% | +0.00000 | 49.362% | -0.02224 |
| origin_2026_01 | 60 | 0.00546547 | -0.220% | +0.110% | 61.413% | 50.000% | +0.00000 | 47.208% | -0.03373 |
| origin_2026_01 | 120 | 0.00745357 | -1.115% | -0.152% | 42.391% | 49.021% | -0.02650 | 39.399% | -0.14984 |
| origin_2026_01 | 240 | 0.01026484 | +0.295% | +0.840% | 61.596% | 50.000% | +0.00000 | 60.656% | +0.12280 |
| origin_2026_01 | 480 | 0.01439627 | -0.240% | +0.923% | 60.106% | 50.000% | +0.00000 | 45.663% | -0.08746 |

## 决策边界

若判定为FAIL，按预注册计划停止：不训练状态标准化个股残差，不读取April及以后数据，不调PatchTST层数、宽度、epoch或普通正则。下一次继续必须先取得真正新增且PIT可审计的指数、ETF或股指期货分钟信息源。

若判定为PASS，才允许另立`absolute_return_state_normalized_residual_v1`合同；最终输出仍须重构为绝对收益。

每个origin均保留`loss_curve.json`、最佳/恢复checkpoint、两张训练曲线、预测、逐日指标、Ridge系数、scaler和manifest。

## 训练可观测性

验证点为`5/10/15/30/60/120` steps，最佳checkpoint由完整固定Valid的七头标准化Huber严格最小值选择；本次最佳step为`30`，Valid loss为`0.409582680`。

![Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)

![Per-head Train/Valid loss](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)

最佳checkpoint分组指标见[`BEST_CHECKPOINT_GROUPED_METRICS.csv`](BEST_CHECKPOINT_GROUPED_METRICS.csv)。市场模型没有股票身份，因此行业和换手率维度明确记为`NOT_APPLICABLE_MARKET_TIMESTAMP_MODEL`，没有伪造股票分组。

外部市场数据可得性见[`DATA_SOURCE_AVAILABILITY.md`](DATA_SOURCE_AVAILABILITY.md)。
