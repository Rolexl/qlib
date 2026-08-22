# Absolute Return Index Market State V1

## 结论

最终判定：`FAIL_INDEX_MARKET_COMMON_RETURN_GATE / EARLY_STOP_AFTER_ORIGIN_2026_01`。

本轮保持原市场共同收益target、时间切分、PatchTST容量、seed、loss、baseline和门禁不变，唯一新增五个宽基指数的25项因果分钟输入。首个January origin失败后，未运行February/March，也未训练个股残差。

- 平均RMSE skill vs最强无信息基线：`-0.0123%`；正skill为`3/7`。
- 平均RMSE skill vs同输入Ridge：`+2.1510%`；正skill为`7/7`。
- 120/240/480分钟Pearson全部为正：`False`。
- day-block bootstrap同时胜过无信息与Ridge的horizon：`0/7`。

| H | RMSE | Skill vs no-info | Skill vs Ridge | ACC | BAcc | MCC | AUC | Pearson |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 5 | 0.00156357 | -0.093% | +0.169% | 50.870% | 49.095% | -0.01838 | 49.208% | -0.01944 |
| 15 | 0.00273696 | +0.032% | +1.643% | 57.391% | 54.744% | +0.10163 | 55.169% | +0.06252 |
| 30 | 0.00388229 | -0.070% | +2.144% | 53.587% | 53.491% | +0.06823 | 54.549% | +0.04861 |
| 60 | 0.00545054 | +0.054% | +2.165% | 61.196% | 50.032% | +0.00304 | 55.966% | +0.07739 |
| 120 | 0.00738013 | -0.119% | +2.760% | 58.913% | 49.494% | -0.04210 | 49.410% | -0.03323 |
| 240 | 0.01032123 | -0.253% | +1.851% | 53.936% | 59.218% | +0.19690 | 63.399% | +0.15811 |
| 480 | 0.01430971 | +0.363% | +4.325% | 60.106% | 50.000% | +0.00000 | 65.855% | +0.28631 |

## 解释

指数信息不是完全无效：240/480分钟AUC分别为`63.40%`和`65.85%`，Pearson分别为`+0.1581`和`+0.2863`。但120分钟Pearson仍为负，整体RMSE没有稳定胜过“不预测变化”的简单基线；480分钟ACC较高但BAcc等于50%，主要来自类别偏置，不能解释为双向判断能力。

因此现阶段只能说新增指数数据改善了中长周期排序/状态辨识，尚不能支持继续训练“状态标准化个股残差”。后续若继续，应另立单变量合同，优先研究中长horizon的target/状态条件化，或补充IF/IH/IC/IM期货信息；不能继续调层数、epoch或普通正则。

## 训练产物

最佳checkpoint：step `60`，完整固定Valid七头Huber为`0.410711652`。

![Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)

![Per-head Train/Valid loss](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)

分组指标：[`BEST_CHECKPOINT_GROUPED_METRICS.csv`](BEST_CHECKPOINT_GROUPED_METRICS.csv)。源与分钟轴审计：[`SOURCE_AND_AXIS_AUDIT.md`](SOURCE_AND_AXIS_AUDIT.md)。
