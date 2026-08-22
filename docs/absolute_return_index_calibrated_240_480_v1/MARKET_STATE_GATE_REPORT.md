# Absolute Return Index Calibrated 240/480 V1

## 结论

最终判定：`FAIL_INDEX_CALIBRATED_240_480_GATE / EARLY_STOP_AFTER_ORIGIN_2026_01`。

本轮先修复 split-local label maturity，再使用互不重叠的 Train、Valid-select、Calibration、Evaluation 四段。模型只训练 240/480m：共享 31 通道 PatchTST encoder，每个 horizon 各有收益头和上涨概率头；Loss 为等权标准化 Huber + `0.1 × BCE`。最佳 checkpoint 为 step 15，只由完整固定 Valid-select 收益 Huber 选择。

| H | Raw Pearson | Raw RMSE skill | Calibrated RMSE skill | Probability AUC | Probability BAcc | Day-block CI low |
|--:|--:|--:|--:|--:|--:|--:|
| 240m | +0.1461 | +0.088% | -2.771% | 66.27% | 50.00% | -0.00002183 |
| 480m | +0.1949 | +0.057% | -4.767% | 43.65% | 47.81% | -0.00005635 |

四项门禁全部未同时满足：

- 两个 horizon 校准后均未胜最强无信息基线；
- 240m 校准斜率因 Calibration 期负相关被约束为 0，最终退化成常数；
- 两个概率头的校准阈值均未在 January 保持双向识别能力；
- 两个 horizon 的逐交易日 bootstrap 置信区间都跨越 0。

## 根因解释

这次结果比“模型完全没学到东西”更具体：映射在连续时间块发生翻转。

| 时间段 | 240m Raw Pearson | 480m Raw Pearson | 240m target mean | 480m target mean |
|:--|--:|--:|--:|--:|
| Valid-select | -0.2222 | -0.0922 | -0.200% | -0.339% |
| Calibration | -0.1381 | +0.0357 | -0.097% | -0.024% |
| January Evaluation | +0.1461 | +0.1949 | +0.148% | +0.444% |

因此 Calibration 学到的负/弱映射进入 January 后方向改变。原始收益输出在 January 仅以约 `0.06%–0.09%` 的极小 RMSE skill 胜过常数基线，远不足以抵抗这种状态漂移；BCE 概率头也没有提供稳定修复。这个证据支持“当前可观测历史指数状态不足以稳定预测未来共同收益”，而不是继续调整层数、宽度、epoch 或普通正则。

## 时间与样本审计

| Segment | 区间 | 有效市场时点 |
|:--|:--|--:|
| Train | 2025-07-01—2025-11-03 | 3,854 |
| Valid-select | 2025-11-03—2025-12-01 | 893 |
| Calibration | 2025-12-01—2026-01-05 | 1,034 |
| Evaluation | 2026-01-05—2026-02-02 | 893 |

每段都排除 47 个未成熟 240m 标签和 94 个未成熟 480m 标签。未读取 April、May、June。按 stop-on-first-failure 合同，不运行 February/March origin，也不训练个股 residual。

## 训练产物

- 最佳 checkpoint：step 15；Valid-select 等头标准化 Huber `0.478859292`。
- 可恢复 `last.pt`、Train-only scaler、calibration、Ridge、逐日指标和冻结 Evaluation 预测均已保留。

![Train/Valid loss](TRAIN_VALID_LOSS_CURVE.png)

![Per-head Train/Valid loss](PER_HEAD_TRAIN_VALID_LOSS_CURVES.png)
