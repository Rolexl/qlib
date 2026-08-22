# 下一次训练的 250-step 评估、checkpoint 与曲线约束

状态：`ACCEPTED_MONITORING_POLICY / NOT_TRAINING_AUTHORIZATION`。

本文件只冻结下一次训练的监控和保存方式，不修改既有 V1、step-curve、V2 或 grouped-clocks 的历史结果，也不授权重新训练、读取 June 及以后数据、refit、策略或交易。

下一次实验的完整建议（数据修复、stride、shuffle、batch、覆盖审计、统一评测与停止规则）见 [NEXT_EXPERIMENT_RECOMMENDATIONS_20260821.md](NEXT_EXPERIMENT_RECOMMENDATIONS_20260821.md)。

## 1. 评估频率

- 从 global optimizer step 250 开始，每 250 steps 在同一份固定 Valid population 上完整评估一次。
- 若训练终点不是 250 的整数倍，终点额外评估一次。
- Train 与 Valid 同时记录 `equal-head standardized Huber` 以及七个 horizon 的 standardized Huber。
- Train 曲线使用刚结束的 250-step window loss；不使用从 step 1 开始的累计均值冒充当前 Train loss。
- Valid 曲线使用完整固定 Valid population；不抽样、不随机改变评估人口。
- 同一 250-step window 记录裁剪前 gradient norm 的 median/p95/max、clip 触发比例、learning rate、累计 samples seen 和 sampler 覆盖摘要。

## 2. Best checkpoint

- 唯一选择指标：`valid_equal_head_standardized_huber`，越小越好。
- Valid loss 严格降低时，原子更新 `best.pt`、`best.json` 和 SHA-256 sidecar；相同数值保留更早 step。
- `best.json` 必须记录 step、epoch、Valid 总 loss、七个 head loss、模型/优化器/scheduler/scaler 身份和数据人口身份。
- 另保存可恢复的 `last.pt`；`last.pt` 只用于中断恢复，不能替代 `best.pt` 做模型选择。
- April、May 或未来 Test 指标不得参与 best checkpoint 选择。

## 3. 曲线输出

每次训练结束自动输出：

1. `train_valid_loss_curve.png`：250-step Train window loss 与完整 Valid loss；
2. `per_head_valid_loss_curve.png`：七个 horizon 的 Valid loss；
3. `loss_curve.json`：绘图使用的原始逐点机器记录；
4. `gradient_lr_curve.png`：gradient norm、clip 触发比例与 learning rate；
5. 在图中标注 best step、epoch/sample-coverage 边界和学习率阶段，不做平滑后替换原始数值。

## 4. 既有数据的限制

现有 grouped-clocks artifact 没有记录 Train loss，只保存候选点的 Valid raw RMSE，因此不能追溯生成真实的 grouped-clocks Train/Valid loss 图。旧 V1 step-curve 具有同口径 Train/Valid standardized Huber，已单独绘图，但它只能解释冻结 V1 的历史训练动力学，不能冒充 grouped-clocks 曲线。

在重新执行训练前，还必须先完成 April/May replay provider 的官方分钟轴、PM signal/Label grid 和 T-1 slow-feature 历史覆盖修复及 parity 验收；否则更密的评估只会更精确地测量错误的数据人口。
