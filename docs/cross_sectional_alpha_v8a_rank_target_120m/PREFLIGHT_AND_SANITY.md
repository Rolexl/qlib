# V8A Rank Target 训练前检查

状态：`PASS_V8A_RANK_TARGET_PREFLIGHT_AND_SMALL_SAMPLE_OVERFIT`。

## Percentile 与真实 sequence 梯度链

- 从 January 冻结 V7 PIT 人口中确定性抽取 32 个 supervised signal，共 19,360 行；
- 按 `average rank` 逐 signal 重算 `(rank - 1) / (n - 1)`；
- 与物化 `target_percentile` 最大绝对误差：`2.9765e-08`；
- 使用 8 条真实 480m sequence 前向、双头 Loss 反向，全部梯度有限；
- backbone 参数量：`160,050`，与 V7 相同。

## 256条固定样本过拟合

- dropout：`0`；
- 固定 January 同一 signal 的 256 条 observable sequence；
- AdamW，学习率 `0.003`，weight decay `0`，1000 updates；
- total loss：`0.868628 → 0.002299`；
- rank Huber：`0.781183 → 0.001002`；
- return Huber：`0.874458 → 0.012976`；
- 判定：`PASS`。

该结果说明 V8A 的两个输出头、rank percentile、return target、mask、归一化和优化器梯度链能够在固定小样本上拟合。该检查不是正式训练，不产生 checkpoint 选择；未读取 April 及以后数据。
