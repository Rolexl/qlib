# Absolute Return Direct V1 epoch 内过拟合定位计划

## 目的

不修改冻结 V1，只定位 March Valid loss 在 epoch 1 内何时达到最低点、何时开始持续转差。

## 固定实验

- Train：`[2025-07-01, 2026-03-02)`；Valid：`[2026-03-02, 2026-04-01)`。
- 沿用 V1 的数据、12+5 特征、7 个收益头、模型、standardized Huber、AdamW、seed、8×GPU、每卡 batch 256。
- 学习率 scheduler 仍按原 6 epoch 计算，只执行前 2 epoch。
- 每 100 个 optimizer steps 记录全局 Train window loss、各头 loss、学习率、梯度范数和吞吐。
- 在 step `100/250/500/1000/1500/2000/3000/4416/6000/8832` 对完整 March Valid 评估并保存诊断 checkpoint。

## 停止与边界

- 到 step 8832 后停止，不做正式 checkpoint 晋升。
- 不读取 April、May、June；不 refit，不执行策略、回测、交易或推送。
- 结果只能回答“过拟合从何时开始”，不能证明模型具备新的泛化能力。
