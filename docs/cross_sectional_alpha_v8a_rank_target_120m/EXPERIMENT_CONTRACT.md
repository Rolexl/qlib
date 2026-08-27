# Cross-sectional Alpha V8A Rank Target Regression 合同

V8A 复用 V7 已冻结的每日 PIT20 换手率 5%–10% 候选池中间 80% 人口、数据、Feature、Train scaler、Tiny PatchTST backbone、容量、seed、optimizer、步数和时间切分。唯一主动变化是训练 objective 与两个既有输出头的语义。

两个输出头不增加参数：

- head 0：同一 signal-time 可观测监督样本中的真实收益 percentile；
- head 1：Train scaler 下的标准化 120m pool-relative return。

损失固定为：

```text
Loss = 1.0 × Huber(rank_head, target_percentile)
     + 0.1 × Huber(return_head, standardized_pool_relative_return)
```

不保留 V5/V7 pairwise、行业 Huber 或 residual Huber，不增加 BCE、AUC、Top-tail Loss、新 Feature 或新模型头。一个完整 signal-time 仍只产生一次 logical update，future outcome observability 仅决定监督 mask，不能改变 PIT population 或预测 TopK 身份。

January 仅选择 checkpoint；February、March 只做冻结迁移。April 及以后禁止读取。晋级要求 January/February/March Rank IC 和 Top20−Middle 均为正，并相对同人口 Ridge 呈现跨期稳定增量；失败后不搜索 Loss 权重。
