# Cross-sectional Alpha V8B Listwise 120m 合同

状态：`V8B_CONTRACT_FROZEN_BEFORE_TRAINING`。

V8B 完整复用 V7 PIT20 5%–10% mid80 人口、V5 dynamic12 + slow5 Feature、120m pool-relative
Label、480m lookback、stride 5、V8A 相同 Tiny PatchTST 容量、seed、AdamW、学习率计划、
5873 updates、January checkpoint selection 和 February/March frozen transfer。

唯一主动变化是把 V8A 的 pointwise percentile Huber 替换成完整 observable list 的 Listwise
cross entropy：

```text
target_distribution = softmax((target_percentile - 0.5) / 1.0)
score_distribution  = softmax(rank_score / 1.0)

Loss = 1.0 × ListwiseCrossEntropy
     + 0.1 × Huber(return_head, standardized_pool_relative_return)
```

两个 temperature 均固定为 `1.0`，没有搜索。target percentile 已经稳健且有界，不再对 raw return
winsorize。future outcome observability 只决定 supervised list 成员，不能改变 signal-time PIT membership、
预测人口或 TopK 身份。

正式训练前必须通过：单机数值/梯度测试、8-rank 完整 signal DDP 梯度等价性、固定小样本过拟合、
有限梯度和 exact-resume 基础设施检查。April 及以后禁止读取。
