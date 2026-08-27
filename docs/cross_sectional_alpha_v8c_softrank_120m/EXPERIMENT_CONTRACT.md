# Cross-sectional Alpha V8C SoftRank 120m 合同

状态：`FROZEN_BEFORE_PROFILE_AND_FORMAL_TRAINING`。

V8C 只改变排序 objective，完整复用 V7 PIT20 5%–10% candidate-mid80 人口、V5
dynamic12 + slow5 Feature、120m pool-relative Label、480m lookback、stride 5、Tiny PatchTST
`160,050` 参数、seed `20260822`、AdamW、BF16、8-GPU DDP、`5,873` supervised updates 和
Train/January/February/March 切分。April 及以后禁止读取。

两个既有输出头不增参数：

```text
head 0 = SoftRank score
head 1 = standardized pool-relative return
```

在每个完整 signal-time PIT 人口先 forward，再只用 outcome-observable 成员监督。对 score
减去 signal 均值，用 detached signal standard deviation 标准化（下限 `0.001`），不抽样任何
pair，用 chunked pairwise sigmoid 得到 soft percentile：

```text
soft_pct_i = (Σ_j sigmoid((z_i - z_j) / 0.1) - 0.5) / (N - 1)
Loss = 1.0 × (1 - Corr(soft_pct, target_percentile))
     + 0.1 × Huber(return_head, standardized_return)
```

pairwise chunk rows 固定为 `128`，correlation epsilon 固定为 `1e-6`。不搜索 temperature、std
floor、chunk、Loss 权重或任何 Feature/模型参数。

checkpoint 仅由完整 January 的 Top20−Middle 选择，且 Rank IC 必须大于零。终局报告
January/February/March Rank IC、Top10/Top20−Middle、winner/loser lift、score dispersion、return
head point metrics，以及相对同人口 Rank-Ridge 和 return-Ridge 的配对5日 block bootstrap。

若 February tail 仍为负或不存在跨期 Ridge 增量，终止 V8C，不回调近似常数。
