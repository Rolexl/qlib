# Cross-sectional Alpha V8D LambdaRank NDCG@20% 合同

状态：`FROZEN_BEFORE_PROFILE_AND_FORMAL_TRAINING`。

V8D 是 A→B→C→D 顺序 objective study 的最后一项。只改变排序 objective，完整复用 V7
PIT20 5%–10% candidate-mid80 人口、V5 dynamic12 + slow5 Feature、120m pool-relative
Label、480m lookback、stride 5、Tiny PatchTST `160,050` 参数、seed `20260822`、AdamW、
BF16、8-GPU DDP、`5,873` supervised updates 和时间切分。April 及以后禁止读取。

两个既有输出头不增参数：

```text
head 0 = LambdaRank NDCG@20% score
head 1 = standardized pool-relative return
```

每个完整 signal-time PIT 人口先 forward，再只用 outcome-observable 成员监督。为避免重复 V6
的 tail-magnitude 语义，relevance 严格使用有方向的 target percentile `q∈[0,1]`，不使用
`|return|`、`|q-0.5|` 或 winner/loser 共同极端标签。

```text
gain(q) = 2^q - 1
discount(position) = 1 / log2(position + 2), position < ceil(0.2N)
                     0,                         otherwise

ΔNDCG_ij = |(gain_i-gain_j)(discount_pos_i-discount_pos_j)| / IDCG@20%

Loss_rank = Σ_{q_i>q_j} ΔNDCG_ij × softplus(-(score_i-score_j)/1.0)
            / Σ_{q_i>q_j} ΔNDCG_ij

Loss = 1.0 × Loss_rank + 0.1 × Huber(return_head, standardized_return)
```

- predicted position 在当前 score 上硬排序并 detach，score 同分时按 row-id 升序打破平局；
- 使用全部严格 `q_i>q_j` 且 `ΔNDCG>0` 的 pair，不抽样，chunk rows=`128`；
- cutoff 固定为当前 observable list 的 `20%`，score temperature=`1.0`；
- 不搜索 relevance、gain、discount、cutoff、temperature、chunk 或 Loss 权重。

checkpoint 仅由完整 January Top20−Middle 选择，Rank IC 必须大于零。终局报告三个已授权
时期的 Rank IC、Top10/Top20−Middle、winner/loser lift、score dispersion、return head 指标，以及与
同人口 Rank-Ridge/return-Ridge 的配对5日 block bootstrap。失败后终止 D 路线，不搜索上述常数。
