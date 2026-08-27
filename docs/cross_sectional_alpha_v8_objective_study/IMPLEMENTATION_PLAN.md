# Cross-sectional Alpha V8A–V8D Ranking Objective Study

状态：`V8A_COMPLETE_FAIL / V8B_COMPLETE_FAIL / V8C_COMPLETE_FAIL / V8D_COMPLETE_FAIL / STUDY_TERMINAL`。

V8A 已完成 8-GPU、120m、单 seed 正式训练。冻结 best step 为 `2250`，正式结论为
`FAIL_V8A_RANK_TARGET_STOP_NO_WEIGHT_SEARCH_NO_APRIL`：January Top20−Middle 为 `+8.10 bp`，
但 February/March 分别为 `−3.77/−3.62 bp`，且两期均显著弱于同目标 Rank-Ridge。
因此不得在 V8A 内继续搜索 rank/return 权重。V8B 亦已完成，正式结论为
`FAIL_V8B_LISTWISE_STOP_NO_TEMPERATURE_OR_WEIGHT_SEARCH_NO_APRIL`：January Top20−Middle 为
`+7.76 bp`，February/March 为 `−6.11/+3.17 bp`，且三期 Rank IC 均弱于同人口
Rank-Ridge。用户已授权并已按 A→B→C→D 顺序完成全部四组实验。

V8C 已完成，正式结论为
`FAIL_V8C_SOFT_SPEARMAN_STOP_NO_APPROXIMATION_OR_WEIGHT_SEARCH_NO_APRIL`：冻结 best step `250`，
January/February/March Rank IC 为 `0.03946/0.01878/0.05285`，Top20−Middle 为
`−0.15/−0.53/+4.87 bp`。它消除了 score 尺度收缩，但未修复 February tail，且不存在
跨期 Rank-Ridge 增量。

V8D 亦已完成，正式结论为
`FAIL_V8D_LAMBDARANK_NDCG20_STOP_NO_SEMANTIC_OR_WEIGHT_SEARCH_NO_APRIL`：冻结 best step `250`，
January/February/March Rank IC 为 `0.03295/−0.00835/0.01429`，Top20−Middle 为
`+5.93/−1.20/+5.75 bp`。February 的宽排序与 Top20 均未通过，且不存在跨期 Rank-Ridge 增量。
V8 objective study 至此终止，完整横向结论见 [FINAL_COMPARISON.md](FINAL_COMPARISON.md)。

终止后已执行只读Stable-Rank selector审计，用于分离宽排序checkpoint selection与Top-tail晋级门；
该审计不训练、不重选、不改变上述正式结论。详见
[STABLE_SELECTOR_AUDIT.md](STABLE_SELECTOR_AUDIT.md)与
[STABLE_SELECTOR_CONTRACT.md](STABLE_SELECTOR_CONTRACT.md)。

## 1. 共同冻结基线

V8A–V8D 都是独立的 Ranking Objective 实验。所有版本共同复用并冻结：

- PIT：每日使用 T-1 结束的最近 20 个交易所交易日完整换手率，先筛 5%–10%，再保留候选池内部 P10–P90；
- V7 已物化的完整 signal-time PIT population、pool-dependent Feature、Label 与 Train scaler；
- Feature：V5 dynamic12 + slow5；
- 120m pool-relative target、480m lookback、stride 5；
- Tiny PatchTST backbone、`160,050` 参数、dropout `0.1`；
- seed `20260822`、AdamW、学习率、scheduler、weight decay、BF16、8-GPU DDP、5873 supervised updates；
- 每个完整 signal-time 一次 logical update；future outcome observability 仅作为监督 mask；
- January 选择 checkpoint，February/March 是冻结 Development 迁移诊断；April 及以后禁止读取；
- 每250 steps记录完整固定 January Train/Valid Loss、Rank IC、Top10/Top20、score dispersion，并保存 best/latest checkpoint；
- 每次正式训练必须生成 `loss_curve.json`、`TRAIN_VALID_LOSS_CURVE.png`、分项 Loss 曲线和完整评测报告。

不得在 V8A–V8D 之间改变 PIT、Feature、backbone、容量、seed、optimizer、训练步数或时间切分。每个版本只能改变预注册 objective 及其必需的输出语义。

## 2. 四个版本

### V8A：Rank Target Regression（已完成，FAIL）

复用两个既有输出头，不增加参数：

```text
head 0 = target percentile score
head 1 = standardized pool-relative return

Loss = 1.0 × Huber(rank_head, target_percentile)
     + 0.1 × Huber(return_head, standardized_return)
```

- 排序指标使用 rank head；
- RMSE/MAE/方向诊断使用 return head；
- 不使用 pairwise、行业 Huber、residual Huber、BCE、AUC 或 Top-tail Loss；
- 同时增加相同 PIT、相同 endpoint Feature 的 Rank-Ridge，直接预测 Train target percentile。

### V8B：Listwise Ranking（已完成，FAIL）

目标是在完整 signal-time list 上优化分布交叉熵。正式实施前必须单独冻结：

- 使用 percentile relevance，避免 raw return 极端值主导；
- score/target temperature；
- 数值稳定与全 signal DDP normalization；
- 一个且仅一个温度组合，不搜索。

V8B 冻结为：

```text
q = softmax((target_percentile - 0.5) / 1.0)
p = softmax(rank_score / 1.0)

Loss = 1.0 × CrossEntropy(q, p)
     + 0.1 × Huber(return_head, standardized_return)
```

- target percentile 已在 `[0,1]` 内，因此不再 winsorize raw return；
- 只在 outcome-observable 成员上形成 supervised list，但完整 PIT population 仍全部 forward 和打分；
- target/score temperature 都固定为 `1.0`，不搜索；
- 复用 V8A 的两个头和弱 return 辅助监督，不增加参数。

### V8C：SoftRank / Soft Spearman（已完成，FAIL）

目标是直接最小化 soft Rank IC。正式训练前先做有界 runtime/gradient profile，验证约600只股票完整截面的：

- 显存、吞吐、有限梯度；
- 8卡全 signal 等价性；
- exact resume；
- soft-rank 近似参数固定且不搜索。

本轮用户已授权按顺序训练；仍必须先通过 profile，不得搜索 soft-rank 近似常数。

V8C 已在 profile 前冻结为不抽样任何 pair 的 chunked pairwise-sigmoid SoftRank：当前 signal
score 按 detached standard deviation 标准化（floor `0.001`），temperature `0.1`、chunk rows
`128`，以 `1 - Corr(soft_percentile, target_percentile)` 为主 Loss，加 `0.1` 弱收益
Huber。这些近似常数不得搜索。

### V8D：LambdaRank / NDCG（已完成，FAIL）

位置敏感 objective，仅用于检验顶部排序。正式实施前必须冻结 relevance、gain、discount 与 pair 权重，并证明不会重新形成 V6 的“winner 与 loser 同时提升”的 tail-magnitude score。V8D 优先级最低。

V8D 已在 profile 前冻结为 LambdaRank NDCG@20%：relevance 为有方向的 target percentile，
gain=`2^q-1`，discount=`1/log2(position+2)` 并在当前 observable list 的 Top20% 截断；
以全部严格 `q_i>q_j` pair 的 `|ΔNDCG|` 加权 logistic loss 主监督，不抽样 pair，score
temperature=`1.0`、chunk rows=`128`，加 `0.1` 弱收益 Huber。禁止搜索上述语义和常数。

## 3. 共同报告与晋级门

每个版本都必须报告 January/February/March：

- daily Rank IC / ICIR 与日期块置信区间；
- Top10−Middle、Top20−Middle；
- decile monotonicity；
- winner lift 与 loser lift；
- outcome coverage；
- score dispersion；
- return head 存在时的 RMSE、MAE、ACC/BAcc/AUC/MCC；
- 相对冻结 V7 return-Ridge 的配对5日 block bootstrap；
- 相对同 objective 线性基线的增量（适用时）。

晋级至少要求：

1. January/February/March Rank IC 均为正；
2. 三期 Top20−Middle 均为正，February 必须修复；
3. 不以显著增加 loser contamination 换取 winner lift；
4. 相对同人口线性基线存在跨期稳定增量；
5. 不根据 February/March 结果回调 Loss 常数。

V8A–V8D 是 Development objective study，不得把多版本中表现最好者描述为未经选择偏差的最终测试结果。April 继续保持 sealed。

## 4. 执行顺序

```text
V8A Rank Target Regression
  ↓ 完整冻结报告与决策
V8B Listwise（需另行授权）
  ↓
V8C SoftRank（先工程 profile，再另行授权训练）
  ↓
V8D LambdaRank（最后，需另行授权）
```

V8A/V8B/V8C/V8D 已依次实施并终止各自 objective 路线内的搜索。四组均未通过共同晋级门；
不得继续搜索 Loss 权重、temperature、SoftRank 近似常数或 LambdaRank 语义。April 及以后保持 sealed。
