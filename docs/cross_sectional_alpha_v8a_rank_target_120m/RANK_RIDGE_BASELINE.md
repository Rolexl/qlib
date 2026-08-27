# V8A 同目标 Rank-Ridge 基线

状态：`PASS_V8A_EXACT_FULL_PIT_RANK_TARGET_RIDGE_BASELINE`。

该基线与 V8A 使用相同的 V7 PIT20 5%–10% mid80 人口、相同 endpoint dynamic12 + slow5 Feature、
相同 Train/January/February/March 边界，直接预测完整 signal-time 内的真实 target percentile。
仅在 January 按与正式模型相同的 Top20 主指标、正 Rank IC 约束和 Top10 tie-break 选择 alpha；
February/March 不参与调参，April 及以后未读取。

冻结 alpha 为 `1e-6`，Train outcome-observable 行数为 `3,660,080`。

| 时段 | Rank IC | Rank IC 5日块下界 | Top10−Middle | Top20−Middle |
|---|---:|---:|---:|---:|
| January | 0.062994 | 0.040282 | 4.08 bp | 2.07 bp |
| February | 0.046547 | 0.042759 | 5.64 bp | 4.25 bp |
| March | 0.037921 | 0.010400 | 8.90 bp | 4.97 bp |

三期 Rank IC 和 Top20−Middle 均为正，且 February 没有复现 V7 PatchTST 的高分尾部翻负。因此它是
V8A 的主要同 objective 模型增量门：V8A 不能只比 V7 好，而必须证明相对该 Rank-Ridge 有跨期稳定增量。

机器身份与预测位于：

- `artifacts/cross_sectional_alpha_v8a_rank_target_120m/run_v1/comparators/rank_ridge/manifest.json`

该步骤没有训练 PatchTST，也没有执行策略、回测、交易或远端推送。
