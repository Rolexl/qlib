# 横截面预测 Loss 设计建议与后续实验方案

> **核心结论**  
> 当前 V5 Loss 适合作为 infrastructure-clean 基线，也适合用于“只检验新 PIT 池”的 V7 对照实验；但若未来单独研究横截面排序目标，建议优先测试 **Rank Target Regression**，其次是 **Listwise / SoftRank**，再考虑 **LambdaRank**。V6 已证明：简单提高 pairwise 或 Top-tail 权重并不能稳定解决问题。

## 适用范围

- 主任务：未来 120m 个股相对股票池收益预测与横截面排序。
- 目标用途：同一 signal-time 内排序，进一步构造 Top10% / Top20% 等选股集合。
- 本文档不建议立即启动新训练；用途是冻结未来 Ranking Objective Study 的候选方案。

# 1. 当前 V5 Loss：合理，但不是纯排序最优解

V5 当前使用“分层收益回归 + Pairwise 排序”的联合损失：

$$
L = 1.0L_{final}+0.5L_{industry}+0.5L_{residual}+0.2L_{pairwise}
$$

最终收益满足：

$$
\hat y^{final}=\hat y^{industry}+\hat y^{residual}
$$

$$
y=y^{industry}+y^{residual}
$$

三个 Huber 项分别监督最终相对收益、行业共同成分和个股残差；Pairwise 则在同一完整 signal-time 横截面内，对真实收益 percentile 距离至少 0.4 的股票对进行排序约束。

## 1.1 为什么它是一个合理基线

- 保留了收益的符号与幅度信息，而不仅仅是“谁排在谁前面”。
- 行业头 + 残差头具有明确的经济分解，可同时建模行业共同强弱和行业内个股强弱。
- V5 已在 infrastructure-clean 条件下验证出稳定的宽截面正 Rank IC，因此该 Loss 不是“无效 Loss”。
- 每个 signal-time 作为一次 logical update，符合横截面任务以“完整截面”为基本样本单位的设计。

## 1.2 主要局限

> **已确认的梯度失衡**  
> 旧 V5 Loss 的 weighted regression gradient norm 约为 weighted pairwise 的 **56.9 倍**；两者 cosine 约 **+0.445**，说明主要问题是监督强度失衡，而不是明显方向冲突。

- 训练目标仍以收益回归为主，而最终产品主要使用横截面排序，训练目标与使用目标存在一定错位。
- 强回归监督容易让输出向条件均值收缩；V5 prediction std 仅约为 target std 的 4%–5%。
- Pairwise 只作为 0.2 的辅助项，并不直接优化整个截面的排序质量。
- 行业/残差两个辅助头的强监督有利于分解解释，但不一定最有利于最终 final score 的排序。

## 1.3 V6 给出的反例

不能把“pairwise 太弱”简单等价为“把 ranking/tail 权重大幅提高”。V6 使用 rank/tail 主导 Loss 后，输出离散度有所增加，但三个月 Rank IC 全部转负，且与 V5 排名高度负相关：

$$
Corr(rank_{V5}, rank_{V6})\approx -0.68\sim-0.75
$$

V6 更像极端事件候选器：它同时提升 winner 与 loser 的命中率，因此不能把“Top-tail 强监督”直接当成 long-only 排序的解决方案。

# 2. 面向横截面排序的候选 Loss 方案

若未来单独开一个 Ranking Objective Study，建议不要继续搜索 V5/V6 之间的权重折中，而是预注册少量、语义明确的排序目标。

## 2.1 方案 A：Rank Target Regression（优先推荐）

将同一 signal-time 内的真实相对收益转换为横截面 percentile：

$$
q_{i,t}=PercentileRank_t(y_{i,t}),\qquad q\in[0,1]
$$

模型主要预测未来横截面位置，而不是精确收益幅度。一个简单版本是：

$$
L=1.0\,Huber(\hat q,q)+0.1\,Huber(\hat y,y)
$$

优点：

- 与最终“排序 → 选股”的使用方式高度一致。
- 消除不同日期横截面收益 dispersion 的尺度差异，数值稳定。
- 复杂度低，不需要 $O(N^2)$ pair，也不需要随机抽 pair。

风险：

- 会损失一部分收益幅度信息，因此建议保留一个很弱的 return-regression 辅助项。

## 2.2 方案 B：Listwise Ranking

Pairwise 一次只比较两只股票，而真正的任务是对同一 signal-time 的完整股票列表进行排序。Listwise 可以直接对整个截面建模。

一种可用形式：

$$
q_i=\frac{\exp(y_i/\tau_y)}{\sum_j\exp(y_j/\tau_y)}
$$

$$
p_i=\frac{\exp(s_i/\tau_s)}{\sum_j\exp(s_j/\tau_s)}
$$

$$
L_{list}=-\sum_i q_i\log p_i
$$

优点：

- 整个横截面共同参与一次 loss，训练对象与排序任务更一致。
- 避免 pair sampling 带来的随机性与 pair-universe 设计问题。

风险：

- 温度参数会改变“关注顶部”还是“关注全截面”的程度，必须预先冻结，不能事后搜索。
- 收益极端值可能影响 soft target，需要冻结稳健归一化或 winsorization 合同。

## 2.3 方案 C：SoftRank / Soft Spearman

直接把训练目标对齐到 Rank IC：

$$
L_{rankIC}=-Corr(SoftRank(s),Rank(y))
$$

优点：

- 训练指标与核心评估指标 Rank IC 直接对齐。
- 适合 broad ranking，不依赖收益绝对尺度。

风险：

- 完整横截面的 soft-rank 计算更复杂，显存与数值稳定性需要单独验证。
- 它优化的是整体单调性，不保证 Top10/Top20 的经济收益一定稳定。

## 2.4 方案 D：LambdaRank / NDCG 风格

如果未来产品明确要求“顶部排序错误更贵”，可以使用位置敏感的 pairwise 权重：

$$
L=\sum_{i,j}|\Delta NDCG_{ij}|\cdot softplus[-d_{ij}(s_i-s_j)]
$$

优点：

- 能让顶部排序更重要，而不是所有 pair 等权。
- 比硬性的 TrueTop20-vs-Middle Loss 更连续。

风险：

- 需要先定义 relevance / gain，容易把产品偏好引入训练。
- 应作为后续方案，而不是第一优先级。

## 2.5 不建议优先采用：继续调普通 Pairwise 权重

不建议把主要精力放在 `0.2 → 0.5 → 1.0` 的权重搜索上。V6 已说明，简单提高排序/尾部监督会把模型推到完全不同的 score 语义，且可能强化“极端程度”而不是“正向收益方向”。

# 3. 推荐的未来 Ranking Objective Study

若未来 PIT / 数据问题稳定后，建议只预注册 3 个方案，不做大规模 loss sweep。

| 方案 | Loss 核心 | 主要目标 | 定位 |
|---|---|---|---|
| Baseline | V5 Huber + Pairwise | 保持现有成熟基线 | 必须保留 |
| Rank Regression | $Huber(\hat q,q)+0.1Huber(\hat y,y)$ | 直接预测横截面位置 | 第一优先 |
| Listwise / SoftRank | Listwise 或 Soft Spearman + 弱收益辅助 | 完整截面排序 | 第二优先 |

## 3.1 固定不变的实验原则

- 同一实验内只改变 Loss；PIT population、Feature、Label、模型容量、seed、optimizer、训练步数和时间切分全部冻结。
- 每个 signal-time 仍为一次 logical update；完整横截面先汇总，再计算 rank/listwise objective。
- future outcome observability 只决定哪些股票可参与监督，不得反向改变 PIT membership 或预测 TopK 身份。
- January 只用于 checkpoint 选择；February、March 只做冻结迁移评估；April 继续保持未读。
- 不做连续权重搜索，不根据 February/March 结果临时增加新的 Loss 变体。

## 3.2 核心评估指标

- daily Rank IC / ICIR：衡量 broad ranking。
- Top10% / Top20% − Middle：衡量高分区是否真正转化为正向相对收益。
- Decile monotonicity：检查 score → return 映射是否单调。
- winner lift 与 loser lift 成对报告，防止把“极端事件识别”误写成“赢家识别”。
- prediction std / target std：监控输出是否过度收缩。
- 同人口 Ridge：作为必须保留的简单基线。
- paired 5-day block bootstrap：用于跨日期稳定性和模型增量判断。

## 3.3 建议的晋级门

任何新的 ranking loss 不应只因 January 更好而晋级。建议至少满足：

- January / February / March 的 Rank IC 保持同方向为正。
- Top20−Middle 三个时期保持同方向为正，尤其不能再次出现 February 或 March 高分区翻转。
- 相对同人口 Ridge 的 Rank IC 或 Top20 指标存在跨期稳定增量，而不是只赢一个时期。
- 不能以明显增加 loser contamination 为代价换取 winner lift。

# 4. 与当前 V7 新 PIT 实验的关系

> **当前不应更改 Loss**  
> V7 的科学问题是“新 PIT population 是否改善横截面 alpha”。为了隔离 PIT 变量，V7 应继续使用 V5 Feature、模型与 Loss；所有依赖 Pool 的 Feature、Label、行业分解、pairwise percentile 和 Train scaler 按新 Pool 重算，但 Loss 本身不变。

只有当新 PIT population 的有效性被单独评估清楚后，才值得另开 Ranking Objective Study。否则 PIT 与 Loss 同时变化，无法判断改善来自何处。

# 5. 建议的执行顺序

1. 先完成 V7 PIT population audit；若人口规模、留存率、行业/市值集中度、outcome coverage 无异常，再训练一次 V7。
2. V7 继续使用 V5 Loss，不采用 V6 tail-aware Loss。
3. 若新 PIT population 自身没有改善，先冻结 PIT 结论，不立即用新 Loss“补救”。
4. 若未来决定单独研究排序 Loss，优先跑 Rank Target Regression，再考虑 Listwise / SoftRank；LambdaRank 放在更后面。
5. 任何新 Loss 必须与 V5 Baseline 和同人口 Ridge 同时比较，并保持 April 未读。

# 6. 最终建议

当前 V5 Loss 的定位应当是：

> **合理、成熟、能学到宽截面排序，但训练目标仍偏收益回归，不代表已经是横截面排序的最优 objective。**

未来若专门优化排序，建议优先级为：

$$
Rank\ Target\ Regression > Listwise/SoftRank > LambdaRank > Pairwise\ 权重搜索
$$

其中最值得首先尝试的是：

> **直接预测横截面 percentile + 弱收益回归辅助。**

它既比 V5 更对齐排序，又不像 V6 那样显式追逐 tail membership，是当前最干净、最容易解释的下一代 ranking baseline。
