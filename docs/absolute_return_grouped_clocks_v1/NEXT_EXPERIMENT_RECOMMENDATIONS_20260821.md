# Courage Strict 下一次实验建议（2026-08-21）

状态：`RESEARCH_RECOMMENDATION / NOT_TRAINING_AUTHORIZATION`。

本文汇总 V1 step-curve、V2 two-layer、multi-rate、grouped-clocks 及 March/April/May 取证后形成的下一次实验建议。它不改写既有结果，不授权重新训练、读取 June/July/August、refit、策略、回测、交易或远端推送。

## 1. 核心判断

下一次实验应当先修复评测人口，再改善训练采样和可观测性；暂不增加模型容量、同源 rolling 特征或 Market＋Residual 分解。

- 现有失败的主要证据是跨月因子收益和暴露不稳定，不是单纯“epoch 不够”。
- global batch 2048 对当前早停诊断偏大，但不是 April/May 失效的根因。
- 数据保存 stride=5 合理；所有 horizon 都用相同训练密度不理想，尤其 120/240/480 分钟 Label 高度重叠。
- 当前 Train 已打乱，不存在“后半段日期完全没训练”的顺序饥饿；但早期 checkpoint 只覆盖了训练行的随机子集，必须增加覆盖审计。

## 2. P0：训练前必须完成的数据修复

下一次训练前，必须先修复并验收 April/May replay provider：

1. official-minute axis 与 canonical Train/March 逐字段一致；
2. stride=5 的 AM/PM signal grid 与 Label grid 完全一致；
3. 每个 horizon 在上午和下午都存在合法 Label，不能再只有每天 24 个上午时点；
4. T-1 slow features、industry、raw bars 达到预注册覆盖门槛；
5. Train/Valid 每个 horizon 按 target-end/availability 做动态 purge；
6. 输出可机读 parity manifest 和 provider/catalog SHA-256。

旧 April/May 结果继续保留为历史证据，但不能用错误人口为下一模型调参。现有 fail-closed 审计入口为 `qlib/contrib/data/absolute_return_direct_v1/replay_repair_audit.py`。

## 3. 数据 stride 与训练采样

### 3.1 保留物化数据的 stride=5

不重建成更稀疏的数据集。stride=5 与最短 5 分钟 horizon 对齐，也保留了后续调整 sampler 的自由度。PatchTST 内部的 `patch_length=30 / patch_stride=15` 是模型切片参数，不是样本 stride，本轮不改。

March 相邻 stride=5 Label 的诊断相关性为：

| Horizon | 相邻 Label 相关性 |
|---:|---:|
| 5m | -0.028 |
| 15m | 0.700 |
| 30m | 0.862 |
| 60m | 0.932 |
| 120m | 0.968 |
| 240m | 0.984 |
| 480m | 0.993 |

这说明长 horizon 的名义行数远大于有效独立时间样本数。

### 3.2 下一次训练的推荐有效 stride

优先采用一个固定主方案，不同时搜索大量组合：

| Head group | Horizon | 推荐有效训练 stride |
|---|---|---:|
| short | 5/15/30/60 | 5 分钟 |
| mid | 120 | 15 分钟 |
| long | 240/480 | 30 分钟 |

实现时保留同一个 stride=5 provider，通过 per-head target mask 或分组 sampler 降低长 horizon 的重叠权重；每个 head 的 loss 仍按自身合法 Label 数归一化。Valid population 保持固定 stride=5，不随训练采样改变。若主方案失败，只允许将 long 诊断性改为 stride=60，不形成无限 stride 搜索。

## 4. Shuffle 与覆盖控制

- 保留 Train 内部 shuffle；禁止按日期顺序直接喂给优化器。
- shuffle 只发生在冻结 Train 区间内，不改变时间切分，也不构成未来信息泄漏。
- 将普通全局随机排列升级为确定性的 `date × instrument × AM/PM × signal-slot` 分层覆盖 sampler；层内随机，跨 rank 不重复。
- 每 250 steps 输出覆盖审计：累计/窗口内 unique dates、instruments、AM/PM、signal slots、各 horizon 合法 Label 数和重复率。
- checkpoint 选择不要求强制训练满一个 epoch。是否停止由固定 Valid 指标决定，但报告必须同时披露累计样本数及相对一次完整遍历的覆盖比例。

当前 March-origin Train 有 9,043,104 行；旧 global batch 2048 下约 4,416 steps/epoch。旧 grouped checkpoint 在 `1000 warm-up + 250 group steps` 时被选中，只产生 2,560,000 次样本抽取，约为一次遍历的 28.3%。由于已启用 shuffle，这 28.3% 分散在整个时间区间，并非仅来自较早日期。

## 5. Batch、学习率与训练预算

下一次主实验建议：

| 参数 | 建议值 |
|---|---:|
| GPU | 8 |
| precision | BF16 |
| batch/GPU | 128 |
| global batch | 1024 |
| DataLoader workers/GPU | 8（profiling 通过后冻结） |
| 初始学习率 | `1.5e-4` |
| weight decay | `1e-2` |
| gradient clip | `1.0` |
| Valid 间隔 | 250 global optimizer steps |

global batch 从 2048 减半时，先按线性规则把 learning rate 从 `3e-4` 降到 `1.5e-4`。训练预算、warm-up 和不同实验的比较统一按 `samples_seen = global_batch × optimizer_steps` 表示，不能直接比较相同步数或强制相同 epoch。

优化器和学习率调度新增以下硬约束：

- 从 step 1 到训练终点只允许一套 AdamW optimizer；不得在 warm-up、head group 或候选 step 之间重建 optimizer，Adam 一阶/二阶状态必须连续。
- 只允许一条连续 scheduler：按预注册总样本预算的前 5% linear warm-up 到 peak learning rate `1.5e-4`，其后单次 cosine decay；不得按 group 重启 warm-up 或 cosine。
- scheduler 的进度按累计 `samples_seen` 解释；resume 后必须恢复 optimizer、scheduler、sampler 和累计样本状态，不能从头计时。
- weight decay `1e-2` 仅施加于普通矩阵权重；bias、LayerNorm 和 embedding 参数使用 `weight_decay=0`。
- 每 250-step window 记录裁剪前 gradient norm 的 median/p95/max、`gradient_clip_norm=1.0` 的触发比例以及实际 learning rate。若长期接近 100% steps 被裁剪，应先判定学习率/梯度尺度异常，而不是继续增加正则。

只保留一个有界诊断分支：global batch 512。它只能在 1024 主实验优化稳定但早停仍过粗时执行，并且必须匹配相同累计样本预算；不再重复运行 batch 2048。

## 6. 模型与 loss 边界

- 保持 V1 的共享 PatchTST、七个绝对未来收益头和最终整体收益预测。
- 共享 backbone 与七个 heads 从 step 1 到训练终点全程端到端联合训练；禁止在 1000 steps 或任何候选点冻结 backbone。
- 下一次主实验不使用 grouped residual adapters，不执行“joint warm-up 后只训练 adapters/heads”，也不组装来自不同训练时钟的局部 state。
- 暂不恢复 Market＋Residual 分解，暂不增加概率头，也不增加同源复杂 Feature。
- 继续使用 equal-head standardized Huber 作为训练和 checkpoint 主指标。
- `5–60 / 120 / 240–480` 只在训练采样密度、loss 记录和诊断上分组；不立即扩展 backbone。
- grouped-clocks 已证明“所有 horizon 共用停止时钟”不是主要根因，因此本轮不再大范围搜索各组训练时长。

当前模型约 742,119 个可训练参数；`d_model=128`、3 层 Transformer、4 heads、FFN 256、dropout `0.1` 和 industry embedding 16 暂无过大证据，本轮保持不变。`lookback=1200`、`patch_length=30`、`patch_stride=15` 对长 horizon 合理但可能弱化 5/15 分钟最近信息，也不与本轮训练机制修复同时修改。

Huber 与产品指标的边界必须明确：标准化 `Huber(delta=1.0)` 适合稳健位置预测，但不完全等价于条件均值/MSE，也不直接优化 ACC/AUC。它在本轮保持不变以避免多变量混淆。只有数据 parity 和本轮训练基础设施通过、收益预测仍失败时，才允许一个独立的 `Huber(delta=1.0) vs standardized MSE` 有界对照；两者必须使用完全相同的数据、sampler、seed、累计样本预算和评估人口，不增加第三种 loss。

若收益指标已经稳定而 5/15 分钟仍显著弱于长 horizon，下一项结构实验才允许在同一模型中增加最近 60--120 分钟的 `patch_length=5 / patch_stride=5` 近期分支，与现有长期分支融合。不得直接缩短全模型 1200 分钟 lookback，也不得同时修改 Feature、loss 和模型宽度。

## 7. 每 250 steps 的评估与保存

监控细则以 [NEXT_TRAINING_EVAL250_POLICY.md](NEXT_TRAINING_EVAL250_POLICY.md) 为准：

1. 每 250 steps 在固定完整 Valid population 上评估；
2. Train loss 使用刚结束的 250-step window，不能用累计均值冒充；
3. 仅按 `valid_equal_head_standardized_huber` 严格下降更新 `best.pt`；
4. 另存 `last.pt` 供 resume，不能用于模型选择；
5. 输出总体和七个 head 的 Train/Valid loss 曲线、原始 JSON、best step、epoch/sample-coverage 边界及 learning-rate 阶段；
6. 同步输出 gradient norm、clip 触发比例和 learning-rate 曲线，检查 clip 是否持续饱和；
7. checkpoint 必须包含模型、优化器、scheduler、scaler、sampler/cycle、global step、samples seen 和数据身份，验证可恢复一致性。

## 8. 训练后统一评测

每次训练结束必须输出同一份有限指标表，不能只写 loss：

- 收益预测：Huber、RMSE、MAE、bias、相对 zero/mean baseline skill；
- 方向诊断：ACC、majority ACC、ACC excess、balanced ACC、MCC、AUC、上涨率及双向 recall；
- 连续/排序诊断：Pearson、Rank IC、Top−Bottom spread；
- 稳定性：按相邻 Development 时间块和 horizon 报告符号，重点检查 120/240/480；
- 暴露：低波动、MA20 bias、市值、换手率及行业暴露的跨期方向和幅度；
- 不确定性：按交易日 block bootstrap 给出主要指标置信区间。

checkpoint 只能由固定 Valid loss 选择，ACC、Rank IC 或 April/May 指标不得反向参与 checkpoint 选择。April/May 已经消费，只能作为历史外推证据；在获得新的精确授权前不得读取 June/July/August。

主实验先使用一个预注册 seed。只有它同时通过数据、训练和内部 Development 稳定性门，才用两个额外预注册 seed 复核；三个 seed 必须全部报告，不能只保留最优 seed。单 seed 未通过时不通过增加 seed 反复抽取幸运结果。

## 9. 有界决策规则

下一次实验的目的，是判断“修复人口＋降低 batch＋控制 Label 重叠＋覆盖均衡”能否改善训练稳定性，不是承诺达到 60% ACC。

- 数据 parity 未通过：停止，不训练。
- 训练/恢复/曲线审计未通过：停止，不评测新时间块。
- optimizer/scheduler continuity、gradient clip 审计或 sampler 覆盖任一失败：视为训练基础设施失败，不解释为模型效果。
- 固定 Valid loss 没有稳定改善，或关键 horizon 在相邻 Development 块继续翻号：停止当前 OHLCV/PatchTST 优化方向。
- 只有内部 Development 稳定性通过后，才另行冻结新的未见时间区间和一次性评估授权。
- 若仍失败，下一优先级是新增真正的信息源或状态变量，而不是继续调 batch、epoch、dropout、模型宽度或堆叠相似因子。

## 10. 预期与限制

global batch 1024、分层 shuffle、分组有效 stride、连续端到端训练和不中断的 optimizer/scheduler 会提高优化更新粒度、样本覆盖可解释性并降低长 Label 重复权重，也会避免旧 grouped-clocks 在 backbone 仅训练 1000 steps 后冻结、随后重置优化状态的问题。但它们不能单独解决已经观察到的多因子 payoff reversal。因此，即使 Train/Valid 曲线更漂亮，也必须以跨时间块稳定性而不是单月平均作为继续条件。

## 11. 执行顺序

```text
P0  修复并验收 April/May replay 人口
 ↓
P1  stride=5 provider + 5/15/30 分组有效训练 stride
    global batch 1024 + 分层 shuffle/覆盖审计
    全 backbone/heads 连续联合训练
    单 optimizer + 单 sample-based scheduler
    每 250 steps 完整 Valid、best/last checkpoint 和曲线
 ↓
P2  P1 通过后，两个额外 seed 复核
 ↓
P3  收益预测仍失败时，只做 Huber vs MSE
 ↓
P4  收益已稳定但 5/15m 仍弱时，只做近期小 patch 分支
```

每一级只允许在上一级通过后启动，禁止把 P1、P3、P4 合并为一次无法归因的大改动。
