# Absolute Return Direct V1/V2 checkpoint 对照取证报告

## 1. 结论

本次对照确认：**step 2000 早停解决了 March Valid 的训练过量问题，但没有解决 April 的跨月失效。**

三种冻结分数——V1 step 2000、V1 epoch 1、V2 epoch 1——在相同 March/April 样本和相同取证口径下，均被判定为 `MULTIFACTOR_INSTABILITY`。因此：

- V2 两层结构不是问题的唯一来源；
- V1 在 step 2000 时已经形成相似的低波动、低 MA20 bias 等暴露；
- V2 扩大了部分暴露漂移，但并非从无到有地产生 April 反转；
- 继续只调整训练步数、epoch 数或 checkpoint 频率，不能修复根因。

本结论是冻结预测与 signal-time observable 的关联性取证，不是因果证明，也不改变 V1/V2 的正式终态。

## 2. 同口径结果

以下均为 120/240/480 分钟三个 horizon 的等权平均；Rank IC 与 spread 均按 signal time 横截面计算。

| checkpoint | March raw Rank IC | April raw Rank IC | March raw spread | April raw spread | April 行业中性 Rank IC |
|---|---:|---:|---:|---:|---:|
| V1 step 2000 | 0.0584 | **-0.0370** | 0.00512 | **-0.00688** | -0.0859 |
| V1 epoch 1 | 0.0474 | -0.0226 | 0.00373 | -0.00338 | -0.0492 |
| V2 epoch 1 | 0.0449 | -0.0213 | 0.00409 | -0.00840 | -0.0729 |

step 2000 是 March 上三者中最强的 checkpoint，但它在 April 的平均 Rank IC 和 spread 反而更差。这说明 March Huber 选出的更早 checkpoint 并没有形成跨月稳健优势，不能仅凭 March 的改善晋升它。

逐 horizon 的 raw Rank IC：

| checkpoint | period | 120m | 240m | 480m |
|---|---|---:|---:|---:|
| V1 step 2000 | March | 0.0435 | 0.0628 | 0.0690 |
| V1 step 2000 | April | -0.0345 | -0.0095 | -0.0670 |
| V1 epoch 1 | March | 0.0394 | 0.0466 | 0.0562 |
| V1 epoch 1 | April | -0.0162 | -0.0079 | -0.0436 |
| V2 epoch 1 | March | 0.0325 | 0.0489 | 0.0534 |
| V2 epoch 1 | April | 0.0064 | -0.0200 | -0.0504 |

三者都表现出 horizon 越长、March 到 April 的反转越严重。尤其 480m，不存在“换成较早 checkpoint 就恢复”的证据。

## 3. 暴露与收益翻转

| checkpoint | material feature-horizon 行 | 稳定暴露但 payoff 翻转 | 暴露漂移 | 240/480m 行业中性后恢复 |
|---|---:|---:|---:|---|
| V1 step 2000 | 73 | 47 | 12 | 否 |
| V1 epoch 1 | 93 | 61 | 7 | 否 |
| V2 epoch 1 | 121 | 67 | 24 | 否 |

这些行包含相关的滚动摘要，不能解释为同等数量的独立因子；它们用于比较暴露广度与稳定性。

早停确实缩小了暴露范围：V1 step 2000 的 material 行少于 V1 epoch 1 和 V2 epoch 1。但在剩余 73 行中，仍有 47 行属于“模型押注方向大致稳定、该因子的未来收益关系却在 April 翻转”。代表性证据包括：

- `stock_realized_vol_1200`：120m score exposure `-0.3331 → -0.4740`，future payoff `-0.0611 → +0.0315`；
- `stock_realized_vol_1200`：480m score exposure `-0.2701 → -0.3959`，future payoff `-0.0777 → +0.0458`；
- `slow_daily_ma20_bias`：240m score exposure `-0.3378 → -0.1600`，future payoff `-0.0658 → +0.2844`。

模型之间的完整 exposure 向量其实很相似：V1 step 2000 与 V2 epoch 1 的 Pearson 相关在 March 为 `0.936—0.969`，April 为 `0.914—0.921`。这进一步说明它们主要在学习同一类信息，只是强度不同。

逐时点 score 排序的一致性相对较低：V1 step 2000 与 V1 epoch 1 在 March 为 `0.509—0.537`，April 降至 `0.425—0.442`；与 V2 epoch 1 在 April 为 `0.348—0.369`。即便总体因子暴露相近，个股层面的具体排序仍不稳定。

## 4. 已排除的简单解释

- **不是单纯行业轮动。** April 行业中性 Rank IC 在三个 checkpoint 的 240/480m 均为负，且多数比 raw 结果更差。
- **不是 V2 单独引入的问题。** V1 step 2000 和 V1 epoch 1 同样出现稳定暴露对应 payoff 翻转。
- **不是只要更早停止就能修复。** step 2000 虽在 March 最优，却在 April 没有泛化优势。
- **不是只由极端收益样本造成。** V2 已有 trim/winsor 取证表明 April 负 spread 在去极值后仍存在；本次没有重复改变正式指标。

## 5. 数据口径与边界

- March：每个模型原始预测 `1,226,880` 行 / `1,008` timestamps；
- April：每个模型原始预测 `1,187,328` 行 / `1,008` timestamps；
- 240/480m 三模型有效人口完全一致；
- 120m 使用三者 valid mask 的严格交集：March `1,127,436` 行，排除 V1-only `3,898` 行；April `547,007` 行，排除 V1-only `953` 行；
- 所有比较均在严格交集上完成，没有为某模型静默补样本；
- April 是已读 Development replay，不是新的未见测试集；
- 未读取 May/June，未训练、未重新选 checkpoint、未执行 refit、策略、回测或交易。

## 6. 下一步建议

1. **保留 step 级验证作为训练基础设施。** 每 250—500 steps 记录训练/Valid 曲线是正确改进，但不把 step 2000 晋升为新正式模型。
2. **暂停继续调 epoch、容量和常规正则。** 当前证据已经把优先级从“训练时长问题”转向“estimand 与状态稳定性问题”。
3. **下一轮只做一个有界目标实验：共同成分与个股残差分解。** 保留最终绝对收益输出，但训练时分别预测市场/行业共同收益与个股残差，最终相加；同时将 factor-neutral residual 作为诊断目标。这样不会把产品目标偷偷改成纯 Rank IC。
4. **加入预注册的稳健性门，而不是只看单月平均。** checkpoint 必须同时满足相邻 Development 时间块不发生 Rank IC/spread 符号翻转，并报告波动、MA20 bias、市值、换手率等主要暴露的跨期稳定性。
5. **短、长 horizon 分开诊断。** 120m 与 240/480m 的学习速度和反转幅度不同；先测试共享 backbone、分组 loss/selector，不立刻扩大模型。
6. **若残差目标仍跨期翻转，再考虑新增信息。** 优先是状态变量或更直接的数据源，而不是继续堆叠同一 OHLCV 的相关滚动变换。

停止条件：若同一信息集下，factor-neutral/residual 目标在多个相邻 Development 块仍无稳定正向证据，则停止优化该 PatchTST 路线，不读取 May/June 试错。

## 7. 机器证据

- `summary.json`：总判定、三模型 diagnosis、输入 SHA 与权限边界；
- `model_period_metrics.csv`：raw/行业中性 Rank IC 与 spread；
- `score_exposures.csv`：三模型逐 feature/horizon 暴露；
- `factor_payoffs.csv`：共同的逐 feature/horizon future payoff；
- `score_similarity.csv`：逐时点模型 score 排序相关；
- `population_intersection.csv`：三模型有效人口交集审计。
