# Cross-sectional Alpha V8A–V8D Ranking Objective Study 终局对比

状态：`A_TO_D_SEQUENTIAL_STUDY_COMPLETE_ALL_FAIL_APRIL_UNREAD`。

## 结论

V8A–V8D 已严格按 A→B→C→D 顺序完成。四组都完整复用同一 V7 PIT20 5%–10%
candidate-mid80 人口、Feature、Label、Train scaler、Tiny PatchTST 容量、seed、optimizer、
`5,873` 个 supervised updates 和时间切分，只改变 objective。四组均为正式 `FAIL`；
April 及以后均未读取。

最重要的结论是：

> **当前 Feature/PIT 中存在稳定的线性宽截面信号，但四种 PatchTST 排序 objective 都没有在
> January→February→March 上稳定超过同人口 Rank-Ridge，也都没有保持三期 Top20−Middle 为正。**

因此，问题不能再简化为“V5 pairwise 太弱，换一个排序 Loss 就会好”。A–D 已经覆盖了
pointwise percentile、listwise distribution、broad Soft-Spearman 和 top-sensitive NDCG@20%；它们均无法
同时满足宽排序、February tail 和 Ridge 增量门。

## 冻结指标

Top20 均为 Top20%−Middle 的真实 120m pool-relative return，单位为 bp。

| 版本 | Objective | Best step | Jan IC | Jan Top20 | Feb IC | Feb Top20 | Mar IC | Mar Top20 | 运行时间 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V8A | percentile Huber + 0.1 return Huber | 2250 | 0.05696 | +8.10 | 0.01958 | -3.77 | 0.01300 | -3.62 | 21.6 min |
| V8B | Listwise CE + 0.1 return Huber | 1250 | 0.03832 | +7.76 | 0.03188 | -6.11 | 0.00768 | +3.17 | 23.6 min |
| V8C | Soft-Spearman + 0.1 return Huber | 250 | 0.03946 | -0.15 | 0.01878 | -0.53 | 0.05285 | +4.87 | 24.0 min |
| V8D | LambdaRank NDCG@20% + 0.1 return Huber | 250 | 0.03295 | +5.93 | -0.00835 | -1.20 | 0.01429 | +5.75 | 33.9 min |
| Rank-Ridge | Train percentile linear baseline | — | 0.06299 | +2.07 | 0.04655 | +4.25 | 0.03792 | +4.97 | — |

Rank-Ridge 是唯一在 January/February/March 同时保持 Rank IC 和 Top20 为正的方案。它不是最好的
January Top20，但它是当前合同下跨期最稳定的排序基线。

## 各 objective 回答了什么

- **V8A** 说明直接回归 percentile 可以在 checkpoint-selection 月形成强 tail，但不迁移；
- **V8B** 说明完整 list 交叉熵也会出现 January tail 选择偏差，February 反转更明显；
- **V8C** 显著恢复 score dispersion，并能让宽 Rank IC 随训练上升，但证明“直接优化宽排序”
  不等于“优化 Top20 经济收益”；
- **V8D** 使用有方向 percentile relevance，因此没有把目标偷换成绝对波动。它能在早期
  checkpoint 提高 January Top20，但 February Rank IC/Top20 仍为负，所以 top-sensitive objective 也没有
  解决时间稳定性。

四个弱 return head 的 RMSE skill 也均未稳定超过同人口 return-Ridge；它们不能被解释为有效的
原始收益幅度预测器。

## 决策

1. 停止 V8 objective 路线；不搜索 A 的 rank/return 权重、B 的 temperature、C 的 soft-rank
   近似常数或 D 的 relevance/gain/discount/cutoff。
2. 不把 A–D 中的最好数字当成无选择偏差的测试结果；这四组共同构成已经使用
   January/February/March 的 Development objective study。
3. 保留同人口 Rank-Ridge 作为当前排序基线和新信息增量门，不进行 April 测试或策略回测。
4. 如果继续横截面路线，下一次实验的主动变量应该是真正新的 PIT 信息或明确的时变状态，
   而不是第五种 OHLCVA 排序 Loss。新信息先用同人口 Rank-Ridge/冻结探针检验增量，再决定
   是否值得训练序列模型。

## 身份与边界

- V8A–V8D 每组都产生并验证 `loss_curve.json`、`TRAIN_VALID_LOSS_CURVE.png`、分项曲线、
  best/latest checkpoint、冻结预测、配对 bootstrap 和 terminal manifest；
- 四组最新读取日期均早于 `2026-04-01`；
- 未执行 multi-horizon、refit、策略、回测、交易或远端推送。

## Post-terminal checkpoint selector审计

V8正式结论冻结后，已增加不训练、只使用January冻结产物的Stable-Rank selector审计。结果确认
Tail-first selector会偏向January Top20峰值，但由于历史没有保存所有中间step的逐日预测和模型
权重，不能冒充完成了全checkpoint Stable-Rank重选。原V8结论未覆盖。

- [Stable-Rank审计](STABLE_SELECTOR_AUDIT.md)
- [未来selector合同](STABLE_SELECTOR_CONTRACT.md)

## 统一 Rank 标准复评

V8正式结论冻结后，已按仓库级统一Rank标准补齐完整PIT人口、宽排序、Top-tail、Rank方向、
收益头、同人口Rank-Ridge配对bootstrap、分组和score exposure指标。复评不训练、不重新选择
checkpoint、不读取April，原A–D正式FAIL保持不变：

- [V8A–V8D统一Rank标准评测](STANDARD_RANK_EVALUATION.md)
