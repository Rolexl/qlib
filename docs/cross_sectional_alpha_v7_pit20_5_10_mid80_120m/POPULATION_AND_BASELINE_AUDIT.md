# Cross-sectional Alpha V7：Population 与同人口 Ridge 审计

状态：`PASS_V7_PRETRAINING_AUDIT_READY_FOR_SINGLE_FORMAL_RUN`。

## PIT population

每日严格使用 T-1 结束的最近 20 个交易所交易日，要求 20/20 个自由流通换手率值有效，不向更早日期回溯。先筛 `[5%,10%]`，再保留候选池 average-rank percentile `[0.1,0.9]`。

| 指标 | 结果 |
|---|---:|
| 交易日 | 182 |
| 候选池日均 / 最终池日均 | 821.59 / 656.59 |
| 最终池最小 / 最大 | 468 / 873 |
| 候选池保留比例均值 | 79.92% |
| 日间 retention 均值 | 93.28% |
| 行业 HHI 最大值 | 0.09895 |
| Unknown 行业率均值 | 0.70% |
| 与 V5 Pool 的 Jaccard 均值 | 0.3473 |

新池不是旧池的小幅 mask 调整：日均 Jaccard 约 0.35，因此 V7 与 V5 只能比较整套 universe 系统，不能解释成同人口模型提升。

为支持首个 Train signal 的完整 480m lookback，另用同一冻结规则计算 `2025-06-27`、`2025-06-30` 两个支持交易日。支持池只生成历史 Feature，不进入训练、验证或 Label 人口。

## Outcome、purge 与行业身份

- 完整人口：5,673,648 行、8,640 个 signal、2,524 只实际人口股票；
- outcome coverage：Train / January / February / March 为 `94.64% / 95.45% / 95.04% / 95.29%`；
- Train→January 已按 target end-time purge：移除 24 个 Train signal slots、11,544 个原始人口行；
- 最新 target time 为 `2026-03-31 14:59:00`，未读取 April；
- 181 个低于 100 可观测成员的 signal 全部局限于分钟源边界 slot 115/235。仍保留完整 PIT 前向，但维持 `minimum_pool_members=100`，这些 cell 不降低门槛、转为 zero-supervision；
- 初版审计曾误用二级行业码查细行业词表，smoke test 在训练前将其拦截。现已固定使用 effective-dated `daily_industry.industry_code`，细行业已知行率 `99.30%`；
- Pool 1m return/breadth、行业 5m return median/breadth/amount-ratio median、pool-relative Label、行业分解、pair percentile 和 Train scaler 均按 V7 重算。

## 同人口 Ridge

Ridge 只使用相同信息集的 signal-time endpoint，Train observed rows 拟合，January 从冻结 alpha grid 选择 `alpha=0.001`。这是 V7 PatchTST 的模型增量基线。

| 时段 | Rank IC | Rank IC 5d lower95 | Top10−Middle | Top20−Middle | Top10 winner lift |
|---|---:|---:|---:|---:|---:|
| January | 0.04409 | 0.02537 | 0.000732 | 0.000708 | 1.1902 |
| February | 0.05008 | 0.03792 | 0.002101 | 0.001376 | 1.2421 |
| March | 0.01000 | -0.01033 | 0.000441 | -0.000131 | 1.1133 |

结论：新 PIT universe 在简单 Ridge 下已修复旧 V5 的 February tail，但 March Top20 仍略负，说明 universe hypothesis 有局部改善、尚未达到三期稳定门。正式 PatchTST 只有在三期 Rank IC/Top20 均为正且相对该 Ridge 有稳定配对增量时才能 PASS。

## 边界

下一步只允许同 seed、同参数的一组正式 120m V7 训练；不扫描 20/60 日、5–10/5–12/5–15 或 mid70/mid80/mid90，不改 Feature/Loss/模型，不读取 April，不执行策略、回测、交易或远端推送。
